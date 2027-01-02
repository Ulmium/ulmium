"""OpenAI-compatible HTTP server."""

import asyncio
import base64
import json
import queue
import threading
import time
import uuid
from dataclasses import dataclass, field

from starlette.applications import Starlette
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

from .guide import JSON, Guides
from .scheduler import Request
from .text import Detokenizer, StopStrings, Thinking
from .tools import Calls, check_tools
from .vision import take_media


class Worker:
    """Runs the scheduler on its own thread and passes tokens to asyncio."""

    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.inbox: queue.Queue = queue.Queue()
        self.sinks: dict[Request, tuple] = {}
        self.error: str | None = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            while True:
                while not self.scheduler.busy or not self.inbox.empty():
                    action, requests, sink = self.inbox.get()
                    if action == "stop":
                        return
                    for request in requests:
                        if action == "cancel":
                            self.scheduler.cancel(request)
                            self.sinks.pop(request, None)
                            continue
                        self.sinks[request] = sink
                        try:
                            self.scheduler.add(request)
                        except ValueError as error:
                            self._send(request, error)
                for request, tokens in self.scheduler.step():
                    failed = request.finish_reason == "error"
                    self._send(request, RuntimeError(request.error) if failed else tokens)
        except Exception as error:  # noqa: BLE001 - the GPU state is unknown, so stop serving
            self.error = str(error)
            for request in list(self.sinks):
                self._send(request, RuntimeError(self.error))

    def _send(self, request, item):
        sink = self.sinks.get(request)
        if sink is None:
            return
        loop, out = sink
        done = isinstance(item, Exception) or request.finish_reason
        if done:
            del self.sinks[request]
        try:
            loop.call_soon_threadsafe(out.put_nowait, (item, request.finish_reason))
        except RuntimeError:  # the event loop has closed
            pass

    async def stream(self, *requests: Request):
        """Yields (new tokens, finish reason) until every request has ended."""
        if self.error:
            raise RuntimeError(self.error)
        out: asyncio.Queue = asyncio.Queue()
        self.inbox.put(("add", requests, (asyncio.get_running_loop(), out)))
        left = len(requests)
        try:
            while left:
                # The timeout covers a request that arrived as the worker failed.
                try:
                    item, reason = await asyncio.wait_for(out.get(), 5)
                except TimeoutError:
                    if self.error:
                        raise RuntimeError(self.error) from None
                    continue
                if isinstance(item, Exception):
                    raise item
                left -= bool(reason)
                yield item, reason
        finally:
            unfinished = [r for r in requests if not r.finish_reason]
            if unfinished:
                self.inbox.put(("cancel", unfinished, None))

    def stop(self):
        self.inbox.put(("stop", None, None))
        self.thread.join()


def _number(body, name, default, low, high, kind=float):
    value = body.get(name)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise ValueError(f"{name} must be a number from {low} to {high}")
    if kind is int and value != int(value):
        raise ValueError(f"{name} must be a whole number")
    return kind(value)


def parse_request(body: dict, prompt: list[int], stop_ids, default_max: int) -> Request:
    if body.get("n") not in (None, 1):
        raise ValueError("n must be 1")
    limit = 2**31 - 1
    max_tokens = _number(body, "max_tokens", default_max, 1, limit, int)
    return Request(
        prompt,
        max_tokens=_number(body, "max_completion_tokens", max_tokens, 1, limit, int),
        temperature=_number(body, "temperature", 1.0, 0, 100),
        top_p=_number(body, "top_p", 1.0, 0, 1),
        top_k=max(_number(body, "top_k", 0, -1, limit, int), 0),
        seed=_number(body, "seed", None, -(2**63), 2**63, int),
        stop_ids=frozenset() if body.get("ignore_eos") else stop_ids,
    )


def parse_format(body: dict) -> dict | None:
    """Returns the JSON schema that the answer must follow, if there is one."""
    form = body.get("response_format")
    if form is None:
        return None
    kind = form.get("type") if isinstance(form, dict) else None
    if kind == "text":
        return None
    if kind == "json_object":
        return JSON
    if kind != "json_schema":
        raise ValueError("the type of response_format must be text, json_object or json_schema")
    outer = form.get("json_schema")
    if not isinstance(outer, dict) or not isinstance(outer.get("schema"), dict):
        raise ValueError("response_format needs a JSON schema in json_schema.schema")
    return outer["schema"]


@dataclass
class Tools:
    """What a request says about tools."""

    shown: list[dict] = field(default_factory=list)  # those that the model knows of
    allowed: list[dict] = field(default_factory=list)  # and may call
    must: bool = False  # call one
    many: bool = True  # calls in one answer

    @property
    def strict(self) -> bool:
        """Whether something about the calls has to be enforced."""
        return self.must or not self.many or any(t["function"].get("strict") for t in self.allowed)


def parse_tools(body: dict, text) -> Tools:
    choice = body.get("tool_choice") or "auto"
    if not body.get("tools"):
        if choice not in ("auto", "none"):
            raise ValueError("tool_choice needs tools")
        return Tools()
    tools = check_tools(body["tools"])
    if choice == "none":
        return Tools()
    if not text.calls:
        raise ValueError("this model cannot call tools")
    many = body.get("parallel_tool_calls") is not False
    if text.calls == "llama" and choice == "auto":  # nothing marks where its calls begin
        many = True
    if choice in ("auto", "required"):
        return Tools(tools, tools, choice == "required", many)
    function = choice.get("function") if isinstance(choice, dict) else None
    name = function.get("name") if isinstance(function, dict) else None
    allowed = [t for t in tools if t["function"]["name"] == name]
    if not allowed:
        raise ValueError("tool_choice must be auto, none, required or name one of the tools")
    return Tools(tools, allowed[:1], True, False)


def parse_input(value, encode, vocab: int) -> list[list[int]]:
    """Reads one text or token list, or a list of them."""

    def is_tokens(v):
        return isinstance(v, list) and v and all(type(t) is int for t in v)

    items = [value] if isinstance(value, str) or is_tokens(value) else value
    if not isinstance(items, list) or not items:
        raise ValueError("input must be a string, a list of token ids, or a list of those")
    prompts = []
    for item in items:
        if not is_tokens(item) and not (isinstance(item, str) and item):
            raise ValueError("each input must be a non-empty string or list of token ids")
        prompts.append(encode(item) if isinstance(item, str) else item)
    if any(not 0 <= t < vocab for p in prompts for t in p):
        raise ValueError("input has a token id outside the vocabulary")
    return prompts


def parse_documents(value) -> list[str]:
    """Reads the documents to rank: texts, or objects with a text."""
    items = value if isinstance(value, list) else [value]
    texts = [d.get("text") if isinstance(d, dict) else d for d in items]
    if not texts or not all(isinstance(t, str) for t in texts):
        raise ValueError("documents must be a list of strings, or of objects with a text")
    return texts


def _error(message: str, status: int):
    kind = "invalid_request_error" if status < 500 else "server_error"
    return JSONResponse({"error": {"message": message, "type": kind}}, status_code=status)


def create_app(scheduler, text, name: str, senses=None) -> Starlette:
    """senses is what reads images and sounds, see vision.py."""
    worker = Worker(scheduler)
    guides = Guides(text, scheduler.model.config.vocab)
    started = int(time.time())

    async def pieces(
        request: Request, stops: list[str], split: Thinking | None, find: Calls | None
    ):
        """Yields (text, thinking, tool calls, finish reason). Without split, thinking is part of
        the text, and without find, so are calls."""
        detokenizer, stop = Detokenizer(text, bool(find)), StopStrings(stops)
        tokens = worker.stream(request)
        try:
            async for new, reason in tokens:
                piece, thinking, calls = detokenizer.add(new, bool(reason)), "", []
                if split:
                    thinking, piece = split.add(piece)
                if find:
                    piece, calls = find.add(piece, bool(reason))
                    if find.count and reason == "stop":
                        reason = "tool_calls"
                piece = stop.add(piece, bool(reason))
                if stop.hit:
                    reason = "stop"
                if piece or thinking or calls or reason:
                    yield piece, thinking, calls, reason
                if stop.hit:
                    return
        finally:
            await tokens.aclose()

    async def complete(http, chat: bool):
        model = scheduler.model
        if not model.can_generate:
            does = "ranks documents" if model.can_rank else "makes embeddings"
            return _error(f"this model only {does}", 400)
        inserts = []
        try:
            body = await http.json()
            if not isinstance(body, dict):
                raise ValueError("the body must be a JSON object")
            if chat:
                messages = body.get("messages")
                if not isinstance(messages, list) or not messages:
                    raise ValueError("messages must be a non-empty list")
                extra = body.get("chat_template_kwargs") or {}
                tools = parse_tools(body, text)
                if tools.shown:
                    extra = {**extra, "tools": tools.shown}
                messages, media = take_media(messages)
                if not media:
                    prompt = text.encode_chat(messages, **extra)
                elif senses is None:
                    raise ValueError("this model only reads text")
                else:  # which takes a while, and others should not wait for it
                    prompt, inserts = await asyncio.to_thread(
                        senses.read, text, messages, media, **extra
                    )
            else:
                tools = Tools()
                prompt = body.get("prompt")
                if isinstance(prompt, str):
                    prompt = text.encode(prompt)
                elif not (isinstance(prompt, list) and all(type(t) is int for t in prompt)):
                    raise ValueError("prompt must be a string or a list of token ids")
                if any(not 0 <= t < scheduler.model.config.vocab for t in prompt):
                    raise ValueError("prompt has a token id outside the vocabulary")
            stops = body.get("stop") or []
            stops = [stops] if isinstance(stops, str) else stops
            if not isinstance(stops, list) or not all(isinstance(s, str) for s in stops):
                raise ValueError("stop must be a string or a list of strings")
            request = parse_request(body, prompt, text.stop_ids, 2**31 - 1 if chat else 16)
            request.inserts = inserts
            schema, split = parse_format(body), None
            if schema is not None or tools.strict:
                # A large schema takes a while, and others should not wait for it.
                request.guide = await asyncio.to_thread(
                    guides.make, schema, prompt, tools.allowed, tools.must, tools.many
                )
                request.stop_ids = text.stop_ids
            if chat and (body.get("tools") or schema is not None):
                split = Thinking(bool(text.is_thinking(prompt)))
            find = Calls(text.calls, tools.shown) if tools.shown else None
        except (ValueError, TypeError) as error:
            return _error(str(error), 400)
        except RuntimeError as error:  # the GPU could not encode an image
            return _error(str(error), 500)

        base = {
            "id": ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex,
            "created": int(time.time()),
            "model": name,
        }

        def usage():
            completion = len(request.output) + request.stop_tokens
            return {
                "prompt_tokens": len(request.prompt),
                "completion_tokens": completion,
                "total_tokens": len(request.prompt) + completion,
                "prompt_tokens_details": {"cached_tokens": request.cached_tokens},
            }

        stream = pieces(request, stops, split, find)
        # The first piece comes before the response so that errors get a status.
        try:
            first = await anext(stream)
        except ValueError as error:
            return _error(str(error), 400)
        except RuntimeError as error:
            return _error(str(error), 500)

        async def everything():
            yield first
            async for item in stream:
                yield item

        if not body.get("stream"):
            parts, thoughts, found, reason = [], [], [], None
            try:
                async for piece, thinking, calls, reason in everything():
                    parts.append(piece)
                    found += calls
                    thoughts.append(thinking)
            except RuntimeError as error:
                return _error(str(error), 500)
            content = "".join(parts)
            choice = {"index": 0, "finish_reason": reason, "logprobs": None}
            if chat:
                choice["message"] = {"role": "assistant", "content": content}
                if any(thoughts):
                    choice["message"]["reasoning_content"] = "".join(thoughts)
                if found:
                    choice["message"] |= {"content": content or None, "tool_calls": found}
            else:
                choice["text"] = content
            kind = "chat.completion" if chat else "text_completion"
            return JSONResponse({**base, "object": kind, "choices": [choice], "usage": usage()})

        async def events():
            kind = "chat.completion.chunk" if chat else "text_completion"

            def event(choices, **more):
                data = {**base, "object": kind, "choices": choices, **more}
                return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"

            opened, count = False, 0
            try:
                async for piece, thinking, calls, reason in everything():
                    choice = {"index": 0, "finish_reason": reason}
                    if chat:
                        more = thinking or calls
                        choice["delta"] = {"content": piece} if piece or not more else {}
                        if thinking:
                            choice["delta"]["reasoning_content"] = thinking
                        if calls:
                            numbered = [{"index": count + i, **c} for i, c in enumerate(calls)]
                            choice["delta"]["tool_calls"] = numbered
                            count += len(calls)
                        if not opened:
                            choice["delta"]["role"] = "assistant"
                    else:
                        choice["text"] = piece
                    opened = True
                    yield event([choice])
                if (body.get("stream_options") or {}).get("include_usage"):
                    yield event([], usage=usage())
                yield "data: [DONE]\n\n"
            except RuntimeError as error:
                yield f"data: {json.dumps({'error': {'message': str(error)}})}\n\n"
            finally:
                await stream.aclose()

        return StreamingResponse(events(), media_type="text/event-stream")

    async def chat_completions(http):
        return await complete(http, True)

    async def completions(http):
        return await complete(http, False)

    async def embeddings(http):
        config = scheduler.model.config
        try:
            body = await http.json()
            if not isinstance(body, dict):
                raise ValueError("the body must be a JSON object")
            form = body.get("encoding_format") or "float"
            if form not in ("float", "base64"):
                raise ValueError("encoding_format must be float or base64")
            size = _number(body, "dimensions", config.dim, 1, config.dim, int)
            prompts = parse_input(body.get("input"), text.encode, config.vocab)
            requests = [Request(p, embed=size) for p in prompts]
            async for _ in worker.stream(*requests):
                pass
        except (ValueError, TypeError) as error:
            return _error(str(error), 400)
        except RuntimeError as error:
            return _error(str(error), 500)

        def encoded(vector):
            if form == "float":
                return vector.tolist()
            return base64.b64encode(vector.astype("<f4").tobytes()).decode()

        data = [
            {"object": "embedding", "index": i, "embedding": encoded(r.vector)}
            for i, r in enumerate(requests)
        ]
        count = sum(len(p) for p in prompts)
        usage = {"prompt_tokens": count, "total_tokens": count}
        return JSONResponse({"object": "list", "data": data, "model": name, "usage": usage})

    async def rerank(http):
        """In the format that Jina and vLLM share, and Cohere for the most part."""
        try:
            body = await http.json()
            if not isinstance(body, dict):
                raise ValueError("the body must be a JSON object")
            if not scheduler.model.can_rank:
                raise ValueError("this model cannot rank documents")
            query, instruction = body.get("query"), body.get("instruction")
            if not isinstance(query, str) or not query:
                raise ValueError("query must be a non-empty string")
            if not isinstance(instruction, str | None):
                raise ValueError("instruction must be a string")
            documents = parse_documents(body.get("documents"))
            top = _number(body, "top_n", 0, 0, 2**31 - 1, int) or len(documents)
            pairs = [text.encode_pair(query, d, instruction) for d in documents]
            requests = [Request(ids, rank=True, types=types) for ids, types in pairs]
            async for _ in worker.stream(*requests):
                pass
        except (ValueError, TypeError) as error:
            return _error(str(error), 400)
        except RuntimeError as error:
            return _error(str(error), 500)
        results = [{"index": i, "relevance_score": r.score} for i, r in enumerate(requests)]
        if body.get("return_documents") is not False:
            for result, document in zip(results, documents):
                result["document"] = {"text": document}
        results.sort(key=lambda r: -r["relevance_score"])
        count = sum(len(ids) for ids, _ in pairs)
        return JSONResponse(
            {
                "id": f"rerank-{uuid.uuid4().hex}",
                "model": name,
                "usage": {"prompt_tokens": count, "total_tokens": count},
                "results": results[:top],
            }
        )

    async def models(http):
        entry = {"id": name, "object": "model", "created": started, "owned_by": "ulmium"}
        return JSONResponse({"object": "list", "data": [entry]})

    async def health(http):
        if worker.error:
            return _error(worker.error, 500)
        return JSONResponse({"status": "ok"})

    app = Starlette(
        routes=[
            Route("/v1/chat/completions", chat_completions, methods=["POST"]),
            Route("/v1/completions", completions, methods=["POST"]),
            Route("/v1/embeddings", embeddings, methods=["POST"]),
            Route("/v1/rerank", rerank, methods=["POST"]),
            Route("/v2/rerank", rerank, methods=["POST"]),
            Route("/rerank", rerank, methods=["POST"]),
            Route("/v1/models", models),
            Route("/health", health),
        ]
    )
    app.state.worker = worker
    return app
