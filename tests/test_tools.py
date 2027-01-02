"""Tool calls in the formats of all model families, on text and through the server."""

import json
from types import SimpleNamespace

import jsonschema
import numpy as np
import pytest
from starlette.testclient import TestClient

from test_guide import Babbler, texts  # noqa: F401 - texts is a fixture
from test_scheduler import FakeModel
from ulmium.guide import GuideError, Guides
from ulmium.scheduler import Request, Scheduler
from ulmium.server import create_app
from ulmium.text import Detokenizer, Text, Thinking
from ulmium.tools import Calls, check_tools, with_objects

TOOL = {
    "type": "function",
    "function": {
        "name": "weather",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "days": {"type": "integer"},
                "exact": {"type": "boolean"},
                "zip": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "more": {"type": "object"},
            },
        },
    },
}
PARIS = {"city": "Paris", "days": 2}
WEATHER = ("weather", PARIS)

XML = "<function={}>\n{}</function>"
XML_PARIS = XML.format(
    "weather",
    "<parameter=city>\nParis\n</parameter>\n<parameter=days>\n2\n</parameter>\n",
)
JSON_PARIS = json.dumps({"name": "weather", "arguments": PARIS})
GEMMA_PARIS = 'call:weather{city:<|"|>Paris<|"|>,days:2}'


def read(kind, text, size):
    """What comes out if the text arrives in pieces of this size, but with whole marks."""
    marks = ["<tool_call>", "</tool_call>", "<|tool_call>", "<tool_call|>", '<|"|>']
    marks += ["[TOOL_CALLS]", "[ARGS]", "<|python_tag|>"]
    calls, out, found = Calls(kind, [TOOL]), "", []
    while text:
        n = next((len(m) for m in marks if text.startswith(m)), size)
        starts = [i for m in marks if (i := text.find(m, 1)) > 0]
        n = min([n, *starts]) if size < 100 else size
        piece, new = calls.add(text[:n], len(text) <= n)
        out, found, text = out + piece, found + new, text[n:]
    assert calls.count == len(found) == len({c["id"] for c in found})
    assert all(c["type"] == "function" for c in found)
    parts = [c["function"] for c in found]
    return out, [(p["name"], json.loads(p["arguments"])) for p in parts]


@pytest.mark.parametrize("size", [1, 7, 1000])
@pytest.mark.parametrize(
    "kind, text, want",
    [
        ("json", "Just text.\n", ("Just text.\n", [])),
        ("json", f"<tool_call>\n{JSON_PARIS}\n</tool_call>", ("", [WEATHER])),
        ("json", f"I look.\n\n<tool_call>{JSON_PARIS}</tool_call>\n", ("I look.", [WEATHER])),
        ("json", f"<tool_call>{JSON_PARIS}</tool_call>\n" * 2, ("", [WEATHER] * 2)),
        ("json", f"<tool_call>\n{JSON_PARIS}\n{JSON_PARIS}\n</tool_call>", ("", [WEATHER] * 2)),
        ("json", f"<tool_call>{JSON_PARIS}", ("", [WEATHER])),  # the end may be missing
        ("json", '<tool_call>{"name": "wea', ('<tool_call>{"name": "wea', [])),
        ("json", "a <tool_call>x</tool_call> b", ("a <tool_call>x</tool_call> b", [])),
        ("json", '<tool_call>{"a": 1}</tool_call>', ('<tool_call>{"a": 1}</tool_call>', [])),
        ("json", f"<tool_call>\n{{{JSON_PARIS}\n</tool_call>", ("", [WEATHER])),
        ("json", f"<tool_call>{{{JSON_PARIS}}} {{{JSON_PARIS}}}</tool_call>", ("", [WEATHER] * 2)),
        ("json", "<tool_call></tool_call>", ("<tool_call></tool_call>", [])),
        ("xml", f"Hm\n\n<tool_call>\n{XML_PARIS}\n</tool_call>", ("Hm", [WEATHER])),
        ("xml", f"<tool_call>\n{XML_PARIS}\n</tool_call>\n" * 3, ("", [WEATHER] * 3)),
        ("xml", f"<tool_call>{XML.format('now', '')}</tool_call>", ("", [("now", {})])),
        ("xml", "<tool_call>\n<function=weather>oops</function>\n</tool_call>", None),
        ("gemma", f"<|tool_call>{GEMMA_PARIS}<tool_call|>", ("", [WEATHER])),
        ("gemma", f"Hm.<|tool_call>{GEMMA_PARIS}<tool_call|>" * 2, ("Hm.Hm.", [WEATHER] * 2)),
        ("gemma", "<|tool_call>call:now{}<tool_call|>", ("", [("now", {})])),
        ("gemma", "<|tool_call>call:weather{city:<tool_call|>", None),
        ("gpt-oss", '<tool_call>weather\n{"city":"Paris","days":2}', ("", [WEATHER])),
        ("mistral", f"[TOOL_CALLS] [{JSON_PARIS}, {JSON_PARIS}]", ("", [WEATHER] * 2)),
        (
            "mistral",
            f"[TOOL_CALLS]weather[ARGS]{json.dumps(PARIS)}[TOOL_CALLS]now[ARGS]{{}}",
            ("", [WEATHER, ("now", {})]),
        ),
        ("llama", JSON_PARIS.replace("arguments", "parameters"), ("", [WEATHER])),
        ("llama", f"<|python_tag|>{JSON_PARIS}; {JSON_PARIS}", ("", [WEATHER] * 2)),
        ("llama", f'{{"type": "function", "function": {JSON_PARIS}}}', ("", [WEATHER])),
        ("llama", '{"a": 1}', ('{"a": 1}', [])),
        ("llama", "In {a}, {b}", ("In {a}, {b}", [])),
        ("llama", '{"name": "a"', ('{"name": "a"', [])),
    ],
)
def test_formats(kind, text, want, size):
    assert read(kind, text, size) == (want or (text, []))


def test_values_without_quotes():
    """Qwen3.5 leaves it to the schema whether a value is a string."""

    def value(name, text):
        call = XML.format("weather", f"<parameter={name}>\n{text}\n</parameter>\n")
        _, [(_, arguments)] = read("xml", f"<tool_call>{call}</tool_call>", 1000)
        return arguments[name]

    assert value("city", "12") == "12" and value("days", "12") == 12
    assert value("city", "") == "" and value("city", " a\n\nb ") == " a\n\nb "
    assert value("exact", "True") is True and value("exact", "false") is False
    assert value("zip", "null") is None and value("zip", "None") is None
    assert value("zip", "a1") == "a1"
    assert value("more", '{"a": [1, "b"]}') == {"a": [1, "b"]}
    assert value("days", "two") == "two" and value("unknown", "[1]") == [1]
    code = "if x:\n    print('</parameter> {')\n<parameter=y"
    assert value("city", code) == code


def test_values_of_gemma():
    text = (
        'call:f{a:<|"|>x, {y}: "z"<|"|>,b:[1,-2.5,<|"|>c<|"|>,[]],c:{d:true,e:null},'
        '<|"|>f g<|"|>:{},h:1e3}'
    )
    want = {"a": 'x, {y}: "z"', "b": [1, -2.5, "c", []], "c": {"d": True, "e": None}}
    want |= {"f g": {}, "h": 1000.0}
    assert read("gemma", f"<|tool_call>{text}<tool_call|>", 1) == ("", [("f", want)])


def test_calls_of_gpt_oss():
    """The name of the function stands before or after the channel."""
    words = ["commentary", " to=functions.weather", " json", "{}", "assistant", "analysis", "Hm"]
    tokenizer = SimpleNamespace(decode=lambda ids: "".join(words[i] for i in ids))
    text = SimpleNamespace(tokenizer=tokenizer, marks={}, channels=[90, 91, 92, 93], thought=[])
    text.call_marks = {}
    after = [91, 0, 1, 2, 92, 3]
    before = [1, 91, 0, 2, 92, 3]
    assert Detokenizer(text, True).add(after, True) == "<tool_call>weather\n{}"
    assert Detokenizer(text, True).add(before, True) == "<tool_call>weather\n{}"
    both = [91, 5, 92, 6, 93, 90, 4, *before, 93, 90, 4, *after]
    want = "<think>Hm</think>\n\n<tool_call>weather\n{}</tool_call><tool_call>weather\n{}"
    assert Detokenizer(text, True).add(both, True) == want
    assert Detokenizer(text, True).add([91, 0, 92, 6], True) == "Hm"
    assert Detokenizer(text).add(after, True) == "{}"


def test_earlier_calls():
    """Templates want the arguments as an object."""

    def message(arguments):
        function = {"name": "f", "arguments": arguments}
        calls = [{"id": "1", "type": "function", "function": function}]
        return {"role": "assistant", "content": None, "tool_calls": calls}

    for arguments, want in [('{"a": 1}', {"a": 1}), ({"a": 1}, {"a": 1}), ("", {}), (None, {})]:
        changed = with_objects(message(arguments))
        assert changed["tool_calls"][0]["function"] == {"name": "f", "arguments": want}
        assert changed["content"] == "" and changed["tool_calls"][0]["id"] == "1"
    for wrong in ("{", "[1]", 5):
        with pytest.raises(ValueError):
            with_objects(message(wrong))
    user = {"role": "user", "content": "hi"}
    assert with_objects(user) is user


@pytest.mark.parametrize(
    "tools",
    ["weather", ["weather"], [{"type": "function"}], [{"type": "function", "function": {}}]]
    + [[{"type": "x", "function": {"name": "a"}}]]
    + [[{"type": "function", "function": {"name": "a", "parameters": []}}]],
)
def test_wrong_tools(tools):
    with pytest.raises(ValueError):
        check_tools(tools)


STRICT = {
    "type": "object",
    "properties": {
        "city": {"type": "string"},
        "days": {"type": "integer", "minimum": 0, "maximum": 99},
        "kind": {"enum": ["a b", "c"]},
        "exact": {"type": "boolean"},
        "spots": {"type": "array", "items": {"$ref": "#/$defs/spot"}, "maxItems": 2},
    },
    "required": ["city", "days", "kind"],
    "additionalProperties": False,
    "$defs": {
        "spot": {
            "type": "object",
            "properties": {"x": {"type": ["integer", "null"], "maximum": 9, "minimum": 0}},
            "required": ["x"],
            "additionalProperties": False,
        }
    },
}
TOOLS = [
    {"type": "function", "function": {"name": "plan", "strict": True, "parameters": STRICT}},
    {"type": "function", "function": {"name": "now"}},
]
FORM = {
    "type": "object",
    "properties": {"ok": {"type": "boolean"}},
    "required": ["ok"],
    "additionalProperties": False,
}
KINDS = [("json", "qwen"), ("xml", "qwen"), ("gemma", "gemma"), ("gpt-oss", "gpt-oss")]
KINDS += [("mistral", "mistral"), ("mistral", "mistral-args"), ("llama", "plain")]


def babble(text, prompts=12, liked='"}],:0truefalsn{ ', **more):
    """What a model with random logits does when it is held to calls. Returns the thinking, the
    text and the calls of the answers that ended."""
    guides = Guides(text, 1000)
    likes = text.encode(liked + "\n</parameter>\n") + [
        *(text.thinking_marks or ()),
        *text.call_marks,
    ]
    likes += [i for i in text.marks if i not in likes] + (text.channels or []) + [*text.stop_ids]
    model = Babbler(likes)
    requests = [
        Request([i, i], 300, temperature=1.0, seed=i, stop_ids=text.stop_ids)
        for i in range(prompts)
    ]
    for r in requests:
        r.guide = guides.make(prompt=r.prompt, **{"schema": None, "tools": TOOLS, **more})
    scheduler = Scheduler(model)
    for r in requests:
        scheduler.add(r)
    while scheduler.busy:
        scheduler.step()
    answers = []
    for r in requests:
        assert r.finish_reason in ("stop", "length"), r.error
        if r.finish_reason == "stop":
            thinking, answer = Thinking().add(Detokenizer(text, True).add(r.output, True))
            answers.append((thinking, *Calls(text.calls, TOOLS).add(answer, True)))
    return answers


def check_call(call):
    name, arguments = call["function"]["name"], json.loads(call["function"]["arguments"])
    assert name in ("plan", "now")
    if name == "plan":
        jsonschema.validate(arguments, STRICT)


@pytest.mark.parametrize("many", [False, True])
@pytest.mark.parametrize("kind, tokens", KINDS)
def test_required_calls(texts, monkeypatch, kind, tokens, many):  # noqa: F811
    text = texts(tokens)
    monkeypatch.setattr(text, "calls", kind)
    answers = babble(text, 30, must=True, many=many)
    assert len(answers) >= 4
    for _, rest, calls in answers:
        assert calls and (many or len(calls) == 1)
        assert many or not rest
        for call in calls:
            check_call(call)
    names = {c["function"]["name"] for _, _, calls in answers for c in calls}
    assert names == {"plan", "now"}


@pytest.mark.parametrize("kind, tokens", KINDS)
def test_calls_or_an_answer(texts, monkeypatch, kind, tokens):  # noqa: F811
    text = texts(tokens)
    monkeypatch.setattr(text, "calls", kind)
    answers = babble(text, 30, schema=FORM)
    assert len(answers) >= 8
    ways = set()
    for _, rest, calls in answers:
        ways.add(bool(calls))
        for call in calls:
            check_call(call)
        if not calls:
            jsonschema.validate(json.loads(rest), FORM)
    assert ways == {False, True}


@pytest.mark.parametrize("kind, tokens", KINDS[:-1])
def test_strict_calls_in_free_text(texts, monkeypatch, kind, tokens):  # noqa: F811
    """Only the calls have to follow a grammar."""
    text = texts(tokens)
    monkeypatch.setattr(text, "calls", kind)
    guide = Guides(text, 1000).make(None, [1, 2], TOOLS)
    if kind == "gpt-oss":
        words = "<|channel|>commentary to=functions.plan<|message|>"
        wrong = "<|channel|>commentary to=functions.other"
        free = "<|channel|>commentary<|message|>Hm {"
        assert guide.count_allowed(text.encode(words)) == len(text.encode(words))
        assert guide.count_allowed(text.encode(free)) == len(text.encode(free))
        assert guide.count_allowed(text.encode(wrong)) < len(text.encode(wrong))
        return
    hello, stop = text.encode("Hm {]"), next(iter(text.stop_ids))
    for token in hello:
        assert guide.allows(token) and guide.allows(stop)
        guide.take(token)
    mark = text.tokenizer.token_to_id({"gemma": "<|tool_call>"}.get(kind, "<tool_call>"))
    mark = text.tokenizer.token_to_id("[TOOL_CALLS]") if kind == "mistral" else mark
    guide.take(mark)
    assert not guide.allows(stop) and not guide.allows(text.encode("}")[0])
    model = np.random.default_rng(0)
    for _ in range(400):  # until a call is complete
        if guide.state == "text":
            break
        guide.take(int(model.choice(np.flatnonzero(guide.mask()))))
    assert guide.state in ("text", "call")


def test_grammar_of_gemma(texts, monkeypatch):  # noqa: F811
    """Its values are no JSON, so they need rules of their own."""
    text = texts("gemma")
    monkeypatch.setattr(text, "calls", "gemma")
    q = '<|"|>'
    schema = {
        "type": "object",
        "properties": {
            "b": {"type": "string", "maxLength": 3, "description": "x"},
            "A": {"type": "array", "items": {"type": "number"}, "minItems": 1, "maxItems": 2},
            "c": {"anyOf": [{"type": "null"}, {"const": "x"}, {"enum": [1, True]}]},
            "d": {"$ref": "#/$defs/tree"},
            "e": {},
        },
        "required": ["b"],
        "$defs": {
            "tree": {"type": "object", "properties": {"next": {"$ref": "#/$defs/tree"}}},
        },
    }
    tool = {"type": "function", "function": {"name": "f", "strict": True, "parameters": schema}}

    def fits(arguments):
        guide = Guides(text, 1000).make(None, [1], [tool], must=True, many=False)
        tokens = text.encode(f"<|tool_call>call:f{{{arguments}}}<tool_call|>")
        return guide.count_allowed(tokens) == len(tokens)

    for right in (
        f"b:{q}a{q}",
        f"b:{q}{q}",
        f"A:[1],b:{q}abc{q}",
        f"A:[1,2.5],b:{q}a{q},c:{q}x{q}",
        f"b:{q}a{q},c:true,d:{{next:{{next:{{}}}}}}",
        f"b:{q}a{q},c:null,e:{{a:[1,{q}b{q},{{}}]}}",
    ):
        assert fits(right), right
    for wrong in ("", f"b:{q}abcd{q}", "b:a", f"A:[],b:{q}a{q}", f"A:[1,2,3],b:{q}a{q}"):
        assert not fits(wrong), wrong
    for wrong in (f"b:{q}a{q},c:2", f"b:{q}a{q},", f"b:{q}a{q},x:1", f",b:{q}a{q}"):
        assert not fits(wrong), wrong


def test_schemas_that_tools_cannot_have(texts, monkeypatch):  # noqa: F811
    """This matters only to strict functions."""
    text = texts("qwen")
    monkeypatch.setattr(text, "calls", "xml")
    tool = json.loads(json.dumps(TOOLS[0]))
    tool["function"]["parameters"]["properties"]["city"]["pattern"] = "a+"
    with pytest.raises(GuideError, match="plan.*pattern"):
        Guides(text, 1000).make(None, [1], [tool])
    tool["function"]["strict"] = False
    assert Guides(text, 1000).make(None, [1], [tool], must=True)
    text = texts("plain")
    monkeypatch.setattr(text, "calls", "llama")
    with pytest.raises(GuideError, match="tool_choice"):
        Guides(text, 1000).make(None, [1], TOOLS)


class Scripted(FakeModel):
    """Says what it is told to, once the prompt ends."""

    def __init__(self, tokens, stop):
        super().__init__(blocks=400, max_blocks=100)
        self.script = [*tokens, stop]

    def submit(self, tokens, pos, *args, **more):
        if pos[0] == 0:
            self.start = len(pos)
        return super().submit(tokens, pos, *args, **more)

    def sample(self, tokens, temperature, seed):
        return self.script[min(len(tokens) - self.start, len(self.script) - 1)]


@pytest.fixture
def ask(texts, tmp_path):  # noqa: F811
    """Returns a function that makes a server for one answer, and asks it."""
    apps = []

    def ask(answer, tools=(TOOL,), kind="xml", **more):
        plain = texts("qwen")
        folder = tmp_path / str(len(apps))
        folder.mkdir()
        (folder / "tokenizer.json").write_text(plain.json)
        shape = "<function=" if kind == "xml" else ""
        template = f"{shape}{{{{ messages[-1].content }}}}{{% if tools %}}T{{% endif %}}"
        config = {"eos_token": "<eos>", "chat_template": template}
        (folder / "tokenizer_config.json").write_text(json.dumps(config))
        text = Text(folder)
        model = Scripted(text.encode(answer), next(iter(text.stop_ids)))
        app = create_app(Scheduler(model), text, "fake")
        apps.append(app)
        body = {"messages": [{"role": "user", "content": "hi"}], "tools": list(tools), **more}
        # To this model, all other tokens are equally likely. If one had to be drawn, it could be
        # <think>, and then it would think up to max_tokens.
        body.setdefault("temperature", 0)
        with TestClient(app) as client:
            return client.post("/v1/chat/completions", json=body)

    yield ask
    for app in apps:
        app.state.worker.stop()


ANSWER = f"<think>\nHm.\n</think>\n\nI look.\n\n<tool_call>\n{XML_PARIS}\n</tool_call>"


def test_server_returns_calls(ask):
    choice = ask(ANSWER).json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    message = choice["message"]
    assert message["content"] == "I look." and message["reasoning_content"] == "Hm."
    [call] = message["tool_calls"]
    assert call["id"] and call["type"] == "function"
    assert call["function"] == {"name": "weather", "arguments": json.dumps(PARIS)}

    message = ask(ANSWER.replace("I look.", "")).json()["choices"][0]["message"]
    assert message["content"] is None and len(message["tool_calls"]) == 1
    choice = ask("No need.").json()["choices"][0]
    assert choice["message"] == {"role": "assistant", "content": "No need."}
    assert choice["finish_reason"] == "stop"


def test_usage_counts_the_stop_token(ask, texts):  # noqa: F811
    """Like vLLM and mlx-lm do. With max_tokens, an answer can end without one."""
    size = len(texts("qwen").encode(ANSWER))
    options = {"stream": True, "stream_options": {"include_usage": True}}
    counts = []
    for more in ({}, {"max_tokens": 3}):
        whole = ask(ANSWER, **more).json()["usage"]
        last = ask(ANSWER, **more, **options).text.strip().split("\n\n")[-2]
        assert json.loads(last[6:])["usage"] == whole
        assert whole["total_tokens"] == whole["prompt_tokens"] + whole["completion_tokens"]
        counts.append(whole["completion_tokens"])
    assert counts == [size + 1, 3]


def test_server_streams_calls(ask):
    lines = ask(ANSWER + "\n" + ANSWER[ANSWER.index("<tool") :], stream=True).text
    events = [json.loads(line[6:]) for line in lines.strip().split("\n\n")[:-1]]
    choices = [e["choices"][0] for e in events]
    deltas = [c["delta"] for c in choices]
    assert "".join(d.get("content") or "" for d in deltas) == "I look."
    assert "".join(d.get("reasoning_content", "") for d in deltas) == "Hm."
    calls = [c for d in deltas for c in d.get("tool_calls", [])]
    assert [c["index"] for c in calls] == [0, 1]
    assert all(json.loads(c["function"]["arguments"]) == PARIS for c in calls)
    assert [c["finish_reason"] for c in choices if c["finish_reason"]] == ["tool_calls"]
    assert deltas[0]["role"] == "assistant"


def test_server_without_calls(ask):
    """Without tools, the text stays as it is. With "none", only the thinking is taken out."""
    message = ask(ANSWER, tools=[]).json()["choices"][0]["message"]
    assert message == {"role": "assistant", "content": ANSWER}
    message = ask(ANSWER, tool_choice="none").json()["choices"][0]["message"]
    assert message["reasoning_content"] == "Hm." and "tool_calls" not in message
    assert message["content"] == ANSWER[ANSWER.index("I look.") :]
    assert ask("a", tools=["x"]).status_code == 400
    assert ask("a", kind="none").status_code == 400
    for choice in ("always", {"type": "function"}, {"function": {"name": "other"}}):
        assert ask("a", tool_choice=choice).status_code == 400
    assert ask("a", tools=[], tool_choice="required").status_code == 400


def test_server_enforces_calls(ask):
    """The model wants to say something else."""
    named = {"type": "function", "function": {"name": "now"}}
    for choice in ("required", named):
        answer = ask("Hello there", TOOLS, tool_choice=choice, max_tokens=300)
        choices = answer.json()["choices"][0]
        assert choices["finish_reason"] == "tool_calls"
        names = [call["function"]["name"] for call in choices["message"]["tool_calls"]]
        assert names == ["now"] if choice == named else names
    call = f"<tool_call>\n{XML.format('now', '')}\n</tool_call>"
    message = ask(call * 2, TOOLS[1:]).json()["choices"][0]["message"]
    assert len(message["tool_calls"]) == 2
    more = {"parallel_tool_calls": False}
    message = ask(call * 2, TOOLS[1:], **more).json()["choices"][0]["message"]
    assert len(message["tool_calls"]) == 1
