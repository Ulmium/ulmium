"""Continuous batching over a paged KV cache.

Each step takes the next token of every running request, then fills what is left
of the token budget with prompt tokens. Steps are submitted before the previous
one has finished: the GPU feeds sampled tokens to the next step by itself, so it
does not idle while Python catches up.

A request with a guide may only get tokens that go on with its schema, which is checked when
a step has finished. Most samples are allowed. For the others, the best token that is allowed
takes their place, and the next step of that request, which began with the wrong one, is
taken back. A sample is the best of all tokens, with some noise added at higher temperatures.
So where it is allowed, it is also the best of those that are, and nothing is lost by looking
only afterwards.

Models with linear attention also have a state per request, which only knows the position
that it has reached. To start from what an earlier request has computed takes a copy of its
state from there. So copies are kept at the end of each prompt, for the next turn of a chat,
and where two requests turned out to have a common start.
"""

import math
import random
import sys
from collections import OrderedDict, deque
from dataclasses import dataclass, field

import numpy as np

from .blocks import BlockPool
from .engine import FEW, POOL, EngineError
from .guess import noise
from .guide import Guide, GuideError

STATE_GAP = 4  # keep a state if that can save a later request this many blocks of tokens


@dataclass(eq=False)
class Insert:
    """Tokens of a prompt that stand for an image or a sound."""

    start: int  # the first one
    vectors: np.ndarray  # of every token, as Model.stored() makes them
    digest: bytes  # the same for the same vectors only
    # The tokens of an image see each other, so all that are still to be computed go into one step.
    whole: bool = True
    # Rows and columns, if the model gives the tokens of an image places in height and width. The
    # text after it then goes on from the largest of them, and not from the number of tokens.
    grid: tuple[int, int] | None = None

    @property
    def end(self) -> int:
        return self.start + len(self.vectors)


def places_at(request, pos):
    """Places of the tokens at these positions, which may be after the prompt."""
    if request.places is None:
        return pos[:, None].repeat(3, 1)
    known = request.places[np.minimum(pos, len(request.places) - 1)]
    after = pos >= len(request.places)
    return np.where(after[:, None], pos[:, None] + request.shift, known)


def places_of(request):
    """Places in time, height and width of the prompt's tokens, and the shift after them."""
    places = np.empty((len(request.prompt), 3), np.int32)
    at = place = 0
    for part in [*request.inserts, None]:
        end = part.start if part else len(places)
        places[at:end] = np.arange(place, place + end - at)[:, None]
        at, place = end, place + end - at
        if part and part.grid:
            rows, columns = part.grid
            y, x = np.divmod(np.arange(rows * columns), columns)
            places[at : part.end] = place + np.stack([np.zeros_like(x), y, x], 1)
            at, place = part.end, place + max(part.grid)
    return places, place - at


@dataclass(eq=False)
class Request:
    prompt: list[int]
    max_tokens: int = 256
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    seed: int | None = None
    stop_ids: frozenset[int] = frozenset()
    embed: int = 0  # make a vector with this many dimensions instead of text
    guide: Guide | None = None  # makes the answer follow a schema
    inserts: list[Insert] = field(default_factory=list)  # images and sounds in the prompt, in order
    rank: bool = False  # say how well a document fits a query instead, both are in the prompt
    types: list[int] | None = None  # of the tokens, for encoders that tell two texts apart

    output: list[int] = field(default_factory=list, init=False)
    stop_tokens: int = field(default=0, init=False)  # 1 if a stop token, not in output, ended it
    vector: np.ndarray | None = field(default=None, init=False)
    score: float | None = field(default=None, init=False)
    finish_reason: str | None = field(default=None, init=False)
    error: str = field(default="", init=False)  # why the finish reason is "error"
    cached_tokens: int = field(default=0, init=False)

    # Scheduler state.
    pos: int = field(default=0, init=False)  # tokens whose KV has been submitted
    # Of the prompt's tokens in time, height and width, if they are not just their positions, and
    # how far those of the tokens after it are from their positions.
    places: np.ndarray | None = field(default=None, init=False)
    shift: int = field(default=0, init=False)
    pending: int = field(default=0, init=False)  # samples submitted but not yet read
    blocks: list[int] = field(default_factory=list, init=False)
    state: int = field(default=-1, init=False)  # number of its state, with linear attention
    copy_from: int = field(default=-1, init=False)  # a kept state that it goes on from
    keep_at: list[int] = field(default_factory=list, init=False)  # where to keep its own
    published: int = field(default=0, init=False)
    prefix: int = field(default=0, init=False)  # pool id of the published blocks
    source: tuple = field(default=(-1, 0), init=False)  # step and row of the last sample
    seeds: deque[int] = field(default_factory=deque, init=False)  # of its next tokens

    def __post_init__(self):
        if self.rank:  # a score is made from a vector
            self.embed = 1
        self.tokens = list(self.prompt)
        self.rng = random.Random(self.seed)
        self.numpy_rng = np.random.default_rng(self.seed)

    def next_seeds(self, count: int) -> list[int]:
        """Those of its next tokens, whether or not they are guessed. They stay the same until
        used ones are removed."""
        while len(self.seeds) < count:
            self.seeds.append(self.rng.getrandbits(32))
        return list(self.seeds)[:count]

    @property
    def on_cpu(self) -> bool:
        """Whether sampling needs the logits on the CPU."""
        return self.temperature > 0 and (self.top_p < 1 or self.top_k > 0)


def sample_cpu(logits: np.ndarray, request: Request) -> int:
    logits = logits / request.temperature
    if request.guide:
        logits = np.where(request.guide.mask(), logits, -np.inf)
    k = request.top_k if 0 < request.top_k < len(logits) else len(logits)
    if k < len(logits):
        index = np.argpartition(logits, -k)[-k:]
        index = index[np.argsort(-logits[index], kind="stable")]
    else:
        index = np.argsort(-logits, kind="stable")
    p = np.exp(logits[index] - logits[index[0]], dtype=np.float64)
    p /= p.sum()
    if request.top_p < 1:
        keep = int(np.searchsorted(np.cumsum(p), request.top_p)) + 1
        index, p = index[:keep], p[:keep] / p[:keep].sum()
    return int(request.numpy_rng.choice(index, p=p))


def sample_allowed(logits: np.ndarray, request: Request, seed: int) -> int:
    """What the GPU would have sampled if there were only the tokens that the guide allows."""
    allowed = np.flatnonzero(request.guide.mask())
    scores = logits[allowed]
    if request.temperature > 0:
        scores = scores / request.temperature + noise(seed, allowed)
    return int(allowed[scores.argmax()])


@dataclass
class Step:
    slot: int
    outputs: list[Request | None]  # None for a sample that no longer counts
    seeds: list[int]
    embeds: list[Request]
    tokens: int


class Scheduler:
    def __init__(self, model, in_flight: int = 2, guesser=None):
        """guesser makes guesses for a request that runs alone, see guess.py."""
        c = model.config
        self.model = model
        self.block_tokens = c.block_tokens
        self.max_blocks = c.max_blocks
        self.max_tokens = c.max_tokens
        self.max_outputs = c.max_outputs
        self.in_flight = in_flight
        self.pool = BlockPool(c.blocks)
        self.cannot_grow = False  # the last try failed
        self.has_states = c.states > 0  # models with linear attention
        self.states = list(range(c.states))  # those that nothing uses
        self.kept = OrderedDict()  # prefix id -> state after it, last used last
        self.copied = set()  # states that the next step copies from
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        self.steps: deque[Step] = deque()
        self.step_id = 0
        self.gpu_seconds = 0.0
        self.guesser = guesser
        # Linear attention cannot take back more than this.
        self.most_guesses = FEW - 1 if self.has_states else self.max_outputs - 1
        self.guessed = self.accepted = 0  # tokens

    def add(self, request: Request):
        limit = self.max_blocks * self.block_tokens
        if not request.prompt:
            raise ValueError("the prompt is empty")
        if request.max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        only = "ranks documents" if self.model.can_rank else "makes embeddings"
        if request.rank:
            if not self.model.can_rank:
                raise ValueError("this model cannot rank documents")
            limit += 1
        elif request.embed:
            if self.model.can_rank:
                raise ValueError(f"this model only {only}")
            if not self.model.can_embed:
                raise ValueError("this model's way of making embeddings is not supported")
            if not 1 <= request.embed <= self.model.config.dim:
                raise ValueError(f"dimensions must be from 1 to {self.model.config.dim}")
            limit += 1  # needs no room for an answer
        elif not self.model.can_generate:
            raise ValueError(f"this model only {only}")
        if len(request.prompt) >= limit:
            raise ValueError(
                f"the prompt has {len(request.prompt)} tokens, the limit is {limit - 1}"
            )
        self._check_inserts(request)
        if any(part.grid for part in request.inserts):
            request.places, request.shift = places_of(request)
        room = 1 if request.embed else limit - len(request.prompt)
        request.max_tokens = min(request.max_tokens, room)
        self.waiting.append(request)

    def _check_inserts(self, request: Request):
        at = 0
        for part in request.inserts:
            if not at <= part.start < part.end <= len(request.prompt):
                raise ValueError("the images and sounds do not fit into the prompt")
            at = part.end
            if part.whole and len(part.vectors) + self.max_outputs > self.max_tokens:
                raise ValueError(
                    f"an image takes {len(part.vectors)} tokens, too many for steps of "
                    f"{self.max_tokens} with {self.max_outputs} requests"
                )
            if part.grid and math.prod(part.grid) != len(part.vectors):
                raise ValueError("the rows and columns of an image do not match its tokens")

    def cancel(self, request: Request):
        if request.finish_reason is None:
            self._finish(request, "cancelled")

    @property
    def busy(self) -> bool:
        return bool(self.waiting or self.running or self.steps)

    def step(self) -> list[tuple[Request, list[int]]]:
        """Submits what it can, then waits for the oldest step.

        Returns the requests that got tokens or finished, with their new tokens.
        """
        if self._alone():
            # Guesses follow the last token, so that has to be known first.
            return self._collect() if self.steps else self._guess()
        while len(self.steps) < self.in_flight and self._submit():
            pass
        return self._collect() if self.steps else []

    # ------------------------------------------------------------ submitting

    def _submit(self) -> bool:
        batch: list[tuple[Request, int]] = []
        self.copied.clear()
        # Requests that are generating go first, so that prompts do not stall them.
        ready = [(r, self._remaining(r)) for r in self.running]
        ready = [(r, n) for r, n in ready if n > 0]
        ready.sort(key=lambda item: item[1] > 1)
        room = self.max_tokens
        prompt = self._prompt_budget([n for _, n in ready])
        fed = False  # whether there are prompt tokens in this step
        for request, n in ready:
            one = n == 1
            n = self._until_kept(request, min(n, room if one else max(0, min(room, prompt))))
            n = self._whole_images(request, n, prompt if fed else room)
            if n and request in self.running and self._reserve(request, n, batch):
                batch.append((request, n))
                room -= n
                prompt -= 0 if one else n
                fed |= not one
        budget = min(room, prompt)
        generating = sum(not r.embed for r in self.running)
        while budget > 0 and self.waiting:
            request = self.waiting[0]
            if request.pending or (not request.embed and generating >= self.max_outputs):
                break
            if self.has_states:
                request.state = self._take_state()
                if request.state < 0:
                    break
            self._reuse_prefix(request)
            n = self._until_kept(request, min(self._remaining(request), budget))
            n = self._whole_images(request, n, budget if fed else room)
            if not n:
                self._drop_kv(request)
                break
            needed = self._blocks_for(len(request.tokens)) - len(request.blocks)
            # Leave each running request room to grow, or it would be preempted.
            self.make_room(needed + len(self.running), alone=not self.running)
            if needed > self.pool.free - len(self.running) and self.running:
                self._drop_kv(request)
                break
            self.waiting.popleft()
            self.running.append(request)
            generating += not request.embed
            if not self._reserve(request, n, batch):
                break
            batch.append((request, n))
            budget -= n
            fed = True
        if not batch:
            return False
        self._launch(batch)
        return True

    def _whole_images(self, request: Request, n: int, most: int) -> int:
        """How many of the next n tokens to take so that no image is split. An image that comes
        first is taken whole, if it has at most `most` tokens."""
        for part in request.inserts:
            if part.whole and part.start < request.pos + n < part.end:
                if part.start > request.pos:
                    return part.start - request.pos
                left = part.end - request.pos
                return left if left <= most else 0
        return n

    def _prompt_budget(self, ready: list[int]) -> int:
        """Prompt tokens for the next step, given what each running request can feed."""
        # A long step delays the requests that are generating.
        generating = any(r.output or r.pending for r in self.running)
        limit = self.max_tokens // 2 if generating else self.max_tokens
        ones = ready.count(1)
        left = sum(ready) - ones
        for request in self.waiting:
            if left > limit:
                break
            left += len(request.tokens)
        # The kernels are fastest when a step fills whole tiles, so generated tokens
        # count too. But a few of them must not push the end of a prompt into a step
        # of its own, and many of them must not stop prompts.
        return limit if left <= limit else max(limit - ones, limit // 2)

    def _remaining(self, r: Request) -> int:
        """Tokens this request can feed now."""
        if len(r.output) + r.pending >= r.max_tokens:
            return 0
        if r.pos < len(r.tokens):
            return len(r.tokens) - r.pos
        # The next token is still on the GPU. Only the step right after the one
        # that sampled it can read it there.
        if r.guide and r.pending > 1:  # a wrong token should not cost more than one step
            return 0
        return int(r.pending > 0 and not r.on_cpu and r.source[0] == self.step_id - 1)

    def _blocks_for(self, tokens: int) -> int:
        return -(-tokens // self.block_tokens)

    def make_room(self, blocks: int, alone: bool = True):
        """Grows the KV cache before this many blocks are allocated, if that helps.

        It gets as large as the requests need it, up to a limit. Up to its usual size, it also
        grows instead of forgetting texts that a later request may start with. alone means that
        no other request could give up its blocks.
        """
        pool, model = self.pool, self.model
        needed = blocks > pool.free
        limit = model.most_blocks if needed else model.usual_blocks
        # After a failure, only a request that has nothing to wait for tries again.
        given_up = self.cannot_grow and not (needed and alone)
        if given_up or pool.count >= limit or not pool.forgets(blocks):
            return
        # Growing takes time, so this counts what all requests will probably need, on top of
        # the texts it remembers.
        wanted = pool.remembered + sum(
            self._blocks_for(len(r.tokens) + min(256, r.max_tokens - len(r.output)))
            for r in (*self.running, *self.waiting)
        )
        short = pool.count + blocks - pool.free
        sizes = [min(limit, max(2 * pool.count, wanted, short))]
        if needed and short < sizes[0]:
            sizes.append(short)  # if there is no memory for that
        for size in sizes:
            try:
                model.grow(size)
            except EngineError as error:
                failure = error
            else:
                pool.grow(size)
                self.cannot_grow = False
                return
        if needed and alone:
            raise failure
        # Requests can also take turns.
        print(f"ulmium: {failure}, so it stays as it is", file=sys.stderr)
        self.cannot_grow = True

    def _reserve(self, request: Request, n: int, batch) -> bool:
        # It may have more than that, for guesses that were wrong.
        missing = max(0, self._blocks_for(request.pos + n) - len(request.blocks))
        self.make_room(missing, alone=len(self.running) == 1)
        while len(request.blocks) < self._blocks_for(request.pos + n):
            block = self.pool.allocate()
            if block is not None:
                request.blocks.append(block)
                continue
            taken = {id(r) for r, _ in batch}
            victims = [r for r in self.running if id(r) not in taken]
            victim = victims[-1]
            self._preempt(victim)
            if victim is request:
                return False
        return True

    def _preempt(self, request: Request):
        self.running.remove(request)
        self._drop_kv(request)
        self.waiting.appendleft(request)

    def _drop_kv(self, request: Request):
        self._release(request)
        request.pos = request.published = 0
        request.prefix = 0
        request.copy_from = -1
        request.keep_at = []

    def _release(self, request: Request):
        """Steps run in order, so the next one can already use what a request gives back."""
        self.pool.release(request.blocks)
        request.blocks = []
        if request.state >= 0:
            self.states.append(request.state)
            request.state = -1

    def _take_state(self) -> int:
        """Returns the number of a free state, or -1. Kept ones have to go for it."""
        if not self.states:
            for prefix, state in self.kept.items():
                if state not in self.copied:
                    self.states.append(self.kept.pop(prefix))
                    break
        return self.states.pop() if self.states else -1

    def _reuse_prefix(self, request: Request):
        """This may end inside an image. What is there was computed with all of the image, and the
        rest of it can see that."""
        size, tokens = self.block_tokens, request.tokens
        blocks, prefix = [], 0
        usable = 0  # blocks
        # At least one token must run to produce logits.
        while (len(blocks) + 1) * size < len(tokens):
            start = len(blocks) * size
            found = self.pool.lookup(prefix, self._key(request, start))
            if found is None:
                break
            block, prefix = found
            blocks.append(block)
            if not self.has_states or prefix in self.kept:
                usable, request.prefix = len(blocks), prefix
        request.blocks = blocks[:usable]
        request.pos, request.published = usable * size, usable
        if self.has_states:
            self.pool.release(blocks[usable:])
            self._plan_states(request, len(blocks), prefix)
        if not request.output:
            request.cached_tokens = request.pos

    def _key(self, request: Request, start: int) -> tuple:
        """What the KV block from this token on depends on, besides those before it."""
        end = start + self.block_tokens
        key = request.tokens[start:end]
        for part in request.inserts:
            for i in range(max(start, part.start), min(end, part.end)):
                key[i - start] = part.digest, i - part.start
        return tuple(key)

    def _plan_states(self, request: Request, known: int, prefix: int):
        """Decides where a request's state comes from and where to keep it.

        The KV cache knows this many blocks that it starts with, up to prefix.
        """
        if request.pos:
            request.copy_from = self.kept[request.prefix]
            self.kept.move_to_end(request.prefix)
            self.copied.add(request.copy_from)
        before = request.published
        # If another request went on differently from there, more may do so.
        places = [known] if self.pool.continues(prefix) else []
        if request.inserts:  # and there may be more questions about an image
            places = sorted([*places, request.inserts[-1].end // self.block_tokens])
        for blocks in [*places, (len(request.tokens) - 1) // self.block_tokens]:
            if blocks >= before + STATE_GAP:
                request.keep_at.append(blocks * self.block_tokens)
                before = blocks

    def _until_kept(self, request: Request, n: int) -> int:
        """A step can keep one state of a request, so it ends there if the next is close."""
        if len(request.keep_at) > 1 and request.keep_at[1] <= request.pos + n:
            return request.keep_at[0] - request.pos
        return n

    def _publish(self, request: Request, keep_at: int = 0, kept: int = -1):
        """Lets others use a request's full blocks, and what its state was after keep_at."""
        size = self.block_tokens
        while (request.published + 1) * size <= min(request.pos, len(request.tokens)):
            i = request.published
            key = self._key(request, i * size)
            request.prefix = self.pool.publish(request.blocks[i], request.prefix, key)
            request.published += 1
            if request.published * size == keep_at:
                if request.prefix in self.kept:  # another request was as fast
                    self.states.append(self.kept.pop(request.prefix))
                self.kept[request.prefix] = kept

    def _use_state(self, request: Request, n: int) -> tuple[int, int, int, int]:
        """What a step with n tokens of a request does with its state, see ulm_state."""
        source, request.copy_from = request.copy_from, -1
        at, to = 0, -1
        if request.keep_at and request.keep_at[0] <= request.pos + n:
            at = request.keep_at.pop(0)
            to = self._take_state()
        return request.state, source, at if to >= 0 else 0, to

    def _launch(self, batch):
        total = sum(n for _, n in batch)
        tokens = np.empty(total, np.int32)
        pos = np.empty(total, np.int32)
        seq = np.empty(total, np.int32)
        tables = np.zeros((len(batch), self.max_blocks), np.int32)
        rows, temperatures, seeds, outputs = [], [], [], []
        hidden_rows, embeds = [], []
        given_rows, vectors = [], []  # those of images
        ends = np.empty(total, np.int32)  # the last position that each token sees
        states = [self._use_state(r, n) for r, n in batch]
        at = 0
        for i, (r, n) in enumerate(batch):
            end = at + n
            tokens[at:end] = (
                r.tokens[r.pos : r.pos + n] if r.pos < len(r.tokens) else -1 - r.source[1]
            )
            pos[at:end] = ends[at:end] = np.arange(r.pos, r.pos + n)
            seq[at:end] = i
            tables[i, : len(r.blocks)] = r.blocks
            for part in r.inserts:
                first, last = max(r.pos, part.start), min(r.pos + n, part.end)
                if first < last:
                    given_rows += range(at + first - r.pos, at + last - r.pos)
                    if part.whole:
                        ends[given_rows[first - last :]] = part.end - 1
                    vectors.append(part.vectors[first - part.start : last - part.start])
            r.pos += n
            if r.pos >= len(r.tokens) and r.embed:
                r.pending += 1
                hidden_rows.append(end - 1)
                embeds.append(r)
            elif r.pos >= len(r.tokens):
                r.source = (self.step_id, len(rows))
                r.pending += 1
                rows.append(end - 1)
                temperatures.append(0.0 if r.on_cpu else r.temperature)
                seeds.append(r.next_seeds(1)[0])
                r.seeds.popleft()
                outputs.append(r)
            at = end
        more = {}
        if given_rows:
            more["given"] = given_rows, np.concatenate(vectors), ends
        if any(r.places is not None for r, _ in batch):
            for name, tokens_at in (("places", pos), ("group_places", pos // POOL * POOL)):
                parts = [places_at(r, tokens_at[seq == i]) for i, (r, _) in enumerate(batch)]
                more[name] = np.concatenate(parts)
        slot = self.model.submit(
            tokens, pos, seq, tables, rows, temperatures, seeds, hidden_rows, states, **more
        )
        self.steps.append(Step(slot, outputs, seeds, embeds, total))
        self.step_id += 1
        for (r, _), (_, _, keep_at, kept) in zip(batch, states):
            self._publish(r, keep_at, kept)
        for r in embeds:
            self.running.remove(r)
            self._release(r)

    # ------------------------------------------------------------ guessing

    def _alone(self) -> bool:
        """Whether there is nothing to do but to generate for one request."""
        if not self.guesser or self.waiting or len(self.running) != 1:
            return False
        r = self.running[0]
        return not r.embed and not r.inserts and r.pos >= len(r.tokens) - bool(r.output)

    def _guess(self) -> list[tuple[Request, list[int]]]:
        """Runs a step with the last token of the only request and guesses of the next ones.

        Every token of the step gives the one that really follows it. That counts up to the
        first wrong guess, so the output is the same as without guesses.
        """
        r = self.running[0]
        most = min(r.max_tokens - len(r.output), self.max_outputs, self.max_tokens) - 1
        most = min(most, self.most_guesses)
        ahead = min(self.guesser.ahead, self.max_blocks * self.block_tokens - r.pos)
        if ahead and not self._reserve(r, ahead, []):
            return []
        guesses = self.guesser.guess(r, r.next_seeds(most + 1), most)
        if r.guide:
            guesses = guesses[: r.guide.count_allowed(guesses)]
        n = len(guesses) + 1
        if not self._reserve(r, n, []):
            return []
        slot = self.model.submit(
            [r.tokens[-1], *guesses],
            np.arange(r.pos, r.pos + n),
            [0] * n,
            np.array([r.blocks + [0] * (self.max_blocks - len(r.blocks))]),
            range(n),
            [0.0 if r.on_cpu else r.temperature] * n,
            r.next_seeds(n),
            states=[(r.state, -1, 0, 0)],
        )
        self.step_id += 1
        sampled, seconds = self.model.wait(slot, n)
        self.gpu_seconds += seconds
        new, reason = [], None
        for row, token in enumerate(sampled):
            r.pos += 1
            try:
                token, complete = self._choose(r, slot, row, token, r.seeds.popleft())
            except GuideError as error:
                r.error, reason = str(error), "error"
                break
            if token in r.stop_ids:
                r.stop_tokens, reason = 1, "stop"
                break
            new.append(token)
            if complete:
                reason = "stop"
                break
            if len(r.output) + len(new) >= r.max_tokens:
                reason = "length"
                break
            if row < len(guesses) and token != guesses[row]:
                break
        r.tokens += new
        r.output += new
        self.guessed += len(guesses)
        self.accepted += r.pos - len(r.tokens) + len(new)
        self._publish(r)
        if reason:
            self._finish(r, reason)
        return [(r, new)]

    # ------------------------------------------------------------ collecting

    def _choose(self, r: Request, slot: int, row: int, token: int, seed: int) -> tuple[int, bool]:
        """Returns the next token of a request, and whether that completes its answer.

        token is what the GPU sampled in this row of a finished step."""
        if r.on_cpu:
            token = sample_cpu(self.model.logits(slot, row), r)
        elif r.guide and not r.guide.allows(token):
            token = sample_allowed(self.model.logits(slot, row), r, seed)
        if not r.guide or token in r.stop_ids:
            return token, False
        r.guide.take(token)
        return token, r.guide.done

    def _take_back(self, r: Request):
        """Forgets the step in flight that began with a token that is not allowed."""
        for step in self.steps:
            for row, other in enumerate(step.outputs):
                if other is r:
                    step.outputs[row] = None
                    r.seeds.appendleft(step.seeds[row])
                    r.pending -= 1
        if r in self.running:
            r.pos = len(r.tokens)

    def _collect(self) -> list[tuple[Request, list[int]]]:
        step = self.steps.popleft()
        sampled, seconds = self.model.wait(step.slot, len(step.outputs))
        self.gpu_seconds += seconds
        changed = []
        for row, (r, token) in enumerate(zip(step.outputs, sampled)):
            if r is None:
                continue
            r.pending -= 1
            if r.finish_reason:  # submitted before the end was known
                continue
            sampled_token = token
            try:
                token, complete = self._choose(r, step.slot, row, token, step.seeds[row])
            except GuideError as error:
                r.error = str(error)
                self._finish(r, "error")
                changed.append((r, []))
                continue
            if token in r.stop_ids:
                r.stop_tokens = 1
                self._finish(r, "stop")
                changed.append((r, []))
                continue
            if token != sampled_token and r.pending:
                self._take_back(r)
            r.tokens.append(token)
            r.output.append(token)
            if r in self.running:
                self._publish(r)
            if complete:
                self._finish(r, "stop")
            elif len(r.output) >= r.max_tokens:
                self._finish(r, "length")
            changed.append((r, [token]))
        if step.embeds:
            vectors = self.model.hidden(step.slot, len(step.embeds))
            for r, vector in zip(step.embeds, vectors):
                r.pending -= 1
                if r.finish_reason:
                    continue
                if r.rank:
                    r.score = self.model.relevance(vector)
                else:
                    vector = vector[: r.embed]
                    r.vector = vector / np.linalg.norm(vector)
                self._finish(r, "stop")
                changed.append((r, []))
        return changed

    def _finish(self, request: Request, reason: str):
        request.finish_reason = reason
        if request in self.running:
            self.running.remove(request)
        elif request in self.waiting:
            self.waiting.remove(request)
        self._release(request)
