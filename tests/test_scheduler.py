"""Scheduler tests on a fake model that runs anywhere.

The fake stores tokens in paged "KV" memory and derives each output from every
token it reads back through the block table, so a wrong block, position or
stale token changes the output. With linear attention, a sequence's state has all of
its tokens too, and both must agree.
"""

import random
from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

from ulmium.blocks import BlockPool
from ulmium.engine import FEW, EngineError, plan_memory
from ulmium.guess import Draft, Guesser, Repeats
from ulmium.scheduler import Insert, Request, Scheduler, sample_cpu

VOCAB, DIM = 1000, 8


def next_token(tokens):
    value = 7
    for t in tokens:
        value = (value * 31 + t + 1) % 1_000_003
    return value % VOCAB


def expected(prompt, count):
    tokens = list(prompt)
    for _ in range(count):
        tokens.append(next_token(tokens))
    return tokens[len(prompt) :]


def expected_vector(prompt, size=DIM):
    v = np.random.default_rng(next_token(prompt)).normal(size=DIM)[:size]
    return v / np.linalg.norm(v)


class FakeModel:
    can_generate = can_embed = True
    can_rank = False

    def __init__(
        self,
        blocks=64,
        max_blocks=16,
        max_tokens=64,
        max_outputs=8,
        block_tokens=4,
        states=0,
        usual=0,
        most=0,
    ):
        self.usual_blocks, self.most_blocks = usual or blocks, max(usual, most) or blocks
        self.config = SimpleNamespace(
            blocks=blocks,
            max_blocks=max_blocks,
            max_tokens=max_tokens,
            max_outputs=max_outputs,
            block_tokens=block_tokens,
            states=states,
            vocab=VOCAB,
            dim=DIM,
        )
        self.kv = np.full((blocks, block_tokens), -1)
        self.states = [[-1]] * states
        self.flight = deque()
        self.previous = []
        self.kept = {}
        self.steps = []  # texts turned into vectors by each step
        self.sizes = []  # tokens in each step
        self.seeds = []
        self.sure = False
        self.fed = 0
        self.slot = 0

    def grow(self, blocks):
        c = self.config
        assert c.blocks < blocks <= self.most_blocks
        more = np.full((blocks - c.blocks, c.block_tokens), -1)
        self.kv = np.concatenate([self.kv, more])
        c.blocks = blocks

    def submit(
        self, tokens, pos, seq, tables, rows, temps, seeds, hidden_rows=(), states=(), given=None,
        places=None, group_places=None,
    ):  # fmt: skip
        c = self.config
        assert len(rows) == len(temps) == len(seeds)
        self.seeds += [int(s) for s in seeds]
        assert not c.states or len(states) == len(tables)
        if c.states:
            used = [use[0] for use in states] + [use[3] for use in states if use[2]]
            sources = {use[1] for use in states} - {-1}
            assert len(set(used)) == len(used) and not sources & set(used)
            assert all(0 <= i < c.states for i in used)
            for own, source, _, _ in states:
                if source >= 0:
                    self.states[own] = self.states[source]
        assert 0 < len(tokens) <= c.max_tokens
        assert len(tables) <= c.max_tokens and len(rows) <= c.max_outputs
        assert len(self.flight) < 3
        self.fed += len(tokens)
        tokens = [self.previous[-1 - t] if t < 0 else int(t) for t in tokens]
        if given:
            places = {(s, p) for s, p in zip(seq, pos)}
            for row, vector in zip(given[0], given[1], strict=True):
                tokens[row] = int(vector[0])
            for row, (s, p, end) in enumerate(zip(seq, pos, given[2], strict=True)):
                assert end == p if row not in given[0] else end >= p
                assert all((s, i) in places for i in range(p, end + 1))
        for t, p, s in zip(tokens, pos, seq):
            self.kv[tables[s][p // c.block_tokens], p % c.block_tokens] = t
            if c.states:
                own, _, keep_at, keep_in = states[s]
                before = self.states[own] if p else []
                assert p <= len(before) < p + FEW  # it can take back a few tokens
                self.states[own] = [*before[:p], t]
                if keep_at == p + 1:
                    self.states[keep_in] = self.states[own]

        def read(row):
            p, table = pos[row], tables[seq[row]]
            found = [self.kv[table[i // c.block_tokens], i % c.block_tokens] for i in range(p + 1)]
            assert -1 not in found
            assert not c.states or self.states[states[seq[row]][0]][: p + 1] == found
            return [int(t) for t in found]

        out = [self.sample(read(row), *how) for row, *how in zip(rows, temps, seeds)]
        self.kept[self.slot] = [next_token(read(row)) for row in hidden_rows]
        self.steps.append(len(hidden_rows))
        self.sizes.append(len(tokens))
        self.previous = out
        self.flight.append((self.slot, out))
        self.slot += 1
        return self.slot - 1

    def sample(self, tokens, temperature, seed):
        return next_token(tokens)

    def wait(self, slot, n_out):
        expected_slot, out = self.flight.popleft()
        assert slot == expected_slot and n_out == len(out)
        return list(out), 0.0

    def logits(self, slot, row):
        """Those of the draft model, which is sure of itself or not."""
        logits = np.zeros(VOCAB, np.float32)
        logits[0] = 100 if self.sure else 0
        return logits

    def hidden(self, slot, rows):
        kept = self.kept.pop(slot)
        assert len(kept) == rows
        return np.array([np.random.default_rng(k).normal(size=DIM) for k in kept])


def run(scheduler, requests):
    for r in requests:
        scheduler.add(r)
    for _ in range(100_000):
        if not scheduler.busy:
            return
        scheduler.step()
    raise AssertionError("the scheduler did not finish")


def assert_no_leak(scheduler):
    c = scheduler.model.config
    assert scheduler.pool.free == c.blocks
    assert sorted([*scheduler.states, *scheduler.kept.values()]) == list(range(c.states))


@pytest.mark.parametrize("in_flight", [1, 2, 3])
def test_batch_matches_sequential(in_flight):
    rng = random.Random(0)
    scheduler = Scheduler(FakeModel(blocks=256), in_flight)
    requests = [
        Request([rng.randrange(VOCAB) for _ in range(rng.randint(1, 40))], rng.randint(1, 20))
        for _ in range(30)
    ]
    run(scheduler, requests)
    for r in requests:
        assert r.output == expected(r.prompt, r.max_tokens)
        assert r.finish_reason == "length"
    assert_no_leak(scheduler)


@pytest.mark.parametrize("seed", range(20))
def test_preemption_keeps_outputs_right(seed):
    rng = random.Random(seed)
    model = FakeModel(blocks=17, max_blocks=16, max_tokens=rng.choice([3, 8, 64]))
    scheduler = Scheduler(model, rng.choice([1, 2, 3]))
    prefix = [rng.randrange(VOCAB) for _ in range(12)]
    requests = [
        Request(prefix[: rng.randint(0, 12)] + [rng.randrange(VOCAB)], rng.randint(1, 40))
        for _ in range(15)
    ]
    run(scheduler, requests)
    for r in requests:
        assert r.output == expected(r.prompt, r.max_tokens)
    assert_no_leak(scheduler)


@pytest.mark.parametrize("seed", range(20))
def test_growing_cache_keeps_outputs_right(seed):
    rng = random.Random(seed)
    most = rng.choice([17, 40, 1000])
    model = FakeModel(blocks=4, usual=16, most=most, max_tokens=rng.choice([3, 8, 64]))
    scheduler = Scheduler(model, rng.choice([1, 2, 3]))
    requests = [
        Request([rng.randrange(VOCAB) for _ in range(rng.randint(1, 30))], rng.randint(1, 30))
        for _ in range(15)
    ]
    run(scheduler, requests)
    for r in requests:
        assert r.output == expected(r.prompt, r.max_tokens)
    assert 16 <= model.config.blocks == scheduler.pool.count <= most
    assert_no_leak(scheduler)


def test_cache_grows_only_when_needed():
    model = FakeModel(blocks=4, usual=16, most=64, max_outputs=16)
    scheduler = Scheduler(model)
    run(scheduler, [Request([1, 2, 3], 5), Request([3, 2, 1], 5)])
    assert model.config.blocks == 4
    # Up to the usual size it grows to remember texts, and no further.
    first = Request(list(range(8)), 1)
    for r in [first, *(Request([100 + i] * 8, 1) for i in range(5))]:
        run(scheduler, [r])
    again = Request(first.prompt + [9], 1)
    run(scheduler, [again])
    assert again.cached_tokens == 8 and 4 < model.config.blocks <= 16
    for i in range(30):
        run(scheduler, [Request([200 + i] * 8, 1)])
    assert model.config.blocks == 16
    # Requests that run at the same time may need more.
    run(scheduler, [Request([300 + i] * 8, 8) for i in range(12)])
    assert 48 <= model.config.blocks <= 64
    assert_no_leak(scheduler)


def test_cache_grows_once_for_a_batch():
    """Next to a text that it remembers already."""
    model = FakeModel(blocks=8, usual=64, max_outputs=16)
    scheduler = Scheduler(model)
    run(scheduler, [Request([1] * 16, 1)])
    sizes, grow = [], model.grow
    model.grow = lambda blocks: (sizes.append(blocks), grow(blocks))
    run(scheduler, [Request([10 + i] * 12, 8) for i in range(8)])
    assert sizes == [44]


def test_cache_that_cannot_grow(capsys):
    """Requests take turns in the KV cache there is, and it does not try again."""
    model = FakeModel(blocks=8, usual=16, most=64, max_blocks=8, max_outputs=16)
    tried = []

    def grow(blocks):
        tried.append(blocks)
        raise EngineError("not enough memory")

    model.grow = grow
    scheduler = Scheduler(model)
    requests = [Request([i] * 8, 8) for i in range(12)]
    run(scheduler, requests)
    for r in requests:
        assert r.output == expected(r.prompt, r.max_tokens)
    assert 1 <= len(tried) <= 2 and model.config.blocks == 8
    assert "not enough memory" in capsys.readouterr().err
    assert_no_leak(scheduler)

    # Without the memory to remember more texts, it forgets some.
    model = FakeModel(blocks=8, usual=16, most=64)
    model.grow = grow
    tried.clear()
    scheduler = Scheduler(model)
    for i in range(8):
        r = Request([i] * 8, 1)
        run(scheduler, [r])
        assert r.output == expected(r.prompt, 1)
    assert tried == [16]

    # While others run, a request waits for them instead.
    model = FakeModel(blocks=8, most=64)
    model.grow = grow
    tried.clear()
    scheduler = Scheduler(model)
    requests = [Request([i] * 8, 8) for i in range(12)]
    run(scheduler, requests)
    assert all(r.output == expected(r.prompt, 8) for r in requests)
    assert 1 <= len(tried) <= 2

    # With less than one context, a long request could never run.
    model = FakeModel(blocks=4, most=64)
    model.grow = grow
    with pytest.raises(EngineError):
        run(Scheduler(model), [Request(list(range(30)), 1)])


def test_prefix_is_reused():
    model = FakeModel()
    scheduler = Scheduler(model)
    prompt = list(range(33))
    run(scheduler, [Request(prompt, 1)])
    model.fed = 0
    again = Request(prompt + [5], 1)
    run(scheduler, [again])
    assert again.cached_tokens == 32
    assert model.fed == 2
    assert again.output == expected(again.prompt, 1)


@pytest.mark.parametrize(
    "length, cached", [(31, 0), (32, 0), (33, 32), (63, 32), (64, 32), (65, 64)]
)
def test_cached_tokens_are_those_not_computed(length, cached):
    """Only full blocks are reused, and never the last token."""
    model = FakeModel(block_tokens=32)
    scheduler = Scheduler(model)
    prompt = list(range(length))
    for reused in (0, cached):
        model.fed = 0
        request = Request(prompt, 1)
        run(scheduler, [request])
        assert request.cached_tokens == reused and model.fed == length - reused
        assert request.output == expected(prompt, 1)


def with_images(parts, max_tokens=1):
    """A request from tokens, from lists of tokens that stand for the vectors of an image and from
    tuples of those for a sound, and all of the tokens."""
    prompt, real, images = [], [], []
    for part in parts:
        if isinstance(part, (list, tuple)):
            vectors = np.array(part)[:, None].repeat(DIM, 1)
            images.append(Insert(len(prompt), vectors, repr(part).encode(), isinstance(part, list)))
            prompt += [0] * len(part)
            real += part
        else:
            prompt.append(part)
            real.append(part)
    return Request(prompt, max_tokens, inserts=images), real


@pytest.mark.parametrize("seed", range(40))
def test_images_stay_whole(seed):
    """FakeModel checks that every token of an image is in one step with those after it."""
    rng = random.Random(seed)
    model = FakeModel(
        blocks=rng.choice([17, 64]), max_tokens=rng.choice([12, 16, 64]), max_outputs=4
    )
    scheduler = Scheduler(model, rng.choice([1, 2, 3]))
    known = [[rng.randrange(VOCAB) for _ in range(rng.choice([1, 5, 8]))] for _ in range(3)]
    requests = []
    for _ in range(15):
        parts = []
        for _ in range(rng.randint(1, 4)):
            parts += range(rng.randint(0, 5))
            if rng.random() < 0.6:
                parts.append(rng.choice(known))
            if rng.random() < 0.3:
                parts.append(tuple(rng.choice(known)))
        requests.append(with_images([*parts, 1], rng.randint(1, 12)))
    for some in (requests[:8], requests[8:]):
        run(scheduler, [r for r, _ in some])
    for r, real in requests:
        assert r.output == expected(real, r.max_tokens)
    assert_no_leak(scheduler)


class Placing(FakeModel):
    """Remembers where the tokens before each of its answers were for the rotary embedding."""

    def __init__(self, **options):
        super().__init__(**options)
        self.placed = np.full((*self.kv.shape, 3), -1)
        self.seen = {}

    def submit(
        self, tokens, pos, seq, tables, rows, *args, places=None, group_places=None, **options
    ):
        size = self.config.block_tokens
        if places is None:
            places = np.repeat(np.array(pos)[:, None], 3, 1)
        blocks = [tables[s][p // size] for s, p in zip(seq, pos)]
        self.placed[blocks, np.array(pos) % size] = places
        if group_places is not None:  # of the first of four tokens, also from earlier steps
            for p, s, place in zip(pos, seq, group_places, strict=True):
                first = p // 4 * 4
                assert (self.placed[tables[s][first // size], first % size] == place).all()
        slot = super().submit(tokens, pos, seq, tables, rows, *args, **options)
        for row in rows:
            at = np.arange(pos[row] + 1)
            where = tables[seq[row]][at // size], at % size
            text = tuple(int(t) for t in self.kv[where])
            self.seen.setdefault(text, set()).add(tuple(map(tuple, self.placed[where].tolist())))
        return slot


@pytest.mark.parametrize("seed", range(20))
def test_places_of_images(seed):
    """They stay the same with steps of any size, with reused beginnings and after a restart."""
    rng = random.Random(seed)
    states = rng.choice([0, 12])
    model = Placing(
        blocks=rng.choice([17, 64]), max_tokens=rng.choice([5, 16, 64]), max_outputs=4,
        states=states,
    )  # fmt: skip
    scheduler = Scheduler(model, rng.choice([1, 2, 3]))
    grids = [(1, 1), (2, 6), (6, 2), (3, 3)]
    requests = []
    for _ in range(15):
        prompt, real, images, places, place = [], [], [], [], 0
        for _ in range(rng.randint(0, 4)):
            count = rng.randint(0, 5)
            prompt += range(count)
            real += range(count)
            places += [(place + i,) * 3 for i in range(count)]
            place += count
            if rng.random() < 0.6:
                grid = rows, columns = rng.choice(grids)
                size = rows * columns
                # Those of the same size have the same vectors, but not the same digest.
                part = Insert(
                    len(prompt), np.full((size, DIM), size), repr(grid).encode(), False, grid
                )
                images.append(part)
                prompt += [0] * size
                real += [size] * size
                places += [
                    (place, place + y, place + x) for y in range(rows) for x in range(columns)
                ]
                place += max(grid)
        prompt, real, places = [*prompt, 1], [*real, 1], [*places, (place,) * 3]
        r = Request(prompt, rng.randint(1, 12), inserts=images)
        requests.append((r, real, places + [(place + i,) * 3 for i in range(1, 13)]))
    for some in (requests[:8], requests[8:]):
        run(scheduler, [r for r, _, _ in some])
    wanted = {}
    for r, real, places in requests:
        assert r.output == expected(real, r.max_tokens)
        for i in range(len(r.output)):
            text = (*real, *r.output[:i])
            wanted.setdefault(text, set()).add(tuple(places[: len(text)]))
    assert all(model.seen[text] == where for text, where in wanted.items())
    assert_no_leak(scheduler)


def test_text_has_no_places():
    """Steps without images do what they always did."""
    model = FakeModel()
    submit, given = model.submit, []
    model.submit = lambda *args, **more: given.append(more) or submit(*args, **more)
    run(Scheduler(model), [Request([1, 2, 3], 5), Request([4] * 30, 2)])
    assert given and not any(given)


def test_images_are_reused():
    model = FakeModel()
    scheduler = Scheduler(model)
    image = [500, 501, 502, 503, 504, 505, 506]
    first, real = with_images([1, 2, image, 3, 4, 5])
    run(scheduler, [first])
    assert first.output == expected(real, 1)
    # With another question, this ends inside the image.
    again, real = with_images([1, 2, image, 7, 8, 9])
    run(scheduler, [again])
    assert again.cached_tokens == 8 and again.output == expected(real, 1)
    # Another image of this size, the same one further on, and only its tokens
    for parts in ([1, 2, image[::-1], 3], [1, 2, 0, image, 3], [1, 2, *[0] * 7, 3]):
        other, real = with_images(parts)
        run(scheduler, [other])
        assert other.cached_tokens == 0 and other.output == expected(real, 1)
    assert_no_leak(scheduler)


def test_states_after_images_are_kept():
    """So the second question about an image does not need to read it again."""
    scheduler = Scheduler(FakeModel(states=8, max_tokens=16))
    image = tuple(range(40, 72))
    for question, cached in ((range(1, 20), 0), (range(20, 30), 32)):
        request, real = with_images([1, image, *question], 3)
        run(scheduler, [request])
        assert request.output == expected(real, 3) and request.cached_tokens == cached
    assert_no_leak(scheduler)


def test_images_do_not_wait_for_ever():
    """Next to requests that generate, a step has less room for prompts than an image needs."""
    scheduler = Scheduler(FakeModel(blocks=256, max_tokens=16, max_outputs=4))
    others = [Request([i], 60) for i in range(3)]
    for r in others:
        scheduler.add(r)
    scheduler.step()
    request, real = with_images([1, list(range(100, 112)), 2])
    scheduler.add(request)
    for _ in range(8):
        scheduler.step()
    assert request.output == expected(real, 1)
    assert not any(r.finish_reason for r in others)


def test_long_sounds():
    """Unlike images, they can take several steps."""
    model = FakeModel(max_tokens=16, max_outputs=8)
    sound = tuple(range(100, 145))
    request, real = with_images([1, sound, 2], 3)
    run(Scheduler(model), [request])
    assert request.output == expected(real, 3)


def test_bad_images():
    scheduler = Scheduler(FakeModel(max_tokens=16, max_outputs=8))
    with pytest.raises(ValueError, match="takes 9 tokens"):
        scheduler.add(with_images([1, [5] * 9, 2])[0])
    vectors = np.zeros((3, DIM))
    for starts in ([2], [-1], [0, 1]):
        images = [Insert(start, vectors, b"") for start in starts]
        with pytest.raises(ValueError, match="do not fit"):
            scheduler.add(Request([1] * 4, inserts=images))
    with pytest.raises(ValueError, match="rows and columns"):
        scheduler.add(Request([1] * 4, inserts=[Insert(0, vectors, b"", False, (2, 3))]))


def test_no_guesses_after_images():
    class Never:
        ahead = 0

        def guess(self, *_):
            raise AssertionError("it cannot see")

    request, real = with_images([1, [5, 6, 7], 2], 6)
    run(Scheduler(FakeModel(), guesser=Never()), [request])
    assert request.output == expected(real, 6)


def test_stop_token_ends_the_request():
    prompt = [1, 2, 3]
    want = expected(prompt, 10)
    at = next(i for i in range(1, 10) if want[i] not in want[:i])
    r = Request(prompt, 10, stop_ids=frozenset([want[at]]))
    scheduler = Scheduler(FakeModel())
    run(scheduler, [r])
    assert r.output == want[:at] and r.finish_reason == "stop" and r.stop_tokens == 1
    assert_no_leak(scheduler)
    r = Request(prompt, at, stop_ids=frozenset([want[at]]))  # ends right before it
    run(scheduler, [r])
    assert r.output == want[:at] and r.finish_reason == "length" and r.stop_tokens == 0


def test_cancel_frees_blocks():
    scheduler = Scheduler(FakeModel())
    a, b = Request([1, 2, 3], 30), Request([4, 5, 6], 30)
    scheduler.add(a)
    scheduler.add(b)
    scheduler.step()
    scheduler.cancel(a)
    while scheduler.busy:
        scheduler.step()
    assert a.finish_reason == "cancelled" and b.output == expected(b.prompt, 30)
    assert_no_leak(scheduler)


def test_prompt_does_not_stall_decoding():
    model = FakeModel(max_tokens=8)
    scheduler = Scheduler(model, in_flight=1)
    a = Request([1], 30)
    scheduler.add(a)
    scheduler.step()
    scheduler.add(Request(list(range(60)), 1))
    for _ in range(5):
        before = len(a.output)
        scheduler.step()
        assert len(a.output) == before + 1


@pytest.mark.parametrize("seed", range(10))
def test_embeddings_mix_with_generation(seed):
    """Few blocks and small steps, so texts are split, wait and get preempted."""
    rng = random.Random(seed)
    model = FakeModel(blocks=17, max_tokens=rng.choice([3, 8, 64]), max_outputs=3)
    scheduler = Scheduler(model, rng.choice([1, 2, 3]))
    prefix = [rng.randrange(VOCAB) for _ in range(12)]
    requests = []
    for _ in range(30):
        prompt = prefix[: rng.randint(0, 12)] + [rng.randrange(VOCAB)]
        if rng.random() < 0.6:
            requests.append(Request(prompt, embed=rng.randint(1, DIM)))
        else:
            requests.append(Request(prompt, rng.randint(1, 30)))
    run(scheduler, requests)
    for r in requests:
        if r.embed:
            np.testing.assert_allclose(r.vector, expected_vector(r.prompt, r.embed))
            assert r.output == [] and r.finish_reason == "stop"
        else:
            assert r.output == expected(r.prompt, r.max_tokens)
    assert_no_leak(scheduler)


def test_short_texts_share_a_step_and_free_their_blocks():
    model = FakeModel()
    scheduler = Scheduler(model, in_flight=1)
    requests = [Request([i, i + 1], embed=DIM) for i in range(40)]
    for r in requests:
        scheduler.add(r)
    assert scheduler._submit()
    assert_no_leak(scheduler)  # before the step has even finished
    run(scheduler, [])
    assert model.steps == [32, 8]  # 64 tokens a step, more texts than max_outputs
    for r in requests:
        np.testing.assert_allclose(r.vector, expected_vector(r.prompt))


def test_step_sizes():
    """Prompts get whole steps when nothing generates, and half steps otherwise."""
    model = FakeModel(blocks=200, max_blocks=100)
    scheduler = Scheduler(model, in_flight=1)
    run(scheduler, [Request(list(range(200)), 1)])
    assert model.sizes == [64, 64, 64, 8]

    model.sizes.clear()
    first = Request([1, 2, 3], 50)
    scheduler.add(first)
    scheduler._submit()
    scheduler.step()
    model.sizes.clear()
    run(scheduler, [Request(list(range(300, 370)), 1)])
    # A long prompt fills half steps together with the generated token. The last 8
    # tokens take their own step.
    assert model.sizes[:4] == [32, 32, 9, 1]

    first = Request([4, 5, 6], 50)
    scheduler.add(first)
    scheduler._submit()
    scheduler.step()
    model.sizes.clear()
    run(scheduler, [Request(list(range(500, 532)), 1)])
    assert model.sizes[:2] == [33, 1]  # not 32 and then 2
    assert len(first.output) == 50
    assert_no_leak(scheduler)


def test_prompts_keep_moving_beside_many_requests():
    model = FakeModel(blocks=400, max_blocks=100, max_tokens=16)
    scheduler = Scheduler(model, in_flight=1)
    for i in range(7):
        scheduler.add(Request([i + 1], 60))
    scheduler.step()
    late = Request(list(range(100, 140)), 1)
    scheduler.add(late)
    for _ in range(10):
        scheduler.step()
    assert late.output == expected(late.prompt, 1)


def test_embedding_limits():
    scheduler = Scheduler(FakeModel())
    for bad in (Request([], embed=1), Request([1] * 65, embed=1), Request([1], embed=DIM + 1)):
        with pytest.raises(ValueError):
            scheduler.add(bad)
    whole = Request([1] * 64, embed=DIM)  # fills the context
    run(scheduler, [whole])
    np.testing.assert_allclose(whole.vector, expected_vector(whole.prompt))
    scheduler.model.can_generate = False
    with pytest.raises(ValueError, match="only makes embeddings"):
        scheduler.add(Request([1]))
    scheduler.model.can_embed = False
    with pytest.raises(ValueError):
        scheduler.add(Request([1], embed=DIM))


def test_scores():
    model = FakeModel()
    with pytest.raises(ValueError, match="cannot rank"):
        Scheduler(model).add(Request([1], rank=True))
    model.can_rank, model.can_generate, model.can_embed = True, False, False
    model.relevance = lambda vector: float(vector.sum())
    scheduler = Scheduler(model)
    prompts = [[1] * 30 + [i] for i in range(20)] + [[1] * 64]
    requests = [Request(p, rank=True) for p in prompts]
    run(scheduler, requests)
    for r in requests:
        vector = np.random.default_rng(next_token(r.prompt)).normal(size=DIM)
        assert r.score == pytest.approx(vector.sum()) and r.vector is None
    for bad in (Request([1]), Request([1], embed=DIM)):
        with pytest.raises(ValueError, match="only ranks documents"):
            scheduler.add(bad)
    with pytest.raises(ValueError, match="limit is 64"):
        scheduler.add(Request([1] * 65, rank=True))


def test_cancel_embedding():
    scheduler = Scheduler(FakeModel())
    a, b, c = (Request([i, 2, 3], embed=DIM) for i in range(3))
    scheduler.add(a)
    scheduler._submit()
    scheduler.add(b)
    scheduler.add(c)
    scheduler.cancel(a)  # on the GPU
    scheduler.cancel(b)  # still waiting
    run(scheduler, [])
    assert a.vector is None and b.vector is None and c.vector is not None
    assert_no_leak(scheduler)


def test_limits():
    scheduler = Scheduler(FakeModel())
    for bad in (Request([]), Request([1] * 64), Request([1], 0)):
        with pytest.raises(ValueError):
            scheduler.add(bad)
    r = Request([1] * 60, 1000)
    run(scheduler, [r])
    assert len(r.output) == 4


def test_pool_evicts_the_end_of_a_prefix_first():
    pool = BlockPool(2)
    a, b = pool.allocate(), pool.allocate()
    parent = pool.publish(a, 0, (1,))
    pool.publish(b, parent, (2,))
    pool.release([a, b])
    assert pool.allocate() == b
    assert pool.lookup(0, (1,)) == (a, parent)


def test_cpu_sampling_respects_top_k_and_top_p():
    logits = np.log(np.array([0.5, 0.3, 0.15, 0.05], dtype=np.float32))
    k = Request([1], temperature=1.0, top_k=2, seed=0)
    p = Request([1], temperature=1.0, top_p=0.7, seed=0)
    assert {sample_cpu(logits, k) for _ in range(200)} == {0, 1}
    assert {sample_cpu(logits, p) for _ in range(200)} == {0, 1}


@pytest.mark.parametrize("seed", range(40))
def test_states_of_linear_attention(seed):
    """More requests than states, too few KV blocks, embeddings and cancelled requests."""
    rng = random.Random(seed)
    states = rng.randint(1, 8)
    model = FakeModel(blocks=rng.randint(16, 60), max_tokens=rng.choice([8, 64]), states=states)
    scheduler = Scheduler(model, rng.randint(1, 3))
    starts = [[rng.randrange(VOCAB) for _ in range(30)] for _ in range(3)]
    requests = []
    for _ in range(60):
        start = rng.choice(starts)[: rng.choice([0, 20, 30])]
        prompt = start + [rng.randrange(VOCAB) for _ in range(rng.randint(1, 30))]
        embed = DIM if rng.random() < 0.2 else 0
        requests.append(Request(prompt, rng.randint(1, 20), embed=embed))
    waiting = list(requests)
    while scheduler.busy or waiting:
        for _ in range(rng.choice([0, 0, 0, 1, 5])):
            if waiting:
                scheduler.add(waiting.pop())
        scheduler.step()
        assert len(scheduler.running) <= states
        added = requests[len(waiting) :]
        if added and rng.random() < 0.02:
            scheduler.cancel(rng.choice(added))
    for r in requests:
        if r.finish_reason == "cancelled":
            assert r.output == expected(r.prompt, len(r.output))
        elif r.embed:
            np.testing.assert_array_equal(r.vector, expected_vector(r.prompt))
        else:
            assert r.output == expected(r.prompt, r.max_tokens)
    assert states < 6 or any(r.cached_tokens for r in requests)
    assert_no_leak(scheduler)


def test_a_chat_goes_on_from_its_last_state():
    model = FakeModel(blocks=256, max_blocks=64, states=3)
    scheduler = Scheduler(model)
    first = Request([5] * 50, 10)
    run(scheduler, [first])
    assert first.cached_tokens == 0
    # The state is kept at the last full block of the prompt that leaves a token to run.
    second = Request(first.prompt + first.output + [7] * 30, 10)
    run(scheduler, [second])
    assert second.cached_tokens == 48
    again = Request(second.prompt, 10)
    run(scheduler, [again])
    assert again.cached_tokens == (len(second.prompt) - 1) // 4 * 4
    for r in (first, second, again):
        assert r.output == expected(r.prompt, 10)
    assert_no_leak(scheduler)


def test_a_common_start_is_kept_once_two_requests_have_it():
    model = FakeModel(blocks=256, max_blocks=64, max_tokens=128, states=8)
    scheduler = Scheduler(model)
    system = list(range(42))  # 10 full blocks and a bit
    cached = []
    for i in range(4):
        r = Request([*system, *[100 + i] * 20], 5)
        run(scheduler, [r])
        assert r.output == expected(r.prompt, 5)
        cached.append(r.cached_tokens)
    assert cached == [0, 0, 40, 40]
    # The second one had to stop there, because a step can keep one state of a request.
    assert [n for n in model.sizes if n > 1] == [62, 40, 22, 22, 22]
    assert_no_leak(scheduler)


def test_running_requests_come_before_kept_states():
    model = FakeModel(blocks=256, max_blocks=32, states=2)
    scheduler = Scheduler(model)
    chats = [Request([i] * 40, 30) for i in range(2)]
    run(scheduler, [chats[0]])
    assert len(scheduler.kept) == 1
    run(scheduler, [Request([9] * 40, 30), Request([8] * 40, 30)])
    assert not scheduler.kept
    run(scheduler, [chats[1]])
    assert [r.output for r in chats] == [expected(r.prompt, 30) for r in chats]
    assert_no_leak(scheduler)


def test_memory_plan():
    """The context comes first, then the 8-bit tables, then room for more requests."""
    mb = 2**20

    def plan(room, tables, context, requests, asked=None, state=0):
        asked = asked and asked * mb
        return plan_memory(room * mb, tables * mb, mb, context, requests, asked, state * mb)

    # In MB, with blocks of one, and room for 32 tokens in each.
    assert plan(1000, 100, 3200, 4) == (400, 3200, True, 1)
    assert plan(250, 100, 3200, 4) == (150, 3200, True, 1)
    assert plan(150, 100, 3200, 4) == (150, 3200, False, 1)
    assert plan(50, 100, 3200, 4) == (50, 1600, False, 1)
    assert plan(-50, 100, 3200, 4) == (0, 0, False, 1)
    assert plan(9000, 0, 32000, 32) == (4096, 32000, True, 1)
    assert plan(300, 100, 3200, 4, 200) == (200, 3200, True, 1)
    assert plan(250, 100, 3200, 4, 200) == (200, 3200, False, 1)

    # The tables may take a part of the context.
    assert plan_memory(180 * mb, 100 * mb, mb, 3200, 4, None, least=2400) == (80, 2560, True, 1)
    assert plan_memory(170 * mb, 100 * mb, mb, 3200, 4, None, least=2400) == (170, 3200, False, 1)
    assert plan_memory(250 * mb, 100 * mb, mb, 3200, 4, None, least=2400) == (150, 3200, True, 1)

    # Every request needs a state, and more of them share what one context leaves.
    assert plan(1000, 100, 3200, 4, state=50) == (400, 3200, True, 8)
    assert plan(3000, 100, 3200, 4, state=50) == (400, 3200, True, 8)

    # Room for images comes from the states too, but not from a whole context or the tables.
    def with_tower(room, tower, kv=None):
        return plan_memory(room * mb, 100 * mb, mb, 3200, 32, kv, 50 * mb, None, tower * mb)

    assert with_tower(1250, 0) == (600, 3200, True, 11)
    assert with_tower(1250, 400) == (400, 3200, True, 7)
    assert with_tower(1250, 1000) == with_tower(1250, 0)
    assert with_tower(1250, 1000, 200 * mb) == with_tower(1250, 0, 200 * mb)
    assert plan(650, 100, 3200, 32, state=50) == (300, 3200, True, 5)
    assert plan(250, 100, 3200, 4, state=50) == (100, 3200, True, 1)
    assert plan(240, 100, 3200, 4, state=50) == (190, 3200, False, 1)
    assert plan(100, 100, 3200, 4, state=50) == (50, 1600, False, 1)
    assert plan(500, 100, 3200, 4, 200, state=50) == (200, 3200, True, 2)
    assert plan(100, 100, 3200, 4, 200, state=50) == (200, 3200, False, 1)


class Wrong(FakeModel):
    """Says something else after some texts, as a small model does."""

    def __init__(self, every, **options):
        super().__init__(**options)
        self.every = every

    def submit(self, *args, **options):
        slot = super().submit(*args, **options)
        out = self.flight[-1][1]
        out[:] = [(t + 1) % VOCAB if t % self.every == 0 else t for t in out]
        return slot


@pytest.mark.parametrize("seed", range(30))
def test_guesses_change_nothing(seed):
    """Requests come alone and together, stop anywhere, and share their beginnings."""
    rng = random.Random(seed)
    draft = Wrong(rng.choice([2, 3, 7, 10_000]), blocks=2, most=16, max_tokens=rng.choice([3, 64]))
    options = {"max_tokens": rng.choice([3, 8, 64]), "max_outputs": rng.choice([1, 3, 8])}
    options["states"] = rng.choice([0, 12])
    model = FakeModel(blocks=40, **options)
    draft.sure = rng.random() < 0.5
    guesser = Guesser(Draft(draft), rng.choice([1, 3, 7]))
    scheduler = Scheduler(model, rng.choice([1, 2, 3]), guesser)
    prefix = [rng.randrange(VOCAB) for _ in range(20)]
    waiting, requests = [], []
    for _ in range(12):
        prompt = prefix[: rng.randint(0, 20)] + [rng.randrange(VOCAB)]
        r = Request(prompt, rng.randint(1, 50), seed=rng.randrange(100))
        want = expected(prompt, r.max_tokens)
        if rng.random() < 0.3:
            r.stop_ids = frozenset([rng.choice(want)])
            want = want[: min(want.index(t) for t in r.stop_ids)]
        waiting.append(r)
        requests.append((r, want))
    streamed = {}
    while waiting or scheduler.busy:
        if waiting and (not scheduler.busy or rng.random() < 0.05):
            scheduler.add(waiting.pop())
        for r, tokens in scheduler.step():
            streamed.setdefault(id(r), []).extend(tokens)
    for r, want in requests:
        want = want[: r.max_tokens]
        assert r.output == streamed[id(r)] == want
        assert r.stop_tokens == (r.finish_reason == "stop")
    assert (scheduler.accepted > 0) == (model.config.max_outputs > 1)
    assert not draft.flight and draft.config.blocks <= 16
    assert_no_leak(scheduler)


def test_right_guesses_save_steps():
    model, draft = FakeModel(), FakeModel()
    scheduler = Scheduler(model, guesser=Guesser(Draft(draft)))
    r = Request([1, 2, 3], 33, seed=1)
    run(scheduler, [r])
    assert r.output == expected(r.prompt, 33)
    assert scheduler.guessed == scheduler.accepted == 23
    # The prompt, one step that was in flight with it, and 4 tokens in each of the others.
    assert len(model.sizes) <= 10
    # The draft reads the start once, and then what it has not guessed itself.
    assert draft.fed <= 3 + 33
    # Both models make the same random choices for the same token.
    plain = FakeModel()
    run(Scheduler(plain), [Request([1, 2, 3], 33, seed=1)])
    assert model.seeds == plain.seeds[:33]
    assert set(draft.seeds) <= set(model.seeds)


def test_a_sure_draft_guesses_more():
    def answer(sure, most):
        model, draft = FakeModel(), FakeModel()
        draft.sure = sure
        scheduler = Scheduler(model, guesser=Guesser(Draft(draft), most))
        r = Request([1, 2, 3], 42)
        run(scheduler, [r])
        assert r.output == expected(r.prompt, 42)
        assert scheduler.guessed == scheduler.accepted
        return max(model.sizes)

    assert answer(True, 7) == 8
    assert answer(False, 7) == answer(True, 3) == 4


def test_a_draft_goes_on_with_a_chat():
    draft = FakeModel()
    scheduler = Scheduler(FakeModel(), guesser=Guesser(Draft(draft)))
    first = Request(list(range(20)), 10)
    run(scheduler, [first])
    draft.fed = 0
    again = Request(first.prompt + first.output + [5], 5)
    run(scheduler, [again])
    assert again.output == expected(again.prompt, 5)
    assert draft.fed < 10


def test_a_draft_without_memory_stops_guessing(capsys):
    def grow(blocks):
        raise EngineError("not enough memory")

    draft = FakeModel(blocks=4, most=16)
    draft.grow = grow
    scheduler = Scheduler(FakeModel(), guesser=Guesser(Draft(draft)))
    r = Request([1, 2, 3], 40)
    run(scheduler, [r])
    assert r.output == expected(r.prompt, 40) and 0 < scheduler.accepted < 16
    assert capsys.readouterr().err.count("not enough memory") == 1


def test_guesses_from_the_text():
    repeats = Repeats()
    r = Request([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 1, 2])
    assert repeats.guess(r, 7) == []
    r.tokens.append(3)
    assert repeats.guess(r, 7) == [4, 5, 6, 7, 8, 9, 10]
    assert repeats.guess(r, 2) == [4, 5]
    r.tokens += [9, 1, 2, 3]
    assert repeats.guess(r, 2) == [9, 1]  # as it went on the last time
    assert repeats.guess(Request([1, 2, 3]), 2) == []
    assert repeats.guess(Request([5, 1, 2, 1, 2, 1]), 5) == [2, 1, 2, 1, 2]


def test_cpu_sampling_is_the_same_with_guesses():
    def answer(guesser):
        model = FakeModel()
        logits = {}
        submit = model.submit

        def spy(*args, **options):
            slot = submit(*args, **options)
            for row, token in enumerate(model.flight[-1][1]):
                logits[slot, row] = np.random.default_rng(token).normal(size=VOCAB) * 5
            return slot

        model.submit, model.logits = spy, lambda slot, row: logits[slot, row].astype(np.float32)
        r = Request([1, 2, 3], 40, temperature=0.7, top_k=5, seed=3)
        run(Scheduler(model, guesser=guesser), [r])
        return r.output

    assert answer(None) == answer(Guesser(Draft(FakeModel())))


@pytest.mark.parametrize("size", range(1, 20))
def test_wrong_guesses_leave_blocks_behind(size):
    """In a cache that still grows, the next step may need fewer blocks than there are."""

    class Bad:
        count, ahead = 1, 0

        def guess(self, request, seeds, most):
            self.count = 8 - self.count
            return [VOCAB - 1] * min(self.count, most)

    scheduler = Scheduler(FakeModel(blocks=16, usual=64), guesser=Bad())
    r = Request(list(range(size)), 40)
    run(scheduler, [r])
    assert r.output == expected(r.prompt, 40)
    assert_no_leak(scheduler)


@pytest.mark.parametrize("states", [0, 12])
def test_a_trained_guesser_gets_room(states):
    """It writes to the KV cache of the model, behind the text."""
    model = FakeModel(blocks=16, usual=64, states=states)

    class Trained:
        ahead = 7

        def guess(self, request, seeds, most):
            at, limit = len(request.tokens) - 1, 16 * 4
            assert request.pos == at and len(request.blocks) * 4 >= min(at + 7, limit)
            for p in range(at, min(at + 7, limit)):  # nobody else may need what was there
                model.kv[request.blocks[p // 4], p % 4] = -1
            right = expected(request.tokens, 2)
            return [*right, VOCAB - 1][:most]

    scheduler = Scheduler(model, guesser=Trained())
    prompt = list(range(30))
    requests = [Request(p, 60) for p in (prompt, prompt[:9], prompt + [5], prompt[:25])]
    for r in requests:
        run(scheduler, [r])
        assert r.output == expected(r.prompt, r.max_tokens)
    assert scheduler.accepted > 60
    assert requests[2].cached_tokens > 0
    assert_no_leak(scheduler)
