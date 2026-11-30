# SPDX-License-Identifier: Apache-2.0
"""Coverage for ``_DumpBlockWatch``.

The watcher exists so an asynchronous dump does not have to be waited on right
after it is submitted: the block pool reports when it actually reuses a dumped
block, and only then does the worker need to wait. These tests pin down the two
properties that makes it safe -- the watch never changes a block's refcount or
free-queue position, and anything the watcher cannot cover is reported as
"already recycled" so the caller falls back to waiting.
"""

import ast
import types
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

HMA_PATH = (
    Path(__file__).resolve().parents[3]
    / "ucm"
    / "integration"
    / "vllm"
    / "hma_connector.py"
)


def _load_watch_class():
    tree = ast.parse(HMA_PATH.read_text())
    node = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "_DumpBlockWatch"
    )
    module = ast.Module(body=[node], type_ignores=[])
    namespace = {
        "logger": types.SimpleNamespace(error=lambda *_args: None),
        "FAWADumpTask": object,
        "KVCacheBlocks": object,
    }
    exec(compile(module, str(HMA_PATH), "exec"), namespace)
    return namespace["_DumpBlockWatch"]


Watch = _load_watch_class()


class FakePool:
    """The parts of BlockPool that unpin_blocks() touches."""

    def __init__(self, num_blocks=8, ref_cnt=1):
        self.blocks = [
            NS(block_id=i, ref_cnt=ref_cnt, is_null=(i == 0)) for i in range(num_blocks)
        ]
        self.queued: list[int] = []
        self.watchers: dict[int, object] = {}

    def unpin_blocks(self, blocks, on_reuse):
        for block in blocks:
            assert block.ref_cnt > 0 and not block.is_null
            block.ref_cnt -= 1
            self.watchers[block.block_id] = on_reuse
            if block.ref_cnt == 0:
                self.queued.append(block.block_id)

    def reuse(self, block_id):
        """What get_new_blocks() does: notify, then hand the block out."""

        watcher = self.watchers.pop(block_id, None)
        if watcher is not None:
            watcher(self.blocks[block_id])


def make_watch(*, pool=None):
    watch = Watch()
    if pool is not None:
        watch.pool = pool
    return watch


def test_watch_does_not_change_the_refcount_or_queue_the_block():
    pool = FakePool()
    watch = make_watch(pool=pool)

    watch.watch([[3, 4], [5]])

    assert [pool.blocks[i].ref_cnt for i in (3, 4, 5)] == [1, 1, 1]
    assert pool.queued == []
    assert sorted(pool.watchers) == [3, 4, 5]


def test_watch_is_idempotent_for_repeated_plans():
    pool = FakePool()
    watch = make_watch(pool=pool)

    watch.watch([[3]])
    watch.watch([[3]])

    assert pool.blocks[3].ref_cnt == 1
    assert list(pool.watchers) == [3]


def test_reuse_is_reported_once_and_handed_to_the_worker():
    pool = FakePool()
    watch = make_watch(pool=pool)
    watch.watch([[3, 4]])

    pool.reuse(4)

    assert watch.take_recycled() == frozenset({4})
    # take_recycled() starts the next step from scratch.
    assert watch.take_recycled() == frozenset()


def test_a_batch_is_left_alone_until_one_of_its_blocks_is_reused():
    watch = make_watch()
    batch = [NS(block_ids=frozenset({7, 8}))]

    assert watch.needs_wait(batch) is False

    watch.merge_recycled(frozenset({8}))
    assert watch.needs_wait(batch) is True

    watch.merge_recycled(frozenset({9}))
    assert watch.needs_wait(batch) is True


def test_a_batch_without_block_coverage_is_always_waited_for():
    watch = make_watch()
    watch.merge_recycled(frozenset({1}))

    assert watch.needs_wait([NS(block_ids=frozenset())]) is True


def test_unwatched_blocks_stay_in_flight_across_steps():
    """A retained block is never recycled, so its dump is never waited for."""

    pool = FakePool()
    watch = make_watch(pool=pool)
    watch.watch([[3]])
    batch = [NS(block_ids=frozenset({3}))]

    for _ in range(10):
        assert watch.needs_wait(batch) is False


def test_prune_forgets_ids_no_in_flight_batch_can_use():
    watch = make_watch()
    watch.merge_recycled(frozenset({1, 2, 3}))

    watch.prune({2, 9})

    assert watch.needs_wait([NS(block_ids=frozenset({1}))]) is False
    assert watch.needs_wait([NS(block_ids=frozenset({2}))]) is True


@pytest.mark.parametrize("missing", ["pool", "unpin_blocks"])
def test_without_the_pool_hook_every_block_counts_as_recycled(missing):
    if missing == "pool":
        watch = make_watch()
    else:
        # An older vLLM has no unpin_blocks() to install the callback with.
        watch = make_watch(pool=NS(blocks=FakePool().blocks))

    watch.watch([[3, 4]])

    assert watch.take_recycled() == frozenset({3, 4})


def test_blocks_already_outside_a_request_are_recycled_immediately():
    pool = FakePool()
    pool.blocks[2].ref_cnt = 0
    watch = make_watch(pool=pool)

    watch.watch([[0, 2, 3]])

    # 0 is the null block, 2 has no owner left; only 3 could be watched.
    assert watch.take_recycled() == frozenset({0, 2})
    assert list(pool.watchers) == [3]


def test_a_failing_pool_degrades_to_waiting():
    pool = FakePool()
    pool.unpin_blocks = lambda *_args: (_ for _ in ()).throw(RuntimeError("nope"))
    watch = make_watch(pool=pool)

    watch.watch([[3]])

    assert watch.take_recycled() == frozenset({3})


def test_bind_pool_follows_the_weak_reference_on_a_block():
    pool = FakePool()
    blocks = NS(blocks=([NS(pool=lambda: pool)], []))

    watch = make_watch()
    watch.bind_pool(blocks)

    assert watch.pool is pool


def test_bind_pool_without_blocks_keeps_the_pool_unset():
    watch = make_watch()

    watch.bind_pool(NS(blocks=()))

    assert watch.pool is None
