"""CPU coverage for Flat payload admission, completion, and staging ownership."""

import ctypes
import sys
import threading
import unittest
import weakref
from collections import deque
from concurrent.futures import Future
from contextlib import contextmanager
from unittest.mock import Mock, patch

import torch

from sglang.srt.mem_cache.hicache_storage import PoolHitPolicy, PoolName, PoolTransfer
from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import (
    DevicePoolEntry,
    DevicePoolGroup,
)
from sglang.srt.mem_cache.storage.flat_memory import flat_memory_direct_linker
from sglang.srt.mem_cache.storage.flat_memory.flat_memory_direct_linker import (
    FlatMemoryDirectLinker,
    LayerLoadCounter,
)
from sglang.srt.mem_cache.storage.flat_memory.io_result import (
    FlatCapacityError,
    FlatUnsafeIOError,
)
from sglang.srt.mem_cache.storage.flat_memory.payload import (
    ALIGNMENT,
    MEDIA_HINT_SSD,
    GPUTransfer,
    PayloadLayout,
    StagingBudget,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _result(status, results, *, error="", requested_bytes=0):
    return {
        "status": status,
        "results": results,
        "error": error,
        "requested_bytes": requested_bytes,
    }


class _NativeIOError(RuntimeError):
    pass


class _CPUManager:
    def __init__(self, capacity):
        self.capacity = capacity
        self.objects = {}
        self.addresses = {}
        self.check_gpu_write = Mock(side_effect=self._check)
        self.put_gpu_file_detailed = Mock(side_effect=self._put)
        self.lookup_addresses = Mock(
            side_effect=lambda keys: [self.addresses.get(key, 0) for key in keys]
        )
        self.read_gpu = Mock(side_effect=self._read)
        self.media_hints = []

    def _check(self, keys, sizes):
        existing = [key in self.objects for key in keys]
        requested = sum(size for size, found in zip(sizes, existing) if not found)
        available = self.capacity - sum(map(len, self.objects.values()))
        return _result(
            "ok" if requested <= available else "capacity",
            existing,
            error="" if requested <= available else "configured store has no room",
            requested_bytes=requested,
        )

    def _put(self, keys, pointers, sizes, media_hint=0):
        self.media_hints.append(media_hint)
        admission = self._check(keys, sizes)
        if admission["status"] != "ok":
            return admission
        for key, pointer, size in zip(keys, pointers, sizes):
            if key not in self.objects:
                self.addresses[key] = (len(self.objects) + 1) * ALIGNMENT
                self.objects[key] = ctypes.string_at(pointer, size)
        return _result(
            "ok", [True] * len(keys), requested_bytes=admission["requested_bytes"]
        )

    def _read(self, addresses, pointers, sizes):
        keys = {address: key for key, address in self.addresses.items()}
        for address, pointer, size in zip(addresses, pointers, sizes):
            ctypes.memmove(pointer, self.objects[keys[address]], size)
        return [True] * len(addresses)


def _request(rows):
    return [
        PoolTransfer(
            name=PoolName.KV,
            host_indices=torch.tensor(rows, dtype=torch.int64, device="cpu"),
            keys=[f"page-{row}" for row in rows],
        )
    ]


def _make_transfer(
    *,
    pages=1,
    capacity=8 * ALIGNMENT,
    batch_pages=128,
    staging_bytes=3 * ALIGNMENT,
    row_bytes=17,
    max_io_bytes=ALIGNMENT,
):
    buffer = torch.arange(pages * row_bytes, dtype=torch.uint8, device="cpu").reshape(
        pages, row_bytes
    )
    entry = DevicePoolEntry(
        name=PoolName.KV,
        indices_from_pool=PoolName.KV,
        device_pool=None,
        components=[[buffer]],
        layer_mapping={0: 0},
        page_size=1,
        rows_are_pages=True,
    )
    layout = PayloadLayout(
        pool_group=DevicePoolGroup([entry], num_layers=1, page_size=1),
        model_namespace="cpu-payload-io",
        tp_rank=0,
        tp_size=1,
        max_io_bytes=max_io_bytes,
    )
    manager = _CPUManager(capacity)
    transfer = GPUTransfer(
        layout=layout,
        manager=manager,
        device=torch.device("cpu"),
        staging_bytes=staging_bytes,
        batch_pages=batch_pages,
    )
    return transfer, manager, buffer, _request(list(range(pages)))


@contextmanager
def _observe_cleanup(transfer):
    events = []
    owners = []
    allocate = torch.empty
    release = transfer.budget.release

    def track_owner(*args, **kwargs):
        owner = allocate(*args, **kwargs)
        owners.append(weakref.ref(owner))
        return owner

    def sync():
        if not owners or owners[-1]() is None:
            raise AssertionError("Staging owner was released before synchronization")
        events.append(("sync", transfer.budget.current_bytes))

    def release_after_sync(size):
        events.append(("release", transfer.budget.current_bytes))
        release(size)

    with (
        patch.object(torch, "empty", side_effect=track_owner),
        patch.object(transfer, "_sync", side_effect=sync),
        patch.object(transfer.budget, "release", side_effect=release_after_sync),
    ):
        yield events


def _two_layer_transfer(*, pages, staging_bytes, batch_pages=128, capacity=64 * ALIGNMENT):
    buffers = [
        torch.arange(pages * ALIGNMENT, dtype=torch.uint8).reshape(pages, ALIGNMENT) + layer
        for layer in range(2)
    ]
    entry = DevicePoolEntry(
        name=PoolName.KV,
        indices_from_pool=PoolName.KV,
        device_pool=None,
        components=[buffers],
        layer_mapping={0: 0, 1: 1},
        page_size=1,
        rows_are_pages=True,
    )
    layout = PayloadLayout(
        pool_group=DevicePoolGroup([entry], num_layers=2, page_size=1),
        model_namespace="cpu-layer-major",
        tp_rank=0,
        tp_size=1,
        max_io_bytes=ALIGNMENT,
    )
    manager = _CPUManager(capacity)
    transfer = GPUTransfer(
        layout=layout,
        manager=manager,
        device=torch.device("cpu"),
        staging_bytes=staging_bytes,
        batch_pages=batch_pages,
    )
    return transfer, manager, buffers, _request(list(range(pages)))


def _split_read_worker(rank, world, init_file, results, page_size):
    """One TP rank of a split restore: read its own layers, then exchange."""
    torch.distributed.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=world
    )
    try:
        # page_size > 1: a page spans page_size token rows, as in the V4 pools.
        layers, pages, row_bytes = 5, 3, 3 * ALIGNMENT // page_size
        source = [
            torch.randint(0, 256, (pages * page_size, row_bytes), dtype=torch.uint8,
                          generator=torch.Generator().manual_seed(layer))
            for layer in range(layers)
        ]
        buffers = [tensor.clone() for tensor in source]
        entry = DevicePoolEntry(
            name=PoolName.KV, indices_from_pool=PoolName.KV, device_pool=None,
            components=[buffers], layer_mapping={layer: layer for layer in range(layers)},
            page_size=page_size, rows_are_pages=page_size == 1,
        )
        layout = PayloadLayout(
            pool_group=DevicePoolGroup([entry], num_layers=layers, page_size=page_size),
            model_namespace="cpu-split-read", tp_rank=rank, tp_size=4,
            max_io_bytes=ALIGNMENT, rank_replicated=True,
        )
        transfer = GPUTransfer(
            layout=layout, manager=_CPUManager(64 * pages * row_bytes),
            device=torch.device("cpu"), staging_bytes=8 * ALIGNMENT,
        )
        request = [
            PoolTransfer(
                name=PoolName.KV,
                host_indices=torch.arange(pages * page_size, dtype=torch.int64),
                keys=[f"page-{page}" for page in range(pages)],
            )
        ]
        transfer.write(request)
        for buffer in buffers:
            buffer.zero_()
        owners = layout.layer_owners(request, parts=world)
        transfer.read(
            request,
            layers=frozenset(l for l, owner in owners.items() if owner == rank),
        )
        # A chunk smaller than one layer's pages forces several broadcasts.
        transfer.share_layers(
            request, owners=owners, rank=rank, group=None,
            group_ranks=list(range(world)), chunk_bytes=ALIGNMENT,
        )
        results[rank] = all(torch.equal(a, b) for a, b in zip(buffers, source))
    finally:
        torch.distributed.destroy_process_group()


def _two_pool_transfer(*, pages, swa_pages, staging_bytes, batch_pages, capacity):
    kv = [torch.full((pages, ALIGNMENT), layer, dtype=torch.uint8) for layer in range(2)]
    swa = [torch.full((pages, ALIGNMENT), 9, dtype=torch.uint8)]
    entries = [
        DevicePoolEntry(
            name=PoolName.KV,
            indices_from_pool=PoolName.KV,
            device_pool=None,
            components=[kv],
            layer_mapping={0: 0, 1: 1},
            page_size=1,
            rows_are_pages=True,
        ),
        DevicePoolEntry(
            name=PoolName.SWA,
            indices_from_pool=PoolName.SWA,
            device_pool=None,
            components=[swa],
            layer_mapping={1: 0},
            page_size=1,
            rows_are_pages=True,
        ),
    ]
    layout = PayloadLayout(
        pool_group=DevicePoolGroup(entries, num_layers=2, page_size=1),
        model_namespace="cpu-two-pool",
        tp_rank=0,
        tp_size=1,
        max_io_bytes=ALIGNMENT,
    )
    manager = _CPUManager(capacity)
    transfer = GPUTransfer(
        layout=layout,
        manager=manager,
        device=torch.device("cpu"),
        staging_bytes=staging_bytes,
        batch_pages=batch_pages,
    )
    tail = list(range(pages - swa_pages, pages))
    request = _request(list(range(pages))) + [
        PoolTransfer(
            name=PoolName.SWA,
            host_indices=torch.tensor(tail, dtype=torch.int64),
            keys=[f"page-{row}" for row in tail],
        )
    ]
    return transfer, manager, request


def _make_linker(transfer):
    linker = FlatMemoryDirectLinker.__new__(FlatMemoryDirectLinker)
    linker.transfer = transfer
    linker.layout = transfer.layout
    linker.device = torch.device("cpu")
    linker.tp_rank = 0
    linker._lock = threading.RLock()
    linker._backup_samples = []
    linker._last_capacity_warning = float("-inf")
    linker._unsafe_error = None
    linker._offloads = deque()
    return linker


class TestFlatPayloadIO(CustomTestCase):
    def test_whole_snapshot_survives_source_reuse_during_first_native_batch(self):
        """All source bytes must be independent before any source-safe receipt."""
        transfer, manager, buffer, request = _make_transfer(
            pages=3, batch_pages=1, staging_bytes=8 * ALIGNMENT
        )
        expected = buffer.clone()
        consumed = threading.Event()
        pointers = []
        native_put = manager.put_gpu_file_detailed.side_effect

        def blocked_put(keys, addresses, sizes):
            self.assertTrue(consumed.is_set(), "Native write still owns source pages")
            self.assertEqual(transfer.budget.current_bytes, 4 * ALIGNMENT - 1)
            pointers.extend(addresses)
            buffer.fill_(231)
            return native_put(keys, addresses, sizes)

        manager.put_gpu_file_detailed.side_effect = blocked_put
        with patch.object(torch, "empty", wraps=torch.empty) as allocate:
            transfer.write(request, on_source_consumed=consumed.set)
        self.assertEqual(allocate.call_count, 1, "Native batches must share one owner")
        self.assertEqual(
            pointers, list(range(pointers[0], pointers[0] + 3 * ALIGNMENT, ALIGNMENT))
        )
        self.assertEqual(manager.check_gpu_write.call_count, 3)
        self.assertTrue(
            all(
                len(call.args[0]) == 1
                for call in manager.check_gpu_write.call_args_list
            )
        )
        buffer.zero_()
        transfer.read(request)
        torch.testing.assert_close(buffer, expected)
        self.assertEqual(transfer.budget.current_bytes, 0)

    def test_streaming_receipt_waits_for_last_pack_not_first_native_batch(self):
        transfer, manager, buffer, request = _make_transfer(
            pages=4, batch_pages=1, staging_bytes=6 * ALIGNMENT
        )
        expected = buffer.clone()
        consumed = threading.Event()
        native_put = manager.put_gpu_file_detailed.side_effect
        calls = 0

        def observed_put(keys, pointers, sizes):
            nonlocal calls
            calls += 1
            self.assertEqual(consumed.is_set(), calls == 4)
            self.assertLessEqual(transfer.budget.current_bytes, 3 * ALIGNMENT)
            if calls == 4:
                buffer.fill_(231)
            return native_put(keys, pointers, sizes)

        manager.put_gpu_file_detailed.side_effect = observed_put
        transfer.write(request, on_source_consumed=consumed.set)
        buffer.zero_()
        transfer.read(request)
        torch.testing.assert_close(buffer, expected)
        self.assertEqual(calls, 4)

    def test_staging_reservation_is_nonblocking_and_includes_alignment(self):
        budget = StagingBudget(4 * ALIGNMENT)
        self.assertTrue(budget.try_acquire(2 * ALIGNMENT - 1))
        self.assertFalse(budget.try_acquire(2 * ALIGNMENT + 2))
        self.assertEqual(budget.current_bytes, 2 * ALIGNMENT - 1)
        budget.release(2 * ALIGNMENT - 1)
        self.assertTrue(budget.try_acquire(4 * ALIGNMENT))
        budget.release(4 * ALIGNMENT)

    def test_snapshot_unavailable_budget_falls_back_without_waiting(self):
        transfer, manager, _, request = _make_transfer(
            pages=3, batch_pages=1, staging_bytes=8 * ALIGNMENT
        )
        held = 5 * ALIGNMENT
        transfer.budget.acquire(held)
        consumed = Mock()
        try:
            with patch.object(
                transfer.budget, "try_acquire", wraps=transfer.budget.try_acquire
            ) as reserve:
                transfer.write(request, on_source_consumed=consumed)
            reserve.assert_called_once_with(4 * ALIGNMENT - 1)
            consumed.assert_called_once_with()
            self.assertEqual(transfer.budget.current_bytes, held)
            self.assertEqual(transfer.budget.wait_count, 0)
            self.assertEqual(transfer.snapshot_writes, 0)
            self.assertEqual(transfer.streaming_writes, 1)
            self.assertEqual(transfer.snapshot_budget_fallbacks, 1)
            self.assertEqual(manager.put_gpu_file_detailed.call_count, 3)
        finally:
            transfer.budget.release(held)

    def test_plan_segments_enumerate_exactly_the_python_fragments(self):
        """A native plan must name, place and order every fragment as fragments()
        does: keys are the on-disk format, and order drives layer progress."""

        def expand(segments):
            return [
                (
                    segments.prefixes[s] + segments.page_keys[pool][page],
                    segments.bases[s] + row * segments.row_bytes[s],
                    segments.lengths[s],
                    segments.padded[s],
                    segments.layers[s],
                )
                for s, pool in enumerate(segments.pools)
                for page, row in enumerate(segments.rows[pool])
            ]

        def python(fragments):
            return [
                (f.key, f.address(), f.nbytes(), f.padded_length, f.layer)
                for f in fragments
            ]

        # fp16 pages of 3 * ALIGNMENT bytes split into two fragments by
        # max_io_bytes, so offsets, element sizes and a subset pool all count.
        pages = 4
        kv = [torch.zeros(pages, 3 * ALIGNMENT // 2, dtype=torch.float16) for _ in range(2)]
        swa = [torch.zeros(pages, 3 * ALIGNMENT // 2, dtype=torch.float16)]
        entries = [
            DevicePoolEntry(name=name, indices_from_pool=name, device_pool=None,
                            components=[buffers], layer_mapping=mapping, page_size=1,
                            rows_are_pages=True)
            for name, buffers, mapping in (
                (PoolName.KV, kv, {0: 0, 1: 1}), (PoolName.SWA, swa, {1: 0}),
            )
        ]
        layout = PayloadLayout(
            pool_group=DevicePoolGroup(entries, num_layers=2, page_size=1),
            model_namespace="cpu-plan", tp_rank=0, tp_size=1,
            max_io_bytes=2 * ALIGNMENT,
        )
        request = _request(list(range(pages))) + [
            PoolTransfer(name=PoolName.SWA, host_indices=torch.tensor([3, 1]),
                         keys=["page-3", "page-1"])
        ]
        self.assertEqual(
            expand(layout.plan_segments(request)), python(layout.fragments(request))
        )
        plan_groups = [
            expand(group)
            for group in layout.write_plan_groups(
                request, max_bytes=20 * ALIGNMENT, max_pages=128
            )
        ]
        fragment_groups = [
            python(group)
            for group in layout.write_groups(
                request, max_bytes=20 * ALIGNMENT, max_fragments=1 << 20
            )
        ]
        self.assertGreater(len(plan_groups), 1)
        self.assertEqual(plan_groups, fragment_groups)

    def test_layer_major_order_and_progress_release_complete_layers_only(self):
        """FC-CIO: the forward may start layer l only after all of l has landed."""
        pages = 3
        transfer, _, buffers, request = _two_layer_transfer(
            pages=pages, staging_bytes=4 * ALIGNMENT, batch_pages=2
        )
        self.assertEqual(
            [fragment.layer for fragment in transfer.layout.fragments(request)],
            [0] * pages + [1] * pages,
        )
        transfer.write(request)
        expected = [buffer.clone() for buffer in buffers]
        for buffer in buffers:
            buffer.zero_()
        progress = []

        def observe(done, total, layer):
            # Every layer reported complete must already be fully in place.
            for complete in range(layer + 1):
                torch.testing.assert_close(buffers[complete], expected[complete])
            progress.append((done, total, layer))

        transfer.read(request, on_progress=observe)
        layers = [layer for *_, layer in progress]
        # Monotonic, layer 0 opens before the read ends, and the last report
        # covers the whole payload.
        self.assertEqual(layers, sorted(layers))
        self.assertIn(0, layers[:-1])
        self.assertEqual(layers[-1], 1)
        self.assertEqual(progress[-1][0], progress[-1][1])

    def test_each_write_extent_holds_whole_pages_in_order(self):
        """One native write is one extent. A batch holding layer slices of many
        pages lets one failed write or one reclaimed extent void every page."""
        for staging, snapshot in ((10 * ALIGNMENT, False), (64 * ALIGNMENT, True)):
            with self.subTest(snapshot=snapshot):
                # Four fragments per batch: two pages, so several extents either way.
                transfer, manager, _, request = _two_layer_transfer(
                    pages=5, staging_bytes=staging, batch_pages=4
                )
                transfer.write(request)
                self.assertEqual(transfer.snapshot_writes, int(snapshot))
                layout = transfer.layout
                written_pages = []
                for call in manager.put_gpu_file_detailed.call_args_list:
                    pages = [layout.page_key_of(key) for key in call.args[0]]
                    for page in set(pages):
                        self.assertEqual(pages.count(page), 2, "page split across extents")
                    written_pages.extend(dict.fromkeys(pages))
                self.assertGreater(manager.put_gpu_file_detailed.call_count, 1)
                self.assertEqual(written_pages, [f"page-{row}" for row in range(5)])

    def test_each_write_extent_holds_every_pool_share_of_its_pages(self):
        """A restore needs each pool's fragments of a page; one pool's share in
        another extent voids the page when that extent is lost."""
        transfer, manager, request = _two_pool_transfer(
            pages=5, swa_pages=2, staging_bytes=16 * ALIGNMENT, batch_pages=6,
            capacity=64 * ALIGNMENT,
        )
        transfer.write(request)
        layout = transfer.layout
        per_page = {f"page-{row}": 2 + (row >= 3) for row in range(5)}
        written = []
        for call in manager.put_gpu_file_detailed.call_args_list:
            pages = [layout.page_key_of(key) for key in call.args[0]]
            for page in set(pages):
                self.assertEqual(pages.count(page), per_page[page], page)
            written.extend(dict.fromkeys(pages))
        self.assertGreater(manager.put_gpu_file_detailed.call_count, 1)
        self.assertEqual(written, [f"page-{row}" for row in range(5)])

    def test_capacity_failure_keeps_leading_pages_whole_in_every_pool(self):
        transfer, _, request = _two_pool_transfer(
            pages=4, swa_pages=4, staging_bytes=16 * ALIGNMENT, batch_pages=6,
            capacity=6 * ALIGNMENT,
        )
        with self.assertRaises(FlatCapacityError):
            transfer.write(request)
        boundaries = transfer.lookup(keys=request[0].keys, transfers=request)
        # Three fragments per page across both pools: two pages fit in six blocks.
        self.assertEqual(max(boundaries, default=0), 2)

    def test_capacity_failure_mid_write_keeps_the_leading_whole_pages(self):
        transfer, manager, _, request = _two_layer_transfer(
            pages=5, staging_bytes=10 * ALIGNMENT, capacity=5 * ALIGNMENT
        )
        with self.assertRaises(FlatCapacityError):
            transfer.write(request)
        boundaries = transfer.lookup(keys=request[0].keys, transfers=request)
        # Two whole pages (4 fragments) fit before the store ran out.
        self.assertEqual(max(boundaries, default=0), 2)

    def test_page_key_of_inverts_every_fragment_key(self):
        """Reclaim reports arrive as fragment keys; a parse that drifts from
        _key() silently stops re-backing up reclaimed pages."""
        transfer, _, _, request = _make_transfer(row_bytes=ALIGNMENT + 1)
        layout = transfer.layout
        page = "request-v1-abc:page:with:colons"
        keys = layout.keys_for_page(name=request[0].name, page_key=page)
        self.assertGreater(len(keys), 1)
        self.assertEqual({layout.page_key_of(key) for key in keys}, {page})
        self.assertIsNone(layout.page_key_of("flat-v1:other:" + keys[0]))

    def test_media_hint_reaches_native_write_on_both_staging_paths(self):
        """FC-GVA: a scope hint dropped on either write path silently lands on DRAM."""
        for budget, row_bytes, max_io, snapshot in (
            (6 * ALIGNMENT - 3, ALIGNMENT + 1, 2 * ALIGNMENT, False),
            (8 * ALIGNMENT, 17, 4 * ALIGNMENT, True),
        ):
            with self.subTest(snapshot=snapshot):
                transfer, manager, _, request = _make_transfer(
                    staging_bytes=budget, row_bytes=row_bytes, max_io_bytes=max_io
                )
                transfer.write(request, media_hint=MEDIA_HINT_SSD)
                self.assertEqual(transfer.snapshot_writes, int(snapshot))
                self.assertTrue(manager.media_hints)
                self.assertEqual(set(manager.media_hints), {MEDIA_HINT_SSD})

    def test_owner_quotas_use_actual_fragments_and_exact_alignment_slack(self):
        for budget, row_bytes, max_io, enabled in (
            (6 * ALIGNMENT - 3, ALIGNMENT + 1, 2 * ALIGNMENT, False),
            (6 * ALIGNMENT - 2, ALIGNMENT + 1, 2 * ALIGNMENT, True),
            (8 * ALIGNMENT, 17, 4 * ALIGNMENT, True),
        ):
            with self.subTest(budget=budget, row_bytes=row_bytes):
                transfer, _, _, request = _make_transfer(
                    staging_bytes=budget, row_bytes=row_bytes, max_io_bytes=max_io
                )
                self.assertEqual(transfer.snapshot_enabled, enabled)
                transfer.write(request)
                transfer.read(request)
                self.assertLessEqual(transfer.budget.peak_bytes, budget)
                self.assertEqual(transfer.snapshot_writes, int(enabled))
                self.assertEqual(transfer.streaming_writes, int(not enabled))
        for budget, snapshot in ((8 * ALIGNMENT - 4, False), (8 * ALIGNMENT - 2, True)):
            with self.subTest(snapshot_budget=budget):
                transfer, _, _, request = _make_transfer(pages=3, staging_bytes=budget)
                transfer.write(request)
                self.assertTrue(transfer.snapshot_enabled)
                self.assertEqual(transfer.snapshot_writes, int(snapshot))
                self.assertLessEqual(transfer.budget.peak_bytes, budget // 2)

    def test_all_streaming_write_and_read_batches_obey_direction_quotas(self):
        transfer, manager, buffer, request = _make_transfer(
            pages=7, staging_bytes=8 * ALIGNMENT + 1
        )
        expected = buffer.clone()
        with patch.object(torch, "empty", wraps=torch.empty) as allocate:
            transfer.write(request)
            write_sizes = [call.args[0] for call in allocate.call_args_list]
            allocate.reset_mock()
            buffer.zero_()
            transfer.read(request)
            read_sizes = [call.args[0] for call in allocate.call_args_list]
        self.assertEqual(manager.put_gpu_file_detailed.call_count, 3)
        self.assertEqual(len(read_sizes), 3)
        self.assertTrue(all(size <= transfer.write_quota_bytes for size in write_sizes))
        self.assertTrue(all(size <= transfer.read_quota_bytes for size in read_sizes))
        torch.testing.assert_close(buffer, expected)

    def test_snapshot_leaves_headroom_for_a_read_while_native_write_is_blocked(self):
        transfer, manager, buffer, _ = _make_transfer(
            pages=4, staging_bytes=8 * ALIGNMENT
        )
        transfer.write(_request([0]))
        expected = buffer[0].clone()
        entered, resume = threading.Event(), threading.Event()
        completed = Future()
        native_put = manager.put_gpu_file_detailed.side_effect

        def blocked_put(*args):
            entered.set()
            if not resume.wait(timeout=3):
                raise AssertionError("Write was not resumed")
            return native_put(*args)

        def write():
            try:
                transfer.write(_request([1, 2, 3]))
                completed.set_result(None)
            except BaseException as error:
                completed.set_exception(error)

        manager.put_gpu_file_detailed.side_effect = blocked_put
        thread = threading.Thread(target=write, daemon=True)
        thread.start()
        try:
            self.assertTrue(entered.wait(timeout=2))
            self.assertEqual(transfer.budget.current_bytes, 4 * ALIGNMENT - 1)
            buffer[0].zero_()
            transfer.read(_request([0]))
            torch.testing.assert_close(buffer[0], expected)
            self.assertEqual(transfer.budget.wait_count, 0)
            self.assertLessEqual(
                transfer.budget.peak_bytes, transfer.budget.total_bytes
            )
            self.assertFalse(completed.done())
        finally:
            resume.set()
            thread.join(timeout=3)
        completed.result(timeout=1)
        self.assertFalse(thread.is_alive())
        self.assertEqual(transfer.budget.current_bytes, 0)

    def test_v4_source_receipt_includes_swa_compressed_indexer_and_state_pools(self):
        sources = (
            (PoolName.SWA, PoolName.SWA),
            (PoolName.DEEPSEEK_V4_C4, PoolName.KV),
            (PoolName.DEEPSEEK_V4_C4_INDEXER, PoolName.KV),
            (PoolName.DEEPSEEK_V4_C128, PoolName.KV),
            (PoolName.DEEPSEEK_V4_C4_STATE, PoolName.SWA),
            (PoolName.DEEPSEEK_V4_C4_INDEXER_STATE, PoolName.SWA),
        )
        for snapshot in (False, True):
            with self.subTest(snapshot=snapshot):
                entries = [
                    DevicePoolEntry(
                        name=name,
                        indices_from_pool=source,
                        device_pool=None,
                        components=[
                            [torch.full((1, 17 + index), index + 1, dtype=torch.uint8)]
                        ],
                        layer_mapping={0: 0},
                        page_size=1,
                        rows_are_pages=True,
                    )
                    for index, (name, source) in enumerate(sources)
                ]
                group = DevicePoolGroup(entries, num_layers=1, page_size=1)
                layout = PayloadLayout(
                    pool_group=group,
                    model_namespace="v4-physical-source-ownership",
                    tp_rank=0,
                    tp_size=1,
                    max_io_bytes=ALIGNMENT,
                )
                manager = _CPUManager(8 * ALIGNMENT)
                transfer = GPUTransfer(
                    layout=layout,
                    manager=manager,
                    device="cpu",
                    batch_pages=1,
                    staging_bytes=(14 if snapshot else 6) * ALIGNMENT,
                )
                requests = group.resolve_transfers(
                    [
                        PoolTransfer(
                            name=name,
                            device_indices=torch.tensor([0]),
                            keys=["page"],
                            hit_policy=policy,
                        )
                        for name, policy in (
                            (PoolName.KV, PoolHitPolicy.ALL_PAGES),
                            (PoolName.SWA, PoolHitPolicy.TRAILING_PAGES),
                        )
                    ]
                )
                expected = [entry.components[0][0].clone() for entry in entries]
                consumed = threading.Event()
                native_put = manager.put_gpu_file_detailed.side_effect
                writes = 0

                def write(keys, pointers, sizes):
                    nonlocal writes
                    writes += 1
                    self.assertEqual(
                        consumed.is_set(), snapshot or writes == len(entries)
                    )
                    if consumed.is_set():
                        for entry in entries:
                            entry.components[0][0].fill_(255)
                    return native_put(keys, pointers, sizes)

                manager.put_gpu_file_detailed.side_effect = write
                transfer.write(requests, on_source_consumed=consumed.set)
                transfer.read(requests)
                for entry, original in zip(entries, expected):
                    torch.testing.assert_close(entry.components[0][0], original)
                self.assertEqual(transfer.snapshot_writes, int(snapshot))
                if snapshot:
                    self.assertEqual(transfer.budget.peak_bytes, 7 * ALIGNMENT - 1)

    def test_snapshot_unsafe_before_pack_holds_source_after_pack_retains_owner(self):
        for fail_pack in (True, False):
            with self.subTest(fail_pack=fail_pack):
                transfer, manager, _, request = _make_transfer(
                    pages=3, staging_bytes=8 * ALIGNMENT
                )
                consumed = Mock()
                failure = FlatUnsafeIOError("completion is unknown")
                target = transfer if fail_pack else manager
                method = "_pack_batch" if fail_pack else "put_gpu_file_detailed"
                with patch.object(target, method, side_effect=failure):
                    with self.assertRaises(FlatUnsafeIOError):
                        transfer.write(request, on_source_consumed=consumed)
                self.assertEqual(consumed.call_count, int(not fail_pack))
                self.assertEqual(len(transfer._retained_staging), 1)
                self.assertEqual(transfer.budget.current_bytes, 4 * ALIGNMENT - 1)
                with self.assertRaises(FlatUnsafeIOError):
                    transfer.budget.try_acquire(1)

    def test_snapshot_keeps_per_batch_capacity_and_partial_write_semantics(self):
        transfer, manager, _, request = _make_transfer(
            pages=3, capacity=ALIGNMENT, staging_bytes=8 * ALIGNMENT, batch_pages=1
        )
        consumed = Mock()
        with self.assertRaises(FlatCapacityError):
            transfer.write(request, on_source_consumed=consumed)
        consumed.assert_called_once_with()
        self.assertEqual(manager.check_gpu_write.call_count, 2)
        self.assertEqual(manager.put_gpu_file_detailed.call_count, 1)
        self.assertEqual(len(manager.objects), 1)
        self.assertEqual(transfer.padded_write_bytes, ALIGNMENT)
        self.assertEqual(transfer.budget.current_bytes, 0)
        transfer.raise_if_unsafe()

    def test_snapshot_duplicate_only_never_reserves_or_allocates(self):
        transfer, manager, _, request = _make_transfer(
            pages=3, capacity=3 * ALIGNMENT, staging_bytes=8 * ALIGNMENT, batch_pages=1
        )
        transfer.write(request)
        consumed = Mock()
        with (
            patch.object(torch, "empty") as allocate,
            patch.object(transfer.budget, "try_acquire") as reserve,
        ):
            transfer.write(request, on_source_consumed=consumed)
        allocate.assert_not_called()
        reserve.assert_not_called()
        consumed.assert_called_once_with()
        self.assertEqual(manager.put_gpu_file_detailed.call_count, 3)

    def test_capacity_preflight_rejects_before_staging_or_packing(self):
        transfer, manager, _, request = _make_transfer(capacity=0)
        with (
            patch.object(torch, "empty") as allocate,
            patch.object(transfer, "_transfer_batch") as pack,
            patch.object(transfer.budget, "acquire") as acquire,
            self.assertRaisesRegex(FlatCapacityError, "configured store has no room"),
        ):
            transfer.write(request)
        allocate.assert_not_called()
        pack.assert_not_called()
        acquire.assert_not_called()
        manager.put_gpu_file_detailed.assert_not_called()
        self.assertEqual(manager.check_gpu_write.call_args.args[1], [ALIGNMENT])
        self.assertEqual(transfer.budget.current_bytes, 0)
        self.assertEqual(transfer.budget.peak_bytes, 0)
        self.assertEqual(transfer.padded_write_bytes, 0)

    def test_duplicate_only_write_skips_staging_when_store_is_full(self):
        transfer, manager, buffer, request = _make_transfer(capacity=ALIGNMENT)
        transfer.write(request)
        stored = dict(manager.objects)
        buffer.fill_(255)
        with (
            patch.object(torch, "empty") as allocate,
            patch.object(transfer, "_transfer_batch") as pack,
            patch.object(transfer.budget, "acquire") as acquire,
        ):
            transfer.write(request)
        allocate.assert_not_called()
        pack.assert_not_called()
        acquire.assert_not_called()
        self.assertEqual(manager.objects, stored)
        self.assertEqual(manager.check_gpu_write.call_count, 2)
        self.assertEqual(manager.put_gpu_file_detailed.call_count, 1)
        self.assertEqual(transfer.budget.current_bytes, 0)

    def test_oversized_rejection_does_not_latch_out_a_smaller_write(self):
        transfer, manager, buffer, request = _make_transfer(pages=2, capacity=ALIGNMENT)
        expected = buffer[0].clone()
        with self.assertRaises(FlatCapacityError):
            transfer.write(request)
        self.assertEqual(manager.objects, {})
        self.assertEqual(transfer.budget.peak_bytes, 0)
        small = _request([0])
        transfer.write(small)
        buffer[0].zero_()
        transfer.read(small)
        torch.testing.assert_close(buffer[0], expected)
        self.assertEqual(len(manager.objects), 1)
        self.assertEqual(transfer.logical_write_bytes, expected.numel())
        self.assertEqual(transfer.budget.current_bytes, 0)

    def test_mixed_duplicates_and_new_keys_still_stage_fresh_payloads(self):
        transfer, manager, buffer, request = _make_transfer(pages=2)
        expected = buffer.clone()
        transfer.write(_request([0]))
        buffer[0].fill_(255)
        transfer.write(request)
        self.assertEqual(manager.put_gpu_file_detailed.call_count, 2)
        self.assertEqual(len(manager.objects), 2)
        buffer.zero_()
        transfer.read(request)
        torch.testing.assert_close(buffer, expected)

    def test_round_trip_uses_aligned_zero_padded_payloads_and_syncs_before_io(self):
        transfer, manager, buffer, request = _make_transfer(pages=2)
        expected = buffer.clone()
        with _observe_cleanup(transfer) as events:
            put = manager.put_gpu_file_detailed.side_effect
            read = manager.read_gpu.side_effect

            def observed_put(keys, pointers, sizes):
                events.append(("write", transfer.budget.current_bytes))
                self.assertTrue(all(pointer % ALIGNMENT == 0 for pointer in pointers))
                self.assertEqual(sizes, [ALIGNMENT, ALIGNMENT])
                return put(keys, pointers, sizes)

            def observed_read(addresses, pointers, sizes):
                events.append(("read", transfer.budget.current_bytes))
                return read(addresses, pointers, sizes)

            manager.put_gpu_file_detailed.side_effect = observed_put
            manager.read_gpu.side_effect = observed_read
            transfer.write(request)
            buffer.zero_()
            transfer.read(request)
        torch.testing.assert_close(buffer, expected)
        for row, stored in zip(expected, manager.objects.values()):
            self.assertEqual(stored[: row.numel()], bytes(row.tolist()))
            self.assertEqual(stored[row.numel() :], bytes(ALIGNMENT - row.numel()))
        self.assertEqual(
            [event for event, _ in events],
            [
                "sync",
                "write",
                "sync",
                "release",
                "sync",
                "read",
                "sync",
                "sync",
                "release",
            ],
        )
        self.assertTrue(all(size == 3 * ALIGNMENT - 1 for _, size in events))
        self.assertEqual(transfer.logical_read_bytes, expected.numel())
        self.assertEqual(transfer.padded_read_bytes, 2 * ALIGNMENT)
        self.assertEqual(transfer.logical_write_bytes, expected.numel())
        self.assertEqual(transfer.padded_write_bytes, 2 * ALIGNMENT)
        self.assertEqual(transfer.budget.current_bytes, 0)

    def test_capacity_race_after_preflight_releases_staging_after_sync(self):
        transfer, manager, _, request = _make_transfer()
        with _observe_cleanup(transfer) as events:

            def reject_write(keys, pointers, sizes):
                events.append(("write", transfer.budget.current_bytes))
                return _result(
                    "capacity", [False], error="another writer won admission"
                )

            manager.put_gpu_file_detailed.side_effect = reject_write
            with self.assertRaisesRegex(
                FlatCapacityError, "another writer won admission"
            ):
                transfer.write(request)
        manager.check_gpu_write.assert_called_once()
        manager.put_gpu_file_detailed.assert_called_once()
        self.assertEqual(
            [event for event, _ in events], ["sync", "write", "sync", "release"]
        )
        self.assertTrue(all(size == 2 * ALIGNMENT - 1 for _, size in events))
        self.assertEqual(transfer.budget.current_bytes, 0)
        self.assertEqual(transfer.padded_write_bytes, 0)
        transfer.raise_if_unsafe()

    def test_io_failures_preserve_diagnostics_without_copying_failed_reads(self):
        cases = (
            ("write_status", RuntimeError, "native pwrite returned EIO"),
            ("write_exception", _NativeIOError, "write completion failed: errno 5"),
            ("read_exception", _NativeIOError, "read completion failed: errno 5"),
            ("read_false", RuntimeError, "did not complete every payload fragment"),
            ("read_short", RuntimeError, "did not complete every payload fragment"),
        )
        for mode, error_type, diagnostic in cases:
            with self.subTest(mode=mode):
                transfer, manager, buffer, request = _make_transfer(pages=2)
                transfer.write(request)
                buffer.fill_(123)
                before = buffer.clone()
                native_error = _NativeIOError(diagnostic)
                reading = mode.startswith("read")
                with _observe_cleanup(transfer) as events:

                    def fail_io(keys_or_addresses, pointers, sizes):
                        events.append(("native", transfer.budget.current_bytes))
                        if reading:
                            for pointer, size in zip(pointers, sizes):
                                ctypes.memset(pointer, 7, size)
                        if mode.endswith("exception"):
                            raise native_error
                        if mode == "write_status":
                            return _result("io_error", [False, False], error=diagnostic)
                        return [True, False] if mode == "read_false" else [True]

                    if reading:
                        manager.read_gpu.side_effect = fail_io
                    else:
                        manager.check_gpu_write.side_effect = (
                            lambda keys, sizes: _result("ok", [False, False])
                        )
                        manager.put_gpu_file_detailed.side_effect = fail_io
                    with self.assertRaisesRegex(error_type, diagnostic) as raised:
                        (transfer.read if reading else transfer.write)(request)
                self.assertNotIsInstance(raised.exception, FlatCapacityError)
                self.assertNotIsInstance(raised.exception, FlatUnsafeIOError)
                if mode.endswith("exception"):
                    self.assertIs(raised.exception, native_error)
                torch.testing.assert_close(buffer, before)
                self.assertEqual(
                    [event for event, _ in events],
                    ["sync", "native", "sync", "release"],
                )
                self.assertTrue(all(size == 3 * ALIGNMENT - 1 for _, size in events))
                self.assertEqual(transfer.budget.current_bytes, 0)
                self.assertEqual(transfer._retained_staging, [])
                self.assertEqual(transfer.logical_read_bytes, 0)
                transfer.raise_if_unsafe()

    def test_successful_earlier_batch_survives_later_capacity_rejection(self):
        transfer, manager, buffer, request = _make_transfer(
            pages=3, capacity=ALIGNMENT, batch_pages=1
        )
        expected = buffer[0].clone()
        with self.assertRaises(FlatCapacityError):
            transfer.write(request)
        self.assertEqual(manager.check_gpu_write.call_count, 2)
        self.assertEqual(manager.put_gpu_file_detailed.call_count, 1)
        self.assertEqual(len(manager.objects), 1)
        self.assertEqual(transfer.logical_write_bytes, expected.numel())
        self.assertEqual(transfer.padded_write_bytes, ALIGNMENT)
        self.assertEqual(transfer.budget.current_bytes, 0)
        buffer[0].zero_()
        transfer.read(_request([0]))
        torch.testing.assert_close(buffer[0], expected)

    def test_malformed_write_results_are_not_capacity_pressure(self):
        cases = (
            (_result("capacity", [], error="bad count"), "wrong number of results"),
            (_result("ok", []), "wrong number of results"),
            (
                _result("unknown_status", [False], error="bad protocol"),
                "unknown_status",
            ),
        )
        for preflight in (True, False):
            for result, diagnostic in cases:
                with self.subTest(preflight=preflight, result=result):
                    transfer, manager, _, request = _make_transfer()
                    method = (
                        manager.check_gpu_write
                        if preflight
                        else manager.put_gpu_file_detailed
                    )
                    method.side_effect = None
                    method.return_value = result
                    with self.assertRaisesRegex(RuntimeError, diagnostic) as raised:
                        transfer.write(request)
                    self.assertNotIsInstance(raised.exception, FlatCapacityError)
                    self.assertEqual(transfer.budget.current_bytes, 0)
                    self.assertEqual(transfer.padded_write_bytes, 0)
                    if preflight:
                        self.assertEqual(transfer.budget.peak_bytes, 0)
                        manager.put_gpu_file_detailed.assert_not_called()

    def test_ok_status_with_incomplete_write_is_an_io_error(self):
        transfer, manager, _, request = _make_transfer()
        manager.put_gpu_file_detailed.side_effect = None
        manager.put_gpu_file_detailed.return_value = _result("ok", [False])
        with self.assertRaisesRegex(RuntimeError, "did not complete every") as raised:
            transfer.write(request)
        self.assertNotIsInstance(raised.exception, FlatCapacityError)
        self.assertEqual(transfer.budget.current_bytes, 0)
        self.assertEqual(transfer.padded_write_bytes, 0)

    def test_cleanup_sync_failure_quarantines_owner_and_blocks_future_io(self):
        transfer, manager, _, request = _make_transfer()
        sync_error = _NativeIOError("stream completion cannot be established")
        owners = []
        original_allocate = torch.empty

        def track_owner(*args, **kwargs):
            owner = original_allocate(*args, **kwargs)
            owners.append(weakref.ref(owner))
            return owner

        with (
            patch.object(torch, "empty", side_effect=track_owner),
            patch.object(transfer, "_sync", side_effect=[None, sync_error]),
            patch.object(transfer.budget, "release") as release,
            self.assertRaisesRegex(FlatUnsafeIOError, str(sync_error)) as raised,
        ):
            transfer.write(request)
        release.assert_not_called()
        self.assertIs(raised.exception.__cause__, sync_error)
        self.assertEqual(len(transfer._retained_staging), 1)
        self.assertIs(transfer._retained_staging[0], owners[0]())
        self.assertEqual(transfer._retained_staging[0].device.type, "cpu")
        self.assertEqual(transfer.budget.current_bytes, 2 * ALIGNMENT - 1)
        self.assertEqual(transfer.padded_write_bytes, 0)
        manager.check_gpu_write.reset_mock()
        manager.put_gpu_file_detailed.reset_mock()
        manager.lookup_addresses.reset_mock()
        with patch.object(torch, "empty") as allocate:
            for operation in (transfer.write, transfer.read):
                with self.assertRaises(FlatUnsafeIOError) as next_error:
                    operation(request)
                self.assertIs(next_error.exception, raised.exception)
        allocate.assert_not_called()
        manager.check_gpu_write.assert_not_called()
        manager.put_gpu_file_detailed.assert_not_called()
        manager.lookup_addresses.assert_not_called()
        with self.assertRaises(FlatUnsafeIOError) as budget_error:
            transfer.budget.acquire(1)
        self.assertIs(budget_error.exception, raised.exception)

    def test_native_unsafe_error_keeps_staging_without_retrying_sync(self):
        transfer, manager, _, request = _make_transfer()
        failure = FlatUnsafeIOError("native DMA has not quiesced")
        manager.put_gpu_file_detailed.side_effect = failure
        with (
            patch.object(transfer, "_sync") as sync,
            patch.object(transfer.budget, "release") as release,
            self.assertRaises(FlatUnsafeIOError) as raised,
        ):
            transfer.write(request)
        self.assertIs(raised.exception, failure)
        sync.assert_called_once()
        release.assert_not_called()
        self.assertEqual(len(transfer._retained_staging), 1)
        self.assertEqual(transfer.budget.current_bytes, 2 * ALIGNMENT - 1)
        with self.assertRaises(FlatUnsafeIOError) as poisoned:
            transfer.budget.acquire(1)
        self.assertIs(poisoned.exception, failure)

    def test_poison_wakes_a_blocked_staging_budget_waiter(self):
        budget = StagingBudget(2 * ALIGNMENT)
        budget.acquire(budget.total_bytes)
        waiting = threading.Event()
        completed = Future()
        error = FlatUnsafeIOError("staging completion failed")
        condition_wait = budget._condition.wait

        def observed_wait(timeout=None):
            waiting.set()
            return condition_wait(timeout)

        def acquire():
            try:
                budget.acquire(1)
            except BaseException as failure:
                completed.set_exception(failure)
            else:
                completed.set_result(None)

        thread = threading.Thread(target=acquire, daemon=True)
        with patch.object(budget._condition, "wait", side_effect=observed_wait):
            thread.start()
            try:
                self.assertTrue(waiting.wait(timeout=2), "waiter did not block")
                budget.poison(error)
                with self.assertRaises(FlatUnsafeIOError) as raised:
                    completed.result(timeout=2)
                self.assertIs(raised.exception, error)
                self.assertEqual(budget.current_bytes, budget.total_bytes)
            finally:
                budget.release(budget.total_bytes)
                thread.join(timeout=2)
        self.assertFalse(thread.is_alive())
        with self.assertRaises(FlatUnsafeIOError) as raised:
            budget.acquire(1)
        self.assertIs(raised.exception, error)

    def test_split_read_owners_are_contiguous_runs_of_layers(self):
        """Each rank must get one contiguous run so its SSD reads stay sequential."""
        transfer, _, request = _two_pool_transfer(
            pages=1, swa_pages=1, staging_bytes=3 * ALIGNMENT, batch_pages=8,
            capacity=16 * ALIGNMENT,
        )
        self.assertEqual(transfer.layout.layer_owners(request, parts=4), {0: 0, 1: 2})
        full = transfer.layout.plan_segments(request)
        part = full.only_layers(frozenset({1}))
        self.assertEqual(set(part.layers), {1})
        self.assertEqual(len(part.layers), full.layers.count(1))
        self.assertEqual((part.page_keys, part.rows), (full.page_keys, full.rows))
        owners = list(range(43))
        runs = [i * 4 // len(owners) for i in range(len(owners))]
        self.assertEqual(runs, sorted(runs))
        self.assertEqual([runs.count(r) for r in range(4)], [11, 11, 11, 10])

    def test_split_read_and_exchange_restore_every_layer_on_every_rank(self):
        """A split restore reads each layer on one rank only; after the exchange
        every rank must hold all layers byte for byte."""
        import tempfile

        import torch.multiprocessing as mp

        world = 2
        for page_size in (1, 2):
            with tempfile.NamedTemporaryFile() as init:
                results = mp.Manager().dict()
                mp.spawn(
                    _split_read_worker,
                    args=(world, init.name, results, page_size),
                    nprocs=world,
                )
            self.assertEqual(dict(results), {0: True, 1: True}, f"page_size={page_size}")

class TestFlatLinkerWriteIO(CustomTestCase):
    def test_write_worker_source_safe_receipt_precedes_durable_completion(self):
        transfer, manager, buffer, _ = _make_transfer(
            pages=3, staging_bytes=8 * ALIGNMENT
        )
        expected = buffer.clone()
        manager.close = Mock()
        linker = FlatMemoryDirectLinker(
            pool_group=transfer.layout.pool_group,
            config={
                "gds_max_io_bytes": ALIGNMENT,
                "gpu_stage_bytes": 8 * ALIGNMENT,
                "gpu_batch_pages": 1,
                "drain_timeout": 0.02,
            },
            model_namespace="source-worker",
            tp_rank=0,
            tp_size=1,
            device="cpu",
            manager=manager,
        )
        entered, resume = threading.Event(), threading.Event()
        native_put = manager.put_gpu_file_detailed.side_effect

        def blocked_put(*args):
            entered.set()
            if not resume.wait(timeout=3):
                raise AssertionError("Write was not resumed")
            return native_put(*args)

        manager.put_gpu_file_detailed.side_effect = blocked_put
        try:
            self.assertTrue(
                linker.offload(
                    [
                        PoolTransfer(
                            name=PoolName.KV,
                            device_indices=torch.tensor([0, 1, 2]),
                            keys=["a", "b", "c"],
                        )
                    ]
                )
            )
            self.assertTrue(entered.wait(timeout=2))
            self.assertEqual(linker.num_source_safe_offloads(), 1)
            self.assertEqual(linker.num_completed_offloads(), 0)
            self.assertTrue(linker.has_unfinished_io())
            self.assertFalse(linker.drain(timeout=0))
            with self.assertRaises(TimeoutError):
                linker.close()
            self.assertFalse(linker._closed)
            self.assertEqual(len(linker._offload_coverage), 1)
            buffer.fill_(231)
        finally:
            resume.set()
            linker.drain_timeout = 2
            linker.close()
        self.assertEqual(len(manager.objects), 3)
        for row, stored in zip(expected, manager.objects.values()):
            self.assertEqual(stored[: row.numel()], bytes(row.tolist()))
        self.assertEqual(linker.transfer.budget.current_bytes, 0)

    def test_unsafe_write_before_and_after_pack_keep_distinct_source_receipts(self):
        for fail_pack in (True, False):
            with self.subTest(fail_pack=fail_pack):
                transfer, manager, _, request = _make_transfer(
                    pages=3, staging_bytes=8 * ALIGNMENT
                )
                linker = _make_linker(transfer)
                source = Future()
                target = transfer if fail_pack else manager
                method = "_pack_batch" if fail_pack else "put_gpu_file_detailed"
                failure = FlatUnsafeIOError("unknown completion")
                with patch.object(target, method, side_effect=failure):
                    result = linker._write(request, None, source)
                self.assertTrue(result.unsafe)
                self.assertFalse(result.success)
                self.assertEqual(source.done(), not fail_pack)
                self.assertIs(linker._unsafe_error, failure)
                self.assertEqual(len(transfer._retained_staging), 1)
                self.assertEqual(transfer.budget.current_bytes, 4 * ALIGNMENT - 1)

    def test_capacity_warning_is_rate_limited_without_error_or_success_samples(self):
        transfer, _, _, request = _make_transfer(capacity=0)
        linker = _make_linker(transfer)
        with (
            patch.object(flat_memory_direct_linker, "logger") as logger,
            patch.object(
                flat_memory_direct_linker.time,
                "monotonic",
                side_effect=[100.0, 104.999, 105.0],
            ),
        ):
            results = [linker._write(request, None) for _ in range(3)]
        self.assertEqual(logger.warning.call_count, 2)
        logger.exception.assert_not_called()
        self.assertEqual(linker._backup_samples, [])
        for result in results:
            self.assertFalse(result.success)
            self.assertTrue(result.capacity_rejected)
            self.assertFalse(result.unsafe)
            self.assertIn("configured store has no room", result.error)
        for result in results[:2]:
            future = Future()
            future.set_result(result)
            linker._offloads.append(
                flat_memory_direct_linker._Offload(future, Future())
            )
        self.assertIs(linker.pop_completed_offload_result(), results[0])
        self.assertIs(linker.pop_completed_offload(), False)

    def test_io_and_unsafe_failures_log_real_exceptions_and_keep_typed_results(self):
        for failure in (
            _NativeIOError("pwrite failed with errno 5"),
            FlatUnsafeIOError("DMA completion is unknown"),
        ):
            with self.subTest(failure=type(failure).__name__):
                transfer, manager, _, request = _make_transfer()
                linker = _make_linker(transfer)
                manager.put_gpu_file_detailed.side_effect = failure
                logged = []
                with patch.object(flat_memory_direct_linker, "logger") as logger:
                    logger.exception.side_effect = lambda *args: logged.append(
                        sys.exc_info()[1]
                    )
                    result = linker._write(request, None)
                self.assertFalse(result.success)
                self.assertFalse(result.capacity_rejected)
                self.assertEqual(result.unsafe, isinstance(failure, FlatUnsafeIOError))
                self.assertEqual(result.error, f"{type(failure).__name__}: {failure}")
                self.assertEqual(linker._backup_samples, [])
                logger.warning.assert_not_called()
                logger.exception.assert_called_once()
                self.assertEqual(logged, [failure])
                future = Future()
                future.set_result(result)
                linker._offloads.append(
                    flat_memory_direct_linker._Offload(future, Future())
                )
                if result.unsafe:
                    self.assertIs(linker._unsafe_error, failure)
                    with self.assertRaisesRegex(FlatUnsafeIOError, str(failure)):
                        linker.pop_completed_offload()
                else:
                    self.assertIsNone(linker._unsafe_error)
                    self.assertIs(linker.pop_completed_offload(), False)

    def test_successful_completion_records_one_sample_and_retires_in_order(self):
        transfer, _, buffer, request = _make_transfer(pages=2)
        linker = _make_linker(transfer)
        with patch.object(
            flat_memory_direct_linker.time, "perf_counter", side_effect=[10.0, 12.0]
        ):
            result = linker._write(request, None)
        self.assertTrue(result.success)
        self.assertEqual(linker._backup_samples, [(2, buffer.numel(), 2.0)])
        first, second = Future(), Future()
        second.set_result(result)
        linker._offloads.extend(
            flat_memory_direct_linker._Offload(future, Future())
            for future in (first, second)
        )
        self.assertEqual(linker.num_completed_offloads(), 0)
        with self.assertRaisesRegex(RuntimeError, "No Flat offload has completed"):
            linker.pop_completed_offload_result()
        first.set_result(result)
        self.assertEqual(linker.num_completed_offloads(), 2)
        self.assertIs(linker.pop_completed_offload_result(), result)
        self.assertIs(linker.pop_completed_offload(), True)
        self.assertEqual(linker.num_completed_offloads(), 0)


if __name__ == "__main__":
    unittest.main()


class TestLayerLoadCounter(CustomTestCase):
    def test_layer_pipelined_read_reports_progress_per_layer_group(self):
        """One 64 MiB batch held a whole 30-40 MB restore, so progress came only
        at its end and a streamed forward waited at layer 0 for the full read."""
        segments = Mock(layers=list(range(43)))
        transfer = Mock(read_batch_bytes=64 << 20, layer_batch_min_bytes=2 << 20)
        split = GPUTransfer._read_plan_batch_bytes
        # 36 MiB over 43 layers is ~0.84 MiB a layer; the 2 MiB floor holds.
        self.assertEqual(split(transfer, segments, 36 << 20), 2 << 20)
        big = 1400 << 20
        self.assertLess(split(transfer, segments, big), big // 40)
        self.assertGreaterEqual(split(transfer, segments, big), big // 43)
        transfer.layer_batch_min_bytes = 0
        self.assertEqual(split(transfer, segments, 36 << 20), 64 << 20)

    def test_batch_index_waits_for_every_member_and_lets_a_failure_finish(self):
        """A combined layer must not open until all restores reached it; a failed
        read only unblocks the forward, whose owner FlatMemoryCache retracts."""
        counter = LayerLoadCounter(num_layers=3)
        first, second = counter.update_producer(), counter.update_producer()
        batch = counter.combine([first, second])
        counter.set_consumer(batch)
        counter.complete_through(first, 1)
        layers = counter.futures[batch]
        self.assertFalse(layers[0].done())
        counter.complete_through(second, 0)
        self.assertTrue(layers[0].done())
        self.assertFalse(layers[1].done())
        counter.wait_until(0)
        counter.complete(second, "injected read failure")
        counter.wait_until(1)
        self.assertIsNotNone(layers[1].exception())
        counter.complete(first, None)
        self.assertTrue(counter.done(batch))
        counter.forget(batch)
        counter.set_consumer(batch)
        counter.wait_until(2)  # a forgotten, finished index never blocks

    def test_gpu_wait_never_blocks_and_every_layer_flag_rises(self):
        """The forward must not block the launching thread on a streamed layer, and
        each layer flag, a failed one included, must rise or the stream hangs."""

        class _Signals:
            slots = 2

            def __init__(self):
                self.waits, self.raised = [], set()

            def slot_address(self, slot):
                return 1000 * slot

            def can_wait(self):
                return True

            def wait(self, *, slot, layer, value):
                self.waits.append((slot, layer, value))

            def signal(self, *, slot, layer, value):
                self.raised.add((slot, layer, value))

            def timed_out(self, *, slot, value):
                return (slot, value) in self.expired

        signals = _Signals()
        signals.expired = set()
        counter = LayerLoadCounter(num_layers=2, signals=signals)
        first, second = counter.update_producer(), counter.update_producer()
        address, value, layers = counter.attach_signal(first)
        self.assertEqual(layers, 2)
        batch = counter.combine([first])
        counter.set_consumer(batch)
        counter.wait_until(0)  # returns at once: enqueued, not awaited
        self.assertEqual(counter.blocked_waits, 0)
        self.assertEqual(signals.waits, [(address // 1000, 0, value)])
        counter.complete(first, "injected read failure")
        self.assertEqual(signals.raised, {(address // 1000, 0, value), (address // 1000, 1, value)})
        self.assertFalse(counter.timed_out(first))
        signals.expired.add((address // 1000, value))  # the spin kernel gave up
        self.assertTrue(counter.timed_out(first))
        # A member without flags keeps the CPU wait; a busy slot is never reused.
        self.assertIsNotNone(counter.attach_signal(counter.update_producer()))  # free slot
        self.assertIsNone(counter.attach_signal(counter.update_producer()))  # first's slot
        counter.set_consumer(counter.combine([second]))
        threading.Timer(0.01, lambda: counter.complete(second, None)).start()
        counter.wait_until(1)
        self.assertEqual(counter.blocked_waits, 1)
