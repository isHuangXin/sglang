"""Rank-local Flat storage linked directly to unified cache device pools."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from concurrent.futures import (
    FIRST_COMPLETED,
    Future,
    InvalidStateError,
    ThreadPoolExecutor,
    wait,
)
from dataclasses import replace
from typing import Any

import msgspec
import torch

from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import DevicePoolGroup
from sglang.srt.mem_cache.storage.flat_memory.io_result import (
    FlatCapacityError,
    FlatUnsafeIOError,
    FlatWriteResult,
)
from sglang.srt.mem_cache.storage.flat_memory.layer_signal import (
    LayerSignals,
    create_layer_signals,
)
from sglang.srt.mem_cache.storage.flat_memory.master_bootstrap import (
    AUTO,
    DEFAULT_MASTER_PORT,
    resolve_master_addr,
    stop_daemon,
)
from sglang.srt.mem_cache.storage.flat_memory.payload import (
    MEDIA_HINT_ANY,
    PAGE_FOUND,
    PAGE_ON_DRAM,
    PAGE_ON_OTHER,
    PAGE_ON_SSD,
    GPUTransfer,
    LookupProbeResult,
    PageRecord,
    PayloadLayout,
)
from sglang.srt.mem_cache.storage.flat_memory.shared_segments import (
    FlatSharedSegments,
    index_slots_for,
)
from sglang.srt.mem_cache.storage.flat_memory.ssd_executor import SSDReadExecutor
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import UnifiedCacheLinker

logger = logging.getLogger(__name__)

# Mirrors MAX_NODES in src/flat_memory/include/gva_encoder.h: the GVA packs the
# segment id into bits [59:48], and Encode() throws above that.
_MAX_GVA_NODES = 4096
# A lookup generation no storage_generation reaches: the receipt is never re-probed.
_NEVER_STALE_GENERATION = 1 << 62


class FlatLoadResult(msgspec.Struct, frozen=True):
    rid: str
    error: str | None = None
    medium: str = "dram"
    elapsed_seconds: float = 0.0
    dram_pages: int = 0
    ssd_pages: int = 0
    mixed_pages: int = 0
    unsafe: bool = False


# FLAT_MEMORY: Source consumption never retires the durable job or lookup dependency.
class _Offload(msgspec.Struct, eq=False):
    future: Future
    source_consumed: Future
    # FLAT_MEMORY: Non-owner stand-in for the owner's in-flight write; resolved
    # when the pair retires, which the MIN all_reduce gates on the owner.
    pending: Future | None = None


class _LookupQuery(msgspec.Struct, eq=False):
    transfers: list[PoolTransfer]
    keys: list[str]
    future: Future[list[int]]
    deadline: float
    dependencies: frozenset[Future] = frozenset()
    eligible: bool = True


class LayerLoadCounter:
    """Per-layer completion; a KV pool's wait_until(layer_id) blocks the forward.

    Each restore owns one index; combine() makes a batch index whose layer l
    completes once every member's layer l has.
    """

    def __init__(self, num_layers: int, signals: LayerSignals | None = None):
        self.num_layers = num_layers
        self.producer_index = -1
        self.consumer_index = -1
        self.futures: dict[int, list[Future]] = {}
        self._lock = threading.Lock()
        self.blocked_waits = 0
        self.blocked_seconds = 0.0
        self.gpu_waits = 0
        # FLAT_MEMORY: restore index -> (slot, value) of its GPU flags. Values never
        # repeat (they survive reset), so a reused slot cannot satisfy a stale wait.
        self._signals = signals
        self._signal_slots: dict[int, tuple[int, int]] = {}
        self._members: dict[int, list[int]] = {}
        self._slot_owner: dict[int, int] = {}
        self._next_value = 0

    def update_producer(self) -> int:
        with self._lock:
            self.producer_index += 1
            self.futures[self.producer_index] = [
                Future() for _ in range(self.num_layers)
            ]
            return self.producer_index

    def set_consumer(self, index: int) -> None:
        self.consumer_index = index

    def _layers(self, index: int) -> list[Future] | None:
        with self._lock:
            return self.futures.get(index)

    def complete_through(self, index: int, layer: int) -> None:
        for future in (self._layers(index) or [])[: max(0, layer + 1)]:
            _resolve(future)

    def complete(self, index: int, error: str | None) -> None:
        for future in self._layers(index) or ():
            if error is None:
                _resolve(future)
            elif not future.done():
                try:
                    future.set_exception(FlatUnsafeIOError(error))
                except InvalidStateError:
                    pass

    def combine(self, indices: list[int]) -> int:
        combined = self.update_producer()
        targets = self._layers(combined)
        members = [layers for index in indices if (layers := self._layers(index))]
        for layer, target in enumerate(targets):
            parts = [layers[layer] for layers in members]
            if not parts:
                _resolve(target)
                continue
            remaining = [len(parts)]
            lock = threading.Lock()

            def finished(_, parts=parts, target=target, remaining=remaining, lock=lock):
                with lock:
                    remaining[0] -= 1
                    if remaining[0]:
                        return
                error = next(
                    (part.exception() for part in parts if part.exception()), None
                )
                if error is None:
                    _resolve(target)
                elif not target.done():
                    target.set_exception(error)

            for part in parts:
                part.add_done_callback(finished)
        with self._lock:
            self._members[combined] = [index for index in indices if index in self.futures]
        return combined

    @property
    def has_signals(self) -> bool:
        return self._signals is not None

    def attach_signal(self, index: int) -> tuple[int, int, int] | None:
        """Give a restore GPU flags: (layer-0 flag address, value to store, layers).

        read_plan stores the value natively, without the GIL, after each layer is
        in place (and through the last layer on failure).
        """
        if self._signals is None:
            return None
        with self._lock:
            layers = self.futures.get(index)
            self._next_value += 1
            value = self._next_value
            slot = value % self._signals.slots
            owner = self._slot_owner.get(slot)
            if layers is None or (owner is not None and owner in self._signal_slots):
                return None  # slot still in use; this restore keeps the CPU wait
            self._slot_owner[slot] = index
            self._signal_slots[index] = (slot, value)
        for layer, future in enumerate(layers):
            # Backup for completions that never reach read_plan.
            future.add_done_callback(
                lambda _, layer=layer: self._signals.signal(
                    slot=slot, layer=layer, value=value
                )
            )
        return self._signals.slot_address(slot), value, self.num_layers

    def wait_until(self, threshold: int) -> None:
        layers = self._layers(self.consumer_index)
        if layers is None:
            return
        # FLAT_MEMORY: A failed layer only lets the forward finish; only the
        # streaming owner reads these pages, and FlatMemoryCache retracts it before
        # its first token is emitted, so its output is never served.
        layer_id = min(threshold, self.num_layers - 1)
        layer = layers[layer_id]
        if layer.done():
            return
        if self._wait_on_gpu(layer_id):
            return
        # FLAT_MEMORY: The launching thread blocks here, so the whole batch (decodes
        # included) stalls; counted for the control log.
        started = time.perf_counter()
        layer.exception()
        self.blocked_waits += 1
        self.blocked_seconds += time.perf_counter() - started

    def timed_out(self, index: int) -> bool:
        """A forward stopped waiting on this restore before its data arrived."""
        with self._lock:
            signal = self._signal_slots.get(index)
        return signal is not None and self._signals.timed_out(slot=signal[0], value=signal[1])

    def _wait_on_gpu(self, layer_id: int) -> bool:
        # FLAT_MEMORY: The forward stream waits on each pending member's flag; the CPU
        # keeps queueing kernels. False when any pending member has no flags.
        if self._signals is None or not self._signals.can_wait():
            return False
        with self._lock:
            pending = [
                self._signal_slots.get(index)
                for index in self._members.get(self.consumer_index, ())
                if index in self.futures and not self.futures[index][layer_id].done()
            ]
        if None in pending:
            return False
        for slot, value in pending:
            self._signals.wait(slot=slot, layer=layer_id, value=value)
        self.gpu_waits += len(pending)
        return True

    def done(self, index: int) -> bool:
        layers = self._layers(index)
        return layers is None or all(future.done() for future in layers)

    def forget(self, index: int) -> None:
        with self._lock:
            layers = self.futures.get(index)
            if layers is not None and all(future.done() for future in layers):
                self.futures.pop(index)
                self._signal_slots.pop(index, None)
                self._members.pop(index, None)

    def reset(self) -> None:
        with self._lock:
            # Their slots stay owned: a late flag write must never land on a reused slot.
            pending = list(self._signal_slots.values())
            self.futures.clear()
            self._members.clear()
            self.producer_index = self.consumer_index = -1
        # FLAT_MEMORY: Release any forward still queued behind a dropped flag.
        for slot, value in pending:
            for layer in range(self.num_layers):
                self._signals.signal(slot=slot, layer=layer, value=value)


def _resolve(future: Future) -> None:
    if not future.done():
        try:
            future.set_result(None)
        except InvalidStateError:
            pass


class FlatMemoryDirectLinker(UnifiedCacheLinker):
    def __init__(
        self,
        *,
        pool_group: DevicePoolGroup,
        config: dict,
        model_namespace: str,
        tp_rank: int,
        tp_size: int,
        device: torch.device | str,
        node_rank: int = 0,
        nnodes: int = 1,
        pp_size: int = 1,
        manager: Any = None,
        barrier: Any = None,
        shm_token: str = "",
        dist_init_addr: str | None = None,
    ):
        if config.get("gds_mode", "compat") != "compat":
            raise ValueError("Flat direct linker requires gds_mode=compat")
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            # FLAT_MEMORY: A fresh worker thread otherwise resolves plain 'cuda' as device 0.
            self.device = torch.device("cuda", torch.cuda.current_device())
        if self.device.type != "cuda" and manager is None:
            raise ValueError("Flat direct linker requires a CUDA device")
        self.pool_group = pool_group
        self.pools = pool_group.entry_map
        self.page_size = pool_group.page_size
        self.num_layers = pool_group.num_layers
        self.tp_rank, self.tp_size = tp_rank, tp_size
        self.node_rank, self.nnodes = node_rank, nnodes
        # FLAT_MEMORY: The share is node-local -- memfd descriptors travel over
        # an abstract Unix socket and an RDMA-registered heap is one host's
        # memory -- but tp_rank is cluster-global and engine.py hands each node
        # a contiguous slice of it. Mirrors _calculate_rank_ranges() rather than
        # importing it, which would make mem_cache depend on entrypoints.
        self.ranks_per_node = tp_size // max(nnodes // max(pp_size, 1), 1)
        self.node_tp_rank = tp_rank % self.ranks_per_node
        # FLAT_MEMORY: Rank-replicated pools (MLA latent KV) hold byte-identical
        # bytes on all ranks, so the node keeps one copy: the node's first rank
        # owns and writes the DRAM segment and the SSD pool, the others attach
        # and read. Head sharded pools stay fully private per rank.
        self.shared_store = bool(pool_group.rank_replicated) and tp_size > 1
        self.offload_owner = not self.shared_store or self.node_tp_rank == 0
        self._config = dict(config)
        self._closed = False
        self._barrier = barrier
        self._owns_manager = manager is None
        self._segments: FlatSharedSegments | None = None
        self._native_config = None
        self._master_proc = None
        self._master_token = (
            f"{model_namespace[:16]}_tp{tp_size}_n{node_rank}_{shm_token}"
        )
        if manager is None:
            from flat_memory_system.manager import FlatMemoryConfig, FlatMemoryManager

            native_config = FlatMemoryConfig.from_dict(config)
            # FLAT_MEMORY: reclamation is on for serving; 0.90 matches Mooncake's
            # eviction high watermark, and the 0.10 hysteresis is arbitrary.
            native_config.reclaim_high_watermark = float(
                config.get("reclaim_high_watermark", 0.90)
            )
            native_config.reclaim_low_watermark = float(
                config.get("reclaim_low_watermark", 0.80)
            )
            # FLAT_MEMORY: twice the default restore_lease_timeout, which bounds a
            # restore's lookup-to-read span.
            native_config.reclaim_min_idle_seconds = float(
                config.get("reclaim_min_idle_seconds", 60.0)
            )
            # FLAT_MEMORY: half the master's 10 s read lease; the lease is what
            # keeps a confirmed copy's bytes from reuse while it is cached.
            native_config.master_lookup_cache_seconds = float(
                config.get("master_lookup_cache_seconds", 5.0)
            )
            # FLAT_MEMORY: one read through a hole beat two reads up to 200-500 KiB
            # in an O_DIRECT sweep of the B200 RAID. Only the unset default is
            # capped by the run size; an explicit value is validated natively.
            if "gds_merge_gap_bytes" not in config:
                native_config.gds_merge_gap_bytes = min(
                    256 * 1024, native_config.gds_max_io_bytes
                )
            # FLAT_MEMORY: on by default; master_addr="off" disables, a
            # host:port uses an existing master. With nnodes > 1 node 0 hosts
            # one master for the cluster, on master_port of dist_init_addr's host.
            native_config.master_addr, self._master_proc = resolve_master_addr(
                mode=str(config.get("master_addr", AUTO)),
                token=self._master_token,
                is_starter=self.node_tp_rank == 0,
                barrier=barrier,
                node_rank=node_rank,
                nnodes=nnodes,
                dist_init_addr=dist_init_addr,
                master_port=int(config.get("master_port", DEFAULT_MASTER_PORT)),
            )
            if native_config.master_addr and not self.shared_store:
                # Private stores are distinct segments to the master, so each
                # rank needs its own id; all would claim 0 otherwise and conflict.
                native_config.segment_id = self._segment_identity()
            native_config.gds_mode = "compat"
            native_config.gpu_id = (
                self.device.index
                if self.device.index is not None
                else torch.cuda.current_device()
            )
            if self.shared_store:
                # One node, one store: all ranks address the same gpu_file_pool.bin
                # and the same DRAM segment, so the node's budget is usable in
                # full instead of being split eight ways.
                native_config.dram_shared = True
                native_config.store_owner = self.offload_owner
                # FLAT_MEMORY: pin after the handover, so the owner and peers pin at once.
                native_config.defer_dram_gpu_registration = True
                # Under memfd every rank maps the same pages, so they all share
                # the owner's segment identity (0) and a GVA means the same
                # thing everywhere. Under rdma a peer must distinguish the
                # owner's segment from its own, so the GVA's 12-bit node field
                # names one process.
                if native_config.dram_share_mode == "rdma":
                    native_config.segment_id = self._segment_identity()
                # peers counts this node's attachers only: distribute() accepts
                # exactly that many and the socket cannot reach another host, so
                # a cluster-wide count would block the owner forever. The token
                # carries node_rank because with pp_size > 1 two nodes run the
                # same tp_rank slice, and on one host that would collide.
                self._segments = FlatSharedSegments(
                    token=(
                        f"flat_mem_{model_namespace[:16]}_tp{tp_size}"
                        f"_n{node_rank}_{shm_token}"
                    ),
                    peers=self.ranks_per_node - 1,
                    dram_bytes=int(native_config.dram_capacity_gb * 1024**3),
                    owner=native_config.store_owner,
                    share_dram=native_config.dram_share_mode == "memfd",
                    hugepages=str(config.get("dram_hugepages", "auto")),
                    # FLAT_MEMORY: size the node-shared key index from the store
                    # capacity; extra-config shared_index_slots overrides it.
                    index_slots=int(
                        config.get("shared_index_slots")
                        or index_slots_for(
                            int(
                                (
                                    native_config.dram_capacity_gb
                                    + native_config.ssd_capacity_gb
                                )
                                * 1024**3
                            )
                        )
                    ),
                )
                native_config.dram_fd = self._segments.dram_fd
                native_config.index_fd = self._segments.index_fd
            else:
                # FLAT_MEMORY: Head-sharded pools keep a private store per rank.
                native_config.ssd_path = os.path.join(
                    native_config.ssd_path, f"tp_rank_{tp_rank}"
                )
            self._native_config = native_config
            self._manager_factory = lambda: FlatMemoryManager(native_config)
            manager = self._create_manager()
        else:
            self._manager_factory = None
        self.manager = manager
        self.layout = PayloadLayout(
            pool_group=pool_group,
            model_namespace=model_namespace,
            tp_rank=tp_rank,
            tp_size=tp_size,
            max_io_bytes=int(config.get("gds_max_io_bytes", 16 * 1024 * 1024)),
            rank_replicated=self.shared_store,
        )
        self.transfer = GPUTransfer(
            layout=self.layout,
            manager=self.manager,
            device=self.device,
            staging_bytes=int(config.get("gpu_stage_bytes", 128 * 1024 * 1024)),
            batch_pages=int(config.get("gpu_batch_pages", 128)),
            native_page_copies=bool(config.get("native_page_copies", True)),
            # FLAT_MEMORY: 2 MiB keeps each NVMe request large; arbitrary.
            layer_batch_min_bytes=(
                int(config.get("layer_wise_min_batch_bytes", 2 * 1024 * 1024))
                if config.get("layer_wise_restore", False)
                else 0
            ),
        )
        # FLAT_MEMORY: Split SSD restores of a node-shared store: each rank reads a
        # contiguous run of layers and share_read broadcasts it to the others, so
        # the node reads each page from SSD once instead of once per rank. A
        # streamed restore needs every layer locally, so SSD layer-wise turns it off.
        self.split_ssd_reads = (
            bool(config.get("restore_split_ssd_reads", False))
            and self.shared_store
            and not config.get(
                "layer_wise_restore_ssd", config.get("layer_wise_restore", False)
            )
        )
        if self.split_ssd_reads and nnodes > 1:
            raise ValueError("Flat restore_split_ssd_reads supports one node only")
        self.split_chunk_bytes = int(config.get("restore_split_chunk_bytes", 256 << 20))
        self._split_reads: dict[str, tuple[list[PoolTransfer], dict[int, int]]] = {}
        self._split_group = None
        self.split_received_bytes = 0
        self.backup_wait_seconds = float(config.get("backup_wait_seconds", 10.0))
        self.drain_timeout = float(config.get("drain_timeout", 30.0))
        if self.backup_wait_seconds < 0 or self.drain_timeout <= 0:
            raise ValueError(
                "Flat backup wait must be nonnegative and drain timeout positive"
            )
        self.layer_done_counter = LayerLoadCounter(
            self.num_layers,
            signals=(
                create_layer_signals(
                    device=self.device,
                    num_layers=self.num_layers,
                    # Above any healthy layer read under load (p90 ~0.5 s); arbitrary.
                    timeout_ms=float(config.get("layer_wise_gpu_wait_timeout_ms", 2000.0)),
                )
                if config.get("layer_wise_restore", False)
                and config.get("layer_wise_gpu_wait", False)
                else None
            ),
        )
        # FLAT_MEMORY: probes are independent per request and release the GIL in
        # the native lookup and its master RPC; one worker queued them for
        # 0.2-4 s at 6 QPS. 4 is arbitrary; not tuned on a real run.
        self._lookup_executor = ThreadPoolExecutor(
            max_workers=max(1, int(config.get("lookup_workers", 4))),
            thread_name_prefix="flat-query",
        )
        # FLAT_MEMORY: one dispatch thread per lease FlatMemoryCache may grant
        # (same keys, same defaults); media I/O threads are sized separately, so
        # more leases than readers keep the age-per-byte SSD queue non-empty.
        ssd_leases = max(1, int(config.get("restore_max_ssd_leases", 16)))
        dram_leases = max(1, int(config.get("restore_max_dram_leases", 16)))
        ssd_readers = max(1, int(config.get("restore_ssd_io_workers", 4)))
        dram_readers = max(1, int(config.get("restore_dram_io_workers", 4)))
        self._dispatch_executor = ThreadPoolExecutor(
            max_workers=ssd_leases + dram_leases, thread_name_prefix="flat-dispatch"
        )
        self._dram_executor = ThreadPoolExecutor(
            max_workers=dram_readers, thread_name_prefix="flat-dram"
        )
        self._ssd_executor = SSDReadExecutor(workers=ssd_readers)
        self._write_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="flat-write"
        )
        self._pending_loads: dict[str, list[PoolTransfer]] = {}
        self._loads: dict[str, Future] = {}
        self._lookups: dict[str, Future[list[int]]] = {}
        self._queries: dict[str, _LookupQuery] = {}
        self._lookup_generations: dict[str, int] = {}
        self._lookup_ssd_pages: dict[str, tuple[bool, ...]] = {}
        # FLAT_MEMORY: rid -> pool -> page key -> page_states bits from the last probe.
        self._lookup_media: dict[str, dict[PoolName, dict[str, int]]] = {}
        self._physical_query_jobs: dict[str, Future[LookupProbeResult]] = {}
        self._storage_generation = 0
        self._offload_coverage: dict[Future, frozenset[PageRecord]] = {}
        self._load_batches: deque[tuple[int, dict[str, Future]]] = deque()
        # FLAT_MEMORY: per-restore layer counter index and (done, total) bytes.
        self._rid_counters: dict[str, int] = {}
        self._rid_signals: dict[str, tuple[int, int, int] | None] = {}
        self._consumer_indices: list[int] = []
        self._read_progress: dict[str, tuple[int, int]] = {}
        # FLAT_MEMORY: "dram" or "ssd" per dispatched restore; mixed counts as ssd.
        self._read_media: dict[str, str] = {}
        # (bytes, seconds) of recent successful restores per medium; 16 is arbitrary.
        self._read_rates: dict[str, deque[tuple[int, float]]] = {
            "dram": deque(maxlen=16),
            "ssd": deque(maxlen=16),
        }
        self._offloads: deque[_Offload] = deque()
        self._prefetch_samples = []
        self._backup_samples = []
        self._last_capacity_warning = float("-inf")
        self._unsafe_error: FlatUnsafeIOError | None = None
        self._lock = threading.RLock()

    def _segment_identity(self) -> int:
        # The GVA's node field must name one process cluster-wide, since the
        # router keys on [segment_id][media] and a collision would resolve a
        # remote block to the local backend. tp_rank alone is not enough: with
        # pp_size > 1 engine.py's tp_rank_range restarts at 0 on each node, so
        # two nodes' rank-0 processes would share an identity.
        # tp_size is the stride because tp_rank < tp_size holds on every node,
        # which makes node_rank recoverable and the mapping injective. A fixed
        # stride (the 16 this comment used to specify) collides as soon as
        # tp_size exceeds it.
        identity = self.node_rank * self.tp_size + self.tp_rank
        if identity >= _MAX_GVA_NODES:
            raise ValueError(
                f"Flat GVA node field holds {_MAX_GVA_NODES} segments, but "
                f"node_rank={self.node_rank} tp_size={self.tp_size} "
                f"tp_rank={self.tp_rank} needs id {identity}"
            )
        return identity

    def _create_manager(self):
        manager = self._build_manager()
        if self._native_config is not None and self._native_config.defer_dram_gpu_registration:
            manager.register_dram_gpu_access()
        return manager

    def _build_manager(self):
        # The owner must have formatted the shared index, mapped the DRAM segment
        # and preallocated the pool file before any peer attaches to them, and
        # must not tear them down while a peer is still mapped. Barriering here
        # is what orders that; the native side never spins waiting (it would need
        # the GIL released, and a crashed rank would hang the rest).
        # The barrier spans the whole TP group while the handover it orders is
        # node-local. That is a superset, so the ordering still holds -- every
        # node's owner is past its manager before any peer connects.
        if not self.shared_store or self._barrier is None:
            return self._manager_factory()
        rdma_shared = self._native_config.dram_share_mode == "rdma"
        if self.offload_owner:
            manager = self._manager_factory()
            payload = ""
            if rdma_shared:
                # The name and base are only knowable after the owner started
                # its transfer engine and allocated the segment, so they travel
                # with the fds rather than through the config the peers were
                # built from. The segment id travels too: a peer cannot derive
                # it without replicating engine.py's tp_rank_range layout.
                payload = (
                    f"{manager.rdma_local_name()}|{manager.dram_segment_base()}"
                    f"|{self._native_config.segment_id}"
                )
            self._barrier()
            # Accepting after the barrier means every peer is already waiting to
            # connect, so the handover cannot outrun the listener.
            self._segments.distribute(payload)
            return manager
        self._barrier()
        self._segments.attach()
        self._native_config.dram_fd = self._segments.dram_fd
        self._native_config.index_fd = self._segments.index_fd
        if rdma_shared:
            fields = self._segments.payload.split("|")
            if len(fields) != 3 or not all(fields):
                raise RuntimeError(
                    "Flat RDMA-shared DRAM handover needs the owner engine "
                    "name, segment base address and segment id, got "
                    f"{self._segments.payload!r}"
                )
            name, base, owner_id = fields
            self._native_config.owner_segment_id = int(owner_id)
            self._native_config.owner_dram_size = int(
                self._native_config.dram_capacity_gb * 1024**3
            )
            self._native_config.owner_rdma_name = name
            self._native_config.owner_dram_base = int(base)
        return self._manager_factory()

    @property
    def storage(self):
        return self

    @property
    def gpu_direct(self) -> bool:
        return True

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("Flat direct linker is closed")

    @staticmethod
    def _snapshot(transfers: list[PoolTransfer]) -> list[PoolTransfer]:
        # FLAT_MEMORY: Worker metadata must not alias a scheduler's mutable key lists.
        return [
            replace(transfer, keys=list(transfer.keys or [])) for transfer in transfers
        ]

    def lookup(self, rid: str, transfers: list[PoolTransfer]) -> list[int]:
        self._check_open()
        expanded = self.pool_group.resolve_transfers(transfers)
        if not expanded:
            return []
        kv = next(transfer for transfer in transfers if transfer.name == PoolName.KV)
        return self.transfer.lookup(keys=list(kv.keys or []), transfers=expanded)

    @property
    def storage_generation(self) -> int:
        with self._lock:
            return self._storage_generation

    def get_lookup_generation(self, rid: str) -> int:
        with self._lock:
            return self._lookup_generations.get(rid, -1)

    def take_reclaimed_pages(self) -> set[str]:
        # FLAT_MEMORY: Only the owner reclaims; a peer's native call returns nothing.
        if self.manager is None:
            return set()
        return {
            page
            for key in self.manager.take_reclaimed_keys()
            if (page := self.layout.page_key_of(key)) is not None
        }

    def restore_ssd_pages(self, rid: str, *, start: int, end: int) -> int:
        # FLAT_MEMORY: GVAs never migrate, so the probe's media bits stay valid.
        with self._lock:
            return sum(self._lookup_ssd_pages.get(rid, ())[start:end])

    def submit_lookup(
        self, rid: str, transfers: list[PoolTransfer]
    ) -> Future[list[int]]:
        self._check_open()
        with self._lock:
            if rid in self._lookups:
                return self._lookups[rid]
            snapshot = self._snapshot(transfers)
            expanded = self.pool_group.resolve_transfers(snapshot)
            kv = next((item for item in snapshot if item.name == PoolName.KV), None)
            future = Future()
            query = _LookupQuery(
                expanded,
                list(kv.keys or []) if kv is not None else [],
                future,
                time.monotonic() + self.backup_wait_seconds,
            )
            self._lookups[rid] = future
            self._queries[rid] = query
            self._submit_query_probe(rid, query)
            return future

    def refresh_lookup(
        self, rid: str, transfers: list[PoolTransfer]
    ) -> Future[list[int]]:
        self._check_open()
        with self._lock:
            old = self._lookups.get(rid)
            if old is not None and not old.done():
                return old
            self.release_lookup(rid)
            return self.submit_lookup(rid, transfers)

    def _submit_query_probe(self, rid: str, query: _LookupQuery) -> None:
        if rid in self._physical_query_jobs:
            return
        offloads = dict(self._offload_coverage)
        coverage = frozenset(
            record for records in offloads.values() for record in records
        )
        generation = self._storage_generation
        final_probe = time.monotonic() >= query.deadline
        query.eligible = False
        future = self._lookup_executor.submit(self._probe, query, coverage)
        self._physical_query_jobs[rid] = future
        future.add_done_callback(
            lambda done: self._query_finished(
                rid, query, done, offloads, generation, final_probe
            )
        )

    def _probe(
        self, query: _LookupQuery, coverage: frozenset[PageRecord]
    ) -> LookupProbeResult:
        if not query.transfers:
            return LookupProbeResult(())
        return self.transfer.lookup_probe(
            keys=query.keys, transfers=query.transfers, pending_coverage=coverage
        )

    def _query_finished(
        self, rid, query, future, offloads, generation, final_probe
    ) -> None:
        with self._lock:
            self._physical_query_jobs.pop(rid)
            # FLAT_MEMORY: A cancelled request ID may already name a new logical query.
            if self._queries.get(rid) is not query:
                return
            if query.future.done():
                self._queries.pop(rid)
                return
            try:
                result = future.result()
            except BaseException as error:
                self._queries.pop(rid)
                if query.future.set_running_or_notify_cancel():
                    query.future.set_exception(error)
                return
            # FLAT_MEMORY: A write completing during the probe must leave a stale receipt.
            self._lookup_generations[rid] = generation
            self._lookup_ssd_pages[rid] = result.ssd_pages
            if result.page_media:
                self._lookup_media[rid] = {
                    name: dict(zip(query.keys, states))
                    for name, states in result.page_media
                }
            else:
                self._lookup_media.pop(rid, None)
            query.dependencies = frozenset(
                job
                for job, records in offloads.items()
                if not result.missing_records.isdisjoint(records)
            )
            if self.backup_wait_seconds == 0:
                # FLAT_MEMORY: Backups are never awaited, so no later write may extend
                # this receipt. On Qwen, re-probes on the global generation found no
                # hit in 5406 tries and held 54% of requests out of admission.
                self._lookup_generations[rid] = _NEVER_STALE_GENERATION
            if (
                final_probe
                or time.monotonic() >= query.deadline
                or not query.dependencies
            ):
                self._queries.pop(rid)
                # FLAT_MEMORY: Future.cancel() can race without acquiring the linker lock.
                if query.future.set_running_or_notify_cancel():
                    query.future.set_result(list(result.boundaries))
            else:
                query.eligible = any(job.done() for job in query.dependencies)

    def poll_queries(self) -> None:
        self._check_open()
        with self._lock:
            now = time.monotonic()
            for rid, query in list(self._queries.items()):
                if query.future.done():
                    self._queries.pop(rid)
                elif query.eligible or now >= query.deadline:
                    self._submit_query_probe(rid, query)

    def release_lookup(self, rid: str) -> None:
        with self._lock:
            self._queries.pop(rid, None)
            self._lookup_generations.pop(rid, None)
            self._lookup_ssd_pages.pop(rid, None)
            self._lookup_media.pop(rid, None)
            future = self._lookups.pop(rid, None)
            if future is not None:
                future.cancel()

    def load(self, rid: str, transfers: list[PoolTransfer]) -> bool:
        self._check_open()
        expanded = self.pool_group.resolve_transfers(
            self._snapshot(transfers), allow_partial=True, allow_missing_kv=True
        )
        if not expanded:
            return False
        with self._lock:
            if rid in self._pending_loads or rid in self._loads:
                raise RuntimeError(f"Flat load for {rid!r} is already queued")
            self._pending_loads[rid] = expanded
        return True

    def cancel_private_load(self, rid: str) -> bool:
        with self._lock:
            return self._pending_loads.pop(rid, None) is not None

    def cancel_queued_load(self, rid: str) -> bool:
        # FLAT_MEMORY: The generic wrapper has already published slots at this point.
        return False

    def _ready_event(self):
        if self.device.type != "cuda":
            return None
        with torch.cuda.device(self.device):
            event = torch.cuda.Event()
            event.record()
        return event

    def start_preparing_loads(self) -> int:
        self._check_open()
        with self._lock:
            if not self._pending_loads:
                return -1
            pending, self._pending_loads = self._pending_loads, {}
            for rid in pending:
                self._rid_counters[rid] = self.layer_done_counter.update_producer()
                if self.layer_done_counter.has_signals and self.transfer.plan_mode:
                    self._rid_signals[rid] = self.layer_done_counter.attach_signal(
                        self._rid_counters[rid]
                    )
                self._read_progress[rid] = (0, 0)
            counter_index = self.layer_done_counter.combine(
                [self._rid_counters[rid] for rid in pending]
            )
            futures = {rid: Future() for rid in pending}
            self._loads.update(futures)
            self._load_batches.append((counter_index, dict(futures)))
            ready_event = self._ready_event()
            for rid, transfers in pending.items():
                self._dispatch_executor.submit(
                    self._dispatch_read,
                    rid,
                    transfers,
                    ready_event,
                    futures[rid],
                    self._rid_counters[rid],
                    futures,
                )
            return counter_index

    def load_progress(self, rid: str) -> tuple[int, int]:
        with self._lock:
            return self._read_progress.get(rid, (0, 0))

    def load_medium(self, rid: str) -> str | None:
        # FLAT_MEMORY: None until the restore is dispatched.
        with self._lock:
            return self._read_media.get(rid)

    def dram_free_fraction(self) -> float | None:
        # FLAT_MEMORY: allocator-free share of this process's local DRAM segments.
        stats = self.manager.get_capacity_stats()
        capacity = stats["dram_capacity_bytes"]
        return stats["dram_free_bytes"] / capacity if capacity else None

    def read_bandwidth(self, medium: str) -> float | None:
        # FLAT_MEMORY: bytes/second over this medium's recent restores; None before any.
        with self._lock:
            samples = list(self._read_rates[medium])
        seconds = sum(sample[1] for sample in samples)
        return sum(sample[0] for sample in samples) / seconds if seconds > 0 else None

    def layer_counter_for(self, rids: list[str]) -> int:
        # FLAT_MEMORY: the batch's consumer index; -1 when no member still streams.
        with self._lock:
            # A finished consumer index reads as done once forgotten, so drop it.
            for index in self._consumer_indices:
                self.layer_done_counter.forget(index)
            self._consumer_indices = [
                index
                for index in self._consumer_indices
                if not self.layer_done_counter.done(index)
            ]
            indices = [
                self._rid_counters[rid]
                for rid in rids
                if rid in self._rid_counters
                and not self.layer_done_counter.done(self._rid_counters[rid])
            ]
            if not indices:
                return -1
            combined = self.layer_done_counter.combine(indices)
            self._consumer_indices.append(combined)
            return combined

    def _progress(self, rid: str, counter_index: int, done, total, layer) -> None:
        with self._lock:
            self._read_progress[rid] = (done, total)
        self.layer_done_counter.complete_through(counter_index, layer)

    def start_layer_wise_loading(self) -> int:
        return self.start_preparing_loads()

    def _media_counts(self, rid, transfers) -> tuple[str, int, int, int]:
        # FLAT_MEMORY: GVAs never migrate, so the probe's media bits stay valid and
        # skip one lookup (and master RPC) per restore. read_plan still resolves
        # current addresses, so a key reclaimed since the probe fails that read.
        with self._lock:
            probed = self._lookup_media.get(rid, {})
        media: dict[str, int] = {}
        for transfer in transfers:
            keys = transfer.keys or []
            known = probed.get(transfer.name)
            if known is not None and all(key in known for key in keys):
                states = [known[key] for key in keys]
            else:
                states = self.transfer.page_states(name=transfer.name, keys=keys)
            for key, state in zip(keys, states):
                if not state & PAGE_FOUND:
                    raise RuntimeError(
                        "Flat GPU restore lost a required payload fragment"
                    )
                media[key] = media.get(key, 0) | state
        on_dram = PAGE_ON_DRAM | PAGE_ON_SSD | PAGE_ON_OTHER
        dram = sum(state & on_dram == PAGE_ON_DRAM for state in media.values())
        ssd = sum(bool(state & PAGE_ON_SSD) for state in media.values())
        mixed = sum(
            bool(state & PAGE_ON_DRAM) and bool(state & PAGE_ON_SSD)
            for state in media.values()
        )
        if any(state & PAGE_ON_OTHER for state in media.values()):
            raise RuntimeError("Flat compat cannot read remote/unknown storage media")
        return ("ssd" if ssd else "dram", dram, ssd, mixed)

    def _dispatch_read(self, rid, transfers, ready_event, result, counter_index, batch):
        try:
            medium, dram, ssd, mixed = self._media_counts(rid, transfers)
            with self._lock:
                self._read_media[rid] = medium
            # FLAT_MEMORY: wait here, one thread per lease, never on a media reader.
            # A later restore's event sits behind an earlier stream's GPU layer waits;
            # blocked on a reader it would queue that stream's own read behind it.
            self._wait_ready(ready_event)
            args = (rid, transfers, medium, dram, ssd, mixed, counter_index)
            if medium == "ssd":
                read = self._ssd_executor.submit(
                    self._read, *args, io_bytes=self._payload_bytes(transfers)
                )
            else:
                read = self._dram_executor.submit(self._read, *args)
            read.add_done_callback(
                lambda done: self._read_finished(
                    done, rid, result, counter_index, batch
                )
            )
        except Exception as error:
            unsafe = isinstance(error, FlatUnsafeIOError)
            self._finish_read(
                FlatLoadResult(rid, str(error), unsafe=unsafe), result, counter_index, batch
            )

    def _read_finished(self, done, rid, result, counter_index, batch):
        try:
            value = done.result()
        except BaseException as error:
            value = FlatLoadResult(
                rid,
                f"{type(error).__name__}: {error}",
                unsafe=isinstance(error, FlatUnsafeIOError),
            )
        self._finish_read(value, result, counter_index, batch)

    def _read(
        self, rid, transfers, medium, dram, ssd, mixed, counter_index
    ) -> FlatLoadResult:
        started = time.perf_counter()
        failure = None
        unsafe = False
        try:
            layers = None
            with self._lock:
                signal = self._rid_signals.get(rid)
                if self.split_ssd_reads and medium == "ssd":
                    owners = self.layout.layer_owners(transfers, parts=self.tp_size)
                    layers = frozenset(
                        layer for layer, owner in owners.items() if owner == self.tp_rank
                    )
                    self._split_reads[rid] = (transfers, owners)
            self.transfer.read(
                transfers,
                medium=medium,
                on_progress=lambda done, total, layer: self._progress(
                    rid, counter_index, done, total, layer
                ),
                signal=signal,
                layers=layers,
            )
        except Exception as error:
            failure = f"{type(error).__name__}: {error}"
            unsafe = isinstance(error, FlatUnsafeIOError)
            logger.exception(
                "Flat GPU restore failed (TP%d, %s)", self.tp_rank, self.device
            )
        elapsed = time.perf_counter() - started
        if failure is None:
            payload_bytes = self._payload_bytes(transfers)
            with self._lock:
                self._prefetch_samples.append((dram + ssd, payload_bytes, elapsed))
                self._read_rates[medium].append((payload_bytes, elapsed))
        return FlatLoadResult(
            rid, failure, medium, elapsed, dram, ssd, mixed, unsafe=unsafe
        )

    def _payload_bytes(self, transfers) -> int:
        return sum(
            len(transfer.keys or [])
            * sum(spec.length for spec in self.layout.specs[transfer.name])
            for transfer in transfers
        )

    def _finish_read(self, value, result, counter_index, batch) -> None:
        if value.error is None and self.layer_done_counter.timed_out(counter_index):
            # FLAT_MEMORY: A forward read these pages before they were in place.
            value = msgspec.structs.replace(
                value, error="Flat layer-wise GPU wait timed out before the read finished"
            )
        with self._lock:
            if value.unsafe:
                self._unsafe_error = FlatUnsafeIOError(value.error)
            result.set_result(value)
        # The batch index combines its members' counters, so it follows on its own.
        self.layer_done_counter.complete(counter_index, value.error)

    def wait_load(self, rid: str, timeout: float) -> None:
        # FLAT_MEMORY: An admitted stream's forward already waited every layer, so
        # only the read's bookkeeping remains; a timeout is left to load_ready.
        with self._lock:
            future = self._loads.get(rid)
        if future is not None:
            try:
                future.exception(timeout=timeout)
            except TimeoutError:
                pass

    def load_ready(self, rid: str) -> bool:
        with self._lock:
            future = self._loads.get(rid)
        if future is None or not future.done():
            return False
        result = future.result()
        if result.unsafe:
            raise FlatUnsafeIOError(result.error)
        if result.error:
            raise RuntimeError(result.error)
        return True

    def get_load_error(self, rid: str) -> str | None:
        with self._lock:
            future = self._loads.get(rid)
        return future.result().error if future is not None and future.done() else None

    def take_load_result(self, rid: str) -> FlatLoadResult | None:
        with self._lock:
            future = self._loads.get(rid)
            if future is None or not future.done():
                return None
            result = future.result()
            self._loads.pop(rid)
            self._read_progress.pop(rid, None)
            self._read_media.pop(rid, None)
            self._rid_signals.pop(rid, None)
            if (index := self._rid_counters.pop(rid, None)) is not None:
                self.layer_done_counter.forget(index)
            kept = deque()
            for counter_index, batch in self._load_batches:
                batch.pop(rid, None)
                if batch:
                    kept.append((counter_index, batch))
                else:
                    self.layer_done_counter.forget(counter_index)
            self._load_batches = kept
        return result

    def forget_request(self, rid: str) -> None:
        self.release_lookup(rid)
        self.take_load_result(rid)
        with self._lock:
            self._split_reads.pop(rid, None)

    def has_split_read(self, rid: str) -> bool:
        with self._lock:
            return rid in self._split_reads

    def share_read(self, rid: str) -> None:
        # FLAT_MEMORY: Scheduler thread only, in rank-agreed order, after every
        # rank's part of the read finished and before the pages are committed.
        with self._lock:
            transfers, owners = self._split_reads.pop(rid)
        if self._split_group is None:
            from sglang.srt.distributed import get_tp_group

            tp_group = get_tp_group()
            self._split_group = (tp_group.device_group, list(tp_group.ranks))
        group, ranks = self._split_group
        self.split_received_bytes += self.transfer.share_layers(
            transfers,
            owners=owners,
            rank=self.tp_rank,
            group=group,
            group_ranks=ranks,
            chunk_bytes=self.split_chunk_bytes,
        )

    def num_completed_loads(self) -> int:
        with self._lock:
            count = 0
            for _, batch in self._load_batches:
                if not all(future.done() for future in batch.values()):
                    break
                count += 1
            return count

    def pop_completed_load_result(self) -> list[FlatLoadResult]:
        with self._lock:
            if not self._load_batches or not all(
                future.done() for future in self._load_batches[0][1].values()
            ):
                raise RuntimeError("No Flat load batch has completed")
            _, batch = self._load_batches.popleft()
            for rid in batch:
                self._loads.pop(rid, None)
            return [future.result() for future in batch.values()]

    def pop_completed_load(self) -> list[str]:
        results = self.pop_completed_load_result()
        errors = [result.error for result in results if result.error]
        if errors:
            raise RuntimeError("; ".join(errors))
        return [result.rid for result in results]

    def offload(
        self,
        transfers: list[PoolTransfer],
        *,
        media_hint: int = MEDIA_HINT_ANY,
        anchor_page: str = "",
    ) -> bool:
        self._check_open()
        expanded = self.pool_group.resolve_transfers(
            self._snapshot(transfers), allow_partial=True
        )
        if not expanded:
            return False
        coverage = self.layout.coverage(expanded)
        if not self.offload_owner:
            # The owner writes the node's single copy, but a non-owner must still
            # retire a complete _Offload pair: num_source_safe_offloads() and
            # num_completed_offloads() feed a MIN all_reduce, so a rank with no
            # pair would hold the commit at zero forever, never release
            # inc_lock_ref, and exhaust the KV pool. Nothing read the source
            # pages, so they are trivially safe to reuse.
            written = Future()
            written.set_result(FlatWriteResult(success=True))
            consumed = Future()
            consumed.set_result(None)
            # The keys carry no rank in shared mode, so this coverage names the
            # exact records the owner is about to write. Registering it keeps
            # lookup_probe()'s pending_coverage and the query dependency retry
            # identical to the owner's, which is what stops a peer from settling
            # a query before the owner's bytes land.
            pending = Future()
            pending.add_done_callback(self._offload_finished)
            with self._lock:
                self._offloads.append(_Offload(written, consumed, pending))
                self._offload_coverage[pending] = coverage
            return True
        ready_event = self._ready_event()
        with self._lock:
            source_consumed = Future()
            future = self._write_executor.submit(
                self._write, expanded, ready_event, source_consumed, media_hint, anchor_page
            )
            self._offloads.append(_Offload(future, source_consumed))
            self._offload_coverage[future] = coverage
            future.add_done_callback(self._offload_finished)
        return True

    def _offload_finished(self, future: Future) -> None:
        with self._lock:
            self._offload_coverage.pop(future)
            # FLAT_MEMORY: A failed later batch may follow earlier published pages.
            self._storage_generation += 1
            for query in self._queries.values():
                if future in query.dependencies:
                    query.eligible = True

    def _write(
        self,
        transfers,
        ready_event,
        source_consumed=None,
        media_hint=MEDIA_HINT_ANY,
        anchor_page="",
    ) -> FlatWriteResult:
        started = time.perf_counter()
        try:
            self._wait_ready(ready_event)
            self.transfer.write(
                transfers,
                on_source_consumed=(
                    (lambda: source_consumed.set_result(None))
                    if source_consumed is not None
                    else None
                ),
                **({"media_hint": media_hint} if media_hint != MEDIA_HINT_ANY else {}),
                **({"anchor_page": anchor_page} if anchor_page else {}),
            )
            pages = len({key for transfer in transfers for key in transfer.keys or []})
            with self._lock:
                self._backup_samples.append(
                    (
                        pages,
                        self._payload_bytes(transfers),
                        time.perf_counter() - started,
                    )
                )
            return FlatWriteResult(success=True)
        except FlatCapacityError as error:
            now = time.monotonic()
            if now - self._last_capacity_warning >= 5.0:
                self._last_capacity_warning = now
                logger.warning(
                    "Flat GPU backup rejected by capacity (TP%d, %s): %s",
                    self.tp_rank,
                    self.device,
                    error,
                )
            return FlatWriteResult(
                success=False, capacity_rejected=True, error=str(error)
            )
        except Exception as error:
            if isinstance(error, FlatUnsafeIOError):
                self._unsafe_error = error
            logger.exception(
                "Flat GPU offload failed (TP%d, %s)", self.tp_rank, self.device
            )
            return FlatWriteResult(
                success=False,
                error=f"{type(error).__name__}: {error}",
                unsafe=isinstance(error, FlatUnsafeIOError),
            )

    @staticmethod
    def _wait_ready(ready_event) -> None:
        if ready_event is not None:
            try:
                ready_event.synchronize()
            except Exception as error:
                raise FlatUnsafeIOError(
                    f"Flat GPU producer did not quiesce: {error}"
                ) from error

    def num_source_safe_offloads(self) -> int:
        with self._lock:
            count = 0
            for offload in self._offloads:
                if not offload.source_consumed.done():
                    break
                offload.source_consumed.result()
                count += 1
            return count

    def num_completed_offloads(self) -> int:
        with self._lock:
            count = 0
            for offload in self._offloads:
                if not offload.future.done():
                    break
                count += 1
            return count

    def pop_completed_offload(self) -> bool:
        result = self.pop_completed_offload_result()
        if result.unsafe:
            raise FlatUnsafeIOError(result.error)
        return result.success

    def peek_completed_offload_results(self, limit: int) -> list[FlatWriteResult]:
        # FLAT_MEMORY: Read-only; peer stand-ins retire only at the gated pop.
        with self._lock:
            results = []
            for offload in self._offloads:
                if len(results) >= limit or not offload.future.done():
                    break
                result = offload.future.result()
                results.append(
                    FlatWriteResult(success=result)
                    if isinstance(result, bool)
                    else result
                )
            return results

    def pop_completed_offload_result(self) -> FlatWriteResult:
        with self._lock:
            if not self._offloads or not self._offloads[0].future.done():
                raise RuntimeError("No Flat offload has completed")
            offload = self._offloads.popleft()
            # A pop is gated by the MIN all_reduce in _poll_offloads, so reaching
            # here means the owner's write for this pair is already durable: the
            # peer's stand-in retires now and releases the queries waiting on it.
            if offload.pending is not None and not offload.pending.done():
                offload.pending.set_result(None)
            result = offload.future.result()
            return (
                FlatWriteResult(success=result) if isinstance(result, bool) else result
            )

    def has_unfinished_io(self) -> bool:
        # FLAT_MEMORY: Ready or failed futures need retirement, not an idle delay.
        with self._lock:
            return (
                any(not query.future.done() for query in self._queries.values())
                or bool(self._physical_query_jobs or self._offload_coverage)
                or any(
                    not future.done()
                    for jobs in (
                        self._loads.values(),
                        (offload.future for offload in self._offloads),
                    )
                    for future in jobs
                )
            )

    def drain(self, timeout: float | None = None) -> bool:
        deadline = time.monotonic() + (
            self.drain_timeout if timeout is None else timeout
        )
        if self._unsafe_error is not None:
            raise self._unsafe_error
        self.transfer.raise_if_unsafe()
        self.start_preparing_loads()
        while True:
            self.poll_queries()
            if self._unsafe_error is not None:
                raise self._unsafe_error
            self.transfer.raise_if_unsafe()
            if not self.has_unfinished_io():
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            with self._lock:
                futures = [
                    future
                    for jobs in (
                        self._loads.values(),
                        (offload.future for offload in self._offloads),
                        self._physical_query_jobs.values(),
                    )
                    for future in jobs
                    if not future.done()
                ]
            # FLAT_MEMORY: Service deferred retries/deadlines, not just physical futures.
            if futures:
                wait(futures, timeout=min(remaining, 0.01), return_when=FIRST_COMPLETED)
            else:
                time.sleep(min(remaining, 0.01))

    def reset(self) -> None:
        if not self.drain():
            raise TimeoutError("Flat GPU I/O did not drain; resources remain owned")
        with self._lock:
            self._loads.clear()
            self._lookups.clear()
            self._queries.clear()
            self._lookup_generations.clear()
            self._lookup_ssd_pages.clear()
            self._lookup_media.clear()
            self._offloads.clear()
            self._load_batches.clear()
            self._rid_counters.clear()
            self._rid_signals.clear()
            self._consumer_indices.clear()
            self._read_progress.clear()
            self.layer_done_counter.reset()

    def close(self) -> None:
        if self._closed:
            return
        self.reset()
        for executor in (
            self._lookup_executor,
            self._dispatch_executor,
            self._dram_executor,
            self._ssd_executor,
            self._write_executor,
        ):
            executor.shutdown(wait=True)
        self._closed = True
        self.manager.close()
        # FLAT_MEMORY: The Python manager's close() only logs; drop both native owners.
        if self._owns_manager:
            self.transfer.manager = None
            self.manager = None
        # Closing the fds after the manager has dropped its mappings lets the
        # kernel reclaim the segment once every rank has done the same.
        if self._segments is not None:
            self._segments.close()
        stop_daemon(self._master_proc, token=self._master_token)
        self._master_proc = None

    def clear(self) -> None:
        self.reset()
        if self._manager_factory is None:
            raise RuntimeError("An injected Flat manager cannot be recreated")
        # The fds survive this, so the segment is never recreated and no second
        # handover is needed. The barriers still order it: every rank must drop
        # its mapping before the owner wipes the index, and none may rebuild
        # against the table until the owner has finished wiping it.
        shared = self.shared_store and self._barrier is not None
        if shared:
            self._barrier()
        self.manager.close()
        self.transfer.manager = None
        self.manager = None
        if shared:
            # An RDMA-shared owner's segment does not survive the manager it
            # belongs to, so the handover has to happen again against the
            # rebuilt one's address. A no-op under memfd.
            self._segments.rearm()
        if shared and self.offload_owner:
            self._segments.reformat_index()
        # _create_manager re-barriers so the owner formats the wiped index
        # before any peer binds to it.
        self.manager = self._create_manager()
        self.transfer.manager = self.manager

    def get_prefetch_stats(self, rid: str) -> dict | None:
        with self._lock:
            future = self._loads.get(rid)
        if future is None or not future.done():
            return None
        result = future.result()
        if result.error:
            raise RuntimeError(result.error)
        return {
            "dram_tokens": result.dram_pages * self.page_size,
            "ssd_tokens": result.ssd_pages * self.page_size,
            "mixed_tokens": result.mixed_pages * self.page_size,
            "dram_elapsed_seconds": (
                result.elapsed_seconds if result.medium == "dram" else 0.0
            ),
            "ssd_elapsed_seconds": (
                result.elapsed_seconds if result.medium == "ssd" else 0.0
            ),
            "dram_ops": int(result.medium == "dram"),
            "ssd_ops": int(result.medium == "ssd"),
        }

    def get_stats(self):
        from sglang.srt.mem_cache.storage.flat_memory.flat_memory_store import (
            make_storage_metrics,
        )

        with self._lock:
            prefetch, self._prefetch_samples = self._prefetch_samples, []
            backup, self._backup_samples = self._backup_samples, []
        return make_storage_metrics(self.manager, prefetch, backup)

    def get_flat_memory_stats(self) -> dict:
        self._check_open()
        return {
            # FLAT_MEMORY: I/O windows identify the bound device, not the TP rank.
            "gpu_id": self.device.index,
            "storage": self.manager.get_stats(),
            "bandwidth": self.manager.get_bandwidth_report(),
            "capacity": self.manager.get_capacity_stats(),
            "cio": self.manager.get_cio_stats(),
            "io_window": self.manager.get_io_window(),
            "transfer": self.transfer.get_stats(),
        }
