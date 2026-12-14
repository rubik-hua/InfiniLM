"""Device-side snapshot pool for linear-attention (mamba/GDN) prefix caching.

A hybrid model recomputes its recurrent state on every prefill, which makes
long agent contexts pay the full prefill cost on every turn. This pool lets a
finished request's recurrent state (one row per linear-attention layer, per
TP rank) be snapshotted at a block boundary and attached to the KV prefix
cache. A later request whose prompt hashes to that prefix restores the
snapshot into a freshly allocated state row and starts its prefill from the
cached boundary instead of the zero state.

Snapshot slots map to rows reserved at the tail of the live state pool
(indexed by ``MambaCacheManager``), so save/restore are plain row copies
issued through the engine on every TP rank. A snapshot is evicted when the
KV blocks it is attached to are all evicted; the caller owns that coupling
(see Scheduler).
"""

import logging

logger = logging.getLogger(__name__)

# Snapshot slots reserved from the state pool tail, sized for a 27B
# hybrid model with TP=8.
DEFAULT_SNAPSHOT_SLOTS = 32


class MambaSnapshotPool:
    """Fixed set of snapshot slots, each holding one state per layer."""

    def __init__(self, num_snapshots: int):
        if num_snapshots < 0:
            raise ValueError("num_snapshots must be non-negative")
        self.num_snapshots = num_snapshots
        # slot -> BlockHash of the prefix block boundary the snapshot ends at
        self.slot_hashes: list[object | None] = [None] * num_snapshots
        # hash -> slot; a hash keeps at most one snapshot (latest wins)
        self.hash_to_slot: dict[object, int] = {}
        # free-slot stack; snapshot 0 is not special, all slots are usable
        self._free_slots: list[int] = list(range(num_snapshots))

    def save(
        self,
        block_hash,
        copy_row_fn,
    ) -> int | None:
        """Snapshot a finished request's state rows and index them by hash.

        ``copy_row_fn(snapshot_slot)`` must copy every linear-attention
        layer's state row for ``mamba_cache_index`` into snapshot slot
        ``snapshot_slot`` (device-to-device, one op per layer).

        Returns the snapshot slot, or None when the pool is full or this
        hash is already cached (a hash maps to one snapshot; the first
        wins, later duplicates add nothing).
        """
        if block_hash in self.hash_to_slot:
            return None
        if not self._free_slots:
            return None
        slot = self._free_slots.pop()
        try:
            copy_row_fn(slot)
        except Exception:
            # Roll the reservation back so the slot stays usable.
            self._free_slots.append(slot)
            raise
        self.hash_to_slot[block_hash] = slot
        self.slot_hashes[slot] = block_hash
        return slot

    def restore(self, block_hash, copy_row_fn) -> int | None:
        """Copy a cached snapshot into a live state row for a cache hit.

        ``copy_row_fn(snapshot_slot)`` must copy the snapshot slot's rows
        into the request's freshly allocated state row (device-to-device).

        Returns the snapshot slot used, or None when this prefix has no
        snapshot (caller must fall back to a zero-state prefill).
        """
        slot = self.hash_to_slot.get(block_hash)
        if slot is None:
            return None
        copy_row_fn(slot)
        return slot

    def evict_for_hash(self, block_hash) -> int | None:
        """Drop the snapshot for a hash whose KV blocks were all evicted.

        Returns the freed slot, or None when nothing was cached.
        """
        slot = self.hash_to_slot.pop(block_hash, None)
        if slot is None:
            return None
        self.slot_hashes[slot] = None
        self._free_slots.append(slot)
        return slot

    def has_snapshot(self, block_hash) -> bool:
        """True when this prefix boundary holds a cached state snapshot."""
        return block_hash in self.hash_to_slot

    def get_num_free_slots(self) -> int:
        return len(self._free_slots)


class MambaSnapshotManager:
    """Facade binding a snapshot pool to one device state pool.

    Owns the details the scheduler must not re-derive at call sites:

    - slot -> row conversion: snapshot slots are pool indexes
      [0, reserved); the device rows are the state pool's reserved tail
      [num_blocks - reserved, num_blocks). Passing a slot as a row index
      would clobber live request rows (and eventually the zero-state
      row) on save and read arbitrary request state on restore.
    - warn-once bookkeeping for pool-too-small / pool-full episodes.
    - save/restore/hit counters and the eviction hook the KV block
      manager calls when a prefix's last block leaves the cache.

    ``copy_rows(src_row, dst_row)`` is the injected engine callback
    (fan-out to every TP rank); the manager never touches tensors.
    """

    def __init__(
        self,
        state_pool,
        copy_rows,
        num_slots: int = DEFAULT_SNAPSHOT_SLOTS,
        block_size: int = 1,
    ):
        self.block_size = max(1, int(block_size))
        reserved = max(0, min(num_slots, state_pool.num_blocks - 2))
        self._reserved = reserved
        self._base_row = state_pool.num_blocks - reserved
        self._copy_rows = copy_rows
        self.pool = MambaSnapshotPool(reserved) if reserved else None
        self._warned = False
        # Counters for the scheduler's periodic stats line; the manager
        # does not log by itself so the scheduler owns the cadence.
        self.saves = 0
        self.restores = 0
        if reserved < num_slots:
            logger.warning(
                "Mamba state pool too small for %d snapshot slots; running with %d",
                num_slots,
                reserved,
            )

    @property
    def active(self) -> bool:
        """False when the state pool could not reserve any tail rows."""
        return self.pool is not None

    @property
    def reserved_rows(self) -> int:
        return self._reserved

    def has_snapshot(self, block_hash) -> bool:
        return self.pool is not None and self.pool.has_snapshot(block_hash)

    def longest_snapshotted_prefix(self, block_hashes) -> int:
        """Longest full-block prefix (in blocks) with a live snapshot.

        The KV hit should be truncated to this boundary: boundaries
        without a snapshot restore to a zero state, which would silently
        discard the reused prefix's recurrent context.
        """
        if self.pool is None:
            return 0
        for length in range(len(block_hashes), 0, -1):
            if self.pool.has_snapshot(block_hashes[length - 1]):
                return length
        return 0

    def save_at_boundary(self, request, num_computed_tokens: int, block_hashes) -> None:
        """Snapshot a request's state row at a block-aligned boundary.

        Follows SGLang's per-chunk checkpoint timing: the state row stays
        owned by the request until it finishes. The row covers
        ``num_computed_tokens``, but the boundary hash only claims full
        blocks, so storing a row that covers more than its key would
        poison the snapshot (a later request would double-count the
        tokens past the boundary in its recurrent state). Only aligned
        commits - where the row content and the boundary coincide - may
        snapshot. Hash-disabled requests (multimodal) have no boundary
        hash to key on and are skipped.
        """
        if self.pool is None:
            return
        boundary_blocks = num_computed_tokens // self.block_size
        if num_computed_tokens != boundary_blocks * self.block_size:
            return
        if boundary_blocks == 0 or request.mamba_cache_index is None:
            return
        if boundary_blocks > len(block_hashes):
            return
        boundary_hash = block_hashes[boundary_blocks - 1]
        if self.pool.has_snapshot(boundary_hash):
            return
        if self.pool.get_num_free_slots() == 0:
            # Evictions only free slots when whole prefixes leave the KV
            # cache, so a full pool silently disables new snapshots. Warn
            # once per full episode; re-arm when a slot frees.
            if not self._warned:
                if self.pool.num_snapshots == 0:
                    logger.warning(
                        "Mamba state pool too small for prefix snapshots; "
                        "prefix caching degrades to plain KV reuse"
                    )
                else:
                    logger.warning(
                        "Mamba snapshot pool is full (%d slots); new "
                        "prefixes will not be cached until old prefixes "
                        "are evicted",
                        self.pool.num_snapshots,
                    )
                self._warned = True
            return
        row = request.mamba_cache_index
        slot = self.pool.save(
            boundary_hash,
            lambda snapshot_slot: self._copy_rows(row, self._base_row + snapshot_slot),
        )
        if slot is not None:
            self.saves += 1

    def restore_into(self, block_hash, request) -> bool:
        """Copy a cached snapshot into the request's fresh state row.

        Returns True when the snapshot existed and was restored. A False
        return means the caller must fall back to a zero-state prefill;
        where the KV hit was truncated to a snapshotted boundary, a False
        here is a broken invariant (the boundary block is pinned, so the
        eviction hook cannot have fired) and the caller should fail
        loudly rather than run with reused KV and a dirty row.
        """
        if self.pool is None:
            return False
        slot = self.pool.hash_to_slot.get(block_hash)
        if slot is None:
            return False
        self._copy_rows(self._base_row + slot, request.mamba_cache_index)
        self.restores += 1
        return True

    def on_prefix_evicted(self, block_hash) -> int | None:
        """Drop the snapshot for a hash whose KV blocks were all evicted;
        re-arms the pool-full warning when a slot frees."""
        slot = self.pool.evict_for_hash(block_hash) if self.pool else None
        if slot is not None:
            self._warned = False
        return slot

    def stats_line(self) -> str | None:
        """One-line summary for the periodic stats log, or None when the
        manager is inactive."""
        if self.pool is None:
            return None
        return "%d saved, %d restored, %d slots free" % (
            self.saves,
            self.restores,
            self.pool.get_num_free_slots(),
        )

    def reset_stats(self) -> None:
        self.saves = 0
        self.restores = 0
