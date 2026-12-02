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

    def get_num_free_slots(self) -> int:
        return len(self._free_slots)
