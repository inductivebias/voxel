"""How much RAM and VRAM a ring slot really costs, and the bounds on ring depth.

This lives beside the code that incurs the cost — :class:`~ome_zarr_writer.slot.BatchSlot` allocates the
shared memory, :func:`~ome_zarr_writer.pyramid.pyramids_3d_numba` allocates the worker's temporaries — so
the model cannot silently drift from the implementation it is modelling.

Budget *policy* deliberately stays with the caller: this package has no view of the machine's RAM or how
it is shared between consumers. What it does own is the vocabulary — the cost model, the depth bounds,
and the failures a ``sizer`` may signal back to :meth:`OMEZarrWriter.begin_stack`.
"""

from vxlib.dtype import Dtype
from vxlib.vector import UIVec3D

from .dataset import ScaleLevel

# Ring depth: at least 2, so collect overlaps downsample/flush; capped at 16 so large-RAM hosts
# can absorb multi-second NVMe writeback stalls without overrunning the camera buffer.
MIN_SLOTS = 2
MAX_SLOTS = 16
_F32_ITEMSIZE = 4  # pyramids_3d_numba reduces into float32 regardless of the store dtype
_GPU_ENCODE_BATCH_VRAM = 2 * 256 * 1024 * 1024  # d_sub + d_comp mini-batch cap in array/gpu.py


class RingSizingError(RuntimeError):
    """A ring could not be sized. Raised by a ``sizer`` passed to :meth:`OMEZarrWriter.begin_stack`."""


class RingBudgetExceededError(RingSizingError):
    """The geometry cannot fit :data:`MIN_SLOTS` within the caller's memory budget.

    Deterministic — the same config against the same budget always fails, so the config is what has to
    change: ``batch_z_shards``, ``shard_z_chunks``, ``max_level``, ``target_shard_gb``, frame size, or
    whatever sets the caller's budget.
    """


class RingMemoryUnavailableError(RingSizingError):
    """The budget allows the ring, but the machine cannot currently supply the memory.

    Transient — something else is holding it. Kept distinct from :class:`RingBudgetExceededError` so
    "this config is too big" and "this machine is busy right now" are not the same failure.
    """


def _voxels(shape: UIVec3D) -> int:
    return shape.z * shape.y * shape.x


def _pos_voxels(shape: UIVec3D) -> int:
    return max(1, shape.z) * max(1, shape.y) * max(1, shape.x)


def _shm_bytes(batch_shape: UIVec3D, max_level: ScaleLevel, dtype: Dtype, raw_batch_shape: UIVec3D | None) -> int:
    shm = sum(_voxels(level.scale(batch_shape)) * dtype.itemsize for level in max_level.levels)
    if raw_batch_shape is not None and raw_batch_shape != batch_shape:
        shm += _voxels(raw_batch_shape) * dtype.itemsize
    return shm


def per_slot_bytes(
    batch_shape: UIVec3D,
    max_level: ScaleLevel,
    dtype: Dtype,
    *,
    use_gpu: bool = False,
    shard_shape: UIVec3D | None = None,
    raw_batch_shape: UIVec3D | None = None,
) -> int:
    """Peak host RAM one ring slot needs, in bytes.

    A slot costs more than the shared memory it owns. While its worker flushes a batch it also holds
    private buffers that never live in the ring:

    - shared memory — L0 plus every pyramid level at ``dtype``, plus the raw frames when preprocessing
      (``BatchSlot.__init__``)
    - worker heap — L1..Lmax as float32, all live at once (``pyramids_3d_numba`` returns them together)
    - worker heap — one ``.astype()`` copy per level, largest at L1 (``_worker_process_and_write``)
    - with ``use_gpu``, pinned host buffers for two shards (``GPUArrayWriter``)

    Counting only the shared memory under-counts by ~36% for uint16 and ~61% for uint8, which
    over-allocates slots and exhausts RAM mid-acquisition. The CPU worker terms are charged even with
    ``use_gpu``: the GPU worker falls back to the CPU one on a VRAM OOM, and ``begin_stack`` may pick the
    CPU worker when VRAM is short.

    The worker terms are charged to every slot, not just the flushing ones. In steady state one slot
    collects while the rest flush, so this over-reserves by at most one slot's transient — cheap next to
    crashing a run that is hours in.
    """
    shm = _shm_bytes(batch_shape, max_level, dtype, raw_batch_shape)
    worker_pyramid = 0
    worker_cast = 0
    for level in max_level.levels:
        if level != ScaleLevel.L0:
            voxels = _voxels(level.scale(batch_shape))
            worker_pyramid += voxels * _F32_ITEMSIZE
            worker_cast = max(worker_cast, voxels * dtype.itemsize)  # one level at a time; L1 is largest
    pinned = 2 * _voxels(shard_shape) * dtype.itemsize if use_gpu and shard_shape is not None else 0
    return shm + worker_pyramid + worker_cast + pinned


def gpu_workspace_bytes(
    batch_shape: UIVec3D,
    max_level: ScaleLevel,
    dtype: Dtype,
    *,
    raw_batch_shape: UIVec3D | None = None,
    shard_shape: UIVec3D | None = None,
) -> int:
    """Device VRAM allocated by one ``GpuPyramidWorkspace`` plus optional ``GPUArrayWriter`` buffers."""
    vram = _pos_voxels(raw_batch_shape) * dtype.itemsize if (raw_batch_shape and raw_batch_shape != batch_shape) else 0
    for level in max_level.levels:
        voxels = _pos_voxels(level.scale(batch_shape))
        vram += voxels * (dtype.itemsize + (_F32_ITEMSIZE if level != ScaleLevel.L0 else 0))
    if max_level != ScaleLevel.L0:
        vram += max(1, batch_shape.z) * max(1, batch_shape.y // 2) * max(1, batch_shape.x // 2) * _F32_ITEMSIZE
    if shard_shape is not None:
        shard_bytes = _voxels(shard_shape) * dtype.itemsize
        vram += shard_bytes + min(2 * shard_bytes, _GPU_ENCODE_BATCH_VRAM)
    return vram


def vram_fits_batch(
    batch_shape: UIVec3D,
    max_level: ScaleLevel,
    dtype: Dtype,
    *,
    free_vram_bytes: int,
    raw_batch_shape: UIVec3D | None = None,
    shard_shape: UIVec3D | None = None,
    max_vram_fraction: float = 0.85,
) -> bool:
    """Return True if a single GPU worker's transient VRAM arena fits within ``max_vram_fraction * free_vram_bytes``."""
    if free_vram_bytes <= 0:
        return False
    needed = gpu_workspace_bytes(
        batch_shape, max_level, dtype, raw_batch_shape=raw_batch_shape, shard_shape=shard_shape
    )
    return needed <= int(free_vram_bytes * max_vram_fraction)


def ring_shm_bytes(
    slots: int,
    batch_shape: UIVec3D,
    max_level: ScaleLevel,
    dtype: Dtype,
    *,
    raw_batch_shape: UIVec3D | None = None,
) -> int:
    """Resident shared memory a ring of ``slots`` holds — the part that stays allocated between volumes.

    Smaller than ``slots * per_slot_bytes(...)``, which also counts the workers' transient buffers.
    """
    return slots * _shm_bytes(batch_shape, max_level, dtype, raw_batch_shape)


def slots_for_budget(
    batch_shape: UIVec3D,
    max_level: ScaleLevel,
    dtype: Dtype,
    *,
    budget_bytes: int,
    available_bytes: int | None = None,
    label: str = "",
    use_gpu: bool = False,
    shard_shape: UIVec3D | None = None,
    raw_batch_shape: UIVec3D | None = None,
) -> int:
    """Deepest ring this geometry can fill within ``budget_bytes``, clamped to the ring-depth bounds.

    Callers supply only the two numbers this package cannot know — how many bytes they are entitled to,
    and (optionally) how many the machine can actually supply right now. The cost model, the bounds, and
    the failure modes stay here, so no caller has to re-derive them.

    ``budget_bytes`` is entitlement, a policy figure; ``available_bytes`` is reality. Keeping them apart
    is what lets "this config is too big for its share" and "this machine is busy" be different failures.
    Pass ``available_bytes=None`` to skip the reality check.

    Raises:
        RingBudgetExceededError: fewer than :data:`MIN_SLOTS` fit the budget. One slot would serialize
            collect against flush, so there is no usable ring below that.
        RingMemoryUnavailableError: the budget allows the ring but the machine cannot back it. This is a
            floor, not a guarantee — free memory is an estimate and can change before the allocation
            lands.
    """
    prefix = f"{label}: " if label else ""
    slot_bytes = per_slot_bytes(
        batch_shape, max_level, dtype, use_gpu=use_gpu, shard_shape=shard_shape, raw_batch_shape=raw_batch_shape
    )
    max_slots = budget_bytes // slot_bytes if slot_bytes else 0
    if max_slots < MIN_SLOTS:
        raise RingBudgetExceededError(
            f"{prefix}cannot fit {MIN_SLOTS} batch slots ({slot_bytes:,} B/slot, {budget_bytes:,} B budget). "
            f"Reduce batch_z_shards, shard_z_chunks, max_level, target_shard_gb, or the frame size; "
            f"or raise the budget."
        )
    slots = min(max_slots, MAX_SLOTS)
    needed = slots * slot_bytes
    if available_bytes is not None and available_bytes < needed:
        raise RingMemoryUnavailableError(
            f"{prefix}{slots} batch slots need {needed:,} B but only {available_bytes:,} B is free. "
            f"Another process is using this machine's memory."
        )
    return slots
