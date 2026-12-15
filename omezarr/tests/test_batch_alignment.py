import pytest
from ome_zarr_writer import ScaleLevel, WriterConfig
from vxlib.vector import Transform, Vec3D


@pytest.mark.parametrize("level", list(ScaleLevel))
@pytest.mark.parametrize("shard_chunks", [1, 2, 32])
@pytest.mark.parametrize("batch_shards", [1, 2])
def test_batches_own_complete_shards(level: ScaleLevel, shard_chunks: int, batch_shards: int) -> None:
    batch_frames = batch_shards * shard_chunks * level.factor
    cfg = WriterConfig(
        transform=Transform.grid(shape=(12000, 800, 800), step=Vec3D(z=0.5, y=3.25, x=3.25)),
        max_level=level,
        shard_frame_chunks=shard_chunks,
        batch_frames=batch_frames,
    )
    assert cfg.rounded_batch_frames == batch_frames
    assert cfg.rounded_batch_frames % cfg.shard_shape.z == 0
