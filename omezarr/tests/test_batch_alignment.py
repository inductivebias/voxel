import pytest
from ome_zarr_writer import ScaleLevel, UIVec3D, UVec3D, WriterConfig


@pytest.mark.parametrize("level", list(ScaleLevel))
@pytest.mark.parametrize("shard_chunks", [1, 2, 32])
@pytest.mark.parametrize("batch_shards", [1, 2])
def test_batches_own_complete_shards(level: ScaleLevel, shard_chunks: int, batch_shards: int) -> None:
    cfg = WriterConfig(
        volume_shape=UIVec3D(z=12000, y=800, x=800),
        voxel_size=UVec3D(z=0.5, y=3.25, x=3.25),
        max_level=level,
        shard_z_chunks=shard_chunks,
        batch_z_shards=batch_shards,
    )
    assert cfg.batch_z == batch_shards * shard_chunks * cfg.chunk_shape.z
    assert cfg.batch_z % cfg.shard_shape.z == 0


def test_shard_shape_rounds_up_to_avoid_sliver_shards() -> None:
    cfg = WriterConfig(
        volume_shape=UIVec3D(z=640, y=666, x=1066),
        voxel_size=UVec3D(z=1.1, y=0.585, x=0.585),
        max_level=ScaleLevel.L0,
        shard_z_chunks=1,
        batch_z_shards=1,
    )
    assert cfg.shard_shape.y >= cfg.volume_shape.y
    assert cfg.shard_shape.x >= cfg.volume_shape.x
    assert cfg.shard_shape.y % cfg.chunk_shape.y == 0
    assert cfg.shard_shape.x % cfg.chunk_shape.x == 0
