"""Scene loading: the COLMAP readers that start every training and render run.

All inputs are the shipped rebuilt 3-view leaves model in `colmap/leaves_rebuilt/`.
"""
import pytest

from scene.colmap_loader import read_extrinsics_binary, read_points3D_binary
from scene.dataset_readers import fetchPly, readColmapSceneInfo, storePly


@pytest.mark.benchmark
def test_read_extrinsics_binary(benchmark, leaves_model):
    images = benchmark(read_extrinsics_binary, str(leaves_model / "images.bin"))
    assert len(images) > 0


@pytest.mark.benchmark
def test_read_points3d_binary(benchmark, leaves_model):
    xyz, rgb, _ = benchmark(read_points3D_binary, str(leaves_model / "points3D.bin"))
    assert xyz.shape[0] == rgb.shape[0] > 0


@pytest.mark.benchmark
def test_store_ply(benchmark, leaves_model, tmp_path):
    # First opening of a scene converts points3D.bin to points3D.ply.
    xyz, rgb, _ = read_points3D_binary(str(leaves_model / "points3D.bin"))
    out = str(tmp_path / "points3D.ply")
    benchmark(storePly, out, xyz, rgb)
    assert fetchPly(out).points.shape == xyz.shape


@pytest.mark.benchmark
def test_read_colmap_scene_info(benchmark, leaves_scene):
    # Same loader call as the training runs: eval split from sparse/0/test.txt,
    # depth parameters from sparse/0/depth_params.json. Image files are only
    # referenced by path here, so the scene folder needs no images.
    info = benchmark(
        readColmapSceneInfo,
        str(leaves_scene),
        images="images_8",
        depths="depths",
        eval=True,
        train_test_exp=False,
    )
    assert len(info.train_cameras) > 0
    assert len(info.test_cameras) == 4
    assert info.point_cloud is not None
