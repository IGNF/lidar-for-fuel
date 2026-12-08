"""Small synthetic IGN and INRAE clouds, shared by the tests of the comparison."""

from pathlib import Path
from types import SimpleNamespace

import laspy
import numpy as np
import pytest
from hydra import compose, initialize

from lidar_for_fuel.compare.compare_clouds import (
    compare_clouds,
    dimensions_from_config,
    match_tiles,
)

TILE = "0513_6856"  # X 513000 -> 514000, Y 6855000 -> 6856000
IGN_NAME = f"Semis_2024_{TILE}_LA93_IGN69.laz"
N_POINTS = 2000


def _write_cloud(path: Path, x, y, z, classes, extra: dict) -> Path:
    header = laspy.LasHeader(point_format=6, version="1.4")
    header.scales = [0.01] * 3
    header.add_extra_dims([laspy.ExtraBytesParams(name, np.float64) for name in extra])
    las = laspy.LasData(header)
    las.x, las.y, las.z, las.classification = x, y, z, classes
    for name, values in extra.items():
        las[name] = values
    path.parent.mkdir(parents=True, exist_ok=True)
    las.write(path)
    return path


@pytest.fixture
def clouds_parameters() -> tuple[dict, dict]:
    """Parameters of match_tiles and compare_clouds, and of write_report, from configs/config.yaml."""
    with initialize(config_path="../../configs", version_base="1.2"):
        config = compose(config_name="config")
    clouds = config.compare.clouds
    compare = {
        "dimensions": dimensions_from_config(clouds.dimensions),
        "ign_altitude": clouds.ign_altitude,
        "inrae_altitude": clouds.inrae_altitude,
        "min_coverage": clouds.min_coverage,
        "tile_width": config.tile_geometry.tile_width,
        "min_inrae_share": clouds.min_inrae_share,
        "n_bands": clouds.n_bands,
    }
    report = {
        "min_coverage": clouds.min_coverage,
        "min_inrae_share": clouds.min_inrae_share,
        "outlier_class": clouds.outlier_class,
    }
    return compare, report


@pytest.fixture
def write_cloud():
    return _write_cloud


@pytest.fixture
def clouds(tmp_path, clouds_parameters):
    """Same points on both sides, with known differences: 0.1, 0 and -0.2 m on the sensor, 0.5 m on the height.

    INRAE has two tiles, split at Y = 6855500. Each one has three more points, outside the IGN tile: one to the
    south or to the north, one to the west and one to the east.
    """
    rng = np.random.default_rng(0)
    x = np.round(rng.uniform(513000, 514000, N_POINTS), 2)
    y = np.round(rng.uniform(6855000, 6856000, N_POINTS), 2)
    x[:4], y[:4] = [513000, 514000, 513000, 514000], [6855000, 6855000, 6856000, 6856000]  # tile corners
    y[4:12] = np.repeat([6855250, 6855500, 6855750, 6855250.01], 2)  # limits of the bands read one by one
    altitude = np.round(rng.uniform(280, 340, N_POINTS), 2)
    height = np.round(altitude - 280, 2)
    classes = np.where(np.arange(N_POINTS) < 10, 18, 5)
    sensor = np.full(N_POINTS, 1000.0)

    ign_extra = {"h_abg": height + 0.5, "X_sensor": sensor + 0.1, "Y_sensor": sensor, "Z_sensor": sensor - 0.2}
    ign_dir, inrae_dir = tmp_path / "ign", tmp_path / "inrae"
    ign_file = _write_cloud(ign_dir / "preprocessed" / IGN_NAME, x, y, altitude, classes, ign_extra)
    for name, part, outside_y in (
        ("south", y < 6855500, [6854900, 6855100, 6855100]),
        ("north", y >= 6855500, [6856100, 6855900, 6855900]),
    ):
        extra = {dim: np.append(sensor[part], [0] * 3) for dim in ("Easting", "Northing", "Elevation")}
        _write_cloud(
            inrae_dir / f"preproc/{name}_preproc.laz",
            np.append(x[part], [513500, 512990, 514010]),
            np.append(y[part], outside_y),
            np.append(height[part], [0] * 3),
            np.append(classes[part], [1] * 3),
            extra | {"Zref": np.append(altitude[part], [300] * 3)},
        )
    params, report_params = clouds_parameters
    preproc_ign_dir, preproc_inrae_dir = ign_dir / "preprocessed", inrae_dir / "preproc"

    def compare(tile_width, min_inrae_share, **compare_params):
        """match_tiles on the IGN tile, then compare_clouds."""
        [match] = match_tiles(preproc_ign_dir, preproc_inrae_dir, tile_width, min_inrae_share, [IGN_NAME])
        return compare_clouds(match, **compare_params)

    return SimpleNamespace(
        compare=compare,
        params=params,
        report_params=report_params,
        tile=TILE,
        n_points=N_POINTS,
        ign_dir=ign_dir,
        ign_file=ign_file,
        inrae_dir=inrae_dir,
        preproc_ign_dir=preproc_ign_dir,
        preproc_inrae_dir=preproc_inrae_dir,
        output_dir=tmp_path / "out",
    )


@pytest.fixture
def edit_cloud():
    """Function that rewrites a cloud after applying `edit` to it."""

    def edit_file(path: Path, edit) -> None:
        las = laspy.read(path)
        las = edit(las) or las
        las.write(path)

    return edit_file
