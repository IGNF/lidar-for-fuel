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
IGN_NAME = f"Semis_2024_{TILE}_LA93_IGN69.copc.laz"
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
    }
    return compare, {"min_coverage": clouds.min_coverage}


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
    y[4:12] = np.repeat([6855250, 6855500, 6855750, 6855250.01], 2)  # near the limit of the INRAE tiles
    altitude = np.round(rng.uniform(280, 340, N_POINTS), 2)
    height = np.round(altitude - 280, 2)
    classes = np.where(np.arange(N_POINTS) < 10, 18, 5)
    sensor = np.full(N_POINTS, 1000.0)

    ign_extra = {"h_agl": height + 0.5, "X_sensor": sensor + 0.1, "Y_sensor": sensor, "Z_sensor": sensor - 0.2}
    ign_dir, inrae_dir = tmp_path / "ign", tmp_path / "inrae"
    ign_file = _write_cloud(ign_dir / "tiles_preprocessing" / IGN_NAME, x, y, altitude, classes, ign_extra)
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
    preproc_ign_dir, preproc_inrae_dir = ign_dir / "tiles_preprocessing", inrae_dir / "preproc"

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


# --- Rasters ----------------------------------------------------------------------------------

PIXEL = 10.0
IGN_BANDS = ["PAD_1_0", "PAD_1_1", "PAD_1_2"]
# Other bands of the INRAE rasters, not compared. The PAD bands are in lowercase: the names are paired whatever
# the case
INRAE_OTHER_BANDS = ["date", "N_1_0", "Ni_1_0", "Cover_2"]


def pixel_value(x: np.ndarray, y: np.ndarray, band: int) -> np.ndarray:
    """IGN value of the band at the centre of the pixel, from its position: an offset of the INRAE pixels changes
    the slope found."""
    return (x - 513000) / 1000 + (y - 6855000) / 10000 + band


def inrae_value(ign: np.ndarray, band: int) -> np.ndarray:
    """INRAE value of a band: equal for PAD_1_0, INRAE = (band + 1) × IGN + band for the others."""
    return (band + 1) * ign + band


def _write_raster(path: Path, left: float, top: float, width: int, height: int, bands: dict, pixel=PIXEL) -> Path:
    """Float32 raster in EPSG:2154, nodata NaN. `bands`: name -> function (x, y) of the centres of the pixels."""
    import rasterio
    from rasterio.transform import from_origin

    x = left + pixel * (np.arange(width) + 0.5)
    y = top - pixel * (np.arange(height) + 0.5)
    xx, yy = np.meshgrid(x, y)
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff",
        "width": width,
        "height": height,
        "count": len(bands),
        "dtype": "float32",
        "crs": "EPSG:2154",
        "transform": from_origin(left, top, pixel, pixel),
        "nodata": np.nan,
    }
    with rasterio.open(path, "w", **profile) as dst:
        for index, (name, function) in enumerate(bands.items(), start=1):
            dst.write(np.broadcast_to(function(xx, yy), xx.shape).astype(np.float32), index)
            dst.set_band_description(index, name)
    return path


def ign_bands(names=IGN_BANDS) -> dict:
    return {name: (lambda x, y, b=int(name.split("_")[-1]): pixel_value(x, y, b)) for name in names}


def inrae_bands(names=IGN_BANDS) -> dict:
    """Bands of an INRAE raster: the other bands first, then the PAD ones, in lowercase."""
    bands = {name: (lambda x, y: np.full(x.shape, 7.0)) for name in INRAE_OTHER_BANDS}
    for name in names:
        b = int(name.split("_")[-1])
        bands[name.lower()] = lambda x, y, b=b: inrae_value(pixel_value(x, y, b), b)
    return bands


def write_tile_rasters(
    ign_dir: Path, pad_dir: Path, x_km: int, y_km: int, ign=None, inrae=None, product=("pad_profile_1m", "pad_1m")
) -> Path:
    """IGN raster of a tile on the COSIA grid (100 × 100 px, origin 0.25 m west and 6.75 m north of the tile, as in
    the real data), and the 4 INRAE rasters of 50 × 50 px that cover it, on the same grid. `product`: suffixes of
    the IGN and INRAE rasters."""
    xmin, ymax = x_km * 1000, y_km * 1000
    left, top = xmin - 0.25, ymax + 6.75
    ign_file = _write_raster(
        ign_dir / f"Semis_2024_{x_km:04d}_{y_km:04d}_LA93_IGN69_{product[0]}.tif",
        left,
        top,
        100,
        100,
        ign or ign_bands(),
    )
    for dx in (0, 500):
        for inrae_top in (top - 10, top - 510):  # ymax - 3.25 and ymax - 503.25, named as in the real data
            name = f"{xmin + dx}_{round(inrae_top)}_{product[1]}.tif"
            _write_raster(pad_dir / name, left + dx, inrae_top, 50, 50, inrae or inrae_bands())
    return ign_file


@pytest.fixture
def write_raster():
    return _write_raster


@pytest.fixture
def rasters(tmp_path):
    """IGN raster of the tile 0513_6856 and its INRAE rasters: 4 that cover it, and 1 to the north that only
    touches a strip of 3.25 m of the tile (left out).

    The kept INRAE rasters cover 999.75 m × 996.75 m of the tile; 9 801 IGN pixels are entirely inside the tile.
    """
    ign_dir, inrae_dir = tmp_path / "ign", tmp_path / "inrae"
    pad_dir = inrae_dir / "pad_1m"
    ign_file = write_tile_rasters(ign_dir, pad_dir, 513, 6856)
    strip = _write_raster(pad_dir / "513000_6856497_pad_1m.tif", 512999.75, 6856496.75, 50, 50, inrae_bands())
    return SimpleNamespace(
        tile=TILE,
        ign_dir=ign_dir,
        inrae_dir=inrae_dir,
        pad_dir=pad_dir,
        ign_file=ign_file,
        strip=strip,
        output_dir=tmp_path / "out",
        bands=IGN_BANDS,
        pixel_value=pixel_value,
        ign_bands=ign_bands,
        inrae_bands=inrae_bands,
        write_tile=lambda x_km, y_km, **kwargs: write_tile_rasters(ign_dir, pad_dir, x_km, y_km, **kwargs),
        write_raster=_write_raster,
    )


# Fuel metrics: FL_k1 is named FL_k1.NA in the INRAE rasters, CBD_cbh is empty there
METRICS = ("fuel_metrics", "fuel_metrics")
METRIC_BANDS = ["CLFL", "FL_k1", "CBD_cbh"]


def metric_bands() -> dict:
    return {name: (lambda x, y, b=b: pixel_value(x, y, b)) for b, name in enumerate(METRIC_BANDS)}


def inrae_metric_bands() -> dict:
    return {
        "CLFL": lambda x, y: inrae_value(pixel_value(x, y, 0), 0),
        "FL_k1.NA": lambda x, y: inrae_value(pixel_value(x, y, 1), 1),
        "CBD_cbh": lambda x, y: np.full(x.shape, np.nan),
    }


@pytest.fixture
def metrics(tmp_path):
    """Fuel metrics of the tile 0513_6856: the IGN raster in the IGN directory, the 4 INRAE rasters that cover it in
    `fuel_metrics/` of the INRAE directory."""
    ign_dir, inrae_dir = tmp_path / "ign", tmp_path / "inrae"
    metrics_dir = inrae_dir / "fuel_metrics"

    def write_tile(x_km, y_km):
        return write_tile_rasters(
            ign_dir, metrics_dir, x_km, y_km, ign=metric_bands(), inrae=inrae_metric_bands(), product=METRICS
        )

    return SimpleNamespace(
        tile=TILE,
        ign_dir=ign_dir,
        inrae_dir=inrae_dir,
        metrics_dir=metrics_dir,
        ign_file=write_tile(513, 6856),
        output_dir=tmp_path / "out",
        write_tile=write_tile,
    )
