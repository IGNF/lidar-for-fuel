from pathlib import Path

import laspy
import numpy as np
import pdal
import pytest
import rasterio
from hydra import compose, initialize
from rasterio.transform import from_bounds

from lidar_for_fuel import main_preprocessing
from lidar_for_fuel.main_preprocessing import preprocess_one_tile

# Real data – must be present in the working directory
_TILE_WITH_TRAJ = Path("data/pointcloud/test_semis_2024_0751_6690_LA93_IGN69_filter_trajectory_1311.laz")
_TILE_NO_TRAJ = Path("data/pointcloud/test_semis_2022_0897_6577_LA93_IGN69_decimation.laz")
_TRAJ_FOLDER = Path("data/trajectory")
_DTM_TILE1 = Path("data/DTM/Semis_2024_0751_6690_LA93_IGN69_10M.tif")

_NODATA = -9999.0


def _make_flat_dtm(path: Path, z_value: float, bounds: tuple) -> str:
    """Write a 200×200 flat GeoTIFF (EPSG:2154) at constant ground elevation z_value."""
    west, south, east, north = bounds
    data = np.full((200, 200), z_value, dtype=np.float32)
    transform = from_bounds(west, south, east, north, 200, 200)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=200,
        width=200,
        count=1,
        dtype="float32",
        crs="EPSG:2154",
        transform=transform,
        nodata=_NODATA,
    ) as dst:
        dst.write(data, 1)
    return str(path)


def _assert_standard_format(path: Path, epsg: int = 2154, input_dims=("dtm_marker", "dsm_marker")) -> None:
    """The cloud is a COPC file with the standard header and types of extra dimensions. `input_dims`: extra
    dimensions kept from the input."""
    pipeline = pdal.Reader.copc(filename=str(path)).pipeline()
    pipeline.execute()
    metadata = pipeline.metadata["metadata"]["readers.copc"]

    assert metadata["copc"]
    assert metadata["compressed"]
    assert (metadata["major_version"], metadata["minor_version"]) == (1, 4)
    assert metadata["global_encoding"] == 17
    assert [metadata[f"scale_{axis}"] for axis in "xyz"] == [0.01] * 3
    assert [metadata[f"offset_{axis}"] for axis in "xyz"] == [0] * 3
    assert rasterio.crs.CRS.from_wkt(metadata["srs"]["horizontal"]).to_epsg() == epsg

    with laspy.open(path) as reader:
        types = {dim.name: dim.dtype for dim in reader.header.point_format.extra_dimensions}
    added = {"X_sensor": np.float64, "Y_sensor": np.float64, "Z_sensor": np.float32, "h_agl": np.float32}
    kept = {"dtm_marker": np.uint8, "dsm_marker": np.uint8, "Time": np.float64}
    assert types == added | {name: kept[name] for name in input_dims}


def test_pipeline_with_trajectory(tmp_path):
    """Full pipeline on a tile whose PointSourceId (13111) has a matching trajectory file.

    Tile bounds (from header): X=[751000, 752000], Y=[6689110, 6690000], Z=[178.68, 262.09].
    Real DTM (data/DTM/Semis_2024_0751_6690_LA93_IGN69_10M.tif): 10 m resolution, EPSG:2154,
    Z_sol ∈ [178.51, 235.83] → h_agl = Z − Z_sol; some high canopy points (h_agl > 80 m) filtered.

    Checks:
    - Extra dims X_sensor, Y_sensor, Z_sensor, h_agl are present in the output.
    - At least some points survive the full pipeline.
    - No NaN / no nodata in X_sensor/Y_sensor/Z_sensor: the trajectory covers all points.
    - h_agl is not nodata: the real DTM covers the entire tile.
    - X_sensor/Y_sensor fall within coherent Lambert-93 ranges.
    - The output is a COPC file in the standard format.
    """
    output = tmp_path / "out.copc.laz"
    preprocess_one_tile(
        input_filename=str(_TILE_WITH_TRAJ),
        trajectory_dir=str(_TRAJ_FOLDER),
        output_path=str(output),
        dtm_path=str(_DTM_TILE1),
    )

    las = laspy.read(str(output))
    extra = {d.name for d in las.point_format.extra_dimensions}

    # ── 1. All four extra fields present, without the temporary Zref ─────────
    assert "X_sensor" in extra
    assert "Y_sensor" in extra
    assert "Z_sensor" in extra
    assert "h_agl" in extra
    assert "Zref" not in extra

    # ── 2. Pipeline produced output points ───────────────────────────────────
    assert las.header.point_count > 0

    # ── 3. No NaN / no nodata in sensor position: PointSourceId 13111 has a trajectory ───
    assert not np.any(np.isnan(las["X_sensor"])), "Unexpected NaN in X_sensor."
    assert not np.any(np.isnan(las["Y_sensor"])), "Unexpected NaN in Y_sensor."
    assert not np.any(np.isnan(las["Z_sensor"])), "Unexpected NaN in Z_sensor."
    assert not np.any(np.asarray(las["X_sensor"]) == _NODATA), "Unexpected nodata (0) in X_sensor."
    assert not np.any(np.asarray(las["Y_sensor"]) == _NODATA), "Unexpected nodata (0) in Y_sensor."
    assert not np.any(np.asarray(las["Z_sensor"]) == _NODATA), "Unexpected nodata (0) in Z_sensor."

    # ── 4. h_agl is valid: real DTM fully covers the tile ────────────────────
    assert not np.any(np.asarray(las["h_agl"]) == _NODATA), "Unexpected nodata in h_agl."

    # ── 5. X_sensor/Y_sensor in Lambert-93 bounds ─────────────────────────────
    assert np.all(las["X_sensor"] > 100_000)
    assert np.all(las["X_sensor"] < 1_300_000)
    assert np.all(las["Y_sensor"] > 6_000_000)
    assert np.all(las["Y_sensor"] < 7_200_000)

    # ── 6. Standard COPC format ──────────────────────────────────────────────
    _assert_standard_format(output)


def test_pipeline_without_trajectory_produces_no_data(tmp_path):
    """Full pipeline on a tile whose PointSourceIds (820, 821, 822, 900, 4004) have no trajectory.

    Tile bounds (from header): X=[897000, 898000], Y=[6576000, 6577000], Z=[374.49, 449.76].
    Synthetic DTM at 374 m → h_agl = Z − 374 ∈ [0, 75]; all points pass filter_z_by_height.

    Checks:
    - Extra dims X_sensor, Y_sensor, Z_sensor, h_agl are present in the output.
    - At least some points survive the full pipeline.
    - All X_sensor/Y_sensor/Z_sensor are 0 (nodata): no trajectory matches any PointSourceId.
    - h_agl is not nodata: the synthetic DTM covers the entire tile.
    - The output is a COPC file in the standard format.
    """
    dtm = _make_flat_dtm(
        tmp_path / "dtm.tif",
        z_value=374.0,
        bounds=(896500, 6575500, 898500, 6577500),
    )
    output = tmp_path / "out.copc.laz"
    preprocess_one_tile(
        input_filename=str(_TILE_NO_TRAJ),
        trajectory_dir=str(_TRAJ_FOLDER),
        output_path=str(output),
        dtm_path=dtm,
    )

    las = laspy.read(str(output))
    extra = {d.name for d in las.point_format.extra_dimensions}

    # ── 1. All four extra fields present ─────────────────────────────────────
    assert "X_sensor" in extra
    assert "Y_sensor" in extra
    assert "Z_sensor" in extra
    assert "h_agl" in extra

    # ── 2. Pipeline produced output points ───────────────────────────────────
    assert las.header.point_count > 0

    # ── 3. All sensor fields are 0 (nodata): no trajectory matches any PointSourceId
    for field in ("X_sensor", "Y_sensor", "Z_sensor"):
        values = np.asarray(las[field])
        assert np.all(values == 0), (
            f"Expected nodata (0) in {field} for all points (no matching trajectory), "
            f"but got: {values[values != 0][:5]}"
        )

    # ── 4. h_agl is valid: synthetic DTM fully covers the tile ───────────────
    assert not np.any(np.asarray(las["h_agl"]) == _NODATA), "Unexpected nodata in h_agl."

    # ── 5. Standard COPC format ──────────────────────────────────────────────
    _assert_standard_format(output)


def test_pipeline_keeps_the_colors(tmp_path):
    """The Red, Green and Blue of the input points are written in the output."""
    las = laspy.convert(laspy.read(_TILE_WITH_TRAJ), point_format_id=7)
    las.red, las.green, las.blue = (np.full(len(las), value) for value in (1000, 2000, 3000))
    colored = tmp_path / "colored.laz"
    las.write(colored)
    output = tmp_path / "out.copc.laz"

    preprocess_one_tile(
        input_filename=str(colored),
        trajectory_dir=str(_TRAJ_FOLDER),
        output_path=str(output),
        dtm_path=str(_DTM_TILE1),
    )

    result = laspy.read(output)
    assert result.header.point_format.id == 7
    assert [np.unique(result[name]).tolist() for name in ("red", "green", "blue")] == [[1000], [2000], [3000]]
    _assert_standard_format(output)


@pytest.mark.parametrize("input_dims", [("dtm_marker", "dsm_marker", "Time"), ()])
def test_pipeline_keeps_the_input_extra_dimensions(tmp_path, input_dims):
    """dtm_marker, dsm_marker and Time keep their values; those missing from the input are not created."""

    def expected(las) -> dict:
        """Values linked to the point, as the COPC points are reordered: markers of 0 and 1, Time."""
        first = np.asarray(las.return_number) == 1
        return {"dtm_marker": first, "dsm_marker": ~first, "Time": np.asarray(las.gps_time) + 0.5}

    las = laspy.read(_TILE_WITH_TRAJ)
    las.remove_extra_dims(["dtm_marker", "dsm_marker"])
    las.add_extra_dims([laspy.ExtraBytesParams(name, np.float64) for name in input_dims])
    for name in input_dims:
        las[name] = expected(las)[name]
    tile = tmp_path / "tile.laz"
    las.write(tile)
    output = tmp_path / "out.copc.laz"

    preprocess_one_tile(
        input_filename=str(tile),
        trajectory_dir=str(_TRAJ_FOLDER),
        output_path=str(output),
        dtm_path=str(_DTM_TILE1),
    )

    _assert_standard_format(output, input_dims=input_dims)
    result = laspy.read(output)
    for name in input_dims:
        assert len(np.unique(result[name])) > 1
        np.testing.assert_array_equal(result[name], expected(result)[name])


def test_pipeline_writes_the_srid(tmp_path):
    """The projection of the output is `srid`, not always the default one."""
    output = tmp_path / "out.copc.laz"

    preprocess_one_tile(
        input_filename=str(_TILE_WITH_TRAJ),
        trajectory_dir=str(_TRAJ_FOLDER),
        output_path=str(output),
        srid="EPSG:2972",
        dtm_path=str(_DTM_TILE1),
    )

    _assert_standard_format(output, epsg=2972)


@pytest.mark.parametrize("input_name", ["tile.laz", "tile.las", "tile.copc.laz"])
def test_main_passes_the_output_name_and_the_srid(tmp_path, monkeypatch, input_name):
    """The output is `<tile>.copc.laz`, whatever the extension of the input, in `io.spatial_reference`."""
    calls = []
    monkeypatch.setattr(main_preprocessing, "preprocess_one_tile", lambda **kwargs: calls.append(kwargs))
    with initialize(config_path="../../configs", version_base="1.2"):
        config = compose(
            config_name="config",
            overrides=[
                f"io.input_dir={tmp_path}",
                f"io.input_filename={input_name}",
                f"io.input_trajectory_dir={tmp_path}",
                f"io.output_dir={tmp_path / 'out'}",
                "io.spatial_reference=EPSG:2972",
            ],
        )

    main_preprocessing.main(config)

    assert [(Path(call["output_path"]), call["srid"]) for call in calls] == [
        (tmp_path / "out" / "tile.copc.laz", "EPSG:2972")
    ]
