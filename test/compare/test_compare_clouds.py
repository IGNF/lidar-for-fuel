import logging

import laspy
import numpy as np
import pytest

import lidar_for_fuel.compare.compare_clouds as compare_module
from lidar_for_fuel.compare.compare_clouds import (
    Dimension,
    MissingInraeCloudError,
    compute_statistics,
    dimensions_from_config,
    match_keys,
    match_tiles,
    read_points,
)

_EXPECTED_DIFFERENCES = {
    "Position X du capteur": 0.1,
    "Position Y du capteur": 0.0,
    "Position Z du capteur": -0.2,
    "Z normalisé": 0.5,
}


# --- Pairing and statistics -------------------------------------------------------------------


def test_match_keys_leaves_out_duplicates():
    a, b = np.array([5, 1, 7, 7, 9]), np.array([9, 7, 5, 2])

    in_a, in_b, duplicates_a, duplicates_b = match_keys(a, b)

    assert sorted(a[in_a]) == [5, 9]
    assert (a[in_a] == b[in_b]).all()
    assert (duplicates_a, duplicates_b) == (2, 1)


@pytest.mark.parametrize("a, b", [([], [1, 2]), ([1, 2], []), ([], [])])
def test_match_keys_empty_side(a, b):
    in_a, in_b, duplicates_a, duplicates_b = match_keys(np.array(a, np.int64), np.array(b, np.int64))

    assert (len(in_a), len(in_b), duplicates_a, duplicates_b) == (0, 0, 0, 0)


def test_compute_statistics_ignores_nan():
    s = compute_statistics(np.array([1.0, -1.0, 3.0, np.nan]))

    assert (s["n"], s["biais"]) == (3, 1.0)
    assert s["mae"] == pytest.approx(5 / 3)
    assert s["rmse"] == pytest.approx(np.sqrt(11 / 3))
    assert set(s) == {"n", "biais", "mae", "rmse"}


def test_compute_statistics_without_value():
    s = compute_statistics(np.array([np.nan]))

    assert s["n"] == 0
    assert np.isnan(s["biais"])


# --- Pairing of the tiles ---------------------------------------------------------------------


@pytest.fixture
def two_ign_tiles(clouds, write_cloud):
    """Second IGN tile, 0516_6856, that no INRAE cloud touches, a .laz cloud on the IGN side and a .copc.laz copy on
    the INRAE side: both are ignored."""
    extra = {name: np.ones(2) for name in ("h_agl", "X_sensor", "Y_sensor", "Z_sensor")}
    write_cloud(
        clouds.preproc_ign_dir / "B_0516_6856.copc.laz",
        [516100, 516900],
        [6855100, 6855900],
        [300, 301],
        [5, 5],
        extra,
    )
    (clouds.preproc_ign_dir / "B_0516_6856.laz").touch()
    (clouds.preproc_inrae_dir / "south_preproc.copc.laz").touch()


def test_match_tiles(clouds, two_ign_tiles):
    matches = match_tiles(clouds.preproc_ign_dir, clouds.preproc_inrae_dir, 1000, 0.2)

    assert [(m.ign_file.name, m.tile, [f.name for f in m.inrae_files]) for m in matches] == [
        ("B_0516_6856.copc.laz", "0516_6856", []),
        (clouds.ign_file.name, clouds.tile, ["north_preproc.laz", "south_preproc.laz"]),
    ]
    assert matches[0].coverage == 0
    assert matches[1].extent == (513000, 6855000, 514000, 6856000)
    assert matches[1].coverage == pytest.approx(1, abs=0.001)


def test_match_tiles_only_the_filenames(clouds, two_ign_tiles):
    matches = match_tiles(clouds.preproc_ign_dir, clouds.preproc_inrae_dir, 1000, 0.2, [clouds.ign_file.name])

    assert [m.tile for m in matches] == [clouds.tile]


def test_match_tiles_reads_the_inrae_headers_once(clouds, two_ign_tiles, monkeypatch):
    read = []
    footprint = compare_module._footprint
    monkeypatch.setattr(compare_module, "_footprint", lambda path: read.append(path.name) or footprint(path))

    match_tiles(clouds.preproc_ign_dir, clouds.preproc_inrae_dir, 1000, 0.2)

    assert read == ["north_preproc.laz", "south_preproc.laz"]


def test_match_tiles_without_inrae_cloud(clouds):
    for path in clouds.preproc_inrae_dir.iterdir():
        path.unlink()

    [match] = match_tiles(clouds.preproc_ign_dir, clouds.preproc_inrae_dir, 1000, 0.2)

    assert (match.inrae_files, match.coverage) == ([], 0)


@pytest.fixture
def north_strip(clouds, write_cloud):
    """INRAE cloud that covers only a 5 m strip on the north edge of the IGN tile (0.5 %)."""
    extra = {name: np.ones(2) for name in ("Easting", "Northing", "Elevation")} | {"Zref": np.array([300, 301])}
    path = clouds.preproc_inrae_dir / "strip_preproc.laz"
    return write_cloud(path, [513000, 514000], [6855995, 6856000], [1, 1], [5, 5], extra)


def test_match_tiles_leaves_out_the_inrae_clouds_under_the_share(clouds, north_strip):
    [match] = match_tiles(clouds.preproc_ign_dir, clouds.preproc_inrae_dir, 1000, 0.2)

    assert [path.name for path in match.inrae_files] == ["north_preproc.laz", "south_preproc.laz"]
    assert [path.name for path in match.left_out] == ["strip_preproc.laz"]
    assert match.coverage == pytest.approx(1, abs=0.001)


def test_match_tiles_uses_the_share(clouds):
    [match] = match_tiles(clouds.preproc_ign_dir, clouds.preproc_inrae_dir, 1000, 0.6)  # each one covers 50 %

    assert (match.inrae_files, match.coverage) == ([], 0)
    assert [path.name for path in match.left_out] == ["north_preproc.laz", "south_preproc.laz"]


# --- Comparison of a tile ---------------------------------------------------------------------


def test_compare_clouds(clouds):
    result = clouds.compare(**clouds.params)

    assert result.tile == clouds.tile
    assert result.extent == (513000, 6855000, 514000, 6856000)
    assert result.paired == result.total("IGN") == result.total("INRAE") == clouds.n_points
    assert result.unpaired("IGN") == result.unpaired("INRAE") == 0
    assert result.duplicates == {"IGN": 0, "INRAE": 0}
    assert result.class_counts["IGN"][18] == result.class_counts["INRAE"][18] == 10
    assert result.without_trajectory == {"IGN": 0, "INRAE": 0}
    for label, value in _EXPECTED_DIFFERENCES.items():
        np.testing.assert_allclose(result.differences[label], value, atol=1e-6)


def test_compare_clouds_reads_all_the_chunks(clouds, monkeypatch):
    monkeypatch.setattr("lidar_for_fuel.compare.compare_clouds._CHUNK_SIZE", 100)

    result = clouds.compare(**clouds.params)

    assert result.paired == result.total("IGN") == result.total("INRAE") == clouds.n_points


def test_compare_clouds_accepts_the_ign_sensor_names_in_the_inrae_clouds(clouds, write_cloud):
    for path in clouds.preproc_inrae_dir.iterdir():
        las = laspy.read(path)
        extra = {
            "X_sensor": las["Easting"],
            "Y_sensor": las["Northing"],
            "Z_sensor": las["Elevation"],
            "Zref": las["Zref"],
        }
        write_cloud(path, las.x, las.y, las.z, las.classification, extra)

    result = clouds.compare(**clouds.params)

    for label, value in _EXPECTED_DIFFERENCES.items():
        np.testing.assert_allclose(result.differences[label], value, atol=1e-6)


def test_compare_clouds_pairs_to_the_centimetre(clouds, edit_cloud):
    def move_points(las):
        z = np.array(las.z)
        z[20] += 0.01
        z[21] -= 1.0
        las.z = z

    edit_cloud(clouds.ign_file, move_points)

    result = clouds.compare(**clouds.params)

    assert result.paired == clouds.n_points - 2
    assert result.unpaired("IGN") == result.unpaired("INRAE") == 2


def test_compare_clouds_pairs_millimetre_inrae_points_as_the_las_writer_rounds_them(clouds, edit_cloud):
    # INRAE clouds at the mm, IGN ones written at the cm: 280.015 / 0.01 is 28001.4999..., rounded down by the LAS
    # writer, while 280.045 is rounded up
    ign = laspy.read(clouds.ign_file)
    targets = {(ign.x[20], ign.y[20]): (280.015, 280.01), (ign.x[21], ign.y[21]): (280.045, 280.05)}

    def set_ign_altitudes(las):
        z = np.array(las.z)
        z[20], z[21] = 280.01, 280.05
        las.z = z

    def to_millimetre(las):
        x, y, zref = np.array(las.x), np.array(las.y), np.array(las["Zref"])
        for (tx, ty), (inrae_altitude, _) in targets.items():
            zref[(x == tx) & (y == ty)] = inrae_altitude
        las.change_scaling(scales=[0.001] * 3, offsets=[500000, 6800000, 0])
        las.x, las.y, las["Zref"] = x, y, zref

    edit_cloud(clouds.ign_file, set_ign_altitudes)
    for path in sorted(clouds.preproc_inrae_dir.glob("*_preproc.laz")):
        edit_cloud(path, to_millimetre)

    result = clouds.compare(**clouds.params)

    assert result.paired == clouds.n_points
    assert result.unpaired("IGN") == 0


def test_compare_clouds_counts_the_duplicates(clouds, edit_cloud):
    def copy_position(las):
        for name in ("X", "Y", "Z"):
            values = np.array(las[name])
            values[21] = values[20]
            las[name] = values

    edit_cloud(clouds.ign_file, copy_position)

    result = clouds.compare(**clouds.params)

    assert result.paired == clouds.n_points - 2
    assert result.duplicates == {"IGN": 2, "INRAE": 1}
    assert (result.unpaired("IGN"), result.unpaired("INRAE")) == (0, 1)


@pytest.mark.parametrize("nodata", [0, -9999])
def test_compare_clouds_excludes_points_without_trajectory_from_the_sensor(clouds, edit_cloud, nodata):
    def remove_trajectory(las):
        for name in ("X_sensor", "Y_sensor", "Z_sensor"):
            values = np.array(las[name])
            values[:30] = nodata
            las[name] = values
        x_sensor = np.array(las["X_sensor"])
        x_sensor[30] = nodata  # only one of the three dimensions: the trajectory is known
        las["X_sensor"] = x_sensor

    edit_cloud(clouds.ign_file, remove_trajectory)

    result = clouds.compare(**clouds.params, trajectory_nodata=nodata)

    assert result.without_trajectory == {"IGN": 30, "INRAE": 0}
    assert result.paired == clouds.n_points
    assert result.class_counts["IGN"][18] == 10
    for label in ("Position X du capteur", "Position Y du capteur", "Position Z du capteur"):
        assert compute_statistics(result.differences[label])["n"] == clouds.n_points - 30
    assert compute_statistics(result.differences["Position Z du capteur"])["biais"] == pytest.approx(-0.2)
    assert compute_statistics(result.differences["Z normalisé"])["n"] == clouds.n_points


@pytest.mark.parametrize("unknown", [0, np.nan])
def test_compare_clouds_excludes_inrae_points_without_trajectory_from_the_sensor(clouds, edit_cloud, unknown):
    def remove_trajectory(las):
        for name in ("Easting", "Northing", "Elevation"):
            values = np.array(las[name])
            values[:20] = unknown
            las[name] = values

    edit_cloud(clouds.preproc_inrae_dir / "north_preproc.laz", remove_trajectory)

    result = clouds.compare(**clouds.params)

    assert result.without_trajectory == {"IGN": 0, "INRAE": 20}
    assert result.paired == clouds.n_points
    for label in ("Position X du capteur", "Position Y du capteur", "Position Z du capteur"):
        assert compute_statistics(result.differences[label])["n"] == clouds.n_points - 20
    assert compute_statistics(result.differences["Z normalisé"])["n"] == clouds.n_points


def test_compare_clouds_inrae_points_at_0_are_without_trajectory_whatever_the_ign_nodata(clouds, edit_cloud):
    def remove_trajectory(las):
        for name in ("Easting", "Northing", "Elevation"):
            values = np.array(las[name])
            values[:20] = 0
            las[name] = values

    edit_cloud(clouds.preproc_inrae_dir / "north_preproc.laz", remove_trajectory)

    result = clouds.compare(**clouds.params, trajectory_nodata=-9999)

    assert result.without_trajectory == {"IGN": 0, "INRAE": 20}
    for label in ("Position X du capteur", "Position Y du capteur", "Position Z du capteur"):
        assert compute_statistics(result.differences[label])["n"] == clouds.n_points - 20


def test_compare_clouds_ignores_the_inrae_copc_files(clouds):
    (clouds.preproc_inrae_dir / "south_preproc.copc.laz").touch()

    result = clouds.compare(**clouds.params)

    assert [path.name for path in result.inrae_files] == ["north_preproc.laz", "south_preproc.laz"]


# --- Extent and coverage ----------------------------------------------------------------------


def test_compare_clouds_partial_coverage(clouds, caplog):
    (clouds.preproc_inrae_dir / "north_preproc.laz").unlink()

    with caplog.at_level(logging.WARNING):
        result = clouds.compare(**clouds.params)

    assert result.coverage == pytest.approx(0.5, abs=0.01)
    assert clouds.tile in caplog.text


def test_compare_clouds_only_in_the_kept_inrae_clouds(clouds):
    # The IGN points of the north half have no INRAE cloud: they are not compared, instead of unpaired
    (clouds.preproc_inrae_dir / "north_preproc.laz").unlink()

    result = clouds.compare(**clouds.params)

    south = int((laspy.read(clouds.ign_file).y < 6855500).sum())
    assert result.paired == result.total("IGN") == result.total("INRAE") == south
    assert result.unpaired("IGN") == result.unpaired("INRAE") == 0


def test_compare_clouds_without_the_strips_left_out(clouds, north_strip):
    result = clouds.compare(**clouds.params)

    assert [path.name for path in result.inrae_files] == ["north_preproc.laz", "south_preproc.laz"]
    assert result.paired == result.total("IGN") == result.total("INRAE") == clouds.n_points


def test_compare_clouds_coverage_counts_overlapping_inrae_tiles_once(clouds):
    (clouds.preproc_inrae_dir / "north_preproc.laz").unlink()
    (clouds.preproc_inrae_dir / "copy_preproc.laz").write_bytes(
        (clouds.preproc_inrae_dir / "south_preproc.laz").read_bytes()
    )

    assert clouds.compare(**clouds.params).coverage == pytest.approx(0.5, abs=0.01)


def test_compare_clouds_without_inrae_cloud_raises(clouds):
    for path in clouds.preproc_inrae_dir.iterdir():
        path.unlink()

    with pytest.raises(FileNotFoundError, match=clouds.tile) as error:
        clouds.compare(**clouds.params)
    assert error.type is MissingInraeCloudError


def test_compare_clouds_point_outside_the_tile_raises_with_the_file_name(clouds, edit_cloud):
    def move_point(las):
        x = np.array(las.x)
        x[0] = 512990
        las.x = x

    edit_cloud(clouds.ign_file, move_point)

    with pytest.raises(ValueError, match=clouds.ign_file.name):
        clouds.compare(**clouds.params)


# --- Missing dimensions -----------------------------------------------------------------------


@pytest.mark.parametrize("producer, dimension", [("ign", "h_agl"), ("inrae", "Zref"), ("inrae", "Easting")])
def test_compare_clouds_missing_dimension_raises(clouds, edit_cloud, producer, dimension):
    path = clouds.ign_file if producer == "ign" else clouds.preproc_inrae_dir / "north_preproc.laz"
    edit_cloud(path, lambda las: las.remove_extra_dim(dimension))

    with pytest.raises(KeyError, match=rf"{dimension}.*{path.name}"):
        clouds.compare(**clouds.params)


# --- Parameters -------------------------------------------------------------------------------


def test_dimensions_from_config():
    dimensions = dimensions_from_config(
        [
            {"label": "Position X du capteur", "ign": "X_sensor", "inrae": ["Easting"], "sensor": True},
            {"label": "H", "ign": "h_agl", "inrae": ["Z"]},
        ]
    )

    assert dimensions == [
        Dimension("Position X du capteur", "X_sensor", ("Easting",), True),
        Dimension("H", "h_agl", ("Z",), False),
    ]


def test_dimensions_from_config_accepts_a_single_inrae_name():
    [dimension] = dimensions_from_config([{"label": "H", "ign": "h_agl", "inrae": "Zref"}])

    assert dimension.inrae == ("Zref",)


def test_read_points_scales_the_x_and_y_coordinates(clouds):
    las = laspy.read(clouds.ign_file)
    area = (51_300_000, 685_500_000, 51_400_000, 685_600_000)  # the whole tile (cm)

    points = read_points(clouds.ign_file, area, [], "Z", [("X",), ("Y",)])

    assert points.values[:, 0] == pytest.approx(np.asarray(las.x))
    assert points.values[:, 1] == pytest.approx(np.asarray(las.y))


def _set_intensity(value):
    def edit(las):
        las.intensity = np.full(len(las.points), value, dtype=np.uint16)

    return edit


def test_compare_clouds_integer_dimension_is_compared_as_float(clouds, edit_cloud):
    edit_cloud(clouds.ign_file, _set_intensity(2))
    for path in clouds.preproc_inrae_dir.glob("*_preproc.laz"):
        edit_cloud(path, _set_intensity(5))
    params = clouds.params | {"dimensions": [Dimension("Intensité", "intensity", ("intensity",))]}

    result = clouds.compare(**params)

    # uint16: 2 - 5 would wrap to 65533
    assert compute_statistics(result.differences["Intensité"])["biais"] == pytest.approx(-3)


def test_compare_clouds_integer_sensor_dimension_without_trajectory(clouds, edit_cloud):
    edit_cloud(clouds.ign_file, _set_intensity(0))
    params = clouds.params | {"dimensions": [Dimension("Intensité", "intensity", ("intensity",), sensor=True)]}

    result = clouds.compare(**params)

    assert result.without_trajectory["IGN"] == clouds.n_points
    assert compute_statistics(result.differences["Intensité"])["n"] == 0


def test_compare_clouds_without_sensor_dimension(clouds, edit_cloud):
    def remove_trajectory(las):
        for name in ("X_sensor", "Y_sensor", "Z_sensor"):
            las[name] = np.zeros(len(las.points))

    edit_cloud(clouds.ign_file, remove_trajectory)
    params = clouds.params | {"dimensions": [Dimension("H", "h_agl", ("Z",))]}

    result = clouds.compare(**params)

    assert list(result.differences) == ["H"]
    assert result.without_trajectory == {"IGN": 0, "INRAE": 0}
    np.testing.assert_allclose(result.differences["H"], 0.5, atol=1e-6)


def test_compare_clouds_uses_the_altitude_parameters(clouds):
    # Pairing on the normalized height of both clouds: the IGN one is 0.5 m higher, so no point is paired
    params = clouds.params | {"ign_altitude": "h_agl", "inrae_altitude": "Z"}

    result = clouds.compare(**params)

    assert result.paired == 0


def test_compare_clouds_reads_the_tile_inrae_cloud_by_inrae_cloud(clouds, monkeypatch):
    reads = []
    read_points = compare_module.read_points

    def spy(path, area_cm, done_cm, *args):
        reads.append((path.name, len(done_cm)))
        return read_points(path, area_cm, done_cm, *args)

    monkeypatch.setattr(compare_module, "read_points", spy)

    result = clouds.compare(**clouds.params)

    # The IGN cloud once per INRAE cloud, each INRAE cloud once
    ign = clouds.ign_file.name
    assert reads == [(ign, 0), ("north_preproc.laz", 0), (ign, 1), ("south_preproc.laz", 1)]
    assert result.paired == result.total("IGN") == result.total("INRAE") == clouds.n_points


def test_compare_clouds_compares_a_point_once_when_inrae_tiles_overlap(clouds):
    south = clouds.preproc_inrae_dir / "south_preproc.laz"
    (clouds.preproc_inrae_dir / "copy_preproc.laz").write_bytes(south.read_bytes())

    result = clouds.compare(**clouds.params)

    assert len(result.inrae_files) == 3
    assert result.paired == result.total("IGN") == result.total("INRAE") == clouds.n_points
    assert result.duplicates == {"IGN": 0, "INRAE": 0}


def test_compare_clouds_uses_the_tile_width(clouds, edit_cloud):
    def keep_north_west_quarter(las):
        x, y = np.array(las.x), np.array(las.y)
        las.points = las.points[(x < 513500) & (y > 6855500)]

    edit_cloud(clouds.ign_file, keep_north_west_quarter)

    result = clouds.compare(**clouds.params | {"tile_width": 500})

    assert result.extent == (513000, 6855500, 513500, 6856000)
    assert result.paired == result.total("IGN") == result.total("INRAE") > 0  # INRAE cropped to the 500 m tile


def test_compare_clouds_tile_too_large_raises(clouds):
    with pytest.raises(ValueError, match="under 1310 m"):
        clouds.compare(**clouds.params | {"tile_width": 2000})
