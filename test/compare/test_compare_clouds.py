import logging

import laspy
import numpy as np
import pytest

from lidar_for_fuel.compare.compare_clouds import (
    Dimension,
    MissingInraeCloudError,
    compare_clouds,
    compute_statistics,
    dimensions_from_config,
    match_keys,
)

_EXPECTED_DIFFERENCES = {"X capteur": 0.1, "Y capteur": 0.0, "Z capteur": -0.2, "Z normalisé": 0.5}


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

    assert (s["n"], s["bias"]) == (3, 1.0)
    assert s["mae"] == pytest.approx(5 / 3)
    assert s["rmse"] == pytest.approx(np.sqrt(11 / 3))
    assert (s["p1"], s["p99"]) == (pytest.approx(-0.96), pytest.approx(2.96))


def test_compute_statistics_without_value():
    s = compute_statistics(np.array([np.nan]))

    assert s["n"] == 0
    assert np.isnan(s["bias"])


# --- Comparison of a tile ---------------------------------------------------------------------


def test_compare_clouds(clouds):
    result = compare_clouds(clouds.ign_file, clouds.preproc_dir, **clouds.params)

    assert result.tile == clouds.tile
    assert result.extent == (513000, 6855000, 514000, 6856000)
    assert result.paired == result.total("IGN") == result.total("INRAE") == clouds.n_points
    assert result.unpaired("IGN") == result.unpaired("INRAE") == 0
    assert result.duplicates == {"IGN": 0, "INRAE": 0}
    assert result.class_counts["IGN"][18] == result.class_counts["INRAE"][18] == 10
    assert result.without_trajectory == 0
    for label, value in _EXPECTED_DIFFERENCES.items():
        np.testing.assert_allclose(result.differences[label], value, atol=1e-6)


def test_compare_clouds_reads_all_the_chunks(clouds, monkeypatch):
    monkeypatch.setattr("lidar_for_fuel.compare.compare_clouds._CHUNK_SIZE", 100)

    result = compare_clouds(clouds.ign_file, clouds.preproc_dir, **clouds.params)

    assert result.paired == result.total("IGN") == result.total("INRAE") == clouds.n_points


def test_compare_clouds_accepts_the_ign_sensor_names_in_the_inrae_clouds(clouds, write_cloud):
    for path in clouds.preproc_dir.iterdir():
        las = laspy.read(path)
        extra = {
            "X_sensor": las["Easting"],
            "Y_sensor": las["Northing"],
            "Z_sensor": las["Elevation"],
            "Zref": las["Zref"],
        }
        write_cloud(path, las.x, las.y, las.z, las.classification, extra)

    result = compare_clouds(clouds.ign_file, clouds.preproc_dir, **clouds.params)

    for label, value in _EXPECTED_DIFFERENCES.items():
        np.testing.assert_allclose(result.differences[label], value, atol=1e-6)


def test_compare_clouds_pairs_to_the_centimetre(clouds, edit_cloud):
    def move_points(las):
        z = np.array(las.z)
        z[20] += 0.01
        z[21] -= 1.0
        las.z = z

    edit_cloud(clouds.ign_file, move_points)

    result = compare_clouds(clouds.ign_file, clouds.preproc_dir, **clouds.params)

    assert result.paired == clouds.n_points - 2
    assert result.unpaired("IGN") == result.unpaired("INRAE") == 2


def test_compare_clouds_counts_the_duplicates(clouds, edit_cloud):
    def copy_position(las):
        for name in ("X", "Y", "Z"):
            values = np.array(las[name])
            values[21] = values[20]
            las[name] = values

    edit_cloud(clouds.ign_file, copy_position)

    result = compare_clouds(clouds.ign_file, clouds.preproc_dir, **clouds.params)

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

    result = compare_clouds(clouds.ign_file, clouds.preproc_dir, **clouds.params, trajectory_nodata=nodata)

    assert result.without_trajectory == 30
    assert result.paired == clouds.n_points
    assert result.class_counts["IGN"][18] == 10
    for label in ("X capteur", "Y capteur", "Z capteur"):
        assert compute_statistics(result.differences[label])["n"] == clouds.n_points - 30
    assert compute_statistics(result.differences["Z capteur"])["bias"] == pytest.approx(-0.2)
    assert compute_statistics(result.differences["Z normalisé"])["n"] == clouds.n_points


def test_compare_clouds_ignores_the_inrae_copc_files(clouds):
    (clouds.preproc_dir / "south_preproc.copc.laz").touch()

    result = compare_clouds(clouds.ign_file, clouds.preproc_dir, **clouds.params)

    assert [path.name for path in result.inrae_files] == ["north_preproc.laz", "south_preproc.laz"]


# --- Extent and coverage ----------------------------------------------------------------------


def test_compare_clouds_partial_coverage(clouds, caplog):
    (clouds.preproc_dir / "north_preproc.laz").unlink()

    with caplog.at_level(logging.WARNING):
        result = compare_clouds(clouds.ign_file, clouds.preproc_dir, **clouds.params)

    assert result.coverage == pytest.approx(0.5, abs=0.01)
    assert clouds.tile in caplog.text


def test_compare_clouds_coverage_counts_overlapping_inrae_tiles_once(clouds):
    (clouds.preproc_dir / "north_preproc.laz").unlink()
    (clouds.preproc_dir / "copy_preproc.laz").write_bytes((clouds.preproc_dir / "south_preproc.laz").read_bytes())

    assert compare_clouds(clouds.ign_file, clouds.preproc_dir, **clouds.params).coverage == pytest.approx(
        0.5, abs=0.01
    )


def test_compare_clouds_without_inrae_cloud_raises(clouds):
    for path in clouds.preproc_dir.iterdir():
        path.unlink()

    with pytest.raises(FileNotFoundError, match=clouds.tile) as error:
        compare_clouds(clouds.ign_file, clouds.preproc_dir, **clouds.params)
    assert error.type is MissingInraeCloudError


def test_compare_clouds_point_outside_the_tile_raises_with_the_file_name(clouds, edit_cloud):
    def move_point(las):
        x = np.array(las.x)
        x[0] = 512990
        las.x = x

    edit_cloud(clouds.ign_file, move_point)

    with pytest.raises(ValueError, match=clouds.ign_file.name):
        compare_clouds(clouds.ign_file, clouds.preproc_dir, **clouds.params)


# --- Missing dimensions -----------------------------------------------------------------------


@pytest.mark.parametrize("producer, dimension", [("ign", "h_abg"), ("inrae", "Zref"), ("inrae", "Easting")])
def test_compare_clouds_missing_dimension_raises(clouds, edit_cloud, producer, dimension):
    path = clouds.ign_file if producer == "ign" else clouds.preproc_dir / "north_preproc.laz"
    edit_cloud(path, lambda las: las.remove_extra_dim(dimension))

    with pytest.raises(KeyError, match=rf"{dimension}.*{path.name}"):
        compare_clouds(clouds.ign_file, clouds.preproc_dir, **clouds.params)


# --- Parameters -------------------------------------------------------------------------------


def test_dimensions_from_config():
    dimensions = dimensions_from_config(
        [
            {"label": "X capteur", "ign": "X_sensor", "inrae": ["Easting"], "sensor": True},
            {"label": "H", "ign": "h_abg", "inrae": ["Z"]},
        ]
    )

    assert dimensions == [
        Dimension("X capteur", "X_sensor", ("Easting",), True),
        Dimension("H", "h_abg", ("Z",), False),
    ]


def test_compare_clouds_without_sensor_dimension(clouds, edit_cloud):
    def remove_trajectory(las):
        for name in ("X_sensor", "Y_sensor", "Z_sensor"):
            las[name] = np.zeros(len(las.points))

    edit_cloud(clouds.ign_file, remove_trajectory)
    params = clouds.params | {"dimensions": [Dimension("H", "h_abg", ("Z",))]}

    result = compare_clouds(clouds.ign_file, clouds.preproc_dir, **params)

    assert list(result.differences) == ["H"]
    assert result.without_trajectory == 0
    np.testing.assert_allclose(result.differences["H"], 0.5, atol=1e-6)


def test_compare_clouds_uses_the_altitude_parameters(clouds):
    # Pairing on the normalized height of both clouds: the IGN one is 0.5 m higher, so no point is paired
    params = clouds.params | {"ign_altitude": "h_abg", "inrae_altitude": "Z"}

    result = compare_clouds(clouds.ign_file, clouds.preproc_dir, **params)

    assert result.paired == 0


@pytest.mark.parametrize("n_bands", [1, 3, 7])
def test_compare_clouds_same_result_whatever_the_number_of_bands(clouds, n_bands):
    reference = compare_clouds(clouds.ign_file, clouds.preproc_dir, **clouds.params)

    result = compare_clouds(clouds.ign_file, clouds.preproc_dir, **clouds.params | {"n_bands": n_bands})

    assert (result.paired, result.total("IGN"), result.total("INRAE")) == (clouds.n_points,) * 3
    assert result.duplicates == reference.duplicates
    for label, value in _EXPECTED_DIFFERENCES.items():
        np.testing.assert_allclose(result.differences[label], value, atol=1e-6)


def test_compare_clouds_uses_the_tile_width(clouds, edit_cloud):
    def keep_north_west_quarter(las):
        x, y = np.array(las.x), np.array(las.y)
        las.points = las.points[(x < 513500) & (y > 6855500)]

    edit_cloud(clouds.ign_file, keep_north_west_quarter)

    result = compare_clouds(clouds.ign_file, clouds.preproc_dir, **clouds.params | {"tile_width": 500})

    assert result.extent == (513000, 6855500, 513500, 6856000)
    assert result.paired == result.total("IGN") == result.total("INRAE") > 0  # INRAE cropped to the 500 m tile


@pytest.mark.parametrize("tile_width, n_bands", [(1000, 0), (2000, 1), (50_000, 100)])
def test_compare_clouds_tile_or_band_too_large_raises(clouds, tile_width, n_bands):
    params = clouds.params | {"tile_width": tile_width, "n_bands": n_bands}

    with pytest.raises(ValueError, match="n_bands"):
        compare_clouds(clouds.ign_file, clouds.preproc_dir, **params)
