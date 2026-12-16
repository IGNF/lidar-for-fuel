import logging
from pathlib import Path

import numpy as np
import pytest
import rasterio

from lidar_for_fuel.compare import compare_rasters as module
from lidar_for_fuel.compare.compare_rasters import (
    MissingInraeRasterError,
    band_statistics,
    compare_rasters,
    get_tile_extent_from_name,
    match_rasters,
    select_bands,
)

TILE_WIDTH, MIN_SHARE, MIN_COVERAGE = 1000, 0.2, 0.99
COVERAGE = 999.75 * 996.75 / 1e6  # the kept INRAE rasters start 0.25 m east of the west edge of the tile
N_INSIDE = 99 * 99  # IGN pixels entirely inside the tile: the first column and the first row cross its edges


def _inrae_files(rasters):
    return sorted(rasters.pad_dir.glob("*_pad_1m.tif"))


def _match(rasters, ign_file=None):
    [match] = match_rasters([ign_file or rasters.ign_file], _inrae_files(rasters), TILE_WIDTH, MIN_SHARE)
    return match


def _compare(rasters, prefix="PAD_1_"):
    return compare_rasters(_match(rasters), band_prefix=prefix, min_coverage=MIN_COVERAGE)


@pytest.fixture
def count_open(monkeypatch):
    """Paths opened with rasterio.open in compare_rasters."""
    opened = []
    real_open = rasterio.open

    def spy(path, *args, **kwargs):
        opened.append(Path(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(module.rasterio, "open", spy)
    return opened


# --- Tile extent ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, extent",
    [
        ("Semis_2022_0485_6241_LA93_IGN69_pad_profile_1m.tif", (485000, 6240000, 486000, 6241000)),
        ("LHD_FXX_0513_6856_PTS_LAMB93_IGN69_pad_profile_1m.tif", (513000, 6855000, 514000, 6856000)),
    ],
)
def test_get_tile_extent_from_name(name, extent):
    assert get_tile_extent_from_name(Path(name), 1000) == extent


def test_get_tile_extent_from_name_without_tile_raises():
    with pytest.raises(ValueError, match="no_tile_pad_profile_1m.tif"):
        get_tile_extent_from_name(Path("no_tile_pad_profile_1m.tif"), 1000)


# --- Matching ---------------------------------------------------------------------------------


def test_match_rasters_keeps_the_rasters_that_cover_the_tile(rasters, caplog):
    with caplog.at_level(logging.INFO):
        match = _match(rasters)

    assert match.tile == rasters.tile
    assert match.extent == (513000, 6855000, 514000, 6856000)
    assert [path.name for path in match.inrae_files] == [
        "513000_6855497_pad_1m.tif",
        "513000_6855997_pad_1m.tif",
        "513500_6855497_pad_1m.tif",
        "513500_6855997_pad_1m.tif",
    ]
    assert match.left_out == [rasters.strip]
    assert match.coverage == pytest.approx(COVERAGE)
    assert match.areas[0] == pytest.approx((513000, 6855000, 513499.75, 6855496.75))
    assert "513000_6856497_pad_1m.tif" in caplog.text


def test_match_rasters_reads_the_inrae_headers_once(rasters, count_open):
    second = rasters.write_tile(515, 6856)
    count_open.clear()
    inrae_files = _inrae_files(rasters)

    matches = match_rasters([rasters.ign_file, second], inrae_files, TILE_WIDTH, MIN_SHARE)

    assert [m.tile for m in matches] == ["0513_6856", "0515_6856"]
    assert sorted(count_open) == inrae_files  # neither the IGN rasters nor an INRAE one twice
    assert [len(m.inrae_files) for m in matches] == [4, 4]


def test_match_rasters_tile_without_inrae_raster(rasters):
    ign_file = rasters.ign_dir / "Semis_2024_0600_6856_LA93_IGN69_pad_profile_1m.tif"

    match = _match(rasters, ign_file)

    assert (match.inrae_files, match.areas, match.coverage, match.left_out) == ([], [], 0, [])


def test_match_rasters_ignores_a_raster_that_only_touches_an_edge(rasters):
    rasters.write_raster(
        rasters.pad_dir / "514000_6855497_pad_1m.tif", 514000, 6855496.75, 50, 50, rasters.inrae_bands()
    )

    match = _match(rasters)

    assert len(match.inrae_files) == 4
    assert match.left_out == [rasters.strip]


# --- Bands ------------------------------------------------------------------------------------


def test_select_bands_by_prefix_whatever_the_case():
    descriptions = ("date", "PAD_1_0", "pad_1_1", "N_1_0", None, "Pad_1_2")

    assert select_bands(descriptions, "PAD_1_") == {"pad_1_0": 2, "pad_1_1": 3, "pad_1_2": 6}
    assert select_bands(descriptions, "") == {"date": 1, "pad_1_0": 2, "pad_1_1": 3, "n_1_0": 4, "pad_1_2": 6}


def test_compare_rasters_pairs_the_bands_by_name(rasters):
    result = _compare(rasters)

    # The other INRAE bands (date, N_1_0...) are neither compared nor reported
    assert result.bands == rasters.bands
    assert (result.ign_only, result.inrae_only) == ([], [])


def test_compare_rasters_band_on_one_side_only(rasters):
    rasters.write_tile(
        513,
        6856,
        ign=rasters.ign_bands(["PAD_1_0", "PAD_1_1", "PAD_1_59"]),
        inrae=rasters.inrae_bands(["PAD_1_0", "PAD_1_1", "PAD_1_4"]),
    )

    result = _compare(rasters)

    assert result.bands == ["PAD_1_0", "PAD_1_1"]
    assert result.ign_only == ["PAD_1_59"]
    assert result.inrae_only == ["pad_1_4"]
    assert set(result.values) == {"PAD_1_0", "PAD_1_1"}


def test_compare_rasters_compares_only_the_bands_of_every_kept_inrae_raster(rasters):
    path = rasters.pad_dir / "513500_6855497_pad_1m.tif"
    rasters.write_raster(path, 513499.75, 6855496.75, 50, 50, rasters.inrae_bands(["PAD_1_0", "PAD_1_1"]))

    result = _compare(rasters)

    assert result.bands == ["PAD_1_0", "PAD_1_1"]
    assert "PAD_1_2" not in result.values
    assert result.ign_only == ["PAD_1_2"]


def test_compare_rasters_reads_each_band_at_its_index_in_each_inrae_raster(rasters):
    # PAD_1_2 is one band earlier in this raster than in the others
    path = rasters.pad_dir / "513500_6855497_pad_1m.tif"
    rasters.write_raster(path, 513499.75, 6855496.75, 50, 50, rasters.inrae_bands(["PAD_1_0", "PAD_1_2"]))

    result = _compare(rasters)

    assert result.bands == ["PAD_1_0", "PAD_1_2"]
    s = band_statistics(*result.values["PAD_1_2"])
    assert (s["n"], s["pente"], s["ordonnee"]) == pytest.approx((N_INSIDE, 3, 2), rel=1e-4)


def test_compare_rasters_without_compared_band_logs_a_warning(rasters, caplog):
    with caplog.at_level(logging.WARNING):
        result = _compare(rasters, prefix="PAD_2_")

    assert result.bands == []
    assert caplog.messages == ["Tile 0513_6856: no band starting with PAD_2_ on both sides, nothing compared"]


def test_compare_rasters_reads_only_the_kept_rasters(rasters, count_open):
    match = _match(rasters)
    count_open.clear()

    compare_rasters(match, band_prefix="PAD_1_", min_coverage=MIN_COVERAGE)

    assert rasters.strip not in count_open


# --- Pixels -----------------------------------------------------------------------------------


def test_compare_rasters_compares_the_pixels_inside_the_tile(rasters):
    result = _compare(rasters)

    for band, name in enumerate(rasters.bands):
        ign, inrae = result.values[name]
        assert len(ign) == N_INSIDE, name
        s = band_statistics(ign, inrae)
        # INRAE = (band + 1) × IGN + band: any offset of the pixels would break the line
        assert s["pente"] == pytest.approx(band + 1, rel=1e-5), name
        assert s["ordonnee"] == pytest.approx(band, abs=1e-4), name
        assert s["r2"] == pytest.approx(1, rel=1e-6), name
    # Centres of the compared pixels: x from 513014.75 to 513994.75, y from 6855011.75 to 6855991.75
    ign = result.values["PAD_1_0"][0]
    assert ign.min() == pytest.approx(rasters.pixel_value(513014.75, 6855011.75, 0), abs=1e-5)
    assert ign.max() == pytest.approx(rasters.pixel_value(513994.75, 6855991.75, 0), abs=1e-5)


def test_compare_rasters_compares_a_pixel_once_when_two_inrae_rasters_overlap(rasters):
    # Over the 2 western INRAE rasters, 10 columns more to the east
    for path in rasters.pad_dir.glob("513000_*"):
        with rasterio.open(path) as src:
            left, top = src.bounds.left, src.bounds.top
        rasters.write_raster(path, left, top, 60, 50, rasters.inrae_bands())

    result = _compare(rasters)

    assert len(result.values["PAD_1_0"][0]) == N_INSIDE


def test_compare_rasters_leaves_out_nan_and_zero_on_both_sides(rasters):
    def zero_west(x, y, value):
        """0 on the first 3 columns inside the tile, NaN on the 2 next ones."""
        out = np.where(x < 513040, 0.0, value)
        return np.where((x > 513040) & (x < 513060), np.nan, out)

    ign = {
        name: (lambda x, y, b=b: zero_west(x, y, rasters.pixel_value(x, y, b))) for b, name in enumerate(rasters.bands)
    }
    inrae = rasters.inrae_bands()
    inrae["pad_1_1"] = lambda x, y: np.where(x < 513040, 0.0, 2 * rasters.pixel_value(x, y, 1) + 1)
    rasters.write_tile(513, 6856, ign=ign, inrae=inrae)

    result = _compare(rasters)

    # 0 on both sides only for PAD_1_1: its 3 columns are left out. The 0 of the IGN side alone are compared
    assert len(result.values["PAD_1_0"][0]) == 99 * (99 - 2)
    assert len(result.values["PAD_1_1"][0]) == 99 * (99 - 2 - 3)
    assert len(result.values["PAD_1_2"][0]) == 99 * (99 - 2)
    for ign, inrae in result.values.values():
        assert np.isfinite(ign).all() and np.isfinite(inrae).all()
        assert not ((ign == 0) & (inrae == 0)).any()


def test_compare_rasters_partial_coverage_is_logged(rasters, caplog):
    for path in rasters.pad_dir.glob("513500_*"):
        path.unlink()

    with caplog.at_level(logging.WARNING):
        result = _compare(rasters)

    assert result.coverage == pytest.approx(499.75 * 996.75 / 1e6)
    assert "The INRAE rasters cover only 49.81 % of the tile 0513_6856" in caplog.messages
    assert len(result.values["PAD_1_0"][0]) == 49 * 99


def test_compare_rasters_tile_without_inrae_raster_raises(rasters):
    match = _match(rasters, rasters.ign_dir / "Semis_2024_0600_6856_LA93_IGN69_pad_profile_1m.tif")

    with pytest.raises(MissingInraeRasterError, match="0600_6856") as error:
        compare_rasters(match, band_prefix="PAD_1_", min_coverage=MIN_COVERAGE)
    assert isinstance(error.value, FileNotFoundError)


# --- Grid -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "left, top, pixel, message",
    [
        (512999.75, 6855496.75, 5.0, "pixel size"),
        (512999.70, 6855496.75, 10.0, "not aligned"),
        (512999.75, 6855496.70, 10.0, "not aligned"),  # shifted in Y
    ],
)
def test_compare_rasters_other_grid_raises(rasters, left, top, pixel, message):
    path = rasters.pad_dir / "513000_6855497_pad_1m.tif"
    size = int(500 / pixel)
    rasters.write_raster(path, left, top, size, size, rasters.inrae_bands(), pixel=pixel)

    with pytest.raises(ValueError, match=rf"{path.name}.*{message}"):
        _compare(rasters)


@pytest.mark.parametrize("left", [512999.7505, 512999.7495])
def test_compare_rasters_shift_within_a_millimetre_is_accepted(rasters, left):
    path = rasters.pad_dir / "513000_6855497_pad_1m.tif"
    rasters.write_raster(path, left, 6855496.75, 50, 50, rasters.inrae_bands())

    assert len(_compare(rasters).values["PAD_1_0"][0]) == N_INSIDE


# --- Statistics -------------------------------------------------------------------------------


def test_band_statistics():
    ign = np.array([1.0, 2.0, 3.0, 4.0])
    inrae = 2 * ign + 1  # 3, 5, 7, 9

    s = band_statistics(ign, inrae)

    assert s["n"] == 4
    assert (s["moy_ign"], s["moy_inrae"]) == (2.5, 6.0)
    assert (s["min_ign"], s["min_inrae"], s["max_ign"], s["max_inrae"]) == (1, 3, 4, 9)
    assert s["biais"] == -3.5
    assert s["biais_relatif"] == pytest.approx(-3.5 / 6)
    assert s["mae"] == 3.5
    assert s["rmse"] == pytest.approx(np.sqrt(np.mean((ign - inrae) ** 2)))
    assert (s["pente"], s["ordonnee"], s["r2"]) == pytest.approx((2, 1, 1))


def test_band_statistics_r2_is_the_square_of_pearson():
    ign, inrae = np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 3.0, 2.0, 5.0])

    assert band_statistics(ign, inrae)["r2"] == pytest.approx(np.corrcoef(ign, inrae)[0, 1] ** 2)


@pytest.mark.parametrize(
    "ign, inrae",
    [([1.0], [2.0]), ([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]), ([1.0, 2.0, 3.0], [2.0, 2.0, 2.0])],
    ids=["n = 1", "constant IGN", "constant INRAE"],
)
def test_band_statistics_without_line(ign, inrae):
    s = band_statistics(np.array(ign), np.array(inrae))

    assert all(np.isnan(s[key]) for key in ("pente", "ordonnee", "r2"))
    assert not np.isnan(s["biais"])


def test_band_statistics_empty_band():
    s = band_statistics(np.empty(0), np.empty(0))

    assert s["n"] == 0
    assert all(np.isnan(value) for key, value in s.items() if key != "n")


def test_band_statistics_zero_inrae_mean():
    assert np.isnan(band_statistics(np.array([1.0, -1.0]), np.array([1.0, -1.0]))["biais_relatif"])


# --- INRAE names ------------------------------------------------------------------------------


def _renamed_inrae(rasters, name="PAD_1_1.NA"):
    """INRAE rasters whose band pad_1_1 is named `name`."""
    inrae = rasters.inrae_bands()
    inrae[name] = inrae.pop("pad_1_1")
    rasters.write_tile(513, 6856, inrae=inrae)


def test_compare_rasters_renames_the_inrae_bands(rasters):
    _renamed_inrae(rasters)

    result = compare_rasters(
        _match(rasters), band_prefix="PAD_1_", min_coverage=MIN_COVERAGE, inrae_names={"Pad_1_1.na": "PAD_1_1"}
    )

    assert result.bands == rasters.bands
    assert (result.ign_only, result.inrae_only) == ([], [])
    assert result.renamed == {"PAD_1_1.NA": "PAD_1_1"}
    s = band_statistics(*result.values["PAD_1_1"])
    assert (s["n"], s["pente"], s["ordonnee"]) == pytest.approx((N_INSIDE, 2, 1), rel=1e-5)


@pytest.mark.parametrize("inrae_names", [None, {}], ids=["no table", "empty table"])
def test_compare_rasters_without_inrae_names_pairs_the_names_as_they_are(rasters, inrae_names):
    _renamed_inrae(rasters)

    result = compare_rasters(_match(rasters), band_prefix="PAD_1_", min_coverage=MIN_COVERAGE, inrae_names=inrae_names)

    assert result.bands == ["PAD_1_0", "PAD_1_2"]
    assert (result.ign_only, result.inrae_only) == (["PAD_1_1"], ["PAD_1_1.NA"])
    assert result.renamed == {}


def test_compare_rasters_renaming_to_a_band_absent_from_the_ign_raster_is_not_listed(rasters):
    _renamed_inrae(rasters)

    result = compare_rasters(
        _match(rasters), band_prefix="PAD_1_", min_coverage=MIN_COVERAGE, inrae_names={"PAD_1_1.NA": "PAD_1_9"}
    )

    assert result.bands == ["PAD_1_0", "PAD_1_2"]
    assert (result.ign_only, result.inrae_only) == (["PAD_1_1"], ["PAD_1_1.NA"])
    assert result.renamed == {}


def test_compare_rasters_inrae_name_absent_is_not_renamed(rasters):
    result = compare_rasters(
        _match(rasters), band_prefix="PAD_1_", min_coverage=MIN_COVERAGE, inrae_names={"FL_k1.NA": "FL_k1"}
    )

    assert result.bands == rasters.bands
    assert result.renamed == {}


# --- Empty bands ------------------------------------------------------------------------------


def test_compare_rasters_no_empty_band(rasters):
    result = _compare(rasters)

    assert (result.empty_ign, result.empty_inrae) == ([], [])


def test_compare_rasters_bands_empty_on_one_side_or_both(rasters):
    def nan(x, y):
        return np.full(x.shape, np.nan)

    ign = rasters.ign_bands()
    ign["PAD_1_0"] = nan
    # Values only in the first column, which crosses the west edge of the tile: empty on the compared pixels
    ign["PAD_1_2"] = lambda x, y: np.where(x < 513000, 1.0, np.nan)
    inrae = rasters.inrae_bands()
    inrae["pad_1_0"] = inrae["pad_1_1"] = nan
    rasters.write_tile(513, 6856, ign=ign, inrae=inrae)

    result = _compare(rasters)

    assert result.bands == rasters.bands  # still compared
    assert result.empty_ign == ["PAD_1_0", "PAD_1_2"]
    assert result.empty_inrae == ["PAD_1_0", "PAD_1_1"]
    assert all(len(result.values[band][0]) == 0 for band in rasters.bands)


def test_compare_rasters_band_zero_on_both_sides_is_not_empty(rasters):
    # As the high PAD strata without vegetation: values at 0, not missing values
    def zero(x, y):
        return np.zeros(x.shape)

    ign, inrae = rasters.ign_bands(), rasters.inrae_bands()
    ign["PAD_1_2"] = inrae["pad_1_2"] = zero
    rasters.write_tile(513, 6856, ign=ign, inrae=inrae)

    result = _compare(rasters)

    assert "PAD_1_2" in result.bands
    assert (result.empty_ign, result.empty_inrae) == ([], [])
    assert len(result.values["PAD_1_2"][0]) == 0
