"""Non-regression on the tile 0513_6856 of the pilot area, too heavy for the repository (about 1.5 min).

Set the environment variable LFF_COMPARE_DATA to the `HE_IGN_Galaxy` folder to run it.
"""

import os
from pathlib import Path

import pytest

from lidar_for_fuel.compare.compare_clouds import (
    compare_clouds,
    compute_statistics,
    match_tiles,
)
from lidar_for_fuel.compare.report_clouds import write_report

_DATA = os.environ.get("LFF_COMPARE_DATA")


@pytest.mark.skipif(not _DATA, reason="LFF_COMPARE_DATA is not set")
def test_compare_clouds_real_tile(tmp_path, clouds_parameters):
    params, report_params = clouds_parameters
    tile_width, min_inrae_share = params.pop("tile_width"), params.pop("min_inrae_share")
    [match] = match_tiles(
        Path(_DATA) / "lidarexpress/novembre/preprocessed",
        Path(_DATA) / "R/2026-10-05_lffr_real-traj_lidarhd-mnt/preproc",
        tile_width,
        min_inrae_share,
        ["Semis_2024_0513_6856_LA93_IGN69.laz"],
    )
    result = compare_clouds(match, **params)

    assert (result.total("IGN"), result.total("INRAE"), result.paired) == (42_038_996, 42_043_683, 42_037_846)
    assert (len(match.inrae_files), len(match.left_out)) == (4, 5)
    assert result.without_trajectory == {"IGN": 0, "INRAE": 0}
    assert (result.class_counts["IGN"][18], result.class_counts["INRAE"][18]) == (3_137, 4_295)
    expected_mae = {
        "Position X du capteur": 0.103,
        "Position Y du capteur": 1.28e-4,
        "Position Z du capteur": 8.67e-5,
        "Z normalisé": 3.93e-3,
    }
    for label, mae in expected_mae.items():
        assert compute_statistics(result.differences[label])["mae"] == pytest.approx(mae, rel=0.01), label

    text = write_report(result, tmp_path, **report_params).read_text(encoding="utf-8")
    assert "| Points dans la partie comparée | 42038996 | 42043683 |" in text
    assert "- Nuage IGN : `Semis_2024_0513_6856_LA93_IGN69.laz`" in text
    assert "- Nuages INRAE : `513000_6855497_preproc.laz`, `513000_6855997_preproc.laz`, " in text
    assert "| Points sans trajectoire | 0 | 0 |" in text
