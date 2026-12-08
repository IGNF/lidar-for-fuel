"""Non-regression on the tile 0513_6856 of the pilot area, too heavy for the repository (about 4 min).

Set the environment variable LFF_COMPARE_DATA to the `HE_IGN_Galaxy` folder to run it.
"""

import os
from pathlib import Path

import pytest

from lidar_for_fuel.compare.compare_clouds import compare_clouds, compute_statistics
from lidar_for_fuel.compare.report_clouds import write_report

_DATA = os.environ.get("LFF_COMPARE_DATA")


@pytest.mark.skipif(not _DATA, reason="LFF_COMPARE_DATA is not set")
def test_compare_clouds_real_tile(tmp_path, clouds_parameters):
    params, report_params = clouds_parameters
    result = compare_clouds(
        Path(_DATA) / "lidarexpress/novembre/preprocessed/Semis_2024_0513_6856_LA93_IGN69.laz",
        Path(_DATA) / "R/2026-10-05_lffr_real-traj_lidarhd-mnt/preproc",
        **params,
    )

    assert (result.total("IGN"), result.total("INRAE"), result.paired) == (42_154_899, 42_159_914, 42_153_749)
    assert len(result.inrae_files) == 9
    assert (result.class_counts["IGN"][18], result.class_counts["INRAE"][18]) == (3_203, 4_392)
    expected_mae = {"X capteur": 0.103, "Y capteur": 1.28e-4, "Z capteur": 8.67e-5, "Z normalisé": 3.93e-3}
    for label, mae in expected_mae.items():
        assert compute_statistics(result.differences[label])["mae"] == pytest.approx(mae, rel=0.01), label

    text = write_report(result, tmp_path, **report_params).read_text(encoding="utf-8")
    assert "| Points dans la dalle | 42154899 | 42159914 |" in text
    assert "9 dalles" in text
    assert "Classe 18 : présente dans les deux nuages." in text
