"""Non-regression on the PAD profiles of 1 m of the tile 0485_6241 (zone Z5_GQ), too heavy for the repository.

Set the environment variable LFF_COMPARE_PAD_DATA to the `data/lff` folder (with `ign/Z5_GQ` and `inrae/Z5_GQ`)
to run it.
"""

import os
from pathlib import Path

import pytest

from lidar_for_fuel.compare.compare_rasters import (
    band_statistics,
    compare_rasters,
    match_rasters,
)
from lidar_for_fuel.compare.report_rasters import write_report

_DATA = os.environ.get("LFF_COMPARE_PAD_DATA")


@pytest.mark.skipif(not _DATA, reason="LFF_COMPARE_PAD_DATA is not set")
def test_compare_pad_real_tile(tmp_path):
    ign_file = Path(_DATA) / "ign/Z5_GQ/Semis_2022_0485_6241_LA93_IGN69_pad_profile_1m.tif"
    inrae_files = sorted((Path(_DATA) / "inrae/Z5_GQ/pad_1m").glob("*_pad_1m.tif"))

    [match] = match_rasters([ign_file], inrae_files, 1000, 0.2)
    result = compare_rasters(match, band_prefix="PAD_1_", min_coverage=0.99)

    # The INRAE rasters (510 m) overlap: the others only touch a strip of the edges of the tile
    assert len(match.inrae_files) == 4
    assert [path.name for path in match.left_out] == [
        "485000_6241497_pad_1m.tif",
        "485500_6241497_pad_1m.tif",
        "486000_6240497_pad_1m.tif",
        "486000_6240997_pad_1m.tif",
        "486000_6241497_pad_1m.tif",
    ]
    assert match.coverage == pytest.approx(999.75 * 996.75 / 1e6)
    assert (len(result.bands), result.ign_only, result.inrae_only) == (60, [], [])
    s = band_statistics(*result.values["PAD_1_0"])
    assert s["n"] == 9_797
    # IGN PAD written raw since step 2 no longer caps it at 5, as R
    assert (s["moy_ign"], s["moy_inrae"]) == pytest.approx((0.8679, 0.8587), rel=1e-3)
    assert (s["pente"], s["r2"]) == pytest.approx((0.9927, 0.9993), rel=1e-3)
    s = band_statistics(*result.values["PAD_1_10"])
    assert s["n"] == 4_262
    assert s["r2"] == pytest.approx(0.9987, rel=1e-3)

    text = write_report(result, tmp_path, min_coverage=0.99).read_text(encoding="utf-8")
    assert "- Part de la dalle comparée : 99,650 %, couverte par les rasters INRAE gardés" in text
    assert "Attention" not in text
    assert "| PAD_1_0 | 9797 | 0,8679 | 0,8587 |" in text
