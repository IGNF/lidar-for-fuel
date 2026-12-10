"""Non-regression on the fuel metrics of the tile 0485_6241 (zone Z5_GQ), too heavy for the repository.

Set the environment variable LFF_COMPARE_PAD_DATA to the `data/lff` folder (with `ign/Z5_GQ` and `inrae/Z5_GQ`)
to run it.
"""

import os
from pathlib import Path

import pytest

from lidar_for_fuel.compare.compare_rasters import compare_rasters, match_rasters
from lidar_for_fuel.compare.report_rasters import write_report

_DATA = os.environ.get("LFF_COMPARE_PAD_DATA")


@pytest.mark.skipif(not _DATA, reason="LFF_COMPARE_PAD_DATA is not set")
def test_compare_fuel_metrics_real_tile(tmp_path):
    ign_file = Path(_DATA) / "ign/Z5_GQ/Semis_2022_0485_6241_LA93_IGN69_fuel_metrics.tif"
    inrae_files = sorted((Path(_DATA) / "inrae/Z5_GQ/fuel_metrics").glob("*_fuel_metrics.tif"))

    [match] = match_rasters([ign_file], inrae_files, 1000, 0.2)
    result = compare_rasters(
        match, band_prefix="", min_coverage=0.99, inrae_names={"FL_k1.NA": "FL_k1", "FL_k2.NA": "FL_k2"}
    )

    # The INRAE rasters (510 m) overlap: the others only touch a strip of the edges of the tile
    assert len(match.inrae_files) == 4
    assert match.coverage == pytest.approx(999.75 * 996.75 / 1e6)
    assert (len(result.bands), result.ign_only, result.inrae_only) == (45, [], [])
    assert {"FL_k1", "FL_k2"} <= set(result.bands)
    assert result.renamed == {"FL_k1.NA": "FL_k1", "FL_k2.NA": "FL_k2"}

    text = write_report(
        result, tmp_path, min_coverage=0.99, name="metriques", title="Étape 3 : métriques de combustible"
    ).read_text(encoding="utf-8")
    assert "- Part de la dalle comparée : 99,650 %, couverte par les rasters INRAE gardés" in text
    assert "- Bandes comparées : 45" in text
    assert "- IGN seul, non comparées : aucune" in text
    assert "- INRAE seul, non comparées : aucune" in text
    assert "- Bandes INRAE renommées : `FL_k1.NA` → `FL_k1`, `FL_k2.NA` → `FL_k2`" in text
