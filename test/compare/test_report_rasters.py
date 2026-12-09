import numpy as np

from lidar_for_fuel.compare.compare_rasters import compare_rasters, match_rasters
from lidar_for_fuel.compare.report_rasters import plot_density, write_report

MIN_COVERAGE = 0.99


def _result(rasters):
    inrae_files = sorted(rasters.pad_dir.glob("*_pad_1m.tif"))
    [match] = match_rasters([rasters.ign_file], inrae_files, 1000, 0.2)
    return compare_rasters(match, band_prefix="PAD_1_", min_coverage=MIN_COVERAGE)


def _report(rasters, result=None):
    result = result or _result(rasters)
    return write_report(result, rasters.output_dir, min_coverage=MIN_COVERAGE).read_text(encoding="utf-8")


def test_write_report(rasters):
    text = _report(rasters)

    folder = rasters.output_dir / rasters.tile
    assert sorted(path.name for path in folder.iterdir()) == [
        f"nuages_pad_{rasters.tile}.png",
        f"rapport_pad_{rasters.tile}.md",
    ]
    assert text.startswith(f"# Étape 2 : profils PAD 1 m — dalle {rasters.tile}\n")
    assert "- Dalle IGN : X 513000 → 514000, Y 6855000 → 6856000" in text
    assert "- Part de la dalle comparée : 99,650 %, couverte par les rasters INRAE gardés" in text
    assert f"- Raster IGN : `{rasters.ign_file.name}`" in text
    assert "- Rasters INRAE : `513000_6855497_pad_1m.tif`, `513000_6855997_pad_1m.tif`, " in text
    assert "ne touchent qu'une bande du bord de la dalle : `513000_6856497_pad_1m.tif`" in text
    assert "Attention" not in text
    assert "- Bandes comparées : 3" in text
    assert "- IGN seul, non comparées : aucune" in text
    assert "| Bande | n | Moy. IGN | Moy. INRAE | Biais | Biais relatif | MAE | RMSE | Pente | Ordonnée | R² |" in text
    # INRAE = IGN for PAD_1_0, INRAE = 2 × IGN + 1 for PAD_1_1
    assert "| PAD_1_0 | 9801 | 0,5549 | 0,5549 | +0 | +0 % | 0 | 0 | 1 | +0 | 1 |" in text
    assert "| PAD_1_1 | 9801 | 1,555 | 4,11 | -2,555 | -62,17 % | 2,555 | 2,571 | 2 | +1 | 1 |" in text
    assert f"![Nuages de densité IGN / INRAE](nuages_pad_{rasters.tile}.png)" in text


def test_write_report_band_on_one_side_and_partial_coverage(rasters):
    rasters.write_tile(
        513,
        6856,
        ign=rasters.ign_bands(["PAD_1_0", "PAD_1_59"]),
        inrae=rasters.inrae_bands(["PAD_1_0", "PAD_1_4"]),
    )
    for path in rasters.pad_dir.glob("513500_*"):
        path.unlink()
    rasters.strip.unlink()

    text = _report(rasters)

    assert "> **Attention :** les rasters INRAE ne couvrent que 49,813 % de la dalle IGN." in text
    assert "ne touchent qu'une bande du bord de la dalle : aucun" in text
    assert "- IGN seul, non comparées : PAD_1_59" in text
    assert "- INRAE seul, non comparées : pad_1_4" in text
    assert "| PAD_1_59 |" not in text


def test_write_report_empty_band(rasters):
    result = _result(rasters)
    result.values["PAD_1_1"] = (np.empty(0, np.float32), np.empty(0, np.float32))

    text = _report(rasters, result)

    assert "| PAD_1_1 | 0 | — | — | — | — | — | — | — | — | — |" in text
    assert f"](nuages_pad_{rasters.tile}.png)" in text


def test_write_report_without_compared_pixel_has_no_figure(rasters):
    result = _result(rasters)
    result.values = {band: (np.empty(0, np.float32), np.empty(0, np.float32)) for band in result.bands}

    text = _report(rasters, result)

    assert [path.name for path in (rasters.output_dir / rasters.tile).iterdir()] == [f"rapport_pad_{rasters.tile}.md"]
    assert "Nuages de densité" not in text


def test_plot_density_one_plot_per_band_with_pixels(rasters, tmp_path, monkeypatch):
    result = _result(rasters)
    result.values["PAD_1_1"] = (np.empty(0, np.float32), np.empty(0, np.float32))
    result.values["PAD_1_2"] = (np.ones(3, np.float32), np.ones(3, np.float32))  # constant: no fitted line
    titles = []
    monkeypatch.setattr(
        "matplotlib.axes.Axes.set_title", lambda ax, label, *args, **kwargs: titles.append(label), raising=True
    )

    assert plot_density(result, tmp_path / "figure.png")

    assert titles == ["PAD_1_0 (n = 9801)", "PAD_1_2 (n = 3)"]
    assert (tmp_path / "figure.png").stat().st_size > 0
