import numpy as np
import pytest
from matplotlib.figure import Figure

from lidar_for_fuel.compare.compare_rasters import compare_rasters, match_rasters
from lidar_for_fuel.compare.report_rasters import plot_density, write_report

MIN_COVERAGE = 0.99


def _result(rasters):
    inrae_files = sorted(rasters.pad_dir.glob("*_pad_1m.tif"))
    [match] = match_rasters([rasters.ign_file], inrae_files, 1000, 0.2)
    return compare_rasters(match, band_prefix="PAD_1_", min_coverage=MIN_COVERAGE)


@pytest.fixture
def figures(monkeypatch):
    """Figures given to `savefig`, which writes nothing."""
    figures = []
    monkeypatch.setattr(Figure, "savefig", lambda self, *args, **kwargs: figures.append(self))
    return figures


def _report(rasters, result=None):
    result = result or _result(rasters)
    report = write_report(
        result, rasters.output_dir, min_coverage=MIN_COVERAGE, name="pad", title="Étape 2 : profils PAD 1 m"
    )
    return report.read_text(encoding="utf-8")


def test_write_report(rasters):
    text = _report(rasters)

    folder = rasters.output_dir / rasters.tile
    assert sorted(path.name for path in folder.iterdir()) == [
        f"nuages_pad_{rasters.tile}.png",
        f"rapport_pad_{rasters.tile}.md",
    ]
    assert text.startswith(f"# Étape 2 : profils PAD 1 m — dalle {rasters.tile}\n")
    assert "- Dalle IGN : X 513000 → 514000, Y 6855000 → 6856000" in text
    assert "- Part de la dalle couverte par les rasters INRAE gardés : 99,650 %\n" in text
    assert f"- Raster IGN : `{rasters.ign_file.name}`" in text
    assert "- Rasters INRAE : `513000_6855497_pad_1m.tif`, `513000_6855997_pad_1m.tif`, " in text
    assert "écartés, car ils couvrent une trop petite part de la dalle : `513000_6856497_pad_1m.tif`" in text
    assert "Attention" not in text
    assert "- Bandes comparées : 3" in text
    assert "- IGN seul, non comparées : aucune" in text
    assert (
        "| Bande | n | Moy. IGN | Moy. INRAE | Min IGN | Min INRAE | Max IGN | Max INRAE | Biais | Biais relatif "
        "| MAE | RMSE | Pente | Ordonnée | R² |\n|" + "---|" * 15 + "\n" in text
    )
    # INRAE = IGN for PAD_1_0, INRAE = 2 × IGN + 1 for PAD_1_1
    assert (
        "| PAD_1_0 | 9801 | 0,5549 | 0,5549 | 0,01592 | 0,01592 | 1,094 | 1,094 | +0 | +0 % | 0 | 0 | 1 | +0 | 1 |"
        in text
    )
    assert (
        "| PAD_1_1 | 9801 | 1,555 | 4,11 | 1,016 | 3,032 | 2,094 | 5,188 | -2,555 | -62,17 % | 2,555 | 2,571 | 2 | +1 "
        "| 1 |" in text
    )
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
    assert "écartés, car ils couvrent une trop petite part de la dalle : aucun" in text
    assert "- IGN seul, non comparées : PAD_1_59" in text
    assert "- INRAE seul, non comparées : pad_1_4" in text
    assert "| PAD_1_59 |" not in text


def test_write_report_empty_band(rasters):
    result = _result(rasters)
    result.values["PAD_1_1"] = (np.empty(0, np.float32), np.empty(0, np.float32))

    text = _report(rasters, result)

    assert "| PAD_1_1 | 0 | — | — | — | — | — | — | — | — | — | — | — | — | — |" in text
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


def test_plot_density_several_rows_one_plot_per_band(rasters, tmp_path, figures):
    names = [f"PAD_1_{i}" for i in range(7)]  # more than a row, the last one is not full
    rasters.write_tile(513, 6856, ign=rasters.ign_bands(names), inrae=rasters.inrae_bands(names))

    plot_density(_result(rasters), tmp_path / "figure.png")

    assert [ax.get_title(loc="left") for ax in figures[0].axes] == [f"{name} (n = 9801)" for name in names]


def test_plot_density_ign_in_x_inrae_in_y_and_fitted_line(rasters, tmp_path, figures):
    result = _result(rasters)
    result.values["PAD_1_2"] = (np.ones(3, np.float32), np.ones(3, np.float32))  # constant: no fitted line

    plot_density(result, tmp_path / "figure.png")

    _, ax, constant = figures[0].axes
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("IGN", "INRAE")
    # INRAE = 2 × IGN + 1 for PAD_1_1
    identity, fit = ax.lines
    np.testing.assert_allclose(identity.get_ydata(), identity.get_xdata())
    np.testing.assert_allclose(fit.get_ydata(), 2 * np.asarray(fit.get_xdata()) + 1, rtol=1e-4)
    [mesh] = ax.collections
    edges = mesh.get_coordinates()
    centers = (edges[:-1, :-1] + edges[1:, 1:]) / 2
    counted = ~np.ma.getmaskarray(mesh.get_array()).reshape(centers.shape[:2])
    x, y = centers[counted].T
    cell = edges[0, 1, 0] - edges[0, 0, 0]
    assert len(x) > 1
    assert np.abs(y - (2 * x + 1)).max() <= 1.5 * cell  # the line crosses every cell with pixels
    assert len(constant.lines) == 1


def test_plot_density_single_pixel_stands_out_from_the_background(rasters, tmp_path, figures):
    result = _result(rasters)
    result.values["PAD_1_1"] = (np.array([0.0] * 500 + [1.0]), np.array([0.0] * 500 + [1.0]))  # an isolated pixel
    result.values["PAD_1_2"] = (np.array([0.0, 1.0]), np.array([0.0, 1.0]))  # isolated pixels only

    plot_density(result, tmp_path / "figure.png")

    for ax in figures[0].axes[1:]:
        [mesh] = ax.collections
        [[red, green, blue, alpha]] = mesh.to_rgba(np.array([1.0]))
        assert alpha == 1
        assert 0.2126 * red + 0.7152 * green + 0.0722 * blue < 0.85  # luminance: 1 for the white background


def test_write_report_without_renamed_nor_empty_band(rasters):
    text = _report(rasters)

    assert "- Vides côté IGN : aucune" in text
    assert "- Vides côté INRAE : aucune" in text
    assert "renommées" not in text  # no table of INRAE names: the PAD report is unchanged


def test_write_report_renamed_and_empty_bands(rasters):
    result = _result(rasters)
    result.renamed = {"FL_k1.NA": "FL_k1", "FL_k2.NA": "FL_k2"}
    result.empty_ign = ["PAD_1_2"]
    result.empty_inrae = ["PAD_1_1", "PAD_1_2"]
    for band in ("PAD_1_1", "PAD_1_2"):
        result.values[band] = (np.empty(0, np.float32), np.empty(0, np.float32))

    text = _report(rasters, result)

    assert "- Bandes INRAE renommées : `FL_k1.NA` → `FL_k1`, `FL_k2.NA` → `FL_k2`" in text
    assert "- Vides côté IGN : PAD_1_2" in text
    assert "- Vides côté INRAE : PAD_1_1, PAD_1_2" in text
    # Still in the table
    assert "| PAD_1_1 | 0 | — | — | — | — | — | — | — | — | — | — | — | — | — |" in text
    assert "| PAD_1_2 | 0 | — | — | — | — | — | — | — | — | — | — | — | — | — |" in text


def test_write_report_name_and_title(rasters):
    report = write_report(
        _result(rasters),
        rasters.output_dir,
        min_coverage=MIN_COVERAGE,
        name="metriques",
        title="Étape 3 : métriques de combustible",
    )

    assert report.name == f"rapport_metriques_{rasters.tile}.md"
    text = report.read_text(encoding="utf-8")
    assert text.startswith(f"# Étape 3 : métriques de combustible — dalle {rasters.tile}\n")
    assert f"](nuages_metriques_{rasters.tile}.png)" in text
