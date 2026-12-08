import re

import numpy as np
import pytest
from matplotlib.figure import Figure

from lidar_for_fuel.compare.compare_clouds import Dimension
from lidar_for_fuel.compare.report_clouds import plot_histograms, write_report


def _report(clouds):
    result = clouds.compare(**clouds.params)
    return write_report(result, clouds.output_dir, **clouds.report_params).read_text(encoding="utf-8")


def test_write_report(clouds):
    text = _report(clouds)

    folder = clouds.output_dir / clouds.tile
    assert sorted(path.name for path in folder.iterdir()) == [
        f"histogrammes_nuages_{clouds.tile}.png",
        f"rapport_nuages_{clouds.tile}.md",
    ]
    assert f"](histogrammes_nuages_{clouds.tile}.png)" in text
    assert "| Points appariés | 2000 (100,000 %) | 2000 (100,000 %) |" in text
    assert "| Dimension | Calcul | n | Biais | MAE | RMSE |" in text
    assert "| Z capteur | Z_sensor (IGN) − Elevation ou Z_sensor (INRAE) | 2000 | -0,2 | 0,2 | 0,2 |" in text
    assert "| 18 | 10 | 10 | +0 |" in text
    assert "Classe 18 : présente dans les deux nuages." in text
    assert "Attention" not in text
    assert re.search(r"- Part de la dalle comparée : 99,9\d\d %, couverte par les dalles INRAE gardées", text)
    assert "écartées" not in text


def test_write_report_lists_the_inrae_clouds_left_out(clouds, write_cloud):
    extra = {name: np.ones(2) for name in ("Easting", "Northing", "Elevation")} | {"Zref": np.array([300, 301])}
    write_cloud(
        clouds.preproc_inrae_dir / "strip_preproc.laz", [513000, 514000], [6855995, 6856000], [1, 1], [5, 5], extra
    )

    text = _report(clouds)

    assert "- Dalles INRAE écartées, chacune sous 20 % de la dalle : `strip_preproc.laz`" in text


def test_write_report_different_counts(clouds, edit_cloud):
    def edit_ign(las):
        for name in ("X", "Y", "Z"):
            values = np.array(las[name])
            values[21] = values[20]  # duplicate
            if name == "Z":
                values[30] += 100  # unpaired
            las[name] = values
        las.points = las.points[5:]  # 5 points only in the INRAE cloud

    def add_class_6(las):
        classes = np.array(las.classification)
        classes[np.flatnonzero(classes == 5)[:3]] = 6
        las.classification = classes

    edit_cloud(clouds.ign_file, edit_ign)
    edit_cloud(clouds.preproc_inrae_dir / "north_preproc.laz", add_class_6)

    lines = _report(clouds).splitlines()

    assert "| Points dans la partie comparée | 1995 | 2000 |" in lines
    assert "| Points appariés | 1992 (99,850 %) | 1992 (99,600 %) |" in lines
    assert "| Points non appariés | 1 | 7 |" in lines
    assert "| Points en double, non appariés | 2 | 1 |" in lines
    assert "| 6 | 0 | 3 | -3 |" in lines
    assert "| **Total** | 1995 | 2000 | -5 |" in lines


def test_write_report_statistics(clouds, edit_cloud):
    def spread_heights(las):
        # The differences with INRAE go from -0.4 to 1.599 m, every mm
        las["h_abg"] = np.array(las["h_abg"]) - 0.9 + np.arange(clouds.n_points) / 1000

    edit_cloud(clouds.ign_file, spread_heights)

    row = "| Z normalisé | h_abg (IGN) − Z (INRAE) | 2000 | +0,5995 | 0,6797 | 0,8323 |"
    assert row in _report(clouds).splitlines()


def test_plot_histograms(clouds, monkeypatch, tmp_path):
    result = clouds.compare(**clouds.params)
    centers = [0.1, -0.2, 0.3, 0.5]
    for dimension, center in zip(result.dimensions, centers):
        # 0.5 % of the differences are far from the others
        result.differences[dimension.label] = np.append(np.linspace(center - 0.01, center + 0.01, 995), [100] * 5)
    figures = []
    monkeypatch.setattr(Figure, "savefig", lambda self, *args, **kwargs: figures.append(self))

    plot_histograms(result, tmp_path / "figure.png")

    assert len(figures[0].axes) == len(result.dimensions)
    for ax, dimension, center in zip(figures[0].axes, result.dimensions, centers):
        label = dimension.label
        assert ax.get_title(loc="left").startswith(label)
        middles = [bar.get_x() + bar.get_width() / 2 for bar in ax.patches]
        heights = [bar.get_height() for bar in ax.patches]
        assert np.average(middles, weights=heights) == pytest.approx(center, abs=0.02)
        assert sum(heights) == pytest.approx(99)
        limit = np.percentile(np.abs(result.differences[label]), 99)
        assert ax.patches[0].get_x() == pytest.approx(-limit)
        assert ax.patches[-1].get_x() + ax.patches[-1].get_width() == pytest.approx(limit)


def test_write_report_partial_coverage(clouds):
    (clouds.preproc_inrae_dir / "north_preproc.laz").unlink()

    text = _report(clouds)

    assert re.search(r"> \*\*Attention :\*\* les dalles INRAE ne couvrent que (49|50),\d+ % de la dalle IGN", text)


def test_write_report_points_without_trajectory(clouds, edit_cloud):
    def remove_trajectory(las):
        for name in ("X_sensor", "Y_sensor", "Z_sensor"):
            las[name] = np.zeros(len(las.points))

    edit_cloud(clouds.ign_file, remove_trajectory)

    text = _report(clouds)

    assert "| Points sans trajectoire | 2000 | — |" in text
    assert "| X capteur | X_sensor (IGN) − Easting ou X_sensor (INRAE) | 0 | — | — | — |" in text
    assert "| Z normalisé | h_abg (IGN) − Z (INRAE) | 2000 | +0,5 |" in text


@pytest.mark.parametrize("missing", [["IGN"], ["INRAE"], ["IGN", "INRAE"]])
def test_write_report_says_where_class_18_is_missing(clouds, edit_cloud, missing):
    def remove_class_18(las):
        las.classification = np.full(len(las.points), 5)

    if "IGN" in missing:
        edit_cloud(clouds.ign_file, remove_class_18)
    if "INRAE" in missing:
        for path in clouds.preproc_inrae_dir.iterdir():
            edit_cloud(path, remove_class_18)

    assert f"Classe 18 : **absente** côté {' et '.join(missing)}." in _report(clouds)


def test_plot_histograms_odd_number_of_dimensions(clouds, monkeypatch, tmp_path):
    params = clouds.params | {"dimensions": clouds.params["dimensions"][:3]}
    result = clouds.compare(**params)
    figures = []
    monkeypatch.setattr(Figure, "savefig", lambda self, *args, **kwargs: figures.append(self))

    plot_histograms(result, tmp_path / "figure.png")

    assert [ax.get_title(loc="left") for ax in figures[0].axes] == [
        "X capteur (X_sensor)",
        "Y capteur (Y_sensor)",
        "Z capteur (Z_sensor)",
    ]


def test_write_report_uses_the_parameters(clouds):
    params = clouds.params | {"dimensions": [Dimension("Hauteur", "h_abg", ("Z",))]}
    result = clouds.compare(**params)

    text = write_report(result, clouds.output_dir, min_coverage=1.01, min_inrae_share=0.2, outlier_class=5).read_text(
        encoding="utf-8"
    )

    assert "| Hauteur | h_abg (IGN) − Z (INRAE) | 2000 | +0,5 |" in text
    assert "| X capteur" not in text
    assert "> **Attention :** les dalles INRAE ne couvrent que" in text  # below min_coverage = 101 %
    assert "Classe 5 : présente dans les deux nuages." in text
