"""
Markdown report (in French) and density plots of the comparison of the rasters of an IGN tile with the INRAE
reference, band by band.
"""

from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.colors import ListedColormap, LogNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from lidar_for_fuel.compare.compare_rasters import RasterComparison, band_statistics
from lidar_for_fuel.compare.report_clouds import (
    _AXIS,
    _GRID,
    _TEXT,
    _TEXT_SECONDARY,
    _format_number,
    _format_percent,
)

_FIT = "#f47230"  # fitted line
_COLUMNS = 5  # density plots per row
# Number of pixels: "Blues" without its light end, so that an isolated pixel stands out from the white background
_DENSITY = ListedColormap(matplotlib.colormaps["Blues"](np.linspace(0.3, 1, 256)))


def _format_relative(value: float) -> str:
    """Relative value as a signed percentage, with a decimal comma."""
    return "—" if np.isnan(value) else f"{_format_number(100 * value, signed=True)} %"


def plot_density(result: RasterComparison, path: Path) -> bool:
    """Write the figure with one density plot per band with compared pixels: IGN in x, INRAE in y.

    Each plot shows the number of pixels on a log scale, the fitted line INRAE = pente × IGN + ordonnée and the
    line y = x.

    Args:
        result (RasterComparison): Result of the comparison.
        path (Path): PNG file to write.

    Returns:
        bool: False if no band has compared pixels: the figure is not written.
    """
    bands = [band for band in result.bands if len(result.values[band][0]) > 0]
    if not bands:
        return False
    n_rows = -(-len(bands) // _COLUMNS)
    n_columns = min(len(bands), _COLUMNS)
    fig = Figure(figsize=(3.4 * n_columns, 3.2 * n_rows + 0.4), layout="constrained")
    axes = list(fig.subplots(n_rows, n_columns, squeeze=False).flat)
    for ax, band in zip(axes, bands):
        ign, inrae = (values.astype(np.float64) for values in result.values[band])
        low, high = float(min(ign.min(), inrae.min())), float(max(ign.max(), inrae.max()))
        if high <= low:  # a single value
            low, high = low - 0.5, high + 0.5
        ax.hist2d(ign, inrae, bins=60, range=[[low, high], [low, high]], norm=LogNorm(), cmap=_DENSITY, cmin=1)
        ax.plot([low, high], [low, high], color=_AXIS, linestyle="--", linewidth=1)
        s = band_statistics(ign, inrae)
        if not np.isnan(s["pente"]):
            ax.plot(
                [low, high], [s["pente"] * low + s["ordonnee"], s["pente"] * high + s["ordonnee"]], color=_FIT, lw=2
            )
        ax.set_xlim(low, high)
        ax.set_ylim(low, high)
        ax.set_title(f"{band} (n = {s['n']})", loc="left", color=_TEXT, fontsize=10)
        ax.set_xlabel("IGN", color=_TEXT_SECONDARY)
        ax.set_ylabel("INRAE", color=_TEXT_SECONDARY)
        ax.grid(color=_GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color(_AXIS)
        ax.tick_params(colors=_TEXT_SECONDARY, length=0, labelsize=8)
    for ax in axes[len(bands) :]:
        ax.remove()
    fig.legend(
        handles=[
            Line2D([], [], color=_FIT, lw=2, label="Droite ajustée INRAE = pente × IGN + ordonnée"),
            Line2D([], [], color=_AXIS, linestyle="--", lw=1, label="INRAE = IGN"),
        ],
        loc="outside upper left",
        ncols=2,
        frameon=False,
        labelcolor=_TEXT,
    )
    fig.savefig(path, dpi=110)
    return True


def write_report(result: RasterComparison, output_dir: Path, min_coverage: float, name: str, title: str) -> Path:
    """Write the report of a tile and its figure in `output_dir/<tile>/`.

    Args:
        result (RasterComparison): Result of the comparison.
        output_dir (Path): Output directory.
        min_coverage (float): Share of the tile (0 to 1) below which the report warns of a partial INRAE coverage.
        name (str): Name of the compared product in the file names.
        title (str): Title of the report, before the tile.

    Returns:
        Path: the report, `rapport_<name>_<tile>.md`.
    """
    folder = output_dir / result.tile
    folder.mkdir(parents=True, exist_ok=True)
    figure = folder / f"nuages_{name}_{result.tile}.png"
    has_figure = plot_density(result, figure)

    xmin, ymin, xmax, ymax = result.extent
    lines = [
        f"# {title} — dalle {result.tile}",
        "",
        f"- Produit le {datetime.now():%Y-%m-%d %H:%M:%S}",
        f"- Dalle IGN : X {xmin} → {xmax}, Y {ymin} → {ymax}",
        f"- Part de la dalle couverte par les rasters INRAE gardés : {_format_percent(result.coverage, 1)}",
        f"- Raster IGN : `{result.ign_file.name}`",
        f"- Rasters INRAE : {', '.join(f'`{path.name}`' for path in result.inrae_files)}",
        "- Rasters INRAE écartés, car ils couvrent une trop petite part de la dalle : "
        + (", ".join(f"`{path.name}`" for path in result.left_out) or "aucun"),
        "",
    ]
    if result.coverage < min_coverage:
        covered = _format_percent(result.coverage, 1)
        lines += [f"> **Attention :** les rasters INRAE ne couvrent que {covered} de la dalle IGN.", ""]
    lines += [
        "## Bandes",
        "",
        f"- Bandes comparées : {len(result.bands)}",
        f"- IGN seul, non comparées : {', '.join(result.ign_only) or 'aucune'}",
        f"- INRAE seul, non comparées : {', '.join(result.inrae_only) or 'aucune'}",
    ]
    if result.renamed:
        renamed = ", ".join(f"`{inrae}` → `{ign}`" for inrae, ign in result.renamed.items())
        lines.append(f"- Bandes INRAE renommées : {renamed}")
    lines += [
        f"- Vides côté IGN : {', '.join(result.empty_ign) or 'aucune'}",
        f"- Vides côté INRAE : {', '.join(result.empty_inrae) or 'aucune'}",
        "",
        "Bande vide d'un côté : aucune valeur de ce côté sur la part de la dalle couverte par les rasters INRAE "
        "gardés. Elle reste dans le tableau, avec n = 0.",
        "",
        "## Statistiques par bande",
        "",
        "| Bande | n | Moy. IGN | Moy. INRAE | Min IGN | Min INRAE | Max IGN | Max INRAE | Biais | Biais relatif "
        "| MAE | RMSE | Pente | Ordonnée | R² |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for band in result.bands:
        s = band_statistics(*result.values[band])
        lines.append(
            f"| {band} | {s['n']} | {_format_number(s['moy_ign'])} | {_format_number(s['moy_inrae'])} "
            f"| {_format_number(s['min_ign'])} | {_format_number(s['min_inrae'])} "
            f"| {_format_number(s['max_ign'])} | {_format_number(s['max_inrae'])} "
            f"| {_format_number(s['biais'], signed=True)} | {_format_relative(s['biais_relatif'])} "
            f"| {_format_number(s['mae'])} | {_format_number(s['rmse'])} | {_format_number(s['pente'])} "
            f"| {_format_number(s['ordonnee'], signed=True)} | {_format_number(s['r2'])} |"
        )
    lines += [
        "",
        "Pixels comparés : entièrement dans la dalle IGN et dans la partie d'un raster INRAE gardé, valides dans "
        "les deux rasters, hors pixels à 0 des deux côtés. Biais = moyenne(IGN − INRAE), biais relatif = biais / "
        "Moy. INRAE. Droite ajustée : INRAE = pente × IGN + ordonnée. R² : carré du coefficient de corrélation de "
        "Pearson. « — » : n = 0, ou, pour la pente, l'ordonnée et le R², n < 2 ou une bande constante.",
        "",
    ]
    if has_figure:
        lines += [
            "## Nuages de densité",
            "",
            f"![Nuages de densité IGN / INRAE]({figure.name})",
            "",
            "Nombre de pixels en échelle logarithmique. Les bandes sans pixel comparé n'ont pas de nuage.",
            "",
        ]

    report = folder / f"rapport_{name}_{result.tile}.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    return report
