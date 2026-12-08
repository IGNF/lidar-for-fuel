"""
Markdown report (in French) and histograms of the comparison of the preprocessed point clouds
(step 1) of an IGN tile with the INRAE reference.
"""

from datetime import datetime
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from lidar_for_fuel.compare.compare_clouds import CloudComparison, compute_statistics

_BAR, _TEXT, _TEXT_SECONDARY, _GRID, _AXIS = "#257de0", "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def _format_number(value: float, signed: bool = False) -> str:
    """Four significant digits, with a decimal comma."""
    if np.isnan(value):
        return "—"
    return f"{value:{'+' if signed else ''}.4g}".replace(".", ",")


def _format_percent(part: float, total: float) -> str:
    return f"{100 * part / total:.3f} %".replace(".", ",") if total else "—"


def plot_histograms(result: CloudComparison, path: Path) -> None:
    """Write the figure with one histogram per dimension, limited to the 99 % smallest differences.

    Args:
        result (CloudComparison): Result of the comparison.
        path (Path): PNG file to write.
    """
    n_rows = -(-len(result.dimensions) // 2)  # two histograms per row
    fig = Figure(figsize=(11, 3.5 * n_rows), layout="constrained")
    axes = list(fig.subplots(n_rows, 2, squeeze=False).flat)
    for ax, dimension in zip(axes, result.dimensions):
        d = result.differences[dimension.label]
        d = d[np.isfinite(d)]
        ax.set_title(f"{dimension.label} ({dimension.ign})", loc="left", color=_TEXT, fontsize=11)
        ax.set_xlabel("Différence IGN − INRAE (m)", color=_TEXT_SECONDARY)
        ax.set_ylabel("Part des points (%)", color=_TEXT_SECONDARY)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=_GRID, linewidth=0.8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(_AXIS)
        ax.tick_params(colors=_TEXT_SECONDARY, length=0)
        ax.ticklabel_format(axis="x", style="sci", scilimits=(-3, 3))
        if len(d) == 0:
            continue
        limit = float(np.percentile(np.abs(d), 99)) or 1e-6
        counts, edges = np.histogram(d, bins=60, range=(-limit, limit))
        ax.bar(
            edges[:-1],
            100 * counts / len(d),
            width=np.diff(edges),
            align="edge",
            color=_BAR,
            edgecolor="white",
            lw=0.5,
        )
    for ax in axes[len(result.dimensions) :]:  # the empty panel of an odd number of dimensions
        ax.remove()
    fig.savefig(path, dpi=130)


def write_report(
    result: CloudComparison, output_dir: Path, min_coverage: float, min_inrae_share: float, outlier_class: int
) -> Path:
    """Write the report of a tile and its figure in `output_dir/<tile>/`.

    Args:
        result (CloudComparison): Result of the comparison.
        output_dir (Path): Output directory.
        min_coverage (float): Share of the tile (0 to 1) below which the report warns of a partial INRAE coverage.
        min_inrae_share (float): Share of the tile (0 to 1) under which an INRAE cloud was left out.
        outlier_class (int): Class that must be present in both clouds; the report says on which side it is missing.

    Returns:
        Path: the report, `rapport_nuages_<tile>.md`.
    """
    folder = output_dir / result.tile
    folder.mkdir(parents=True, exist_ok=True)
    figure = folder / f"histogrammes_nuages_{result.tile}.png"
    plot_histograms(result, figure)

    xmin, ymin, xmax, ymax = result.extent
    n_ign, n_inrae = result.total("IGN"), result.total("INRAE")
    lines = [
        f"# Étape 1 : nuages prétraités — dalle {result.tile}",
        "",
        f"- Produit le {datetime.now():%Y-%m-%d %H:%M:%S}",
        f"- Dalle IGN : X {xmin} → {xmax}, Y {ymin} → {ymax}",
        f"- Part de la dalle comparée : {_format_percent(result.coverage, 1)}, couverte par les dalles INRAE gardées",
        f"- Nuage IGN : `{result.ign_file}`",
        f"- Nuages INRAE : {len(result.inrae_files)} dalles de `{result.inrae_files[0].parent}`",
    ]
    if result.left_out:
        lines.append(
            f"- Dalles INRAE écartées, chacune sous {_format_number(100 * min_inrae_share)} % de la dalle : "
            + ", ".join(f"`{path.name}`" for path in result.left_out)
        )
    lines.append("")
    if result.coverage < min_coverage:
        covered = _format_percent(result.coverage, 1)
        lines += [f"> **Attention :** les dalles INRAE ne couvrent que {covered} de la dalle IGN.", ""]
    lines += [
        "## Points",
        "",
        "| Indicateur | IGN | INRAE |",
        "|---|---|---|",
        f"| Points dans la partie comparée | {n_ign} | {n_inrae} |",
        f"| Points appariés | {result.paired} ({_format_percent(result.paired, n_ign)}) "
        f"| {result.paired} ({_format_percent(result.paired, n_inrae)}) |",
        f"| Points non appariés | {result.unpaired('IGN')} | {result.unpaired('INRAE')} |",
        f"| Points en double, non appariés | {result.duplicates['IGN']} | {result.duplicates['INRAE']} |",
        f"| Points sans trajectoire | {result.without_trajectory} | — |",
        "",
        "Deux points sont appariés quand X, Y et l'altitude réelle sont égaux au centimètre. Un point est en double "
        "quand plusieurs points du nuage IGN ou du nuage INRAE ont sa position.",
        "",
        "Les points IGN sans trajectoire sont exclus des statistiques et des histogrammes du capteur.",
        "",
        "## Différences IGN − INRAE sur les points appariés (m)",
        "",
        "| Dimension | Calcul | n | Biais | MAE | RMSE | p1 | p99 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for dimension in result.dimensions:
        s = compute_statistics(result.differences[dimension.label])
        lines.append(
            f"| {dimension.label} | {dimension.ign} (IGN) − {' ou '.join(dimension.inrae)} (INRAE) | {s['n']} "
            f"| {_format_number(s['biais'], signed=True)} | {_format_number(s['mae'])} | {_format_number(s['rmse'])} "
            f"| {_format_number(s['p1'], signed=True)} | {_format_number(s['p99'], signed=True)} |"
        )
    lines += [
        "",
        f"![Histogrammes des différences]({figure.name})",
        "",
        "Chaque histogramme montre les 99 % de points dont l'écart est le plus faible.",
        "",
        "## Points par classe",
        "",
        "| Classe | IGN | INRAE | IGN − INRAE |",
        "|---|---|---|---|",
    ]
    ign_counts, inrae_counts = result.class_counts["IGN"], result.class_counts["INRAE"]
    for c in np.flatnonzero(ign_counts + inrae_counts):
        lines.append(f"| {c} | {ign_counts[c]} | {inrae_counts[c]} | {ign_counts[c] - inrae_counts[c]:+d} |")
    lines.append(f"| **Total** | {n_ign} | {n_inrae} | {n_ign - n_inrae:+d} |")
    missing = [producer for producer, counts in result.class_counts.items() if counts[outlier_class] == 0]
    status = f"**absente** côté {' et '.join(missing)}" if missing else "présente dans les deux nuages"
    lines += ["", f"Classe {outlier_class} : {status}.", ""]

    report = folder / f"rapport_nuages_{result.tile}.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    return report
