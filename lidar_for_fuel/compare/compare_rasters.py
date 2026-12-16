"""
Comparison of the rasters of an IGN tile with the INRAE reference, band by band: the INRAE rasters that cover
the tile are read on the IGN grid, then each band of the same name is compared pixel by pixel.
Used for the PAD profiles (step 2) and the fuel metrics (step 3).
"""

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
import shapely
from rasterio.windows import Window

from lidar_for_fuel.compare.compare_clouds import compute_statistics

logger = logging.getLogger(__name__)

# X of the west edge and Y of the north edge of the tile, in km. A lookahead, so that "Semis_2022_0485_6241_"
# gives both "2022_0485" and "0485_6241": the last one is the tile
_TILE_NAME = re.compile(r"(?=_(\d{4})_(\d{4})_)")
_TOLERANCE = 1e-3  # m: tolerance on the pixel size and on the offset of the grids


class MissingInraeRasterError(FileNotFoundError):
    """No INRAE raster covers the IGN tile."""


def get_tile_extent_from_name(path: Path, tile_width: int) -> tuple[int, int, int, int]:
    """Extent of the IGN tile of a file, from the last `_XXXX_YYYY_` of its name (km of the west and north edges).

    Args:
        path (Path): IGN file, e.g. `Semis_2022_0485_6241_LA93_IGN69_pad_profile_1m.tif`.
        tile_width (int): Tile width in meters (config.tile_geometry.tile_width).

    Raises:
        ValueError: If the name has no `_XXXX_YYYY_` part.

    Returns:
        tuple[int, int, int, int]: xmin, ymin, xmax, ymax (m).
    """
    found = _TILE_NAME.findall(path.name)
    if not found:
        raise ValueError(f"{path}: no tile coordinates (_XXXX_YYYY_) in the file name")
    x_km, y_km = found[-1]
    xmin, ymax = int(x_km) * 1000, int(y_km) * 1000
    return xmin, ymax - tile_width, xmin + tile_width, ymax


def _raster_footprint(path: Path) -> shapely.Polygon:
    """Extent of a raster, from its header only."""
    with rasterio.open(path) as src:
        return shapely.box(*src.bounds)


@dataclass
class RasterMatch:
    """IGN tile and the INRAE rasters kept for it."""

    tile: str  # X of the west edge and Y of the north edge, in km
    extent: tuple[int, int, int, int]  # xmin, ymin, xmax, ymax (m)
    ign_file: Path
    inrae_files: list[Path]
    areas: list[tuple[float, float, float, float]]  # part of the tile in each kept INRAE raster: the compared area
    coverage: float  # share of the IGN tile covered by the kept INRAE rasters (0 to 1)
    left_out: list[Path]  # INRAE rasters that touch the tile, but cover less than min_inrae_share of it


def match_rasters(
    ign_files: list[Path],
    inrae_files: list[Path],
    tile_width: int,
    min_inrae_share: float,
) -> list[RasterMatch]:
    """Pair each IGN raster with the INRAE rasters that cover its tile, by reading only the headers of the rasters.

    Same method as `match_tiles` for the clouds: the extents of the INRAE rasters are read once for all the IGN
    tiles, then indexed. The extent of an IGN tile comes from the name of its raster. An INRAE raster is kept only
    if it covers at least `min_inrae_share` of the tile: the rasters that only touch a strip of its edges are left
    out, and the parts of the tile in them are not compared.

    Args:
        ign_files (list[Path]): IGN rasters.
        inrae_files (list[Path]): INRAE rasters (tiles of 500 m).
        tile_width (int): Width of the IGN tiles in meters (config.tile_geometry.tile_width).
        min_inrae_share (float): Share of the IGN tile (0 to 1) that an INRAE raster must cover to be kept.

    Raises:
        ValueError: If the name of an IGN raster has no `_XXXX_YYYY_` part.

    Returns:
        list[RasterMatch]: one item per IGN raster, in the order of `ign_files`. `inrae_files` is empty for an IGN
            tile that no INRAE raster covers enough.
    """
    inrae_files = sorted(inrae_files)
    footprints = [_raster_footprint(path) for path in inrae_files]
    tree = shapely.STRtree(footprints)  # spatial index: finds the INRAE rasters of a tile without testing them all
    matches = []
    for ign_file in ign_files:
        extent = get_tile_extent_from_name(ign_file, tile_width)
        box = shapely.box(*extent)
        parts = {i: footprints[i].intersection(box) for i in sorted(tree.query(box, predicate="intersects"))}
        parts = {i: part for i, part in parts.items() if part.area > 0}  # a raster that only touches an edge
        kept = [i for i, part in parts.items() if part.area / box.area >= min_inrae_share]
        match = RasterMatch(
            tile=f"{extent[0] // 1000:04d}_{extent[3] // 1000:04d}",
            extent=extent,
            ign_file=ign_file,
            inrae_files=[inrae_files[i] for i in kept],
            areas=[parts[i].bounds for i in kept],
            coverage=shapely.union_all([parts[i] for i in kept]).area / box.area,
            left_out=[inrae_files[i] for i in parts if i not in kept],
        )
        if match.left_out:
            logger.info(
                "Tile %s: %d INRAE rasters kept, %d left out (each under %.0f %% of the tile): %s",
                match.tile,
                len(kept),
                len(match.left_out),
                min_inrae_share * 100,
                ", ".join(path.name for path in match.left_out),
            )
        matches.append(match)
    return matches


def select_bands(descriptions: tuple, prefix: str) -> dict[str, int]:
    """Bands whose name starts with `prefix`, whatever the case.

    Args:
        descriptions (tuple): Band names of a raster (rasterio `descriptions`).
        prefix (str): Prefix of the bands to keep. "" keeps all the named bands.

    Returns:
        dict[str, int]: lowercase name -> band index (from 1), in the order of the raster.
    """
    prefix = prefix.lower()
    return {
        name.lower(): index
        for index, name in enumerate(descriptions, start=1)
        if name and name.lower().startswith(prefix)
    }


def check_grid(ign: rasterio.DatasetReader, inrae: rasterio.DatasetReader, inrae_file: Path) -> tuple[int, int]:
    """Check that the INRAE raster is on the IGN grid: same pixel size, origins shifted by whole pixels.

    Args:
        ign (rasterio.DatasetReader): IGN raster.
        inrae (rasterio.DatasetReader): INRAE raster.
        inrae_file (Path): Path of the INRAE raster, for the error message.

    Raises:
        ValueError: If the pixel sizes differ, or if the origins are not shifted by a whole number of pixels
            (tolerance 1 mm).

    Returns:
        tuple[int, int]: offset of the INRAE pixels from the IGN ones, in columns and in rows:
            INRAE column = IGN column + offset in columns, idem for the rows.
    """
    ign_x, ign_y = ign.transform.a, ign.transform.e
    inrae_x, inrae_y = inrae.transform.a, inrae.transform.e
    if abs(ign_x - inrae_x) > _TOLERANCE or abs(ign_y - inrae_y) > _TOLERANCE:
        raise ValueError(
            f"{inrae_file}: pixel size {abs(inrae_x)} x {abs(inrae_y)} m, different from the IGN one "
            f"({abs(ign_x)} x {abs(ign_y)} m)"
        )
    shift_x = (ign.transform.c - inrae.transform.c) / ign_x
    shift_y = (ign.transform.f - inrae.transform.f) / ign_y
    gap_x, gap_y = abs(shift_x - round(shift_x)) * abs(ign_x), abs(shift_y - round(shift_y)) * abs(ign_y)  # m
    if gap_x > _TOLERANCE or gap_y > _TOLERANCE:
        raise ValueError(f"{inrae_file}: its pixels are not aligned with the IGN grid")
    return round(shift_x), round(shift_y)


def _pixels_inside(ign: rasterio.DatasetReader, area: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    """IGN pixels entirely inside an area: first column, first row, end column and end row (excluded)."""
    left, top = ign.transform.c, ign.transform.f
    size_x, size_y = ign.transform.a, -ign.transform.e
    xmin, ymin, xmax, ymax = area
    tolerance = _TOLERANCE / size_x
    col_start = max(int(np.ceil((xmin - left) / size_x - tolerance)), 0)
    col_end = min(int(np.floor((xmax - left) / size_x + tolerance)), ign.width)
    row_start = max(int(np.ceil((top - ymax) / size_y - tolerance)), 0)
    row_end = min(int(np.floor((top - ymin) / size_y + tolerance)), ign.height)
    return col_start, row_start, max(col_end, col_start), max(row_end, row_start)


def _read(src: rasterio.DatasetReader, indexes: list[int], window: Window | None = None) -> np.ndarray:
    """Bands of a raster as float64, with its nodata set to NaN."""
    height, width = (window.height, window.width) if window else (src.height, src.width)
    if not indexes:
        return np.empty((0, height, width))
    values = src.read(indexes, window=window).astype(np.float64)
    if src.nodata is not None and not np.isnan(src.nodata):
        values[values == src.nodata] = np.nan
    return values


@dataclass
class RasterComparison:
    """Result of the comparison of the rasters of one IGN tile."""

    tile: str
    extent: tuple[int, int, int, int]  # xmin, ymin, xmax, ymax (m)
    ign_file: Path
    inrae_files: list[Path]
    left_out: list[Path]  # INRAE rasters that cover less than min_inrae_share of the tile: not read
    coverage: float  # share of the IGN tile covered by the kept INRAE rasters (0 to 1)
    bands: list[str]  # compared bands, with their IGN names, in the order of the IGN raster
    ign_only: list[str]  # bands only in the IGN raster: not compared
    inrae_only: list[str]  # bands only in the INRAE rasters: not compared
    values: dict[str, tuple[np.ndarray, np.ndarray]]  # band -> IGN and INRAE values of the compared pixels
    renamed: dict[str, str]  # INRAE name -> IGN name, for the INRAE bands renamed by `inrae_names`
    # Compared bands without any finite value on the IGN side, or on the INRAE side, on the pixels of the tile
    # covered by the kept INRAE rasters
    empty_ign: list[str]
    empty_inrae: list[str]


def compare_rasters(
    match: RasterMatch,
    band_prefix: str,
    min_coverage: float,
    inrae_names: dict[str, str] | None = None,
) -> RasterComparison:
    """Compare an IGN raster with the INRAE rasters, band by band, on the pixels of the IGN tile.

    Only the bands whose name starts with `band_prefix` (whatever the case) are read, then paired by name, after the
    INRAE bands named in `inrae_names` are given their IGN name. For each kept INRAE raster, only the window of its
    part of the tile is read, and its pixels are placed on the IGN grid by a whole pixel offset, without resampling.
    A pixel covered by two INRAE rasters is compared once.

    A compared band is empty on a side if it has no finite value on that side on the pixels of the tile covered by
    the kept INRAE rasters: it stays compared, with no pixel.

    A pixel is compared if it is entirely inside the tile and the part of a kept INRAE raster, finite on both
    sides and not 0 on both sides. The IGN pixels that cross the edge of the tile are left out.

    Args:
        match (RasterMatch): IGN tile and its INRAE rasters, from `match_rasters`.
        band_prefix (str): Prefix of the compared bands, e.g. "PAD_1_".
        min_coverage (float): Share of the tile (0 to 1) below which a partial INRAE coverage is logged.
        inrae_names (dict[str, str] | None): INRAE name -> IGN name of the bands named differently on both sides,
            whatever the case, e.g. {"FL_k1.NA": "FL_k1"}. Default: None, the names are paired as they are.

    Raises:
        MissingInraeRasterError: If no INRAE raster covers the IGN tile.
        ValueError: If an INRAE raster is not on the IGN grid.

    Returns:
        RasterComparison: the values of the compared pixels, band by band, and the compared bands empty on a side.
    """
    tile = match.tile
    if match.coverage == 0:
        raise MissingInraeRasterError(f"No INRAE raster covers the tile {tile} ({match.ign_file.name})")
    if match.coverage < min_coverage:
        logger.warning("The INRAE rasters cover only %.2f %% of the tile %s", match.coverage * 100, tile)

    targets = {inrae.lower(): ign for inrae, ign in (inrae_names or {}).items()}  # lowercase INRAE name -> IGN name
    with rasterio.open(match.ign_file) as ign:
        ign_bands = select_bands(ign.descriptions, band_prefix)
        ign_names = {name.lower(): name for name in ign.descriptions if name}
        inrae_bands = {}  # lowercase name, once renamed -> index, for each INRAE raster
        inrae_labels = {}  # lowercase name, once renamed -> name in the INRAE rasters
        renamed = {}  # INRAE name -> IGN name, for the renamed bands
        for inrae_file in match.inrae_files:
            with rasterio.open(inrae_file) as inrae:
                inrae_bands[inrae_file] = {}
                for name, index in select_bands(inrae.descriptions, band_prefix).items():
                    label = inrae.descriptions[index - 1]
                    if name in targets:
                        renamed[label] = ign_names.get(targets[name].lower(), targets[name])
                        name = targets[name].lower()
                    inrae_bands[inrae_file][name] = index
                    inrae_labels[name] = label
        in_all_inrae = set.intersection(*(set(bands) for bands in inrae_bands.values()))
        in_any_inrae = set.union(*(set(bands) for bands in inrae_bands.values()))
        compared = [name for name in ign_bands if name in in_all_inrae]
        ign_only = [ign_names[name] for name in ign_bands if name not in in_all_inrae]
        renamed = {inrae: ign for inrae, ign in renamed.items() if ign.lower() in compared}  # applied renamings only
        if not compared:
            logger.warning("Tile %s: no band starting with %s on both sides, nothing compared", tile, band_prefix)
        inrae_only = [inrae_labels[name] for name in sorted(in_any_inrae - set(ign_bands))]
        for name in ign_only:
            logger.warning("Tile %s: band %s only in the IGN raster, not compared", tile, name)
        for name in inrae_only:
            logger.warning("Tile %s: band %s only in the INRAE rasters, not compared", tile, name)

        ign_values = _read(ign, [ign_bands[name] for name in compared])
        inrae_values = np.full_like(ign_values, np.nan)
        # IGN pixels entirely inside the tile: the COSIA grid of the rasters is not aligned on the km
        x0, y0, x1, y1 = _pixels_inside(ign, match.extent)
        inside_tile = np.zeros((ign.height, ign.width), dtype=bool)
        inside_tile[y0:y1, x0:x1] = True
        filled = np.zeros_like(inside_tile)  # IGN pixels already given an INRAE value
        for inrae_file, area in zip(match.inrae_files, match.areas):
            with rasterio.open(inrae_file) as inrae:
                shift_col, shift_row = check_grid(ign, inrae, inrae_file)
                c0, r0, c1, r1 = _pixels_inside(ign, area)
                # Clipped to the INRAE raster, for safety: the area is inside it
                c0, r0 = max(c0, -shift_col), max(r0, -shift_row)
                c1, r1 = min(c1, inrae.width - shift_col), min(r1, inrae.height - shift_row)
                if c1 <= c0 or r1 <= r0:
                    continue
                window = Window(c0 + shift_col, r0 + shift_row, c1 - c0, r1 - r0)
                indexes = [inrae_bands[inrae_file][name] for name in compared]
                part = _read(inrae, indexes, window)
            new = ~filled[r0:r1, c0:c1] & inside_tile[r0:r1, c0:c1]
            inrae_values[:, r0:r1, c0:c1][:, new] = part[:, new]
            filled[r0:r1, c0:c1] |= new

    values, empty_ign, empty_inrae = {}, [], []
    for band, ign_band, inrae_band in zip(compared, ign_values, inrae_values):
        name = ign_names[band]
        # Empty on a side: no finite value on the covered pixels of the tile, before the other pixels are left out
        for side, side_band, empty in (("IGN", ign_band, empty_ign), ("INRAE", inrae_band, empty_inrae)):
            if not np.isfinite(side_band[filled]).any():
                empty.append(name)
                logger.warning("Tile %s: band %s empty on the %s side", tile, name, side)
        keep = filled & np.isfinite(ign_band) & np.isfinite(inrae_band) & ~((ign_band == 0) & (inrae_band == 0))
        values[name] = (ign_band[keep].astype(np.float32), inrae_band[keep].astype(np.float32))

    return RasterComparison(
        tile=tile,
        extent=match.extent,
        ign_file=match.ign_file,
        inrae_files=match.inrae_files,
        left_out=match.left_out,
        coverage=match.coverage,
        bands=[ign_names[name] for name in compared],
        ign_only=ign_only,
        inrae_only=inrae_only,
        values=values,
        renamed=renamed,
        empty_ign=empty_ign,
        empty_inrae=empty_inrae,
    )


def band_statistics(ign: np.ndarray, inrae: np.ndarray) -> dict[str, float]:
    """Statistics of a band on the compared pixels, and the fitted line INRAE = pente × IGN + ordonnee.

    Args:
        ign (np.ndarray): IGN values of the compared pixels.
        inrae (np.ndarray): INRAE values of the same pixels.

    Returns:
        dict[str, float]: `n`, `moy_ign`, `moy_inrae`, `min_ign`, `min_inrae`, `max_ign`, `max_inrae`, `biais`,
            `biais_relatif` (bias / INRAE mean), `mae`, `rmse`, `pente`, `ordonnee` and `r2`. All but `n` are NaN if
            n = 0; `pente`, `ordonnee` and `r2` are NaN if n < 2 or if a band is constant.
    """
    x, y = np.asarray(ign, dtype=np.float64), np.asarray(inrae, dtype=np.float64)
    stats = compute_statistics(x - y)
    sides = ("moy_ign", "moy_inrae", "min_ign", "min_inrae", "max_ign", "max_inrae")
    stats |= dict.fromkeys((*sides, "biais_relatif", "pente", "ordonnee", "r2"), float("nan"))
    if len(x) == 0:
        return stats
    stats["moy_ign"], stats["moy_inrae"] = float(x.mean()), float(y.mean())
    stats["min_ign"], stats["min_inrae"] = float(x.min()), float(y.min())
    stats["max_ign"], stats["max_inrae"] = float(x.max()), float(y.max())
    if stats["moy_inrae"] != 0:
        stats["biais_relatif"] = stats["biais"] / stats["moy_inrae"]
    dx, dy = x - stats["moy_ign"], y - stats["moy_inrae"]
    sxx, syy, sxy = float(dx @ dx), float(dy @ dy), float(dx @ dy)
    if len(x) >= 2 and sxx > 0 and syy > 0:
        stats["pente"] = sxy / sxx
        stats["ordonnee"] = stats["moy_inrae"] - stats["pente"] * stats["moy_ign"]
        stats["r2"] = sxy**2 / (sxx * syy)
    return stats
