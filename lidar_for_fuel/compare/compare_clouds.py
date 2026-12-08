"""
Comparison of the preprocessed point clouds (step 1) of an IGN tile with the INRAE reference:
the points of both clouds are paired by position, then the sensor position and the normalized
height of the paired points are compared.
"""

import logging
from dataclasses import dataclass
from pathlib import Path

import laspy
import numpy as np
import shapely
from pdaltools.las_info import get_tile_origin_using_header_info

logger = logging.getLogger(__name__)

_CHUNK_SIZE = 2_000_000  # points
# Bits of the position key (cm): Z in the 24 lowest ones, then Y relative to the band, then X relative to the tile
_Z_BITS, _Y_BITS, _X_BITS = 24, 17, 22  # 24 + 17 + 22 = 63, the sign bit of the int64 stays free


@dataclass(frozen=True)
class Dimension:
    """Dimension compared between the IGN and the INRAE clouds (config.compare.clouds.dimensions).

    "Z" is the LAS Z coordinate: the real altitude in the IGN clouds, the normalized height in the INRAE ones.
    """

    label: str  # name in the report
    ign: str
    inrae: tuple[str, ...]  # accepted names, the first one found is used: they depend on the INRAE run
    sensor: bool = False  # part of the sensor position, unknown for the IGN points without trajectory


def dimensions_from_config(dimensions: list) -> list[Dimension]:
    """Dimensions of config.compare.clouds.dimensions.

    Args:
        dimensions (list): Entries with the keys `label`, `ign`, `inrae` (list of names) and optionally `sensor`.

    Returns:
        list[Dimension]: the dimensions, in the order of the config.
    """
    return [
        Dimension(label=d["label"], ign=d["ign"], inrae=tuple(d["inrae"]), sensor=bool(d.get("sensor", False)))
        for d in dimensions
    ]


class MissingInraeCloudError(FileNotFoundError):
    """No INRAE cloud covers the IGN tile."""


@dataclass
class Points:
    """Points of one producer: position key (cm), class and one column per compared dimension."""

    key: np.ndarray
    classification: np.ndarray
    values: np.ndarray


@dataclass
class CloudComparison:
    """Result of the comparison of one IGN tile. The dicts by producer have the keys "IGN" and "INRAE"."""

    tile: str
    extent: tuple[int, int, int, int]  # xmin, ymin, xmax, ymax (m)
    ign_file: Path
    inrae_files: list[Path]
    dimensions: list[Dimension]
    coverage: float  # share of the IGN tile covered by the INRAE tiles
    paired: int
    without_trajectory: int  # IGN points whose sensor position is unknown
    duplicates: dict[str, int]
    class_counts: dict[str, np.ndarray]  # number of points of each class (256 values)
    differences: dict[str, np.ndarray]  # label of the dimension -> IGN - INRAE on the paired points

    def total(self, producer: str) -> int:
        return int(self.class_counts[producer].sum())

    def unpaired(self, producer: str) -> int:
        return self.total(producer) - self.paired - self.duplicates[producer]


def get_tile_extent(ign_file: Path, tile_width: int) -> tuple[int, int, int, int]:
    """Extent of the IGN tile of a cloud, without buffer.

    Args:
        ign_file (Path): IGN cloud.
        tile_width (int): Tile width in meters (config.tile_geometry.tile_width).

    Raises:
        ValueError: If the points of the cloud do not all belong to the same tile.

    Returns:
        tuple[int, int, int, int]: xmin, ymin, xmax, ymax (m).
    """
    try:
        origin_x, origin_y = get_tile_origin_using_header_info(str(ign_file), tile_width=tile_width)
    except ValueError as error:
        raise ValueError(f"{ign_file}: {error}") from error
    xmin, ymax = int(origin_x), int(origin_y)
    return xmin, ymax - tile_width, xmin + tile_width, ymax


def find_inrae_clouds(preproc_dir: Path, extent: tuple[int, int, int, int]) -> tuple[list[Path], float]:
    """Find the INRAE clouds that touch an extent.

    Args:
        preproc_dir (Path): `preproc/` folder of the INRAE run.
        extent (tuple[int, int, int, int]): xmin, ymin, xmax, ymax (m).

    Returns:
        tuple[list[Path], float]: the clouds and the share of the extent they cover (0 to 1).
    """
    tile = shapely.box(*extent)
    files, footprints = [], []
    for path in sorted(preproc_dir.glob("*_preproc.laz")):  # leaves out the .copc.laz copies
        with laspy.open(path) as reader:
            footprint = shapely.box(*reader.header.mins[:2], *reader.header.maxs[:2])
        if footprint.intersects(tile):
            files.append(path)
            footprints.append(footprint.intersection(tile))
    return files, shapely.union_all(footprints).area / tile.area


def _find_dimension(header: laspy.LasHeader, names: tuple[str, ...], path: Path) -> str:
    """First of `names` found in the cloud."""
    available = set(header.point_format.dimension_names)
    for name in names:
        if name in available:
            return name
    raise KeyError(f"Missing dimension {' or '.join(names)} in {path}")


def _read_dimension(points: laspy.ScaleAwarePointRecord, name: str) -> np.ndarray:
    return np.asarray(points.z if name == "Z" else points[name])  # points["Z"] is the unscaled integer


def _to_cm(values: np.ndarray) -> np.ndarray:
    return np.rint(values * 100).astype(np.int64)


def read_points(
    paths: list[Path], box_cm: tuple[int, int, int, int], altitude: str, dimensions: list[tuple[str, ...]]
) -> Points:
    """Read the points of a box, chunk by chunk.

    Args:
        paths (list[Path]): Clouds to read.
        box_cm (tuple[int, int, int, int]): xmin, ymin, xmax, ymax of the box (cm), bounds included.
        altitude (str): Dimension of the real altitude.
        dimensions (list[tuple[str, ...]]): Accepted names of each dimension to read.

    Raises:
        KeyError: If a dimension is missing in a cloud.

    Returns:
        Points: the points of the box. Their key packs X, Y and the real altitude in cm.
    """
    xmin, ymin, xmax, ymax = box_cm
    keys, classes, values = [], [], []
    for path in paths:
        with laspy.open(path) as reader:
            header = reader.header
            # Before the Y test: a missing dimension is reported even if the cloud is skipped
            altitude_name = _find_dimension(header, (altitude,), path)
            names = [_find_dimension(header, accepted, path) for accepted in dimensions]
            # Skip a cloud outside the box without decompressing it (1 cm margin for rounding)
            if header.y_max * 100 < ymin - 1 or header.y_min * 100 > ymax + 1:
                continue
            # By chunks, to limit the memory used
            for chunk in reader.chunk_iterator(_CHUNK_SIZE):
                # Integer cm: the same position gives the same value in both clouds, whatever their LAS scale
                x, y = _to_cm(np.asarray(chunk.x)), _to_cm(np.asarray(chunk.y))
                inside = (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)
                if not inside.any():
                    continue
                # + 10 km: the bit packing needs a positive altitude
                z = _to_cm(_read_dimension(chunk, altitude_name)[inside]) + 1_000_000
                # One int64 per position, so that pairing is a sort of integers
                keys.append(((x[inside] - xmin) << (_Y_BITS + _Z_BITS)) | ((y[inside] - ymin) << _Z_BITS) | z)
                classes.append(np.asarray(chunk.classification)[inside].astype(np.uint8))
                # One column per compared dimension
                values.append(np.column_stack([_read_dimension(chunk, name)[inside] for name in names]))
    if not keys:
        return Points(np.empty(0, np.int64), np.empty(0, np.uint8), np.empty((0, len(dimensions))))
    return Points(np.concatenate(keys), np.concatenate(classes), np.concatenate(values))


def match_keys(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Pair the equal keys. A key found several times in `a` or in `b` is ambiguous: it is left out and counted.

    Args:
        a (np.ndarray): Keys of the first cloud.
        b (np.ndarray): Keys of the second cloud.

    Returns:
        tuple[np.ndarray, np.ndarray, int, int]: the paired indices in `a` and in `b`, then the number of
            ambiguous points in `a` and in `b`.
    """
    # order_a and order_b map the sorted keys back to the points of each cloud
    order_a, order_b = np.argsort(a), np.argsort(b)
    sorted_a, sorted_b = a[order_a], b[order_b]
    # A key repeated in either cloud cannot be paired with certainty: it is left out on both sides
    repeated = np.union1d(sorted_a[1:][np.diff(sorted_a) == 0], sorted_b[1:][np.diff(sorted_b) == 0])
    keep_a, keep_b = ~np.isin(sorted_a, repeated), ~np.isin(sorted_b, repeated)
    ambiguous_a, ambiguous_b = int((~keep_a).sum()), int((~keep_b).sum())
    sorted_a, order_a = sorted_a[keep_a], order_a[keep_a]
    sorted_b, order_b = sorted_b[keep_b], order_b[keep_b]
    if len(sorted_b) == 0:  # searchsorted needs at least one key
        return order_a[:0], order_b, ambiguous_a, ambiguous_b
    # Place of each key of a in sorted_b: the key is paired if sorted_b holds the same value there
    position = np.minimum(np.searchsorted(sorted_b, sorted_a), len(sorted_b) - 1)
    found = sorted_b[position] == sorted_a
    return order_a[found], order_b[position[found]], ambiguous_a, ambiguous_b


def compare_clouds(
    ign_file: Path,
    preproc_dir: Path,
    dimensions: list[Dimension],
    ign_altitude: str,
    inrae_altitude: str,
    min_coverage: float,
    tile_width: int,
    n_bands: int,
    trajectory_nodata: float = 0,
) -> CloudComparison:
    """Compare a preprocessed IGN cloud with the INRAE clouds, on the extent of the IGN tile.

    Args:
        ign_file (Path): Preprocessed IGN cloud.
        preproc_dir (Path): `preproc/` folder of the INRAE run.
        dimensions (list[Dimension]): Dimensions to compare (config.compare.clouds.dimensions).
        ign_altitude (str): Dimension of the real altitude in the IGN clouds, used to pair the points.
        inrae_altitude (str): Dimension of the real altitude in the INRAE clouds, used to pair the points.
        min_coverage (float): Share of the tile (0 to 1) below which a partial INRAE coverage is logged.
        tile_width (int): Tile width in meters (config.tile_geometry.tile_width).
        n_bands (int): Number of horizontal bands of the tile, read one after the other: more bands use less
            memory, but read the clouds more times.
        trajectory_nodata (float): Value of the sensor dimensions for the IGN points without trajectory
            (config.preprocessing.trajectory.nodata). Default: 0.

    Raises:
        ValueError: If the points of the IGN cloud do not all belong to the same tile, or if `tile_width` and
            `n_bands` give a tile or a band too large for the position key.
        MissingInraeCloudError: If no INRAE cloud covers the IGN tile.
        KeyError: If a dimension is missing in a cloud.

    Returns:
        CloudComparison: the differences IGN - INRAE of the paired points and the numbers of points.
    """
    # Tile name: X of the west edge and Y of the north edge, in km
    if n_bands < 1:
        raise ValueError(f"n_bands must be at least 1, got {n_bands}")
    # The tile (in X) and each band (in Y) must fit in the bits of the position key
    if tile_width * 100 >= 2**_X_BITS or tile_width * 100 / n_bands >= 2**_Y_BITS - 1:
        raise ValueError(
            f"Tile of {tile_width} m in {n_bands} bands: the tile must be under {2**_X_BITS // 100} m and each band "
            f"under {(2**_Y_BITS - 1) // 100} m, increase n_bands"
        )
    extent = get_tile_extent(ign_file, tile_width)
    tile = f"{extent[0] // 1000:04d}_{extent[3] // 1000:04d}"
    # The INRAE tiles (500 m) are not aligned with the IGN ones: all those that touch the tile are read
    inrae_files, coverage = find_inrae_clouds(preproc_dir, extent)
    if coverage == 0:
        raise MissingInraeCloudError(f"No INRAE cloud covers the tile {tile} in {preproc_dir}")
    if coverage < min_coverage:
        logger.warning("The INRAE clouds cover only %.2f %% of the tile %s", coverage * 100, tile)

    # Horizontal bands, read one after the other: the two whole clouds would not fit in memory.
    # "+ 1": the north edge of the tile belongs to the last band.
    xmin, ymin, xmax, ymax = (value * 100 for value in extent)
    edges = np.linspace(ymin, ymax + 1, n_bands + 1).astype(int)
    paired = without_trajectory = 0
    duplicates = {"IGN": 0, "INRAE": 0}
    class_counts = {"IGN": np.zeros(256, np.int64), "INRAE": np.zeros(256, np.int64)}
    sensor = np.array([d.sensor for d in dimensions], dtype=bool)  # columns of the sensor position
    differences = []
    for i, (low, high) in enumerate(zip(edges[:-1], edges[1:]), start=1):
        logger.info("Tile %s: band %d/%d", tile, i, n_bands)
        box = (xmin, int(low), xmax, int(high) - 1)  # bounds included
        ign = read_points([ign_file], box, ign_altitude, [(d.ign,) for d in dimensions])
        inrae = read_points(inrae_files, box, inrae_altitude, [d.inrae for d in dimensions])
        # Classes counted on all the points, paired or not
        class_counts["IGN"] += np.bincount(ign.classification, minlength=256)
        class_counts["INRAE"] += np.bincount(inrae.classification, minlength=256)
        # Points without trajectory: sensor set to NaN, left out of the statistics; the others stay compared
        unknown_sensor = (ign.values[:, sensor] == trajectory_nodata).all(axis=1) & sensor.any()
        ign.values[np.ix_(unknown_sensor, sensor)] = np.nan
        without_trajectory += int(unknown_sensor.sum())
        in_ign, in_inrae, ambiguous_ign, ambiguous_inrae = match_keys(ign.key, inrae.key)
        duplicates["IGN"] += ambiguous_ign
        duplicates["INRAE"] += ambiguous_inrae
        paired += len(in_ign)
        # float32 halves the memory, with a precision well below the differences measured
        differences.append((ign.values[in_ign] - inrae.values[in_inrae]).astype(np.float32))
        del ign, inrae  # before reading the next band

    return CloudComparison(
        tile=tile,
        extent=extent,
        ign_file=ign_file,
        inrae_files=inrae_files,
        dimensions=dimensions,
        coverage=coverage,
        paired=paired,
        without_trajectory=without_trajectory,
        duplicates=duplicates,
        class_counts=class_counts,
        differences={
            d.label: np.concatenate([part[:, column] for part in differences]) for column, d in enumerate(dimensions)
        },
    )


def compute_statistics(difference: np.ndarray) -> dict[str, float]:
    """Statistics of the finite differences.

    Args:
        difference (np.ndarray): Differences IGN - INRAE.

    Returns:
        dict[str, float]: number of values `n`, `bias`, `mae`, `rmse` and 1st and 99th percentiles `p1` and `p99`.
            All but `n` are NaN without any finite value.
    """
    d = difference[np.isfinite(difference)]
    if len(d) == 0:
        return {"n": 0, **dict.fromkeys(("bias", "mae", "rmse", "p1", "p99"), float("nan"))}
    p1, p99 = np.percentile(d, [1, 99])
    return {
        "n": len(d),
        "bias": float(d.mean(dtype=np.float64)),
        "mae": float(np.abs(d).mean(dtype=np.float64)),
        "rmse": float(np.sqrt(np.square(d).mean(dtype=np.float64))),
        "p1": float(p1),
        "p99": float(p99),
    }
