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

_CHUNK_SIZE = 2_000_000  # number of points decompressed at a time when reading a cloud, to limit the memory used
_Z_BITS, _Y_BITS = 24, 17  # bits of Z and Y (cm) in the position key used to pair the points
_INRAE_TRAJECTORY_NODATA = 0  # sensor of the INRAE points without trajectory (or NaN), whatever the IGN nodata
_SCALED = {"X": "x", "Y": "y", "Z": "z"}  # LAS coordinates: points["X"] is the unscaled integer


@dataclass(frozen=True)
class Dimension:
    """Dimension compared between the IGN and the INRAE clouds (config.compare.clouds.dimensions).

    "Z" is the LAS Z coordinate: the real altitude in the IGN clouds, the normalized height in the INRAE ones.
    """

    label: str  # name in the report
    ign: str
    inrae: tuple[str, ...]  # accepted names, the first one found is used: they depend on the INRAE run
    sensor: bool = False  # part of the sensor position, unknown for the points without trajectory


def dimensions_from_config(dimensions: list) -> list[Dimension]:
    """Dimensions of config.compare.clouds.dimensions.

    Args:
        dimensions (list): Entries with the keys `label`, `ign`, `inrae` (a name or a list of names) and optionally
            `sensor`.

    Returns:
        list[Dimension]: the dimensions, in the order of the config.
    """
    return [
        Dimension(
            label=d["label"],
            ign=d["ign"],
            # A single name is not split into its letters
            inrae=(d["inrae"],) if isinstance(d["inrae"], str) else tuple(d["inrae"]),
            sensor=bool(d.get("sensor", False)),
        )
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
    coverage: float  # share of the IGN tile covered by the kept INRAE tiles: the compared area
    paired: int
    without_trajectory: dict[str, int]  # points whose sensor position is unknown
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


def _footprint(path: Path) -> shapely.Polygon:
    """Extent of a cloud, from its header only."""
    with laspy.open(path) as reader:
        return shapely.box(*reader.header.mins[:2], *reader.header.maxs[:2])


@dataclass
class TileMatch:
    """IGN tile and the INRAE clouds kept for it."""

    tile: str  # X of the west edge and Y of the north edge, in km
    extent: tuple[int, int, int, int]  # xmin, ymin, xmax, ymax (m)
    ign_file: Path
    inrae_files: list[Path]
    areas: list[tuple[float, float, float, float]]  # part of the tile in each kept INRAE cloud: the compared area
    coverage: float  # share of the IGN tile covered by the kept INRAE clouds (0 to 1)
    left_out: list[Path]  # INRAE clouds that touch the tile, but cover less than min_inrae_share of it


def match_tiles(
    preproc_ign_dir: Path,
    preproc_inrae_dir: Path,
    tile_width: int,
    min_inrae_share: float,
    filenames: list[str] | None = None,
) -> list[TileMatch]:
    """Pair each IGN tile with the INRAE clouds that cover it, by reading only the headers of the clouds.

    The headers of the INRAE clouds are read once for all the IGN tiles. The INRAE tiles are not aligned with the
    IGN ones (500 m, shifted): an IGN tile is covered by 4 of them, and touched on its edges by a few more, kept
    only if they cover at least `min_inrae_share` of the tile. The parts of the tile in the clouds left out are not
    compared.

    Args:
        preproc_ign_dir (Path): Folder of the preprocessed IGN clouds.
        preproc_inrae_dir (Path): Folder of the preprocessed INRAE clouds (`*_preproc.laz`).
        tile_width (int): Width of the IGN tiles in meters (config.tile_geometry.tile_width).
        min_inrae_share (float): Share of the IGN tile (0 to 1) that an INRAE cloud must cover to be kept.
        filenames (list[str] | None): IGN clouds to pair. Default: all the `.laz` files of `preproc_ign_dir`,
            without the `.copc.laz` copies.

    Raises:
        ValueError: If the points of an IGN cloud do not all belong to the same tile.

    Returns:
        list[TileMatch]: one item per IGN cloud, in the order of `filenames`. `inrae_files` is empty for an IGN
            tile that no INRAE cloud covers enough.
    """
    inrae_files = sorted(preproc_inrae_dir.glob("*_preproc.laz"))  # leaves out the .copc.laz copies
    footprints = [_footprint(path) for path in inrae_files]
    tree = shapely.STRtree(footprints)  # spatial index: finds the INRAE clouds of a tile without testing them all
    if filenames is None:
        filenames = sorted(path.name for path in preproc_ign_dir.glob("*.laz") if not path.name.endswith(".copc.laz"))
    matches = []
    for filename in filenames:
        ign_file = preproc_ign_dir / filename
        extent = get_tile_extent(ign_file, tile_width)
        box = shapely.box(*extent)
        parts = {i: footprints[i].intersection(box) for i in sorted(tree.query(box, predicate="intersects"))}
        # The thin strips on the edges of the tile are left out: their clouds would be read for very few points
        kept = [i for i, part in parts.items() if part.area / box.area >= min_inrae_share]
        match = TileMatch(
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
                "Tile %s: %d INRAE clouds kept, %d left out (each under %.0f %% of the tile)",
                match.tile,
                len(kept),
                len(match.left_out),
                min_inrae_share * 100,
            )
        matches.append(match)
    return matches


def _find_dimension(header: laspy.LasHeader, names: tuple[str, ...], path: Path) -> str:
    """First of `names` found in the cloud."""
    available = set(header.point_format.dimension_names)
    for name in names:
        if name in available:
            return name
    raise KeyError(f"Missing dimension {' or '.join(names)} in {path}")


def _read_dimension(points: laspy.ScaleAwarePointRecord, name: str) -> np.ndarray:
    return np.asarray(getattr(points, _SCALED[name]) if name in _SCALED else points[name])


def _to_cm(values: np.ndarray) -> np.ndarray:
    # As the LAS writer of the IGN clouds (scale 0.01, offset 0) rounds the mm coordinates of some INRAE runs: half
    # away from zero, on values / 0.01. np.rint rounds half to even, and values * 100 differs from values / 0.01 on
    # some halves (6384497.665)
    return np.trunc(values / 0.01 + np.copysign(0.5, values)).astype(np.int64)


def read_points(
    path: Path,
    area_cm: tuple[int, int, int, int],
    done_cm: list[tuple[int, int, int, int]],
    altitude: str,
    dimensions: list[tuple[str, ...]],
) -> Points:
    """Read the points of a cloud in a compared area, chunk by chunk.

    Args:
        path (Path): Cloud to read.
        area_cm (tuple[int, int, int, int]): xmin, ymin, xmax, ymax of the area (cm), bounds included.
        done_cm (list[tuple[int, int, int, int]]): Areas already compared (cm): their points are left out, so that
            a point is compared only once when two INRAE tiles overlap.
        altitude (str): Dimension of the real altitude.
        dimensions (list[tuple[str, ...]]): Accepted names of each dimension to read.

    Raises:
        KeyError: If a dimension is missing in a cloud.

    Returns:
        Points: the points of the area. Their key packs X, Y and the real altitude in cm.
    """
    xmin, ymin, xmax, ymax = area_cm
    keys, classes, values = [], [], []
    with laspy.open(path) as reader:
        altitude_name = _find_dimension(reader.header, (altitude,), path)
        names = [_find_dimension(reader.header, accepted, path) for accepted in dimensions]
        # By chunks, to limit the memory used
        for chunk in reader.chunk_iterator(_CHUNK_SIZE):
            # Integer cm: the same position gives the same value in both clouds, whatever their LAS scale
            x, y = _to_cm(np.asarray(chunk.x)), _to_cm(np.asarray(chunk.y))
            inside = (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)
            for a, b, c, d in done_cm:
                inside &= ~((x >= a) & (x <= c) & (y >= b) & (y <= d))
            if not inside.any():
                continue
            # + 10 km: the bit packing needs a positive altitude
            z = _to_cm(_read_dimension(chunk, altitude_name)[inside]) + 1_000_000
            # One int64 per position, so that pairing is a sort of integers
            keys.append(((x[inside] - xmin) << (_Y_BITS + _Z_BITS)) | ((y[inside] - ymin) << _Z_BITS) | z)
            classes.append(np.asarray(chunk.classification)[inside].astype(np.uint8))
            # One column per compared dimension, in float: NaN for the unknown sensor, no wrap of unsigned integers
            values.append(np.column_stack([_read_dimension(chunk, name)[inside] for name in names]).astype(np.float64))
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
    match: TileMatch,
    dimensions: list[Dimension],
    ign_altitude: str,
    inrae_altitude: str,
    min_coverage: float,
    trajectory_nodata: float = 0,
) -> CloudComparison:
    """Compare a preprocessed IGN cloud with the INRAE clouds, on the extent of the IGN tile.

    The tile is compared INRAE cloud by INRAE cloud: the IGN points in the area of an INRAE cloud are paired with
    its points by X, Y and real altitude (Z for IGN, Zref for INRAE), then the next INRAE cloud is read. Only one
    area of each cloud is in memory at a time.

    Args:
        match (TileMatch): IGN tile and its INRAE clouds, from `match_tiles`.
        dimensions (list[Dimension]): Dimensions to compare (config.compare.clouds.dimensions).
        ign_altitude (str): Dimension of the real altitude in the IGN clouds.
        inrae_altitude (str): Dimension of the real altitude in the INRAE clouds.
        min_coverage (float): Share of the tile (0 to 1) below which a partial INRAE coverage is logged.
        trajectory_nodata (float): Value of the sensor dimensions for the IGN points without trajectory.
            Default: 0. The INRAE points without trajectory are at 0, whatever this value. NaN means no trajectory
            on both sides.

    Raises:
        ValueError: If the tile is too large for the position key.
        MissingInraeCloudError: If no INRAE cloud covers the IGN tile.
        KeyError: If a dimension is missing in a cloud.

    Returns:
        CloudComparison: the differences IGN - INRAE of the paired points and the numbers of points.
    """
    tile, extent, coverage = match.tile, match.extent, match.coverage
    # Each compared area, inside the tile, must fit in the bits of the position key
    tile_width = extent[2] - extent[0]
    if tile_width * 100 >= 2**_Y_BITS:
        raise ValueError(f"Tile of {tile_width} m: the tile must be under {2**_Y_BITS // 100} m")
    if coverage == 0:
        raise MissingInraeCloudError(f"No INRAE cloud covers the tile {tile} ({match.ign_file.name})")
    if coverage < min_coverage:
        logger.warning("The INRAE clouds cover only %.2f %% of the tile %s", coverage * 100, tile)

    # Area of each INRAE cloud in the tile, read one after the other: the two whole clouds would not fit in memory
    areas = [tuple(int(v) for v in _to_cm(np.array(area))) for area in match.areas]
    paired = 0
    without_trajectory = {"IGN": 0, "INRAE": 0}
    duplicates = {"IGN": 0, "INRAE": 0}
    class_counts = {"IGN": np.zeros(256, np.int64), "INRAE": np.zeros(256, np.int64)}
    sensor = np.array([d.sensor for d in dimensions], dtype=bool)  # columns of the sensor position
    differences = []
    for i, (inrae_file, area) in enumerate(zip(match.inrae_files, areas)):
        logger.info("Tile %s: INRAE cloud %d/%d, %s", tile, i + 1, len(areas), inrae_file.name)
        ign = read_points(match.ign_file, area, areas[:i], ign_altitude, [(d.ign,) for d in dimensions])
        inrae = read_points(inrae_file, area, areas[:i], inrae_altitude, [d.inrae for d in dimensions])
        # Classes counted on all the points, paired or not
        class_counts["IGN"] += np.bincount(ign.classification, minlength=256)
        class_counts["INRAE"] += np.bincount(inrae.classification, minlength=256)
        # Points without trajectory (sensor at nodata or NaN): sensor set to NaN, left out of the statistics
        for producer, points, nodata in (
            ("IGN", ign, trajectory_nodata),
            ("INRAE", inrae, _INRAE_TRAJECTORY_NODATA),
        ):
            position = points.values[:, sensor]
            unknown_sensor = ((position == nodata) | np.isnan(position)).all(axis=1) & sensor.any()
            points.values[np.ix_(unknown_sensor, sensor)] = np.nan
            without_trajectory[producer] += int(unknown_sensor.sum())
        in_ign, in_inrae, ambiguous_ign, ambiguous_inrae = match_keys(ign.key, inrae.key)
        duplicates["IGN"] += ambiguous_ign
        duplicates["INRAE"] += ambiguous_inrae
        paired += len(in_ign)
        # float32 halves the memory, with a precision well below the differences measured
        differences.append((ign.values[in_ign] - inrae.values[in_inrae]).astype(np.float32))
        del ign, inrae  # before reading the next area

    return CloudComparison(
        tile=tile,
        extent=extent,
        ign_file=match.ign_file,
        inrae_files=match.inrae_files,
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
        dict[str, float]: number of values `n`, `biais`, `mae` and `rmse`. All but `n` are NaN without any finite
            value.
    """
    d = difference[np.isfinite(difference)]
    if len(d) == 0:
        return {"n": 0, **dict.fromkeys(("biais", "mae", "rmse"), float("nan"))}
    return {
        "n": len(d),
        "biais": float(d.mean(dtype=np.float64)),
        "mae": float(np.abs(d).mean(dtype=np.float64)),
        "rmse": float(np.sqrt(np.square(d).mean(dtype=np.float64))),
    }
