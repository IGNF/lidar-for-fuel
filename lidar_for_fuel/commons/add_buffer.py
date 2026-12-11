"""
Add a buffer to a LiDAR tile by reading points from neighboring tiles.
"""

import logging

import laspy
import numpy as np
import pandas as pd
from pdaltools.las_info import get_buffered_bounds_from_filename
from pdaltools.las_merge import create_list

logger = logging.getLogger(__name__)

_CHUNK_SIZE = 2_000_000  # number of points decompressed at a time, to limit the memory used


def read_buffered_points(
    input_dir: str,
    input_filename: str,
    buffer_width: float,
    dimensions: dict[str, str],
    tile_width: int = 1000,
    tile_coord_scale: int = 1000,
) -> pd.DataFrame:
    """Read the points of a tile and of the buffer around it, taken from its neighbors.

    The same points, in the same order, as the buffered file of pdaltools'
    `create_las_with_buffer`, without writing it: the clouds are read by chunks, on several
    cores, and only the points inside the buffered bounds and the requested dimensions are kept.
    A dense tile and its buffer, with all their dimensions, do not fit in memory.

    The values are the same as long as all the tiles share the scale and offset of the queried
    tile: pdaltools writes the buffered file with those of the queried tile, which rounds the
    coordinates of a neighbor with other ones, while they are kept here.

    Args:
        input_dir (str): Directory of pointclouds (where neighbor tiles are looked up).
        input_filename (str): Full path to the queried LiDAR tile.
        buffer_width (float): Width of the buffer to add around the tile (m).
        dimensions (dict[str, str]): Column of the DataFrame -> dimension in laspy
            (e.g. "x" for the scaled X coordinate).
        tile_width (int): Tile width in meters. Default 1000.
        tile_coord_scale (int): Scale used in filenames to describe coordinates in meters.
            Default 1000.

    Returns:
        pd.DataFrame: one column per dimension, for the points of the tile and of its buffer.
    """
    (xmin, xmax), (ymin, ymax) = get_buffered_bounds_from_filename(
        input_filename, buffer_width=buffer_width, tile_width=tile_width, tile_coord_scale=tile_coord_scale
    )
    # The neighbors, then the tile itself, as in pdaltools
    filenames = create_list(input_dir, input_filename, tile_width, tile_coord_scale)

    parts = {name: [] for name in dimensions}
    for filename in filenames:
        n_kept = 0
        with laspy.open(filename) as reader:
            # Empty arrays: give the types of the columns, even without any point kept
            no_point = laspy.ScaleAwarePointRecord.zeros(0, header=reader.header)
            for name, dimension in dimensions.items():
                parts[name].append(np.asarray(no_point[dimension]))
            for chunk in reader.chunk_iterator(_CHUNK_SIZE):
                x, y = np.asarray(chunk.x), np.asarray(chunk.y)
                # Bounds included, as PDAL's filters.crop used by pdaltools
                inside = (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)
                if not inside.any():
                    continue
                for name, dimension in dimensions.items():
                    parts[name].append(np.asarray(chunk[dimension])[inside])
                n_kept += int(inside.sum())
        if n_kept == 0:
            logger.warning("File %s ignored in the buffer: no point in the buffered bounds", filename)

    # Column by column, freeing the chunks of each one: only one column is ever held twice
    columns = {name: np.concatenate(parts.pop(name)) for name in dimensions}
    logger.info(
        "read_buffered_points: %d points of %s with a buffer of %s m, from %d files",
        len(columns[next(iter(dimensions))]),
        input_filename,
        buffer_width,
        len(filenames),
    )
    return pd.DataFrame(columns, copy=False)
