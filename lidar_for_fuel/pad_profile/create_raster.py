"""
Bind PAD parameters once into an `aggregation` callable for `compute_pixel_aggregates`

"""

import logging
from typing import Callable

import numpy as np
import pandas as pd

from lidar_for_fuel.pad_profile.calculate_pad_profile import pad_metrics_core

logger = logging.getLogger(__name__)


def compute_pixel_aggregates(
    points_df: pd.DataFrame,
    global_origin_x: float,
    global_origin_y: float,
    tile_origin_x: float,
    tile_origin_y: float,
    tile_size: float,
    resolution_factor: float,
    aggregation: Callable,
) -> tuple[pd.DataFrame, tuple, int]:
    """Assign a point cloud to the CosiaFrance pixel grid and run an aggregation per pixel.

    Args:
        points_df (pd.DataFrame): DataFrame with raw X, Y coordinates (and the columns
            needed by `aggregation`), covering at least the tile + its buffer.
        global_origin_x (float): X of the CosiaFrance grid anchor (e.g. 98029.75).
        global_origin_y (float): Y of the CosiaFrance grid anchor (north edge, e.g. 6045536.75).
        tile_origin_x (float): X of the tile's own (raw, unaligned) top-left corner.
        tile_origin_y (float): Y of the tile's own (raw, unaligned) top-left corner.
        tile_size (float): Tile side length in map units (e.g. 1000 for a 1 km dalle).
        resolution_factor (float): Pixel size in map units (e.g. 10 for the CosiaFrance grid).
        aggregation (callable): Function run on each pixel (e.g. the PAD profile calc).

    Returns:
        tuple: (aggregated, origin_pixel, nb_pixels). `aggregated` is a DataFrame indexed by
            (pixel_y, pixel_x), one column per output band, holding only the pixels where
            `aggregation` returned a result (pixels where it returned None are dropped ->
            NoData once rasterized). `origin_pixel` is the CosiaFrance grid corner (ix, iy)
            This window is anchored on and `nb_pixels` is the tile's integer side length in pixels;
            together with `global_origin_x`/`global_origin_y` and `resolution_factor`, they
            hold everything needed to build the output raster's affine transform.
    """

    def get_pixel_index(x, y, origin_x, origin_y):
        pixel_x = (x - origin_x) // resolution_factor
        pixel_y = (y - origin_y) // resolution_factor + 1  # pixel origin above the upmost point
        return pixel_x, pixel_y

    # --- Step 1: extract the CosiaFrance window -------------------
    # Extract the CosiaFrance grid covering the tile from an origin point and a pixel size.
    # origin_pixel = nearest (floor) CosiaFrance grid corner to the tile's own raw corner
    # (tile_origin_x, tile_origin_y).
    origin_pixel = get_pixel_index(tile_origin_x, tile_origin_y, global_origin_x, global_origin_y)

    # / ! \ nb_pixels is computed from tile_size alone (never from the buffer)
    nb_pixels = int(tile_size // resolution_factor)

    # --- Step 2: assign each point of the cloud to a pixel (ix, iy) --------------------
    # / ! \ Indices are computed relative to the grid's global origin, not the tile's own origin
    # The indices are kept beside the points, not added to them: copying the points of a dense
    # tile, to add two columns or to filter them, does not fit in memory.
    pixel_x, pixel_y = get_pixel_index(
        points_df["X"].to_numpy(), points_df["Y"].to_numpy(), global_origin_x, global_origin_y
    )

    # Keep only points whose pixel falls within the tile's window (excluding the
    # buffer): half-open interval so no pixel is ever counted twice between tiles.
    in_window = (
        (pixel_x >= origin_pixel[0])
        & (pixel_x < origin_pixel[0] + nb_pixels)
        & (pixel_y <= origin_pixel[1])
        & (pixel_y > origin_pixel[1] - nb_pixels)
    )
    if not in_window.any():
        raise ValueError(
            f"No point of the tile (tile_origin=({tile_origin_x}, {tile_origin_y})) falls "
            "within the extracted CosiaFrance window: check the buffer loaded around the "
            "tile and the coordinates passed to compute_pixel_aggregates."
        )

    # --- Step 3: run the calculation (aggregation) on each pixel's points ---------
    # The points of the window are sorted by pixel (row, then column) without being moved, unlike
    # groupby, which copies them all: the points of a pixel are gathered only when it is computed.
    # The sort is stable, so the points of a pixel keep the order of the cloud, as with groupby.
    # Each array over the points weighs about 0.5 GB on a dense tile: they are computed in place and
    # freed as soon as possible, so that only a few of them are held at a time.
    first_row = origin_pixel[1] - nb_pixels + 1
    window_rows = np.flatnonzero(in_window)
    del in_window
    pixel_key = pixel_y[window_rows]  # key of the pixel: row, then column
    del pixel_y
    pixel_key -= first_row
    pixel_key *= nb_pixels
    column = pixel_x[window_rows]
    del pixel_x
    column -= origin_pixel[0]
    pixel_key += column
    del column
    pixel_key = pixel_key.astype(np.int64)
    order = np.argsort(pixel_key, kind="stable")
    window_rows = window_rows[order]
    pixel_key = pixel_key[order]
    del order
    starts = np.flatnonzero(np.r_[True, pixel_key[1:] != pixel_key[:-1]])
    ends = np.r_[starts[1:], len(pixel_key)]
    keys = pixel_key[starts]
    del pixel_key

    columns = {name: points_df[name].to_numpy() for name in points_df.columns}
    results = []
    for start, end in zip(starts, ends):
        rows = window_rows[start:end]
        group = pd.DataFrame({name: values[rows] for name, values in columns.items()}, index=points_df.index[rows])
        results.append(aggregation(group))
    aggregated = pd.Series(
        results,
        index=pd.MultiIndex.from_arrays(
            [keys // nb_pixels + first_row, keys % nb_pixels + origin_pixel[0]], names=["pixel_y", "pixel_x"]
        ),
    ).dropna()  # pixels where aggregation returned None -> NoData
    if not aggregated.empty and isinstance(aggregated.iloc[0], (dict, pd.Series)):
        # One output band per key, as groupby().apply() did
        aggregated = pd.DataFrame(aggregated.tolist(), index=aggregated.index)
    else:
        # `aggregation` returned a scalar: a single output band.
        aggregated = aggregated.to_frame(name="value")
    if aggregated.empty:
        # Every pixel's `aggregation` returned None (quality guard)
        raise ValueError(
            f"`aggregation` returned no result for the tile (tile_origin=({tile_origin_x}, "
            f"{tile_origin_y})): every pixel failed"
        )

    return aggregated, origin_pixel, nb_pixels


def build_pad_aggregation(
    scanning_angle: bool,
    limit_N_points: int,
    limit_flight_agl: float,
    deviation_days: int,
    z0: float,
    dz: float,
    nlayers: int | None,
    dz_low: float,
    nlayers_low: int | None,
    ground_margin: float,
    cover_type: str,
    height_cover: float,
    use_cover: bool,
    G: float,
    omega: float,
    keep_values: list,
    keep_classes: list,
) -> Callable[[pd.DataFrame], dict[str, float] | None]:
    """Bind PAD parameters once into an `aggregation` callable for `compute_pixel_aggregates`.

    The returned function adapts one pixel's points (the DataFrame that `compute_pixel_aggregates`
    gives for each pixel) to `pad_metrics_core`'s array-based signature.

    Args:
        See `pad_metrics_core` for every parameter.

    Returns:
        Callable[[pd.DataFrame], dict[str, float] | None]: pass as `aggregation` to
        `compute_pixel_aggregates`.
    """

    def aggregate(group: pd.DataFrame) -> dict[str, float] | None:
        return pad_metrics_core(
            gpstime=group["GpsTime"].to_numpy(dtype=np.float64),
            x=group["X"].to_numpy(dtype=np.float64),
            y=group["Y"].to_numpy(dtype=np.float64),
            h_abg=group["h_abg"].to_numpy(dtype=np.float64),
            z=group["Z"].to_numpy(dtype=np.float64),
            return_number=group["ReturnNumber"].to_numpy(dtype=np.float64),
            classification=group["Classification"].to_numpy(dtype=np.float64),
            x_sensor=group["X_sensor"].to_numpy(dtype=np.float64),
            y_sensor=group["Y_sensor"].to_numpy(dtype=np.float64),
            z_sensor=group["Z_sensor"].to_numpy(dtype=np.float64),
            scanning_angle=scanning_angle,
            limit_N_points=limit_N_points,
            limit_flight_agl=limit_flight_agl,
            deviation_days=deviation_days,
            z0=z0,
            dz=dz,
            nlayers=nlayers,
            dz_low=dz_low,
            nlayers_low=nlayers_low,
            ground_margin=ground_margin,
            cover_type=cover_type,
            height_cover=height_cover,
            use_cover=use_cover,
            G=G,
            omega=omega,
            keep_values=keep_values,
            keep_classes=keep_classes,
        )

    return aggregate
