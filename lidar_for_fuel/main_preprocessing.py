#!/usr/bin/env python3
"""
Main script for LiDAR file validation in fPC preprocessed pipeline.
Validates single file or all files in directory.
"""

import logging
import os
import tempfile
from pathlib import Path

import hydra
import pdal
from omegaconf import DictConfig
from pdaltools.check_las import check_pdal_can_open_file_with_retry_decorator

from lidar_for_fuel.commons.filter_points_by_dimension_values import (
    filter_by_dimension_values,
)
from lidar_for_fuel.preprocessing.add_trajectory import add_trajectory_to_points
from lidar_for_fuel.preprocessing.download_dtm_from_geoplateforme import download_dtm
from lidar_for_fuel.preprocessing.filter_outliers import detect_outliers
from lidar_for_fuel.preprocessing.normalize_height_by_dtm import (
    add_h_agl,
    filter_z_by_height,
)
from lidar_for_fuel.preprocessing.validate_lidar_file import check_lidar_file

logger = logging.getLogger(__name__)

# Standard parameters of the output clouds, after pdaltools.standardize_format. writers.copc sets the LAS version
# (1.4), the compression and the point format (6, 7 or 8, from the color dimensions) itself, and rejects these options.
STANDARD_PARAMETERS = dict(
    forward="all",
    global_encoding=17,  # GPS time in standard format, projection in WKT
    # X and Y in double: float32 is too coarse for the Lambert-93 coordinates (0.5 m on Y)
    extra_dims=["X_sensor=double", "Y_sensor=double", "Z_sensor=float32", "h_agl=float32"],
    scale_x=0.01,  # precision of the stored coordinates
    scale_y=0.01,
    scale_z=0.01,
    offset_x=0,
    offset_y=0,
    offset_z=0,
)

# Extra dimensions of the input clouds, written in the output when the input has them: name in PDAL -> name and type in
# the file. The markers are 0 or 1 (LAS has no boolean type). PDAL reads a dimension named "Time" as its own
# "OffsetTime".
INPUT_EXTRA_DIMS = {"dtm_marker": "dtm_marker=uint8", "dsm_marker": "dsm_marker=uint8", "OffsetTime": "Time=double"}


@check_pdal_can_open_file_with_retry_decorator(delay=10, filepath="output_path")
def preprocess_one_tile(
    input_filename: str,
    trajectory_dir: str,
    output_path: str,
    srid: str = "EPSG:2154",
    filter_dimension: str = "Classification",
    filter_values: list = [1, 2, 3, 4, 5, 6, 9, 17, 64, 67],
    nodata_value: float = -9999.0,
    min_height_filter: float = -3.0,
    height_filter: float = 80.0,
    trajectory_nodata: int = 0,
    mean_k: int = 5,
    multiplier: float = 10.0,
    dtm_layer: str = "IGNF_LIDAR-HD_MNT_ELEVATION.ELEVATIONGRIDCOVERAGE.LAMB93",
    dtm_epsg: int = 2154,
    dtm_resolution: float = 0.5,
    dtm_timeout: int = 60,
    dtm_path: str = None,
) -> None:
    """Run the full preprocessing pipeline on one tile.

    If ``dtm_path`` is provided the DTM download is skipped and that file is
    used directly. This allows tests to inject a local DTM without a network
    call while keeping the download step as the default production behaviour.

    Args:
        input_filename: Path to the input LAS/LAZ file.
        trajectory_dir: Folder containing JSON trajectory files.
        output_path: Path for the output COPC file (`.copc.laz`).
        srid: Spatial reference of the input and output files. Default: EPSG:2154.
        filter_dimension: LiDAR dimension used for class filtering. Default: Classification.
        filter_values: Classification values to keep (config.preprocessing.filter.keep_values).
        nodata_value: Value assigned to h_agl for NoData DTM pixels. Default: -9999.
        min_height_filter: Minimum height above ground to keep (m). Default: -3.
        height_filter: Maximum height above ground to keep (m). Default: 80.
        trajectory_nodata: Value for sensor fields when no trajectory is found. Default: 0.
        mean_k: Number of nearest neighbours for outlier detection. Default: 5.
        multiplier: Standard deviation multiplier for outlier detection. Default: 10.
        dtm_layer: IGN Géoplateforme layer identifier for DTM download.
        dtm_epsg: EPSG code for DTM download. Default: 2154.
        dtm_resolution: DTM pixel size in metres. Default: 0.5.
        dtm_timeout: Timeout in seconds for the DTM download. Default: 60.
        dtm_path: Path to an existing DTM GeoTIFF. If provided, skips the download.
    """
    pipeline = check_lidar_file(input_filename, srid)
    pipeline = filter_by_dimension_values(pipeline, filter_dimension, filter_values)
    pipeline.execute()
    points = pipeline.arrays[0]

    filename = os.path.basename(input_filename)
    input_dir = os.path.dirname(input_filename)

    if dtm_path is None:
        with tempfile.TemporaryDirectory() as tmp_dtm_dir:
            dtm_path = download_dtm(filename, input_dir, dtm_layer, tmp_dtm_dir, dtm_epsg, dtm_resolution, dtm_timeout)
            points = add_h_agl(points, dtm_path, nodata_value=nodata_value)
            points = filter_z_by_height(points, min_height_filter, height_filter)
    else:
        points = add_h_agl(points, dtm_path, nodata_value=nodata_value)
        points = filter_z_by_height(points, min_height_filter, height_filter)

    points = add_trajectory_to_points(points, trajectory_dir, trajectory_nodata)

    pipeline_out = pdal.Pipeline(arrays=[points])
    pipeline_out = detect_outliers(pipeline_out, mean_k, multiplier)
    # writers.copc rejects "all" next to typed dimensions: the input ones are listed by name
    kept_dims = [dim for pdal_name, dim in INPUT_EXTRA_DIMS.items() if pdal_name in points.dtype.names]
    parameters = STANDARD_PARAMETERS | {"extra_dims": STANDARD_PARAMETERS["extra_dims"] + kept_dims}
    (pipeline_out | pdal.Writer.copc(filename=output_path, a_srs=srid, **parameters)).execute()


@hydra.main(config_path="../configs/", config_name="config.yaml", version_base="1.2")
def main(config: DictConfig):
    """Normalize and add various attributes of the input LAS/LAZ file and save it as COPC file.

    It can run either on a single file, or on each file of a folder.

    Args:
        config (DictConfig): hydra configuration (configs/config.yaml by default).
    """
    logging.basicConfig(level=logging.INFO)

    input_dir = config.io.input_dir
    if input_dir is None:
        raise ValueError("config.io.input_dir is empty, please provide an input directory in the configuration")
    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"The input directory ({input_dir}) doesn't exist.")

    trajectory_dir = config.io.input_trajectory_dir
    if trajectory_dir is None:
        raise ValueError(
            "config.io.input_trajectory_dir is empty, please provide an input directory in the configuration"
        )
    if not os.path.isdir(trajectory_dir):
        raise FileNotFoundError(f"The input directory ({trajectory_dir}) doesn't exist.")

    output_dir = config.io.output_dir
    if output_dir is None:
        raise ValueError("config.io.output_dir is empty, please provide an input directory in the configuration")
    os.makedirs(output_dir, exist_ok=True)

    initial_las_filename = config.io.input_filename

    def main_on_one_tile(filename):
        tile_stem = Path(filename).stem.removesuffix(".copc")
        logging.info(f"\nProcessing tile : {tile_stem}")
        preprocess_one_tile(
            input_filename=os.path.join(input_dir, filename),
            trajectory_dir=trajectory_dir,
            output_path=os.path.join(output_dir, f"{tile_stem}.copc.laz"),
            srid=config.io.spatial_reference,
            filter_dimension=config.preprocessing.filter.dimension,
            filter_values=list(config.preprocessing.filter.keep_values),
            nodata_value=config.dtm.nodata_value,
            min_height_filter=config.preprocessing.normalize.min_height_filter,
            height_filter=config.preprocessing.normalize.height_filter,
            trajectory_nodata=config.preprocessing.trajectory.nodata,
            mean_k=config.preprocessing.filter_outlier.mean_k,
            multiplier=config.preprocessing.filter_outlier.multiplier,
            dtm_layer=config.dtm.download.dtm_layer,
            dtm_epsg=config.dtm.download.epsg,
            dtm_resolution=config.dtm.download.resolution,
            dtm_timeout=config.dtm.download.timeout,
        )

    if initial_las_filename:
        main_on_one_tile(initial_las_filename)
    else:
        for file in os.listdir(input_dir):
            main_on_one_tile(file)


if __name__ == "__main__":
    main()
