#!/usr/bin/env python3
"""
Main script for comparing the IGN data with the INRAE reference, tile by tile.
Compares the preprocessed point clouds (step 1) of a single tile or of all the tiles of a directory.
"""

import logging
import os
from pathlib import Path

import hydra
from omegaconf import DictConfig

from lidar_for_fuel.compare.compare_clouds import (
    MissingInraeCloudError,
    compare_clouds,
    dimensions_from_config,
)
from lidar_for_fuel.compare.report_clouds import write_report

logger = logging.getLogger(__name__)

# Folders of the preprocessed clouds, in the IGN directory and in the directory of the INRAE run
_IGN_CLOUDS_FOLDER = "preprocessed"
_INRAE_CLOUDS_FOLDER = "preproc"


@hydra.main(config_path="../configs/", config_name="config.yaml", version_base="1.2")
def main(config: DictConfig):
    """Compare preprocessed IGN clouds with the INRAE ones and write a report per tile.

    It can run either on a single cloud of `preprocessed/` (`io.input_filename`), or on each of its
    `.laz` files (the `.copc.laz` copies are ignored).

    Args:
        config (DictConfig): hydra configuration (configs/config.yaml by default).

    Raises:
        ValueError: If `io.input_dir`, `io.output_dir` or `compare.inrae_dir` is empty.
        FileNotFoundError: If `io.input_dir`, `compare.inrae_dir` or their folder of clouds does not exist,
            or if no INRAE cloud covers the tile of `io.input_filename`.
    """
    logging.basicConfig(level=logging.INFO)

    input_dir = config.io.input_dir
    if input_dir is None:
        raise ValueError("config.io.input_dir is empty, please provide an input directory in the configuration")
    inrae_dir = config.compare.inrae_dir
    if inrae_dir is None:
        raise ValueError("config.compare.inrae_dir is empty, please provide an input directory in the configuration")
    ign_clouds_dir = Path(input_dir) / _IGN_CLOUDS_FOLDER
    inrae_clouds_dir = Path(inrae_dir) / _INRAE_CLOUDS_FOLDER
    for directory in (input_dir, ign_clouds_dir, inrae_dir, inrae_clouds_dir):
        if not os.path.isdir(directory):
            raise FileNotFoundError(f"The input directory ({directory}) doesn't exist.")

    output_dir = config.io.output_dir
    if output_dir is None:
        raise ValueError("config.io.output_dir is empty, please provide an output directory in the configuration")
    os.makedirs(output_dir, exist_ok=True)
    clouds = config.compare.clouds
    dimensions = dimensions_from_config(clouds.dimensions)

    def main_on_one_tile(filename):
        logger.info("Processing tile : %s", os.path.splitext(filename)[0])
        result = compare_clouds(
            ign_file=ign_clouds_dir / filename,
            preproc_dir=inrae_clouds_dir,
            dimensions=dimensions,
            ign_altitude=clouds.ign_altitude,
            inrae_altitude=clouds.inrae_altitude,
            min_coverage=clouds.min_coverage,
            tile_width=config.tile_geometry.tile_width,
            n_bands=clouds.n_bands,
            trajectory_nodata=config.preprocessing.trajectory.nodata,
        )
        report = write_report(
            result, Path(output_dir), min_coverage=clouds.min_coverage, outlier_class=clouds.outlier_class
        )
        logger.info("Report written: %s", report)

    if config.io.input_filename:
        main_on_one_tile(config.io.input_filename)
    else:
        files = sorted(
            file for file in os.listdir(ign_clouds_dir) if file.endswith(".laz") and not file.endswith(".copc.laz")
        )
        if not files:
            logger.warning("No *.laz file in the input directory (%s): nothing to process", ign_clouds_dir)
        for file in files:
            try:
                main_on_one_tile(file)
            except MissingInraeCloudError as error:
                logger.warning("%s: tile skipped", error)


if __name__ == "__main__":
    main()
