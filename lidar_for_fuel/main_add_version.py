#!/usr/bin/env python3
"""
Main script writing the metadata of the LiDAR tiles, with the version of lidar_for_fuel, in a GeoPackage.
The metadata come from a tile index ("tableau d'assemblage", TA) in GeoJSON.
"""

import logging
import os
from pathlib import Path

import hydra
from omegaconf import DictConfig

from lidar_for_fuel.add_version.add_version_to_mtd import add_version_to_mtd
from lidar_for_fuel.add_version.export_mtd import export_mtd
from lidar_for_fuel.add_version.get_mtd_from_ta import get_mtd_from_ta

# Only for the metadata of the IGN release stream (see add_version):
# from lidar_for_fuel.add_version.compute_extent import compute_extent
# from lidar_for_fuel.add_version.download_mtd_from_geoplateforme import (
#     get_mtd_from_stream,
# )

logger = logging.getLogger(__name__)


def add_version(input_ta: Path, output_path: Path) -> None:
    """Add the lidar_for_fuel version to the metadata of all the tiles of a TA.
    Args:
        input_ta (Path): Path to the tile index ("tableau d'assemblage", TA) in GeoJSON, which
            holds the metadata of the tiles.
        output_path (Path): Path of the GeoPackage file to write. Parent directories are
            created when missing. An existing file is replaced. The geometries are in the reference
            system of the TA.
    """
    logger.info("Adding the lidar_for_fuel version to the metadata of %s", input_ta)

    metadata, epsg = get_mtd_from_ta(input_ta)
    export_mtd(add_version_to_mtd(metadata), output_path, epsg=epsg)

    # Other way to add metadata: from the release stream of the IGN (Géoplateforme, WFS), which only
    # holds the released tiles, without the production tiles at the edge of the blocks. It needs the
    # list of the LAS/LAZ files (las_files) and their EPSG code (epsg) instead of the TA.
    # extent = compute_extent(las_files)
    # metadata = get_mtd_from_stream(extent, epsg=epsg)
    # export_mtd(add_version_to_mtd(metadata), output_path, epsg=epsg)


@hydra.main(config_path="../configs/", config_name="config.yaml", version_base="1.2")
def main(config: DictConfig):
    """
    Args:
        config (DictConfig): hydra configuration (configs/config.yaml by default).
    """
    logging.basicConfig(level=logging.INFO)

    input_ta = config.add_version.input_ta
    if not input_ta:
        raise ValueError("config.add_version.input_ta is empty, please provide a TA (GeoJSON) in the configuration")
    if not os.path.isfile(input_ta):
        raise FileNotFoundError(f"The TA ({input_ta}) doesn't exist.")

    output_dir = config.add_version.output_dir
    if output_dir is None:
        raise ValueError(
            "config.add_version.output_dir is empty, please provide an output directory in the configuration"
        )
    if not os.path.isdir(output_dir):
        raise FileNotFoundError(f"The output directory ({output_dir}) doesn't exist.")

    output_filename = config.add_version.output_filename
    if output_filename is None:
        raise ValueError(
            "config.add_version.output_filename is empty, please provide an output filename in the configuration"
        )

    if not output_filename.endswith(".gpkg"):
        output_filename = output_filename + ".gpkg"

    add_version(
        input_ta=input_ta,
        output_path=os.path.join(output_dir, output_filename),
    )


if __name__ == "__main__":
    main()
