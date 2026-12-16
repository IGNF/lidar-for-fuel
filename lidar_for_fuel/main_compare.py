#!/usr/bin/env python3
"""
Main script for comparing the IGN data with the INRAE reference, tile by tile.
Compares the preprocessed point clouds (step 1), the PAD profiles of 1 m (step 2) and the fuel metrics (step 3) of a
single tile or of all the tiles of a directory.
"""

import logging
import os
from functools import partial
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from lidar_for_fuel.compare import report_clouds, report_rasters
from lidar_for_fuel.compare.compare_clouds import (
    MissingInraeCloudError,
    compare_clouds,
    dimensions_from_config,
    match_tiles,
)
from lidar_for_fuel.compare.compare_rasters import (
    MissingInraeRasterError,
    compare_rasters,
    match_rasters,
)

logger = logging.getLogger(__name__)


def _folder(directory: str, folder: str | None) -> Path:
    """`folder` in `directory`, or `directory` itself if `folder` is null."""
    return Path(directory) / folder if folder else Path(directory)


def _step_directories(config: DictConfig, step: str) -> tuple[Path, Path]:
    """IGN and INRAE folders read by a step: `ign_folder` in `io.input_dir` and `inrae_folder` in
    `compare.inrae_dir`, from the section of the step in `compare`."""
    section = config.compare[step]
    return _folder(config.io.input_dir, section.ign_folder), _folder(config.compare.inrae_dir, section.inrae_folder)


def _compare_clouds_step(config: DictConfig, ign_dir: Path, inrae_dir: Path, output_dir: Path) -> None:
    """Step 1: compare the preprocessed clouds of each tile."""
    clouds = config.compare.clouds
    dimensions = dimensions_from_config(clouds.dimensions)

    # Headers only: which INRAE clouds touch each IGN tile
    filenames = [config.io.input_filename] if config.io.input_filename else None
    matches = match_tiles(ign_dir, inrae_dir, config.tile_geometry.tile_width, clouds.min_inrae_share, filenames)
    if not matches:
        logger.warning("No *.laz file in the input directory (%s): nothing to process", ign_dir)

    for match in matches:
        logger.info("Processing tile : %s", match.ign_file.stem)
        try:
            result = compare_clouds(
                match,
                dimensions=dimensions,
                ign_altitude=clouds.ign_altitude,
                inrae_altitude=clouds.inrae_altitude,
                min_coverage=clouds.min_coverage,
                trajectory_nodata=config.preprocessing.trajectory.nodata,
            )
        except MissingInraeCloudError as error:
            if filenames:  # the only tile asked for
                raise
            logger.warning("%s: tile skipped", error)
            continue
        report = report_clouds.write_report(result, output_dir, min_coverage=clouds.min_coverage)
        logger.info("Report written: %s", report)


def _compare_raster_step(
    config: DictConfig, ign_dir: Path, inrae_dir: Path, output_dir: Path, step: str, name: str, title: str
) -> None:
    """Raster step (steps 2 and 3): compare the IGN raster of each tile with the INRAE ones, band by band.

    Args:
        config (DictConfig): hydra configuration.
        ign_dir (Path): Folder of the IGN rasters.
        inrae_dir (Path): Folder of the INRAE rasters.
        output_dir (Path): Output directory.
        step (str): Step, and its section in `config.compare`.
        name (str): Name of the compared product in the file names of the reports.
        title (str): Title of the reports.
    """
    section = config.compare[step]
    product = section.product
    inrae_names = section.get("inrae_names")
    inrae_names = OmegaConf.to_container(inrae_names, resolve=True) if inrae_names else None
    suffix = f"_{product.ign}.tif"
    if config.io.input_filename:
        ign_files = [ign_dir / f"{Path(config.io.input_filename).stem}{suffix}"]
        if not ign_files[0].is_file():
            raise FileNotFoundError(f"The IGN raster ({ign_files[0]}) doesn't exist.")
    else:
        ign_files = sorted(ign_dir.glob(f"*{suffix}"))
        if not ign_files:
            logger.warning("No *%s file in the input directory (%s): nothing to process", suffix, ign_dir)

    # Headers only: which INRAE rasters touch each IGN tile
    inrae_files = sorted(inrae_dir.glob(f"*_{product.inrae}.tif"))
    matches = match_rasters(ign_files, inrae_files, config.tile_geometry.tile_width, section.min_inrae_share)

    for match in matches:
        logger.info("Processing tile : %s", match.ign_file.stem)
        try:
            result = compare_rasters(
                match, band_prefix=product.bands, min_coverage=section.min_coverage, inrae_names=inrae_names
            )
        except MissingInraeRasterError as error:
            if config.io.input_filename:  # the only tile asked for
                raise
            logger.warning("%s: tile skipped", error)
            continue
        report = report_rasters.write_report(
            result, output_dir, min_coverage=section.min_coverage, name=name, title=title
        )
        logger.info("Report written: %s", report)


# Function of each step of config.compare.steps
_STEPS = {
    "clouds": _compare_clouds_step,
    "pad": partial(_compare_raster_step, step="pad", name="pad", title="Étape 2 : profils PAD 1 m"),
    "fuel_metrics": partial(
        _compare_raster_step, step="fuel_metrics", name="metriques", title="Étape 3 : métriques de combustible"
    ),
}


@hydra.main(config_path="../configs/", config_name="config.yaml", version_base="1.2")
def main(config: DictConfig):
    """Compare the IGN data with the INRAE ones, for each step of `compare.steps`, and write a report per tile
    and per step.

    - "clouds": the preprocessed clouds of `<io.input_dir>/<compare.clouds.ign_folder>` with those of
      `<compare.inrae_dir>/<compare.clouds.inrae_folder>` (`tiles_preprocessing/` and `preproc/` by default).
    - "pad": the `*_pad_profile_1m.tif` rasters of `<io.input_dir>/<compare.pad.ign_folder>` with those of
      `<compare.inrae_dir>/<compare.pad.inrae_folder>` (`io.input_dir` itself and `pad_1m/` by default).
    - "fuel_metrics": the `*_fuel_metrics.tif` rasters of `<io.input_dir>/<compare.fuel_metrics.ign_folder>` with
      those of `<compare.inrae_dir>/<compare.fuel_metrics.inrae_folder>` (`io.input_dir` itself and
      `fuel_metrics/` by default), every band, after the INRAE bands of `compare.fuel_metrics.inrae_names` are
      given their IGN name.

    A null `ign_folder` or `inrae_folder` means `io.input_dir` or `compare.inrae_dir` itself.

    It can run either on a single tile (`io.input_filename`, the name of the IGN cloud: the raster of a raster step
    is `<stem of io.input_filename>_<compare.<step>.product.ign>.tif`, e.g. `_pad_profile_1m.tif`), or on all the
    tiles of the IGN folders.

    Args:
        config (DictConfig): hydra configuration (configs/config.yaml by default).

    Raises:
        ValueError: If `io.input_dir`, `io.output_dir` or `compare.inrae_dir` is empty, or if a step is unknown.
        FileNotFoundError: If `io.input_dir`, `compare.inrae_dir` or a folder read by a step does not exist,
            if the IGN raster of `io.input_filename` does not exist, or if no INRAE data covers its tile.
    """
    logging.basicConfig(level=logging.INFO)

    input_dir = config.io.input_dir
    if input_dir is None:
        raise ValueError("config.io.input_dir is empty, please provide an input directory in the configuration")
    inrae_dir = config.compare.inrae_dir
    if inrae_dir is None:
        raise ValueError("config.compare.inrae_dir is empty, please provide an input directory in the configuration")
    steps = list(config.compare.steps)
    unknown = [step for step in steps if step not in _STEPS]
    if unknown:
        raise ValueError(f"Unknown step(s) in config.compare.steps: {unknown}, expected some of {list(_STEPS)}")

    # The folders of every step are checked before the first one runs
    directories = {step: _step_directories(config, step) for step in steps}
    for directory in (input_dir, inrae_dir, *(d for pair in directories.values() for d in pair)):
        if not os.path.isdir(directory):
            raise FileNotFoundError(f"The input directory ({directory}) doesn't exist.")

    output_dir = config.io.output_dir
    if output_dir is None:
        raise ValueError("config.io.output_dir is empty, please provide an output directory in the configuration")
    os.makedirs(output_dir, exist_ok=True)

    for step in steps:
        logger.info("Step: %s", step)
        _STEPS[step](config, *directories[step], Path(output_dir))


if __name__ == "__main__":
    main()
