# LidarForFuel industrialization

This repo contains the code [lidarForFuel](https://github.com/oliviermartin7/LidarForFuel) written with R and developped by Olivier Martin : that code be re-written to accommodate specified changes to industralization.


## Content

lidarforfuel aims to compute fuel metrics from airborne LiDAR data and map them at a large scale. Currently, two R functions have been developed:
1) fPCpretreatment: pretreatment of a point cloud
2) pad_metrics: calculate PAD and
3) ffuelmetrics2Rast(): computing fuel metrics. These functions can be used either at the plot scale for specific analyses on small areas or at a large scale using a catalog of LiDAR tiles from the lidR package.

![Illustration summarising the global approach!](img/readme_1_general.png)

It is important to note that the function fCBDprofile_fuelmetrics for computing fuel metrics/profile needs as entry a pretreated point cloud obtained with the fPCpretreatment.



# Installation / Usage

This library can be used in different ways:
* directly from sources: `make install` creates a mamba environment with the required dependencies
* installed with `pip` from pypi: ` pip install lidar_for_fuel`
* used in a docker container: see documentation [Dockerfile](Dockerfile)

## Launching the steps

Each step is a [Hydra](https://hydra.cc) entry point: its parameters are in [configs/config.yaml](configs/config.yaml) and can be overridden on the command line. Each one runs on a single file (`io.input_filename`) or on all the files of a folder (`io.input_dir`), and writes its outputs in `io.output_dir`.

### Step 2 — PAD profile

```bash
python -m lidar_for_fuel.main_pad_profile io.input_dir=<preprocessed tiles> io.output_dir=<output dir>
```

Writes 8 rasters per tile in `io.output_dir`, among which `{stem}_pad_profile_1m.tif`, the PAD of the 1 m strata (bands `PAD_{dz}_{h_bottom}`), input of step 3. Example: [scripts/example_launch_pad_profile.sh](scripts/example_launch_pad_profile.sh).

### Step 3 — Fuel metrics

```bash
python -m lidar_for_fuel.main_fuel_metrics io.input_dir=<step 2 output dir> io.output_dir=<output dir>
```

- **Input**: the `*_pad_profile_1m.tif` files of `io.input_dir` (the other step 2 rasters of the folder are ignored), or only `io.input_filename` if it is set: a file name inside `io.input_dir`, which stays required.
- **Parameters**: the `fuel_metrics` section of the config (INRAE values by default). `fma_can` and `fma_shrub` are a value in [0.05, 0.5] kg/m² or the path to the FMA map; `pad_max` is the PAD cap applied when the PAD raster is read (5 by default). The existence of an FMA map is checked before the first tile; an FMA value and the values of an FMA map are checked tile by tile.
- **Output**: one `{stem}_fuel_metrics.tif` per tile (the `_pad_profile_1m` suffix is removed), on the grid of the PAD raster (10 m), one float32 band per metric, nodata NaN, named and ordered as in R `ffuelmetrics2`. The number of bands depends on the config: 19 + 8 × (number of ladder fuel thresholds) + (number of canopy top thresholds), i.e. 45 with the default config. Pixels without data (all-NaN PAD, or no FMA) are NaN on all the bands. The list of the bands is in the docstring of `fuel_metrics_core` ([lidar_for_fuel/fuel_metrics/calculate_fuel_metrics.py](lidar_for_fuel/fuel_metrics/calculate_fuel_metrics.py)).

Example: [scripts/example_launch_fuel_metrics.sh](scripts/example_launch_fuel_metrics.sh).

### Comparison with the INRAE reference

```bash
python -m lidar_for_fuel.main_compare io.input_dir=<IGN dir> io.output_dir=<output dir> compare.inrae_dir=<INRAE run dir>
```

Compares the IGN data with those of an INRAE run, tile by tile, for each step of `compare.steps` (`[clouds, pad, fuel_metrics]` by default; e.g. `"compare.steps=[pad]"` for step 2 only). The folders read by the chosen steps are checked before the first one runs.

#### Step 1: preprocessed clouds (`clouds`)

Compares the preprocessed clouds (step 1) of the IGN with those of an INRAE run, point by point.

- **Input**: the `.laz` files of `<IGN dir>/<compare.clouds.ign_folder>` (`preprocessed/`, the output directory of step 1) (the `.copc.laz` copies are ignored), or only `io.input_filename` if it is set, and the `*_preproc.laz` files of `<INRAE run dir>/<compare.clouds.inrae_folder>` (`preproc/`). A null folder means the directory itself. The headers of the IGN and INRAE clouds are read first, once, to find the INRAE tiles that cover each IGN tile: only those that cover at least `compare.clouds.min_inrae_share` of it (20 %) are read, usually 4, then cropped to the IGN tile; the thin strips of the tile in the other INRAE tiles are not compared.
- **Output**: for each tile, `<output dir>/<tile>/rapport_nuages_<tile>.md` (in French) and its figure: number of paired points, statistics and histograms of the differences IGN − INRAE (sensor position, normalized height), number of points per class. A tile without INRAE data is skipped with a warning.
- **Parameters**: the `compare.clouds` section of the config gives the IGN and INRAE folders (`ign_folder`, `inrae_folder`), the compared dimensions, the altitudes used to pair the points, the share of the IGN tile an INRAE tile must cover to be read (20 %) and the coverage below which the report warns (99 %). The tile is compared INRAE tile by INRAE tile, to limit the memory used. The tile width is `tile_geometry.tile_width`.
- **Resources**: about 3 min and 3.5 GB of memory for a tile of 42 million points.

#### Step 2: PAD profiles of 1 m (`pad`)

Compares the `pad_profile_1m` rasters of the IGN with the `pad_1m` rasters of an INRAE run, band by band.

- **Input**: the `*_pad_profile_1m.tif` files of `<IGN dir>/<compare.pad.ign_folder>`, or of `<IGN dir>` itself if `ign_folder` is null (default), or only `<stem of io.input_filename>_pad_profile_1m.tif` if `io.input_filename` is set, and the `*_pad_1m.tif` rasters (tiles of 500 m) of `<INRAE run dir>/<compare.pad.inrae_folder>` (`pad_1m/`; the run dir itself if null). As for the clouds, the extents of the INRAE rasters are read once, from their headers, to find those that cover at least `compare.pad.min_inrae_share` of each IGN tile (20 %); the extent of an IGN tile comes from the `_XXXX_YYYY_` of its file name. Only the window of the tile in each kept INRAE raster is read, and only its `PAD_1_*` bands. IGN and INRAE must be on the same grid (same pixel size, origins shifted by whole pixels): there is no resampling.
- **Compared pixels**: entirely inside the IGN tile and the part of a kept INRAE raster, valid on both sides, and not 0 on both sides. The bands are paired by name, whatever the case; a band on one side only is listed and not compared.
- **Output**: for each tile, `<output dir>/<tile>/rapport_pad_<tile>.md` (in French) and its figure `nuages_pad_<tile>.png`: per band, n, means, bias, relative bias, MAE, RMSE, slope, intercept and R² of the fitted line INRAE = slope × IGN + intercept, and a density plot per band with compared pixels. A tile without INRAE raster is skipped with a warning.
- **Parameters**: the `compare.pad` section of the config: `ign_folder` and `inrae_folder`, `product` (suffixes of the IGN and INRAE rasters, prefix of the compared bands), `min_inrae_share` (20 %) and `min_coverage` (99 %).
- **Empty bands**: a compared band without any value on the IGN side, or on the INRAE side, on the part of the tile covered by the kept INRAE rasters stays in the table with n = 0 and "—", and is listed as empty on that side.

#### Step 3: fuel metrics (`fuel_metrics`)

Compares the `fuel_metrics` rasters of the IGN with those of an INRAE run, band by band, with the method of step 2 (pairing, grid, compared pixels, statistics, density plots).

- **Input**: the `*_fuel_metrics.tif` files of `<IGN dir>/<compare.fuel_metrics.ign_folder>` (`<IGN dir>` itself by default), or only `<stem of io.input_filename>_fuel_metrics.tif` if `io.input_filename` is set, and the `*_fuel_metrics.tif` rasters (INRAE tiles) of `<INRAE run dir>/<compare.fuel_metrics.inrae_folder>` (`fuel_metrics/`), not the `fuel_metrics.tif` mosaic. Every band is compared (45 with the default config).
- **Band names**: the INRAE bands listed in `compare.fuel_metrics.inrae_names` (INRAE name -> IGN name, whatever the case) are given their IGN name before the pairing: `FL_k1.NA` and `FL_k2.NA` by default. The renamed bands are listed in the report. Without this table, the names are paired as they are: use `~compare.fuel_metrics.inrae_names` or `compare.fuel_metrics.inrae_names=null` on the command line to pair the names as they are (`compare.fuel_metrics.inrae_names={}` does not empty the table: Hydra merges dicts). The categorical metrics (`ProfType*`) are compared as the others.
- **Output**: for each tile, `<output dir>/<tile>/rapport_metriques_<tile>.md` (in French) and its figure `nuages_metriques_<tile>.png`, as for step 2. The bands empty on a side are listed.
- **Parameters**: the `compare.fuel_metrics` section of the config: as `compare.pad`, plus `inrae_names`.

Example: [scripts/example_launch_compare.sh](scripts/example_launch_compare.sh).

## Project tree


* `.github/`: folder containing issue templates and GitHub Actions;
* `.vscode/`: folder containing a VS Code configuration for the project;
* `configs/`: folder containing YAML file to configure the code;
* `doc/`: folder containing documentation .md files (e.g., install.md);
* `data/`: folder containing data for tests;
* `img/`: folder containing images;
* `lidar_for_fuel/`: folder contains the code;
* `scripts/`: folder contains examples for lauching the code;
* `tests/`: scripts and instructions for running tests;
* `README.md`: this file


# Dev / Build

## Contribute

Every time the code is changed, think of updating the version file: [lidar_for_fuel/_version.py](lidar_for_fuel/_version.py`)

Please log your changes in [CHANGELOG.md](CHANGELOG.md)

To lint the code automatically on commit, install the precommit hooks with ```make install-precommit```

## Tests

Create the conda environment: `make install`

Run unit tests: `make testing`

## Pip package

To generate a pip package and deploy it on pypi, use the [Makefile](Makefile) at the root of the repo:

* `make build`: build the library
* `make install`: update environment with mamba
* `make deploy` : deploy it on pypi

## Docker image

To build a docker image with the library installed: `make docker-build`

To test the docker image: `make docker-test`


# Contacts


| Nom      | Prénom  | mail                  | fonction |
| -------- | ------- | --------------------- | -------- |
| DUPAYS   | Malvina | malvina.dupays@ign.fr | DSI IGN  |
| VAUCHIER | Lea     | lea.vauchier@ign.fr   | DSI IGN  |
