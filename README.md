# LidarForFuel industrialization

This repo contains the code [lidarForFuel](https://github.com/oliviermartin7/LidarForFuel) written with R and developped by Olivier Martin : that code be re-written to accommodate specified changes to industralization.


## Content

Lidar-for-fuel aims to compute fuel metrics from airborne LiDAR data and map them at a large scale. 

The main workflow has three steps:
1. `fPCpretreatment()` has to match the `main_preprocessing.py` : normalizes the point cloud and adds sensor trajectory. 
2. `pad_metrics()` has to match the `main_pad_profile.py` : computes vertical plant area density (PAD) profiles.
3. `ffuelmetricsRast()` has to match the `main_fuel_metrics.py` : derives fuel metrics from the profiles.

Other package functions can help you estimate sensor trajectories, calculate fuel mass per area from leaf mass area and wood density, compare the result and filter point clouds.

![Illustration summarising the global approach!](img/workflow_fuel_metrics.png)

It's important to note that this diagram comes from code developed by INRAE.



# Installation / Usage

This library can be used in different ways:
* directly from sources: `make install` creates a mamba environment with the required dependencies
* installed with `pip` from pypi: ` pip install lidar_for_fuel`
* used in a docker container: see documentation [Dockerfile](Dockerfile)


## Launching the steps

Each step is a [Hydra](https://hydra.cc) entry point: its parameters are in [configs/config.yaml](configs/config.yaml) and can be overridden on the command line. Each one runs on a single file (`io.input_filename`) or on all the files of a folder (`io.input_dir`), and writes its outputs in `io.output_dir`.


### Step 1.A — Preprocessing

```bash
python -m lidar_for_fuel.main_preprocessing io.input_dir=<point cloud dir> io.input_trajectory_dir=<trajectory dir> io.output_dir=<output dir>
```

Filters the classes of each tile, adds the height above ground ( `h_agl`) and the position of the sensor to its points (`X_sensor`, `Y_sensor`and `Z_sensor`), and detects the outliers.

#### **Inputs**: 
- `io.input_dir` : The folder which contains LAS/LAZ tiles; or only file, it must also use the parameter `io.input_filename`.
- `io.input_trajectory_dir` : The folder which contains the trajectories in GeoJSON (`.json`) per flight axis, with `_axe_<PointSourceId>` in its name. 
- The LiDAR HD `DTM` of each tile (0.5 m) is downloaded from the IGN Géoplateforme: an internet connection is required.

#### **Parameters**: 
- The `preprocessing` section of the config gives : 
```
  filter:  # Classes to keep 
    dimension: Classification
    keep_values: [1, 2, 3, 4, 5, 6, 9, 17, 18, 64, 67]  
  filter_outlier: # Parameters for detecting the outliers with statistical method
    mean_k: 5
    multiplier: 10
  normalize: # The heights above ground kept 
    min_height_filter: -3
    height_filter: 80
  trajectory: #  The sensor position of the points without trajectory
    nodata: 0
```
- The `DTM` section of the config gives :
```
dtm:
  download:
    resolution: 0.5 # Pixel size in metres
    dtm_layer : "IGNF_LIDAR-HD_MNT_ELEVATION.ELEVATIONGRIDCOVERAGE.LAMB93"
    timeout: 60
    epsg: 2154
  input_filename: null
  output_subfolder: "DTM"
  nodata_value: -9999  # h_agl value assigned to points on NoData DTM pixels

```
#### **Output**: 
- `io.output_dir` : The folder where the preprocessed clouds are written: one COPC file `<tile>.copc.laz` per tile, with the name of the input tile, input of step 2. The dimensions `h_agl` (height above ground), `X_sensor`, `Y_sensor` and `Z_sensor` are added; `Z` stays the altitude. The outliers are kept, in class 18. The points without DTM value are removed. The clouds have a standard format: LAS 1.4, scale 0.01, offset 0, projection of `io.spatial_reference` in WKT (global encoding 17); `X_sensor` and `Y_sensor` are in float64, `Z_sensor` and `h_agl` in float32; the extra dimensions `dtm_marker` and `dsm_marker` (0 or 1, in uint8) and `Time` (in float64) are kept when the input has them, the other extra dimensions of the input are not written; the colors of the input are kept, and the point format depends on them: 6 without color, 7 with RGB, 8 with RGB and infrared.

Example: [scripts/example_launch_preprocessing.sh](scripts/example_launch_preprocessing.sh).

### Step 1.B — Metadata of the tiles

```bash
python -m lidar_for_fuel.main_add_version add_version.input_ta=<TA.geojson> add_version.output_dir=<output dir> add_version.output_filename=<name>.gpkg
```

Writes the metadata of the tiles, with the version of lidar_for_fuel, in a GeoPackage. The metadata come from the tile index ("tableau d'assemblage", TA) of the block, which also holds the production tiles at the edge of the block; no internet connection is required.

#### **Inputs**: 
- `add_version.input_ta` (mandatory) : The TA in GeoJSON, one feature per tile. An error is raised if one of the attributes below is missing, if the TA has no reference system (`crs`), or if it holds no tile. The point clouds are not read.

#### **Output**: 
- `<add_version.output_dir>/<add_version.output_filename>` : The GeoPackage (layer `metadata`), with one feature per tile of the TA, in the reference system of the TA (`io.spatial_reference` is not used). The tiles without geometry are ignored, with a warning. The other attributes of the TA are not written. The output folder must exist; an existing file is replaced.

| Attribute | TA attribute | Value |
|---|---|---|
| `coordonnees_nw` | `nom` | text |
| `systeme_planimetrique` | `rig` | text |
| `systeme_altimetrique` | `rea` | text |
| `code_mission` | `codemissio` | text |
| `moa_acquisition` | `mouvrage` | text |
| `moe_acquisition` | `moeuvreacq` | text |
| `moe_classement_automatique` | `moeuvrecla` | text |
| `moe_classement_manuel` | `moeuvreopt` | text |
| `date_debut_acquisition` | `datedebut` | `yyyy-mm-dd` |
| `date_fin_acquisition` | `datefin` | `yyyy-mm-dd` |
| `date_edition` | `dateeditio` | `yyyy-mm-dd` |
| `capteur` | `instrument` | list of sensors, in JSON |
| `nombre_points` | `nb_pts` | integer |
| `procede_classement` | `classement`, `reprises` | see below |
| `version_lidarforfuel` | | version of lidar_for_fuel |

| `classement` | `reprises` | `procede_classement` |
|---|---|---|
| LHDSTV1 | NR | ST_AUTO |
| LHDSTV1 | LHDSTV1 | ST_AUTO_MANUEL |
| LHDSTV1 | LHDOV1 | ST_AUTO_MANUEL_POST_EXP |
| LHDSTV1 | LHDOV3 | ST_AUTO_MANUEL_POST_MIXAGE |
| LHDV5 | NR | IGN_AUTO_V5 |
| LHDV5DROM | NR | IGN_AUTO_DROM |
| LHDV5 | LHDOV0 | IGN_AUTO_MANUEL |
| LHDV5 | LHDOV1 | IGN_AUTO_POST_EXP |
| LHDV5 | LHDOV2 | IGN_AUTO_POST_CHAMPS |
| LHDV5 | LHDOV3 | IGN_AUTO_POST_MIXAGE |
| LHDV5 | LHDOV4 | IGN_AUTO_POST_CHAMPS_MIXAGE |

For any other pair, `procede_classement` is empty and a warning lists the pairs.

Example: [scripts/example_launch_add_version.sh](scripts/example_launch_add_version.sh).


### Step 2 — PAD profile

```bash
python -m lidar_for_fuel.main_pad_profile io.input_dir=<preprocessed tiles> io.output_dir=<output dir>
```
Computes vertical plant area density (PAD) profiles : 9 rasters (.GeoTiff).

```
    # 1. PAD (Plant Area Density), low strata (dz_low=0.5 m, 0-2 m, 4 strata)
    "PAD_0.5_0":   ...,  # PAD between 0 and 0.5 m (m²/m³), capped at 5
    "PAD_0.5_0.5": ...,  # PAD between 0.5 and 1 m
    "PAD_0.5_1":   ...,  # PAD between 1 and 1.5 m
    "PAD_0.5_1.5": ...,  # PAD between 1.5 and 2 m

    # 2. PAD (Plant Area Density) profile (dz=1 m, 0-60 m, 60 strata)
    "PAD_1_0":  ...,     # PAD between 0 and 1 m (m²/m³), capped at 5
    "PAD_1_1":  ...,     # PAD between 1 and 2 m
    "PAD_1_2":  ...,     # PAD between 2 and 3 m
    # ...
    "PAD_1_i":  ...,     # PAD between i and i+1 m
    # ...
    "PAD_1_59": ...,     # PAD between 59 and 60 m

    # 3. Point classes per pixel (after temporal filtering, before vegetation/ground subsetting)
    "Class_1":  ...,     # number of class 1 points (unclassified)
    "Class_2":  ...,     # number of class 2 points (ground)
    "Class_3":  ...,     # number of class 3 points (low vegetation)
    "Class_4":  ...,     # number of class 4 points (medium vegetation)
    "Class_5":  ...,     # number of class 5 points (high vegetation)
    "Class_6":  ...,     # number of class 6 points (building)
    "Class_9":  ...,     # number of class 9 points (water)
    "Class_17": ...,     # number of class 17 points (bridge deck)
    "Class_18": ...,     # number of class 18 points (high noise)
    "Class_64": ...,     # number of class 64 points
    "Class_66": ...,     # number of class 66 points
    "Class_67": ...,     # number of class 67 points
    "Total":    ...,     # number of points, all classes combined (>= sum of Class_*)

    # 4. Number of incoming rays (N) per height stratum (main profile, dz=1 m)
    "N_1_0":  ...,       # rays entering the 0-1 m stratum
    "N_1_1":  ...,       # rays entering the 1-2 m stratum
    # ...
    "N_1_59": ...,       # rays entering the 59-60 m stratum

    # 5. Number of intercepted rays (Ni) per height stratum (main profile, dz=1 m)
    "Ni_1_0":  ...,      # interceptions in the 0-1 m stratum (<= N_1_0)
    "Ni_1_1":  ...,      # interceptions in the 1-2 m stratum (<= N_1_1)
    # ...
    "Ni_1_59": ...,      # interceptions in the 59-60 m stratum (<= N_1_59)

    # 6. Cover
    "Cover_h_pad": ...,  # cover at the height_cover threshold (NaN if use_cover=False)
    "Cover_2":     ...,  # vegetation cover above 2 m
    "Cover_4":     ...,  # vegetation cover above 4 m
    "Cover_6":     ...,  # vegetation cover above 6 m

    # 7. Scan angle
    "cos_theta": ...,    # mean cosine of the scan angle (1.0 if scanning_angle=False)

    # 8. Dates, from filter_points_by_date
    "Date_maj": ...,     # most frequent acquisition date (center of the ±deviation_days window)
    "Date_min": ...,     # lower bound of the window: Date_maj - deviation_days
    "Date_max": ...,     # upper bound of the window: Date_maj + deviation_days

    # 9. Path length
    "pl_facteur": ...,   # correction factor for computing the ray path length
```

#### **Inputs**: 
- `io.input_dir` : The folder which contains the tiles, output of step 1. Only its `.copc.laz` files are read, the other files are ignored. To process only one file, which must also be a `.copc.laz`, also use the parameter `io.input_filename`.

#### **Parameters**: 
- The `pad_profile` section of the config gives : 
```
pad_profile:
  buffer:
    size: 10  # buffer width (m) merged in from neighboring tiles to avoid edge effects
  cos_theta:
    scanning_angle: True
    limit_N_points: 0 # Minimum number of point in the pixel/plot for computing profiles & metrics
    limit_flight_agl: 800 # Limit flight height above ground in m. If the distance between the flight height and the ground and (Z_sensor - Zref) is lower than `limit_flight_agl`, NULL is returned
  compute_ni_n:
    z0: 0.0 # Minimum height of the first layer in meters
    dz: 1.0 # Height of a layer in meters
    nlayers: 60 # Number of layers
    dz_low: 0.5
    nlayers_low: 4
    ground_margin: 0.1 # Margin between the ground (Z=0) and the minimum height of the first layer in meters. This margin is used to remove the points near the ground from the PAD computation
  compute_cover:
    cover_type: "all" # Should all returns or only first returns be considered for cover estimation
    height_cover: 4.0 # The height from which the canopy cover should be estimated
    use_cover: True #  Use cover for PAD estimates
  compute_pad:
    G: 0.5 # Leaf projection ratio
    omega: 0.87 # Clumping factor
    keep_values: [2, 3, 4, 5, 9]
  create_raster: # Cosia grid
    origin_x: 98039.75
    origin_y: 7111486.75
    resolution_factor: 10.0
```

#### **Output**: 
- `io.output_dir` : The folder which contains 9 rasters (`.GeoTiff`) per tile, among which `{stem}_pad_profile_1m.tif`, the PAD of the 1 m strata (bands `PAD_{dz}_{h_bottom}`), input of step 3. 

Example: [scripts/example_launch_pad_profile.sh](scripts/example_launch_pad_profile.sh).


### Step 3 — Fuel metrics

```bash
python -m lidar_for_fuel.main_fuel_metrics io.input_dir=<step 2 output dir> io.output_dir=<output dir>
```
Derives fuel metrics from the profiles. the raster `fuel_metrics.tif` per tile contains 45 bands : 
```
    # All values are decimals, except ProfType* (integers stored as float32)

    # 1. Fuel loads
    "CLFL":  ...,              # canopy and ladder fuel load above canopy_height_threshold (kg/m²), >= 0
    "FL_k1": ...,              # fuel load of the 1st stratum, uncorrected (kg/m²), >= 0
    "FL_k2": ...,              # fuel load of the 2nd stratum, uncorrected (kg/m²), >= 0

    # 2. Ladder fuel metrics, for each ladder threshold s (0p010, 0p020, 0p050)
    "LadderBot_0p010": ...,    # bottom of the ladder fuel, s=0.010 (m), 0-60
    "LadderBot_0p020": ...,    # bottom of the ladder fuel, s=0.020
    "LadderBot_0p050": ...,    # bottom of the ladder fuel, s=0.050

    "LadderTop_0p010": ...,    # top of the ladder fuel, s=0.010 (m), 0-60
    "LadderTop_0p020": ...,    # top of the ladder fuel, s=0.020
    "LadderTop_0p050": ...,    # top of the ladder fuel, s=0.050

    "LadderLoad_0p010": ...,   # ladder fuel load, s=0.010 (kg/m²), >= 0
    "LadderLoad_0p020": ...,   # ladder fuel load, s=0.020
    "LadderLoad_0p050": ...,   # ladder fuel load, s=0.050

    "SFLeq0_0p010": ...,       # equivalent surface fuel load, Perrakis (2025), simple formula, s=0.010 (kg/m²), >= 0
    "SFLeq0_0p020": ...,       # same, s=0.020
    "SFLeq0_0p050": ...,       # same, s=0.050

    "SFLeq_intot_0p010": ...,  # equivalent surface fuel load, Perrakis (2025), integrated formula, s=0.010 (kg/m²), >= 0
    "SFLeq_intot_0p020": ...,  # same, s=0.020
    "SFLeq_intot_0p050": ...,  # same, s=0.050

    # Profile type: 1 = no canopy
    #               2 = canopy without ladder fuel
    #               3 = ladder fuel continuous from the surface
    #               4 = suspended ladder fuel
    "ProfType_0p010": ...,     # profile type, s=0.010, in {1, 2, 3, 4}
    "ProfType_0p020": ...,     # profile type, s=0.020
    "ProfType_0p050": ...,     # profile type, s=0.050

    "CFL_0p010": ...,          # canopy fuel load above LadderTop, s=0.010 (kg/m²), >= 0
    "CFL_0p020": ...,          # canopy fuel load above LadderTop, s=0.020
    "CFL_0p050": ...,          # canopy fuel load above LadderTop, s=0.050

    "FSG_0p010": ...,          # fuel strata gap, s=0.010 (m), >= 0
    "FSG_0p020": ...,          # fuel strata gap, s=0.020
    "FSG_0p050": ...,          # fuel strata gap, s=0.050

    # 3. Canopy heights
    "CTH_0p0012": ...,         # canopy top height, density threshold 0.0012 (m), 0-60
    "CTH_0p0100": ...,         # canopy top height, density threshold 0.0100 (m), 0-60
    "CDH":    ...,             # dominant height, capped by CTH_0p0100 (m), 0-60
    "CBH":    ...,             # canopy base height (m), 0-60
    "CBH2":   ...,             # "continuous" canopy base height, main metric (m), >= canopy_height_threshold (1 m), <= 60
    "FSG":    ...,             # copy of FSG_0p020 (default threshold) (m), >= 0
    "CBHlow": ...,             # canopy base height searched in the lower part, between 1 m and CTH/3 (m), 0-60

    # 4. CBD (Canopy Bulk Density) (kg/m³), between 0 and bd_max (1)
    "CanBDmax":    ...,        # maximum CBD, used to find CBH
    "CanBDmin":    ...,        # minimum CBD, used to find CBH
    "CanBDlowmax": ...,        # maximum CBD in the lower part, used to find CBHlow
    "CanBDlowmin": ...,        # minimum CBD in the lower part, used to find CBHlow
    "CBDcan":      ...,        # mean CBD between CBH2 and min(CDH, CTH)

    # CBD of the stratum whose lower bound equals CBH, CBH2 or CBHlow,
    # taken from the CBD of the first computation (FMA cut at CHT)
    "CBD_cbh":    ...,         # CBD of the stratum starting at CBH
    "CBD_cbh2":   ...,         # CBD of the stratum starting at CBH2 (NaN when CBH2 does not come from 3A)
    "CBD_cbhlow": ...,         # CBD of the stratum starting at CBHlow

    # 5. Copies of the default threshold values (s=0p020)
    "LFL":      ...,           # copy of LadderLoad_0p020 (kg/m²), >= 0
    "CFL":      ...,           # copy of CFL_0p020 (kg/m²), >= 0
    "ProfType": ...,           # copy of ProfType_0p020, in {1, 2, 3, 4}
```

#### **Inputs**: 
- `io.input_dir` : The folder which contains `*_pad_profile_1m.tif` files (.GeoTiff), output of step 2; or only file, it must also use the parameter `io.input_filename`.

#### **Parameters**: 
- The `fuel_metrics` section of the config gives : 
```
fuel_metrics:
  fma_can: 0.2543576 # Fuel mass area in kg/m2 for canopy
  fma_shrub: 0.2543576 # Fuel mass area in kg/m2 for shrub
  smooth_pad: false # If true PADval is smoothed by a moving average with a window of 3
  ladder_fuel_bd_thresholds: [0.01, 0.02, 0.05] # Minimal bulk density thresholds for Ladder fuels (kg/m3)
  canopy_height_threshold: 1 # Default minimal value of height in m for canopy/ladder (versus surface fuel) to look for CBH and CTH, typically 1 to 3 m (default 1m)
  canopy_bd_thresh_frac: 0.3 # Fraction threshold to combine CBDmin and CBDmax to look for CBH (0.5 is average, 0.1 is close to CBDmin)
  canopy_top_bd_thresholds: [0.0012, 0.01] # Minimal bulkDensity to look for CTH (canopy height but in terms of fuel<Height)
  cbh_threshold_ratio: 0.333 # Ratio of total height above which we look for CBH
  bd_max: 1 # Max value of bulk density kg/m3 for canopy (above CanopyHeightThreshold=1 m only) 
  m_perrakis: 2.5 # M factor from Perrakis 2025
  pad_max: 5 # PAD cap (m²/m³) applied when step 3 reads the PAD raster
```

#### **Output**: 
- `io.output_dir` : The folder which contains `{stem}_fuel_metrics.tif` (`.GeoTiff`) per tile.

Example: [scripts/example_launch_fuel_metrics.sh](scripts/example_launch_fuel_metrics.sh).


### Comparaison with the INRAE reference

```bash
python -m lidar_for_fuel.main_compare io.input_dir=<IGN dir> io.output_dir=<output dir> compare.inrae_dir=<INRAE run dir>
```

Compares the IGN data with those of an INRAE run, tile by tile, for each step of `compare.steps` (`[clouds, pad, fuel_metrics]` by default; e.g. `"compare.steps=[pad]"` for step 2 only). The folders read by the chosen steps are checked before the first one runs.

#### Step 1: preprocessed clouds (`clouds`)

Compares the preprocessed clouds (step 1) of the IGN with those of an INRAE run, point by point.

- **Input**: the `.copc.laz` files of `<IGN dir>/<compare.clouds.ign_folder>` (`tiles_preprocessing/`, the output directory of step 1) (the other `.laz` files are ignored), or only `io.input_filename` if it is set, and the `*_preproc.laz` files of `<INRAE run dir>/<compare.clouds.inrae_folder>` (`preproc/`). A null folder means the directory itself. The headers of the IGN and INRAE clouds are read first, once, to find the INRAE tiles that cover each IGN tile: only those that cover at least `compare.clouds.min_inrae_share` of it (20 %) are read, usually 4, then cropped to the IGN tile; the thin strips of the tile in the other INRAE tiles are not compared.
- **Output**: for each tile, `<output dir>/<tile>/rapport_nuages_<tile>.md` (in French) and its figure: number of paired points, statistics and histograms of the differences IGN − INRAE (sensor position, normalized height), number of points per class. A tile without INRAE data is skipped with a warning.

#### Step 2: PAD profiles of 1 m (`pad`)

Compares the `pad_profile_1m` rasters of the IGN with the `pad_1m` rasters of an INRAE run, band by band.

- **Input**: the `*_pad_profile_1m.tif` files of `<IGN dir>/<compare.pad.ign_folder>`, or of `<IGN dir>` itself if `ign_folder` is null (default), or only `<io.input_filename without .copc.laz or .laz>_pad_profile_1m.tif` if `io.input_filename` is set, and the `*_pad_1m.tif` rasters (tiles of 500 m) of `<INRAE run dir>/<compare.pad.inrae_folder>` (`pad_1m/`; the run dir itself if null). As for the clouds, the extents of the INRAE rasters are read once, from their headers, to find those that cover at least `compare.pad.min_inrae_share` of each IGN tile (20 %); the extent of an IGN tile comes from the `_XXXX_YYYY_` of its file name. Only the window of the tile in each kept INRAE raster is read, and only its `PAD_1_*` bands. IGN and INRAE must be on the same grid (same pixel size, origins shifted by whole pixels): there is no resampling.
- **Output**: for each tile, `<output dir>/<tile>/rapport_pad_<tile>.md` (in French) and its figure `nuages_pad_<tile>.png`: per band, n, means, minima, maxima, bias, relative bias, MAE, RMSE, slope, intercept and R² of the fitted line INRAE = slope × IGN + intercept, and a density plot per band with compared pixels. A tile without INRAE raster is skipped with a warning.

#### Step 3: fuel metrics (`fuel_metrics`)

Compares the `fuel_metrics` rasters of the IGN with those of an INRAE run, band by band, with the method of step 2 (pairing, grid, compared pixels, statistics, density plots).

- **Input**: the `*_fuel_metrics.tif` files of `<IGN dir>/<compare.fuel_metrics.ign_folder>` (`<IGN dir>` itself by default), or only `<io.input_filename without .copc.laz or .laz>_fuel_metrics.tif` if `io.input_filename` is set, and the `*_fuel_metrics.tif` rasters (INRAE tiles) of `<INRAE run dir>/<compare.fuel_metrics.inrae_folder>` (`fuel_metrics/`), not the `fuel_metrics.tif` mosaic. Every band is compared (45 with the default config).
- **Output**: for each tile, `<output dir>/<tile>/rapport_metriques_<tile>.md` (in French) and its figure `nuages_metriques_<tile>.png`, as for step 2. The bands empty on a side are listed.

Example: [scripts/example_launch_compare.sh](scripts/example_launch_compare.sh).



## Project tree


* `.github/`: folder containing issue templates and GitHub Actions;
* `.vscode/`: folder containing a VS Code configuration for the project;
* `configs/`: folder containing YAML file to configure the code;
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
