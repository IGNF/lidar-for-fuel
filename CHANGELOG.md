# not yet released
- Add fuel metrics computation (step 3, port of R "ffuelmetrics2"):
    - Add function "read PAD heights" from the PAD band names
    - Add function "prepare PAD profile" (invalid values set to 0, optional 3-strata smoothing)
    - Add function "compute CBD" (PAD x FMA, capped at bd_max)
    - Add function "read FMA" as a single value or from an FMA map; a value or a map value must be in [0.05, 0.5] kg/m²
    - Add function "cap PAD": the PAD bands read from pad_profile_1m are brought back into [0, pad_max] (values above pad_max and +inf set to pad_max, negative values set to 0); R does not cap
    - Add function "select default ladder threshold" (threshold closest to the median)
    - Add function "compute canopy metrics" (CTH, CDH, CBH, CBH2, CBHlow, CanBD*, CBDcan, CBD_cbh, CBD_cbh2, CBD_cbhlow)
    - Add function "compute ladder metrics" (LadderBot, LadderTop, LadderLoad, SFLeq0, SFLeq_intot, ProfType, CFL, FSG for each ladder threshold)
    - Add function "fuel metrics core": fuel loads (CLFL, FL_k1, FL_k2), default ladder metrics (LFL, CFL, FSG, ProfType) and all metrics with the R band names and order (reference: R lidarforfuel Dev 00c654c); a pixel with no data (PAD all NaN, or no FMA) gets NaN on all metrics, instead of the zero loads and ProfType 1 of R
    - Add function "export fuel metrics": reads a pad_profile_1m raster and the FMA (value or map), caps the PAD on read, computes the fuel metrics pixel by pixel and writes {stem}_fuel_metrics.tif on the same grid (one float32 band per metric); logs per tile the no-data pixels, the partly NaN profiles set to 0 and the PAD values capped; a FMA error names the PAD raster and the FMA parameter
    - Add main script "main_fuel_metrics" (Hydra, as main_pad_profile): computes the fuel metrics of a pad_profile_1m raster ("io.input_filename") or of every *_pad_profile_1m.tif of "io.input_dir", with the "fuel_metrics" section of the config, and writes one {stem}_fuel_metrics.tif per tile in "io.output_dir"; example in scripts/example_launch_fuel_metrics.sh, usage in the README
- Add main script "main_compare": compares the preprocessed clouds (step 1) of the IGN with the INRAE reference ("compare.inrae_dir"), point by point, and writes a Markdown report with histograms per tile; the compared dimensions, the altitudes used for the pairing, the minimum coverage are in the "compare.clouds" section of the config, the tile width is "tile_geometry.tile_width"; the headers of the IGN and INRAE clouds are read once to pair each IGN tile with the INRAE tiles that cover at least "compare.clouds.min_inrae_share" of it (20 %, "match_tiles"); the strips of the tile in the other INRAE tiles are not compared; the tile is compared INRAE tile by INRAE tile, to limit the memory used; new dependency matplotlib; example in scripts/example_launch_compare.sh, usage in the README
- main_compare: add "compare.steps" (["clouds", "pad"] by default); the folders are checked for the chosen steps only; the IGN and INRAE folders of each step are set by "compare.<step>.ign_folder" and "compare.<step>.inrae_folder" (null: the directory itself; "preprocessed" and "preproc" for the clouds)
- Add the comparison of the PAD profiles of 1 m (step 2, "pad" step of main_compare): each IGN *_pad_profile_1m.tif is paired with the INRAE rasters of "<compare.inrae_dir>/<compare.pad.inrae_folder>" ("pad_1m") that cover at least "compare.pad.min_inrae_share" of its tile ("match_rasters", same method as "match_tiles", extents read once from the headers); only the window of the tile and the PAD_1_* bands of the INRAE rasters are read, on the IGN grid without resampling; bands paired by name whatever the case; per band: n, means, bias, relative bias, MAE, RMSE, fitted line INRAE = slope × IGN + intercept and R², in a Markdown report with density plots per tile; new "compare.pad" section of the config; the IGN rasters are in "io.input_dir" itself by default
- Add the comparison of the fuel metrics (step 3, "fuel_metrics" step of main_compare, now in the default "compare.steps"): each IGN *_fuel_metrics.tif is compared with the INRAE *_fuel_metrics.tif of "<compare.inrae_dir>/<compare.fuel_metrics.inrae_folder>" ("fuel_metrics") with the method of step 2, on every band; the INRAE bands of "compare.fuel_metrics.inrae_names" (FL_k1.NA, FL_k2.NA) are given their IGN name before the pairing ("compare_rasters" argument "inrae_names") and listed in the report; report "rapport_metriques_<tile>.md"; new "compare.fuel_metrics" section of the config; the raster steps share one loop
- Raster comparison (steps 2 and 3): the compared bands without any value on the IGN side or on the INRAE side, on the part of the tile covered by the kept INRAE rasters, are listed in the report ("empty_ign", "empty_inrae")
- Clouds comparison (step 1): the INRAE points without trajectory are those whose sensor is 0 or NaN, whatever "preprocessing.trajectory.nodata" (IGN side); "inrae" of "compare.clouds.dimensions" accepts a single name; the X and Y coordinates are scaled; the compared values are read as float. Tests on real data removed: the comparison is tested on synthetic data only
- Config: add the "fuel_metrics" section (INRAE values, "cbh_threshold_ratio" 0.333, "pad_max" 5)
- Add the R reference data of a pilot tile (point cloud, DTM, PAD rasters, fuel metrics computed with R lidarforfuel Dev 00c654c and its script)
- Commons: move "write_geotiff" to lidar_for_fuel/commons, shared by pad_profile and fuel_metrics
- PAD profile: the PAD rasters (pad_profile_1m, pad_sb_0.5m) are no longer capped at 5, as in R "pad_metrics"; PAD rasters written by v0.3.0 or earlier are capped and must be regenerated before a comparison with R; the cap is now applied when the fuel metrics read the PAD raster

# v0.3.0
- Fix outliers : Classify statistical outliers using height above ground without removing points, and assign in classe "18"
- Fix for downloading DTM : The output grid is aligned on the native DTM grid and extends half a pixel beyond the tile bounds
- use ign-pdal-tools v1.18.1 to get logs when checking output las
- Add metadata by LIDAR tile : metadata and version for LidarForFuel

# v0.2.0
- Get a buffer around the input pointcloud in order to compensate the difference between las tiling grid and the output raster grid
- Finish PAD profil computation
- Export result PAD profile in 9 rasters:
        - Plant Area Density by stratum of the low-strata bands. (0.5m strata)
        - Plant Area Density by stratum of the main profile, cover-corrected when possible (1m strata)
        - Point count per class
        - Cumulative entering-ray count for each stratum of the main profile.
        - Vegetation/ground hit count for each stratum of the main profile.
        - cos theta
        - pl factor
        - Canopy cover fraction by stratum (2m strata)
        - Points acquisition dates (min, max, maj)

# v0.1.1
- Preprocessing: Add "check_las" decorator to return an error when the output las cannot be read
- [Work in progress] Add PAD profile computation:
    - Add check las on preprocessing
    - Add function "compute cos theta"
    - Add function "build vertical strata"
    - Add function "compute Ni and N"
    - Add function "calculate the fractions of incoming rays intercepted for each "NRD" stratum"
    - Add function "compute Gap Fraction"
    - Add function "calculate PAD profile"


# v0.1.0
- Add function "check lidar data"
- Add function "filter by deviation day"
- Add function "filter by dimension / values"
- Add function "detect and remove outliers"
- Add function "download DTM LIDAR HD from Geoplateforme"
- Add function "normalize height"
- Add function "add trajectory"
- Update version for cicd_deploy.yml

# v0.0.2
- Add folder "configs" in Dockerfile

# v0.0.1
- Initialized GitHub repository.
- Implemented continuous integration pipeline to automatically build Docker image on each version tag.
- Introduced "main_pretreatment" function that validates input LiDAR tiles (validate_lidar_file.py).