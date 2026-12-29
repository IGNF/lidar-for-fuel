# not yet released
- BREAKING: main_add_version reads the metadata of the tiles in a tile index ("tableau d'assemblage", TA) in GeoJSON, given by the new mandatory parameter "add_version.input_ta", instead of the WFS service of the IGN Géoplateforme, which does not hold the production tiles at the edge of the blocks; the TA attributes are renamed, "procede_classement" is deduced from "classement" and "reprises"; all the tiles of the TA are written, in the reference system of the TA, "io.input_dir", "io.input_filename" and "io.spatial_reference" are no longer used; the functions of the WFS way are kept
- BREAKING: the dimension "h_abg" (height above ground) of the preprocessed clouds (step 1) is renamed "h_agl", in the code, the config and the test data; the clouds preprocessed before this change must be preprocessed again (or their dimension renamed) before step 2 and main_compare
- BREAKING: the preprocessed clouds (step 1) are written in COPC, "<tile>.copc.laz" instead of "<tile>.laz", with standard parameters (LAS 1.4, scale 0.01, offset 0, global encoding 17, projection of "io.spatial_reference"); "Z_sensor" and "h_agl" are in float32, "X_sensor" and "Y_sensor" stay in float64; "dtm_marker" and "dsm_marker" (uint8) and "Time" (float64) are kept when the input has them, the other extra dimensions of the input are no longer written. All the tiles of a folder must be preprocessed again: step 2 only finds the neighbours with the same extension, so in a folder that mixes ".laz" and ".copc.laz" tiles the buffer is incomplete
- main_pad_profile: when it runs on a folder, only the "*.copc.laz" files are read, the other files are ignored; "io.input_filename" must also be a ".copc.laz" file, any other LAS/LAZ file raises an error; the step 2 test clouds of data/ are converted to COPC
- main_compare: add the missing "compare.steps", "compare.clouds.ign_folder" and "compare.clouds.inrae_folder" to the config
- main_compare, clouds comparison (step 1): only the "*.copc.laz" files of the IGN directory are read, the other ".laz" files are ignored
- The rasters of step 2 are named after the cloud without ".copc.laz" ("X.copc.laz" gives "X_pad_profile_1m.tif"), also in the raster search of main_compare
- Add fuel metrics computation (step 3):
    - Add function "read FMA" as a single value or from an FMA map; a value or a map value must be in [0.05, 0.5] kg/m²
    - Add function "read PAD heights" from the PAD band names
    - Add function "prepare PAD profile" (invalid values set to 0, optional 3-strata smoothing)
    - Add function "cap PAD": the PAD bands read from pad_profile_1m are brought back into [0, pad_max] (values above pad_max and +inf set to pad_max, negative values set to 0); R does not cap
    - Add function "compute CBD" (PAD x FMA, capped at bd_max)
    - Add function "select default ladder threshold" (threshold closest to the median)
    - Add function "compute canopy metrics" (CTH, CDH, CBH, CBH2, CBHlow, CanBD*, CBDcan, CBD_cbh, CBD_cbh2, CBD_cbhlow)
    - Add function "compute ladder metrics" (LadderBot, LadderTop, LadderLoad, SFLeq0, SFLeq_intot, ProfType, CFL, FSG for each ladder threshold)
    - Add function "fuel metrics core": fuel loads (CLFL, FL_k1, FL_k2), default ladder metrics (LFL, CFL, FSG, ProfType) and all metrics with the band names and order; a pixel with no data (PAD all NaN, or no FMA) gets NaN on all metrics, instead of the zero loads and ProfType 1 of R.
    - Add function "export fuel metrics": reads a pad_profile_1m raster and the FMA (value or map), caps the PAD on read, computes the fuel metrics pixel by pixel and writes {stem}_fuel_metrics.tif on the same grid (one float32 band per metric); logs per tile the no-data pixels, the partly NaN profiles set to 0 and the PAD values capped; a FMA error names the PAD raster and the FMA parameter
    - Add main script "main_fuel_metrics" (Hydra, as main_pad_profile): computes the fuel metrics of a pad_profile_1m raster ("io.input_filename") or of every *_pad_profile_1m.tif of "io.input_dir", with the "fuel_metrics" section of the config, and writes one {stem}_fuel_metrics.tif per tile in "io.output_dir"; 
- Add main script "main_compare": compares the preprocessed clouds (step 1) of the IGN with the INRAE reference, point by point, and writes a Markdown report with histograms per tile; the compared dimensions.
- Clouds comparison (step 1): the INRAE points without trajectory are those whose sensor is 0 or NaN, whatever "preprocessing.trajectory.nodata" (IGN side); "inrae" of "compare.clouds.dimensions" accepts a single name; the X and Y coordinates are scaled; the compared values are read as float (no wrap of the unsigned integer dimensions)
- Clouds comparison (step 1): the coordinates are rounded to the cm half away from zero on value / 0.01, as the LAS writer of the IGN clouds (scale 0.01) does, so that the INRAE points at the mm are paired with the IGN points
- UPDATE : in the "Preprocessing", the buildings (class 6) are kept ("preprocessing.filter.keep_values"), as in the INRAE clouds.
- main_compare: add "compare.steps" (["clouds", "pad", "fuel_metrics"] by default); the folders are checked for the chosen steps only; the IGN and INRAE folders of each step are set by "compare.<step>.ign_folder" and "compare.<step>.inrae_folder" (null: the directory itself; "tiles_preprocessing" and "preproc" for the clouds)
- Add the comparison of the PAD profiles of 1 m (step 2, "pad" step of main_compare): each IGN *_pad_profile_1m.tif is paired with the INRAE rasters of "<compare.inrae_dir>/<compare.pad.inrae_folder>" ("pad_1m") that cover at least "compare.pad.min_inrae_share" of its tile ("match_rasters", same method as "match_tiles", extents read once from the headers); only the window of the tile and the PAD_1_* bands of the INRAE rasters are read, on the IGN grid without resampling; bands paired by name whatever the case; per band: n, means, minima, maxima, bias, relative bias, MAE, RMSE, fitted line INRAE = slope × IGN + intercept and R², in a Markdown report with density plots per tile; new "compare.pad" section of the config; the IGN rasters are in "io.input_dir" itself by default
- Add the comparison of the fuel metrics (step 3, "fuel_metrics" step of main_compare): each IGN *_fuel_metrics.tif is compared with the INRAE *_fuel_metrics.tif of "<compare.inrae_dir>/<compare.fuel_metrics.inrae_folder>" ("fuel_metrics") with the method of step 2, on every band; the INRAE bands of "compare.fuel_metrics.inrae_names" (FL_k1.NA, FL_k2.NA) are given their IGN name before the pairing ("compare_rasters" argument "inrae_names") and listed in the report; report "rapport_metriques_<tile>.md"; new "compare.fuel_metrics" section of the config; the raster steps share one loop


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