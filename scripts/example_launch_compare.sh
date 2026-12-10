# For launching the comparison of the IGN data with the INRAE reference, tile by tile
# io.input_dir is the IGN directory, compare.inrae_dir the directory of the INRAE run. compare.steps chooses the
# compared steps: "clouds" (preprocessed/ of the IGN directory with preproc/ of the INRAE run), "pad" (the
# *_pad_profile_1m.tif of the IGN directory with pad_1m/ of the INRAE run) and "fuel_metrics" (the
# *_fuel_metrics.tif of the IGN directory with fuel_metrics/ of the INRAE run). The folders of each step are set by
# compare.<step>.ign_folder and compare.<step>.inrae_folder (null: the directory itself).
# Every tile is compared; add io.input_filename=<name>.laz to compare one.
python -m lidar_for_fuel.main_compare \
  io.input_dir=<IGN directory> \
  io.output_dir=./tmp/compare/ \
  compare.inrae_dir=<INRAE run directory>

# Only the PAD profiles of 1 m (step 2), e.g. on data/lff: the IGN rasters are in io.input_dir itself
python -m lidar_for_fuel.main_compare \
  io.input_dir=<IGN step 2 directory> \
  io.output_dir=./tmp/compare/ \
  compare.inrae_dir=<INRAE run directory> \
  "compare.steps=[pad]"

# Only the fuel metrics (step 3) of one tile, e.g. on data/lff: the IGN rasters are in io.input_dir itself
python -m lidar_for_fuel.main_compare \
  io.input_dir=<IGN step 3 directory> \
  io.output_dir=./tmp/compare/ \
  compare.inrae_dir=<INRAE run directory> \
  io.input_filename=Semis_2022_0485_6241_LA93_IGN69.laz \
  "compare.steps=[fuel_metrics]"
