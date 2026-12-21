# For launching the comparison of the IGN data with the INRAE reference, tile by tile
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
  "compare.steps=[fuel_metrics]"
