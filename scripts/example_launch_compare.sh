# For launching the comparison of the preprocessed IGN clouds (step 1) with the INRAE reference
# io.input_dir is the IGN directory that contains preprocessed/, compare.inrae_dir the directory of the INRAE run
# that contains preproc/. Every .laz of preprocessed/ is compared; add io.input_filename=<name>.laz to compare one.
python -m lidar_for_fuel.main_compare \
  io.input_dir=<IGN directory> \
  io.output_dir=./tmp/compare/ \
  compare.inrae_dir=<INRAE run directory>
