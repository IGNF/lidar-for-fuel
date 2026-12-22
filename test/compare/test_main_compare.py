import pytest
from hydra import compose, initialize

from lidar_for_fuel.main_compare import main


@pytest.mark.parametrize("extension", [".copc.laz", ".laz"])
def test_main_compare_finds_the_raster_of_the_input_cloud(rasters, extension):
    """`io.input_filename` is the name of the cloud: its raster has the same name, without the extension."""
    cloud_name = rasters.ign_file.name.replace("_pad_profile_1m.tif", extension)
    with initialize(config_path="../../configs", version_base="1.2"):
        config = compose(
            config_name="config",
            overrides=[
                f"io.input_dir={rasters.ign_dir}",
                f"io.input_filename={cloud_name}",
                f"io.output_dir={rasters.output_dir}",
                f"compare.inrae_dir={rasters.inrae_dir}",
                "++compare.steps=[pad]",
            ],
        )

    main(config)

    assert (rasters.output_dir / rasters.tile / f"rapport_pad_{rasters.tile}.md").is_file()
