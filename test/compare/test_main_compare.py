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
                "compare.steps=[pad]",
            ],
        )

    main(config)

    assert (rasters.output_dir / rasters.tile / f"rapport_pad_{rasters.tile}.md").is_file()


def test_main_compare_runs_every_step_with_the_default_config(clouds, rasters, metrics):
    """The three steps and their folders come from configs/config.yaml, without any override."""
    with initialize(config_path="../../configs", version_base="1.2"):
        config = compose(
            config_name="config",
            overrides=[
                f"io.input_dir={clouds.ign_dir}",
                f"io.output_dir={clouds.output_dir}",
                f"compare.inrae_dir={clouds.inrae_dir}",
            ],
        )

    main(config)

    reports = sorted(path.name for path in (clouds.output_dir / clouds.tile).glob("rapport_*.md"))
    assert reports == [f"rapport_{name}_{clouds.tile}.md" for name in ("metriques", "nuages", "pad")]
