import logging
import shutil

import numpy as np
import pytest
from hydra import compose, initialize

from lidar_for_fuel.compare.compare_rasters import MissingInraeRasterError
from lidar_for_fuel.main_compare import main


def _config(*overrides):
    """configs/config.yaml with `overrides`, as `python -m lidar_for_fuel.main_compare` builds it."""
    with initialize(config_path="../../configs", version_base="1.2"):
        return compose(config_name="config", overrides=list(overrides))


def _run(data, *overrides, steps="[clouds]"):
    """Run the comparison on the clouds or the rasters of a fixture, by default only the "clouds" step."""
    main(
        _config(
            f"io.input_dir={data.ign_dir}",
            f"io.output_dir={data.output_dir}",
            f"compare.inrae_dir={data.inrae_dir}",
            f"compare.steps={steps}",
            *overrides,
        )
    )


def _reports(data):
    return sorted(path.name for path in data.output_dir.glob("*/*.md"))


@pytest.fixture
def second_tile(clouds, write_cloud):
    """Second IGN tile, 0516_6856. The INRAE clouds do not reach it."""
    extra = {name: np.ones(2) for name in ("h_abg", "X_sensor", "Y_sensor", "Z_sensor")}
    path = clouds.ign_dir / "preprocessed/Semis_2024_0516_6856_LA93_IGN69.laz"
    return write_cloud(path, [516100, 516900], [6855100, 6855900], [300, 301], [5, 5], extra)


# --- Folder or file ---------------------------------------------------------------------------


def test_main_compare_processes_the_tiles_of_a_folder(clouds, second_tile, write_cloud, caplog):
    extra = {name: np.ones(2) for name in ("Easting", "Northing", "Elevation")} | {"Zref": np.array([300, 301])}
    write_cloud(
        clouds.preproc_inrae_dir / "east_preproc.laz", [516100, 516900], [6855100, 6855900], [1, 1], [5, 5], extra
    )
    for path in list((clouds.ign_dir / "preprocessed").iterdir()):
        shutil.copy(path, path.with_suffix(".copc.laz"))

    with caplog.at_level(logging.INFO):
        _run(clouds)

    assert _reports(clouds) == ["rapport_nuages_0513_6856.md", "rapport_nuages_0516_6856.md"]
    processed = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Processing tile")]
    assert processed == [
        "Processing tile : Semis_2024_0513_6856_LA93_IGN69",
        "Processing tile : Semis_2024_0516_6856_LA93_IGN69",
    ]


def test_main_compare_processes_only_the_input_filename(clouds, second_tile):
    _run(clouds, f"io.input_filename={clouds.ign_file.name}")

    assert _reports(clouds) == ["rapport_nuages_0513_6856.md"]


def test_main_compare_uses_the_trajectory_nodata_of_the_config(clouds, edit_cloud):
    def remove_trajectory(las):
        for name in ("X_sensor", "Y_sensor", "Z_sensor"):
            las[name] = np.full(len(las.points), -9999.0)

    edit_cloud(clouds.ign_file, remove_trajectory)

    _run(clouds, "preprocessing.trajectory.nodata=-9999")

    report = clouds.output_dir / clouds.tile / f"rapport_nuages_{clouds.tile}.md"
    assert "| Points sans trajectoire | 2000 | 0 |" in report.read_text(encoding="utf-8")


def test_main_compare_does_not_modify_the_inputs(clouds):
    files = [*clouds.ign_dir.rglob("*.laz"), *clouds.inrae_dir.rglob("*.laz")]
    before = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in files}

    _run(clouds)

    assert {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in files} == before
    assert [*clouds.ign_dir.rglob("*.laz"), *clouds.inrae_dir.rglob("*.laz")] == files


def test_main_compare_folder_without_cloud_logs_a_warning(clouds, caplog):
    clouds.ign_file.unlink()

    with caplog.at_level(logging.WARNING):
        _run(clouds)

    assert caplog.messages == [
        f"No *.laz file in the input directory ({clouds.ign_dir / 'preprocessed'}): " "nothing to process"
    ]


# --- Tile without INRAE cloud -----------------------------------------------------------------


def test_main_compare_folder_skips_a_tile_without_inrae_cloud(clouds, write_cloud, caplog):
    # First in the alphabetical order: the next tile must still be processed
    extra = {name: np.ones(2) for name in ("h_abg", "X_sensor", "Y_sensor", "Z_sensor")}
    path = clouds.ign_dir / "preprocessed/Semis_2024_0500_6856_LA93_IGN69.laz"
    write_cloud(path, [500100, 500900], [6855100, 6855900], [300, 301], [5, 5], extra)

    with caplog.at_level(logging.WARNING):
        _run(clouds)

    assert len(caplog.messages) == 1 and "0500_6856" in caplog.messages[0]
    assert _reports(clouds) == ["rapport_nuages_0513_6856.md"]


def test_main_compare_input_filename_without_inrae_cloud_raises(clouds, second_tile):
    with pytest.raises(FileNotFoundError, match="0516_6856"):
        _run(clouds, f"io.input_filename={second_tile.name}")


# --- Config errors ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "key, message",
    [
        ("io.input_dir", "config.io.input_dir is empty, please provide an input directory in the configuration"),
        ("io.output_dir", "config.io.output_dir is empty, please provide an output directory in the configuration"),
        (
            "compare.inrae_dir",
            "config.compare.inrae_dir is empty, please provide an input directory in the configuration",
        ),
    ],
)
def test_main_compare_null_directory_raises(clouds, key, message):
    with pytest.raises(ValueError, match=rf"^{message}$"):
        _run(clouds, f"{key}=null")


@pytest.mark.parametrize(
    "key, folder", [("io.input_dir", "ign"), ("io.input_dir", "ign/preprocessed"), ("compare.inrae_dir", "inrae")]
)
def test_main_compare_missing_directory_raises(clouds, key, folder):
    missing = clouds.ign_dir.parent / folder
    shutil.rmtree(missing)

    with pytest.raises(FileNotFoundError, match=rf"directory \({missing}\) doesn't exist.$"):
        _run(clouds)
    assert not clouds.output_dir.exists()


def test_main_compare_clouds_reads_the_folders_of_the_config(clouds):
    clouds.preproc_ign_dir.rename(clouds.ign_dir / "nuages")
    clouds.preproc_inrae_dir.rename(clouds.inrae_dir / "nuages_inrae")

    _run(clouds, "compare.clouds.ign_folder=nuages", "compare.clouds.inrae_folder=nuages_inrae")

    assert _reports(clouds) == ["rapport_nuages_0513_6856.md"]


def test_main_compare_clouds_null_folders_read_the_directories(clouds):
    for folder, directory in ((clouds.preproc_ign_dir, clouds.ign_dir), (clouds.preproc_inrae_dir, clouds.inrae_dir)):
        for path in folder.iterdir():
            path.rename(directory / path.name)
        folder.rmdir()

    _run(clouds, "compare.clouds.ign_folder=null", "compare.clouds.inrae_folder=null")

    assert _reports(clouds) == ["rapport_nuages_0513_6856.md"]


def test_main_compare_missing_preproc_directory_raises(clouds):
    shutil.rmtree(clouds.preproc_inrae_dir)

    with pytest.raises(FileNotFoundError, match=rf"directory \({clouds.preproc_inrae_dir}\) doesn't exist.$"):
        _run(clouds)


# --- Steps ------------------------------------------------------------------------------------


def test_main_compare_runs_the_steps_of_the_config(clouds, rasters):
    # Both fixtures write in the same IGN and INRAE directories
    _run(clouds, steps="[clouds,pad]")

    assert _reports(clouds) == ["rapport_nuages_0513_6856.md", "rapport_pad_0513_6856.md"]


def test_main_compare_runs_the_three_steps_by_default():
    assert list(_config().compare.steps) == ["clouds", "pad", "fuel_metrics"]


def test_main_compare_unknown_step_raises(clouds):
    with pytest.raises(ValueError, match="Unknown step"):
        _run(clouds, steps="[clouds,metrics]")
    assert not clouds.output_dir.exists()


def test_main_compare_checks_only_the_folders_of_the_steps(rasters):
    # No preprocessed/ nor preproc/: the "clouds" step is not asked for
    _run(rasters, steps="[pad]")

    assert _reports(rasters) == ["rapport_pad_0513_6856.md"]


@pytest.mark.parametrize("folder", ["inrae/pad_1m", "ign/pad"])
def test_main_compare_missing_pad_directory_raises(rasters, folder):
    missing = rasters.ign_dir.parent / folder
    shutil.rmtree(missing, ignore_errors=True)

    with pytest.raises(FileNotFoundError, match=rf"directory \({missing}\) doesn't exist.$"):
        _run(rasters, *(["compare.pad.ign_folder=pad"] if folder == "ign/pad" else []), steps="[pad]")
    assert not rasters.output_dir.exists()


# --- PAD step ---------------------------------------------------------------------------------


def test_main_compare_pad_processes_the_rasters_of_a_folder(rasters, caplog):
    rasters.write_tile(515, 6856)
    # Other step 2 rasters of the folder are ignored
    shutil.copy(rasters.ign_file, rasters.ign_dir / rasters.ign_file.name.replace("pad_profile_1m", "cover"))

    with caplog.at_level(logging.INFO):
        _run(rasters, steps="[pad]")

    assert _reports(rasters) == ["rapport_pad_0513_6856.md", "rapport_pad_0515_6856.md"]
    processed = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Processing tile")]
    assert processed == [
        "Processing tile : Semis_2024_0513_6856_LA93_IGN69_pad_profile_1m",
        "Processing tile : Semis_2024_0515_6856_LA93_IGN69_pad_profile_1m",
    ]


def test_main_compare_pad_reads_the_folders_of_the_config(rasters):
    (rasters.ign_dir / "pad").mkdir()
    rasters.ign_file.rename(rasters.ign_dir / "pad" / rasters.ign_file.name)
    rasters.pad_dir.rename(rasters.inrae_dir / "rasters")

    _run(rasters, "compare.pad.ign_folder=pad", "compare.pad.inrae_folder=rasters", steps="[pad]")

    assert _reports(rasters) == ["rapport_pad_0513_6856.md"]


def test_main_compare_pad_null_inrae_folder_reads_the_inrae_dir(rasters):
    for path in rasters.pad_dir.iterdir():
        path.rename(rasters.inrae_dir / path.name)

    _run(rasters, "compare.pad.inrae_folder=null", steps="[pad]")

    assert _reports(rasters) == ["rapport_pad_0513_6856.md"]


def test_main_compare_pad_processes_only_the_input_filename(rasters):
    rasters.write_tile(515, 6856)

    _run(rasters, "io.input_filename=Semis_2024_0513_6856_LA93_IGN69.laz", steps="[pad]")

    assert _reports(rasters) == ["rapport_pad_0513_6856.md"]


def test_main_compare_pad_missing_input_raster_raises(rasters):
    with pytest.raises(FileNotFoundError, match="Semis_2024_0600_6856_LA93_IGN69_pad_profile_1m.tif"):
        _run(rasters, "io.input_filename=Semis_2024_0600_6856_LA93_IGN69.laz", steps="[pad]")


def test_main_compare_pad_folder_skips_a_tile_without_inrae_raster(rasters, caplog):
    # First in the alphabetical order: the next tile must still be processed
    shutil.copy(rasters.ign_file, rasters.ign_dir / "Semis_2024_0500_6856_LA93_IGN69_pad_profile_1m.tif")

    with caplog.at_level(logging.WARNING):
        _run(rasters, steps="[pad]")

    assert len(caplog.messages) == 1 and "0500_6856" in caplog.messages[0]
    assert _reports(rasters) == ["rapport_pad_0513_6856.md"]


def test_main_compare_pad_input_filename_without_inrae_raster_raises(rasters):
    shutil.copy(rasters.ign_file, rasters.ign_dir / "Semis_2024_0500_6856_LA93_IGN69_pad_profile_1m.tif")

    with pytest.raises(FileNotFoundError, match="0500_6856"):
        _run(rasters, "io.input_filename=Semis_2024_0500_6856_LA93_IGN69.laz", steps="[pad]")


def test_main_compare_pad_folder_without_raster_logs_a_warning(rasters, caplog):
    rasters.ign_file.unlink()

    with caplog.at_level(logging.WARNING):
        _run(rasters, steps="[pad]")

    assert caplog.messages == [
        f"No *_pad_profile_1m.tif file in the input directory ({rasters.ign_dir}): nothing to process"
    ]


def test_main_compare_pad_does_not_modify_the_inputs(rasters):
    files = [*rasters.ign_dir.rglob("*.tif"), *rasters.inrae_dir.rglob("*.tif")]
    before = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in files}

    _run(rasters, steps="[pad]")

    assert {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in files} == before
    assert [*rasters.ign_dir.rglob("*.tif"), *rasters.inrae_dir.rglob("*.tif")] == files


# --- Fuel metrics step ------------------------------------------------------------------------


def _metrics_report(data):
    return (data.output_dir / data.tile / f"rapport_metriques_{data.tile}.md").read_text(encoding="utf-8")


def test_main_compare_fuel_metrics_processes_only_the_input_filename(metrics):
    metrics.write_tile(515, 6856)

    _run(metrics, "io.input_filename=Semis_2024_0513_6856_LA93_IGN69.laz", steps="[fuel_metrics]")

    assert _reports(metrics) == ["rapport_metriques_0513_6856.md"]
    assert (metrics.output_dir / metrics.tile / f"nuages_metriques_{metrics.tile}.png").is_file()
    text = _metrics_report(metrics)
    assert text.startswith(f"# Étape 3 : métriques de combustible — dalle {metrics.tile}\n")
    assert "- Bandes comparées : 3" in text


def test_main_compare_fuel_metrics_processes_the_rasters_of_a_folder(metrics):
    metrics.write_tile(515, 6856)

    _run(metrics, steps="[fuel_metrics]")

    assert _reports(metrics) == ["rapport_metriques_0513_6856.md", "rapport_metriques_0515_6856.md"]


def test_main_compare_fuel_metrics_renames_the_inrae_bands_and_lists_the_empty_ones(metrics):
    _run(metrics, steps="[fuel_metrics]")

    text = _metrics_report(metrics)
    assert "- IGN seul, non comparées : aucune" in text
    assert "- INRAE seul, non comparées : aucune" in text
    assert "- Bandes INRAE renommées : `FL_k1.NA` → `FL_k1`" in text
    assert "| FL_k1 | 9801 |" in text
    assert "- Vides côté IGN : aucune" in text
    assert "- Vides côté INRAE : CBD_cbh" in text
    assert "| CBD_cbh | 0 | — | — | — | — | — | — | — | — | — |" in text


@pytest.mark.parametrize(
    "override", ["~compare.fuel_metrics.inrae_names", "compare.fuel_metrics.inrae_names=null"], ids=["absent", "null"]
)
def test_main_compare_fuel_metrics_without_inrae_names_pairs_the_names_as_they_are(metrics, override):
    _run(metrics, override, steps="[fuel_metrics]")

    text = _metrics_report(metrics)
    assert "- IGN seul, non comparées : FL_k1" in text
    assert "- INRAE seul, non comparées : FL_k1.NA" in text
    assert "renommées" not in text


def test_main_compare_fuel_metrics_missing_input_raster_raises(metrics):
    with pytest.raises(FileNotFoundError, match="Semis_2024_0600_6856_LA93_IGN69_fuel_metrics.tif"):
        _run(metrics, "io.input_filename=Semis_2024_0600_6856_LA93_IGN69.laz", steps="[fuel_metrics]")


def test_main_compare_fuel_metrics_input_filename_without_inrae_raster_raises(metrics):
    shutil.copy(metrics.ign_file, metrics.ign_dir / "Semis_2024_0500_6856_LA93_IGN69_fuel_metrics.tif")

    with pytest.raises(MissingInraeRasterError, match="0500_6856"):
        _run(metrics, "io.input_filename=Semis_2024_0500_6856_LA93_IGN69.laz", steps="[fuel_metrics]")


def test_main_compare_fuel_metrics_folder_skips_a_tile_without_inrae_raster(metrics, caplog):
    # First in the alphabetical order: the next tile must still be processed
    shutil.copy(metrics.ign_file, metrics.ign_dir / "Semis_2024_0500_6856_LA93_IGN69_fuel_metrics.tif")

    with caplog.at_level(logging.WARNING):
        _run(metrics, steps="[fuel_metrics]")

    skipped = [message for message in caplog.messages if "tile skipped" in message]
    assert len(skipped) == 1 and "0500_6856" in skipped[0]
    assert _reports(metrics) == ["rapport_metriques_0513_6856.md"]


def test_main_compare_missing_fuel_metrics_directory_raises_before_any_step(rasters, metrics):
    # Both fixtures write in the same IGN and INRAE directories
    shutil.rmtree(metrics.metrics_dir)

    with pytest.raises(FileNotFoundError, match=rf"directory \({metrics.metrics_dir}\) doesn't exist.$"):
        _run(metrics, steps="[pad,fuel_metrics]")
    assert not metrics.output_dir.exists()


def test_main_compare_fuel_metrics_does_not_modify_the_inputs(metrics):
    files = [*metrics.ign_dir.rglob("*.tif"), *metrics.inrae_dir.rglob("*.tif")]
    before = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in files}

    _run(metrics, steps="[fuel_metrics]")

    assert {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in files} == before
    assert [*metrics.ign_dir.rglob("*.tif"), *metrics.inrae_dir.rglob("*.tif")] == files
