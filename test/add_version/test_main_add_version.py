import socket

import geopandas as gpd
import pytest
from hydra import compose, initialize
from utils import TEST_TILE_EXTENT, _ta_feature, write_ta

from lidar_for_fuel._version import __version__
from lidar_for_fuel.main_add_version import add_version, main


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("Unexpected network access")

    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)


def _main_config(input_ta, output_dir, output_filename):
    """configs/config.yaml with the overrides of the command line, as `python -m lidar_for_fuel.main_add_version`."""
    overrides = [
        f"add_version.input_ta={'null' if input_ta is None else repr(str(input_ta))}",
        f"add_version.output_dir='{output_dir}'",
        f"add_version.output_filename={output_filename}",
    ]
    with initialize(config_path="../../configs", version_base="1.2"):
        return compose(config_name="config", overrides=overrides)


def test_add_version_writes_all_the_tiles_of_the_ta(tmp_path):
    output_path = tmp_path / "out" / "metadata.gpkg"
    # The second tile is at the edge of a block, not released: the WFS service does not hold it.
    features = [_ta_feature(751000.0, 6690000.0, diffusion=True), _ta_feature(897000.0, 6577000.0, diffusion=False)]
    input_ta = write_ta(tmp_path / "ta.geojson", features)

    add_version(input_ta, output_path)

    geodataframe = gpd.read_file(output_path, layer="metadata")
    assert geodataframe.crs.to_epsg() == 2154
    assert list(geodataframe["coordonnees_nw"]) == ["0751-6690", "0897-6577"]
    assert list(geodataframe["version_lidarforfuel"]) == [__version__, __version__]
    minx, maxx, miny, maxy = TEST_TILE_EXTENT
    assert geodataframe.geometry.iloc[0].bounds == pytest.approx((minx, miny, maxx, maxy))


@pytest.mark.parametrize("output_filename", ["metadata", "metadata.gpkg"])
def test_main_only_needs_the_ta(tmp_path, output_filename):
    """The default config has no input directory."""
    input_ta = write_ta(tmp_path / "ta.geojson", [_ta_feature(751000.0, 6690000.0)])
    output_dir = tmp_path / "out"
    output_dir.mkdir()

    main(_main_config(input_ta, output_dir, output_filename))

    assert [path.name for path in output_dir.iterdir()] == ["metadata.gpkg"]
    geodataframe = gpd.read_file(output_dir / "metadata.gpkg", layer="metadata")
    assert list(geodataframe["coordonnees_nw"]) == ["0751-6690"]


def test_main_writes_the_tiles_in_the_reference_system_of_the_ta(tmp_path):
    """TA of La Réunion, whereas io.spatial_reference is in Lambert 93 by default."""
    feature = _ta_feature(340000.0, 7650000.0, rig="RGR92UTM40S", classement="LHDV5DROM")
    input_ta = write_ta(tmp_path / "ta.geojson", [feature], epsg=2975)

    main(_main_config(input_ta, tmp_path, "metadata"))

    geodataframe = gpd.read_file(tmp_path / "metadata.gpkg", layer="metadata")
    assert geodataframe.crs.to_epsg() == 2975
    assert geodataframe.geometry.iloc[0].bounds == pytest.approx((340000.0, 7649000.0, 341000.0, 7650000.0))


@pytest.mark.parametrize(
    "input_ta, error, message",
    [
        (None, ValueError, "input_ta is empty"),
        ("", ValueError, "input_ta is empty"),
        ("missing.geojson", FileNotFoundError, "missing.geojson"),
    ],
)
def test_main_without_ta(tmp_path, input_ta, error, message):
    with pytest.raises(error, match=message):
        main(_main_config(input_ta, tmp_path, "metadata"))
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("missing_attribute", [True, False])
def test_main_writes_nothing_when_the_ta_is_not_usable(tmp_path, missing_attribute):
    feature = _ta_feature(751000.0, 6690000.0)
    del feature["properties"]["nb_pts"]
    input_ta = write_ta(tmp_path / "ta.geojson", [feature] if missing_attribute else [])
    output_dir = tmp_path / "out"
    output_dir.mkdir()

    with pytest.raises(ValueError, match="nb_pts" if missing_attribute else "No tile"):
        main(_main_config(input_ta, output_dir, "metadata"))
    assert list(output_dir.iterdir()) == []
