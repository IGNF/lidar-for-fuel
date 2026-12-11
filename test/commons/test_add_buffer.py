from pathlib import Path

import pandas as pd
import pdal
import pytest
from pdaltools.las_add_buffer import create_las_with_buffer

from lidar_for_fuel.commons.add_buffer import read_buffered_points

_INPUT_DIR = Path("data/buffer")
_CENTRAL_TILE = _INPUT_DIR / "Semis_2022_0691_6484_LA93_IGN69_preprocessed.laz"
# Column of the DataFrame -> dimension in laspy: scaled coordinates, a bit field and extra dimensions
_DIMENSIONS = {
    "X": "x",
    "Y": "y",
    "Z": "z",
    "GpsTime": "gps_time",
    "ReturnNumber": "return_number",
    "Classification": "classification",
    "h_abg": "h_abg",
    "X_sensor": "X_sensor",
}


@pytest.mark.parametrize("chunk_size", [1_000, 10_000_000], ids=["several_chunks", "one_chunk"])
@pytest.mark.parametrize("buffer_width", [0, 30])
def test_read_buffered_points_matches_the_pdaltools_buffer(tmp_path, monkeypatch, buffer_width, chunk_size):
    """Same points, in the same order, with the same values and types as the buffered file
    written by pdaltools and read by PDAL."""
    monkeypatch.setattr("lidar_for_fuel.commons.add_buffer._CHUNK_SIZE", chunk_size)
    buffered_file = tmp_path / "buffered.las"
    create_las_with_buffer(
        input_dir=str(_INPUT_DIR),
        tile_filename=str(_CENTRAL_TILE),
        output_filename=str(buffered_file),
        buffer_width=buffer_width,
        spatial_ref="EPSG:2154",
    )
    pipeline = pdal.Pipeline() | pdal.Reader.las(filename=str(buffered_file), nosrs=True)
    pipeline.execute()
    expected = pd.DataFrame(pipeline.arrays[0])[list(_DIMENSIONS)]

    points = read_buffered_points(
        input_dir=str(_INPUT_DIR),
        input_filename=str(_CENTRAL_TILE),
        buffer_width=buffer_width,
        dimensions=_DIMENSIONS,
        tile_width=1000,
        tile_coord_scale=1000,
    )

    assert len(points) > 1_000  # so that the clouds are read in several chunks of 1 000 points
    pd.testing.assert_frame_equal(points, expected)


def test_read_buffered_points_without_point_in_the_bounds(tmp_path):
    """A tile whose points all lie outside its theoretical extent gives an empty DataFrame,
    with the expected columns and types."""
    tile = tmp_path / "Semis_2022_0001_0001_LA93_IGN69.laz"
    tile.write_bytes(_CENTRAL_TILE.read_bytes())

    points = read_buffered_points(
        input_dir=str(tmp_path),
        input_filename=str(tile),
        buffer_width=0,
        dimensions=_DIMENSIONS,
        tile_width=1000,
        tile_coord_scale=1000,
    )

    assert list(points.columns) == list(_DIMENSIONS)
    assert len(points) == 0
    assert points["X"].dtype == "float64"
    assert points["Classification"].dtype == "uint8"
