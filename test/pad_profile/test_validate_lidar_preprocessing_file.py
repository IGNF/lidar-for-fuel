""" Tests for pad_profile/validate_lidar_preprocessing_file
— validates extra dims h_agl, X_sensor, Y_sensor, Z_sensor. """

import os
import shutil
from pathlib import Path

import laspy
import numpy as np
import pytest

from lidar_for_fuel.pad_profile.validate_lidar_preprocessing_file import (
    check_lidar_file,
)

TMP_PATH = Path("./tmp/check_lidar_pad_profile")

# File produced by the preprocessing pipeline: has all 4 required extra dims.
PREPROCESSED_LAS = Path(
    "data/pointcloud/test_semis_2024_0751_6690_LA93_IGN69_filter_trajectory_1311_preprocessed.copc.laz"
)


def setup_module(module):
    """Clean and recreate tmp directory before tests."""
    if TMP_PATH.is_dir():
        shutil.rmtree(TMP_PATH)
    os.makedirs(TMP_PATH)


def _write_las_with_extra_dims(path: Path, extra_dim_names: list[str]) -> None:
    """Write a minimal LAS 1.4 file with the given extra byte dimensions."""
    header = laspy.LasHeader(point_format=6, version="1.4")
    header.add_extra_dims([laspy.ExtraBytesParams(name=n, type=np.float64) for n in extra_dim_names])
    las = laspy.LasData(header=header)
    n = 5
    las.x = np.zeros(n)
    las.y = np.zeros(n)
    las.z = np.ones(n) * 10.0
    for name in extra_dim_names:
        setattr(las, name, np.zeros(n))
    las.write(str(path))


# ── error cases ───────────────────────────────────────────────────────────────


def test_check_lidar_file_not_exists():
    with pytest.raises(FileNotFoundError):
        check_lidar_file("nonexistent.copc.laz")


@pytest.mark.parametrize("name", ["file.txt", "file.las", "file.laz", "copc.laz", "file.COPC.LAZ"])
def test_check_lidar_file_unsupported_extension(name):
    """Only the `.copc.laz` files are accepted, not the other LAS/LAZ files."""
    unsupported = TMP_PATH / name
    unsupported.write_text("fake")
    with pytest.raises(ValueError, match="Unsupported extension"):
        check_lidar_file(str(unsupported))


def test_check_lidar_file_missing_all_extra_dims():
    """A file without any extra dims must raise ValueError naming missing dims."""
    raw = TMP_PATH / "raw.copc.laz"
    _write_las_with_extra_dims(raw, [])
    with pytest.raises(ValueError, match="Missing required extra dimensions"):
        check_lidar_file(str(raw))


def test_check_lidar_file_missing_some_extra_dims():
    """A file with only a subset of the required extra dims must raise ValueError."""
    partial = TMP_PATH / "partial_extra_dims.copc.laz"
    _write_las_with_extra_dims(partial, ["h_agl", "X_sensor"])  # Y_sensor and Z_sensor missing
    with pytest.raises(ValueError, match="Missing required extra dimensions") as exc_info:
        check_lidar_file(str(partial))
    error_message = str(exc_info.value)
    assert "Y_sensor" in error_message
    assert "Z_sensor" in error_message


def test_check_lidar_file_valid_preprocessed_file_passes():
    # Should not raise
    check_lidar_file(str(PREPROCESSED_LAS))
