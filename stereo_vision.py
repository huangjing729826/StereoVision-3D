# stereo_vision.py
# StereoVision-3D
# Computational Stereo Vision and Three-Dimensional Reconstruction
# Python 3.10+
# Dependencies: numpy, opencv-python
# Optional: opencv-contrib-python, open3d
# Status: Experimental implementation, not runtime-validated.
#
# Examples:
#   python stereo_vision.py demo
#   python stereo_vision.py capture --left-id 0 --right-id 1
#   python stereo_vision.py calibrate --dataset dataset --square-size 0.025
#   python stereo_vision.py reconstruct --left left.png --right right.png
#   python stereo_vision.py live --left-id 0 --right-id 1
#   python stereo_vision.py batch --dataset dataset
#   python stereo_vision.py inspect --calibration calibration.npz
#   python stereo_vision.py benchmark
#
# Coordinate system:
#   X: positive to the right
#   Y: positive downward
#   Z: positive forward
#   Physical distances are expressed in meters.
#   Disparities are expressed in pixels.

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import sys
import time

from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


# ============================================================
# Global configuration
# ============================================================

PROJECT_NAME = "StereoVision-3D"
VERSION = "1.0.0"

SUPPORTED_IMAGES = {
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff",
}

LOGGER = logging.getLogger(PROJECT_NAME)


def configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def ensure_directory(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def create_run_directory(root: str | Path, prefix: str) -> Path:
    root = ensure_directory(root)
    directory = root / f"{prefix}_{timestamp()}"
    directory.mkdir(exist_ok=False)
    return directory


def json_converter(value):
    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        return float(value)

    if isinstance(value, np.bool_):
        return bool(value)

    if isinstance(value, Path):
        return str(value)

    raise TypeError(f"Unsupported JSON type: {type(value)}")


def save_json(path: Path, data: dict) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
            default=json_converter,
            allow_nan=False,
        )


def read_image(path: str | Path) -> np.ndarray:
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    data = np.fromfile(str(path), dtype=np.uint8)

    if data.size == 0:
        raise ValueError(f"Empty image file: {path}")

    image = cv2.imdecode(data, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError(f"Unable to decode image: {path}")

    return image


def write_image(path: str | Path, image: np.ndarray) -> None:
    path = Path(path)
    ensure_directory(path.parent)

    success, data = cv2.imencode(path.suffix, image)

    if not success:
        raise IOError(f"Unable to encode image: {path}")

    data.tofile(str(path))


def to_grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image

    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)

    raise ValueError("Unsupported image format")


def to_bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

    if image.ndim == 3 and image.shape[2] == 3:
        return image

    raise ValueError("Unsupported image format")


def validate_stereo_pair(
    left: np.ndarray,
    right: np.ndarray,
) -> None:
    if left is None or right is None:
        raise ValueError("Both stereo images must be provided")

    if left.shape[:2] != right.shape[:2]:
        raise ValueError(
            f"Image dimensions differ: {left.shape} and {right.shape}"
        )

    if left.dtype != np.uint8 or right.dtype != np.uint8:
        raise ValueError("Stereo images must use uint8 data")

    if left.size == 0 or right.size == 0:
        raise ValueError("Stereo images cannot be empty")


def collect_image_pairs(
    dataset: str | Path,
) -> list[tuple[Path, Path]]:
    dataset = Path(dataset)
    left_directory = dataset / "left"
    right_directory = dataset / "right"

    if not left_directory.is_dir():
        raise FileNotFoundError(left_directory)

    if not right_directory.is_dir():
        raise FileNotFoundError(right_directory)

    def index_images(directory: Path) -> dict[str, Path]:
        files = {}

        for path in sorted(directory.iterdir()):
            if not path.is_file():
                continue

            if path.suffix.lower() not in SUPPORTED_IMAGES:
                continue

            if path.stem in files:
                raise ValueError(
                    f"Duplicate image identifier: {path.stem}"
                )

            files[path.stem] = path

        return files

    left_files = index_images(left_directory)
    right_files = index_images(right_directory)

    common = sorted(set(left_files) & set(right_files))

    missing = set(left_files) ^ set(right_files)

    if missing:
        LOGGER.warning(
            "Ignoring %d unmatched images",
            len(missing),
        )

    if not common:
        raise ValueError("No matching stereo image pairs found")

    return [
        (left_files[name], right_files[name])
        for name in common
    ]


# ============================================================
# Data models
# ============================================================

@dataclass
class CameraConfiguration:
    left_id: int = 0
    right_id: int = 1
    width: int = 1280
    height: int = 720
    fps: int = 30
    buffer_size: int = 1
    use_mjpg: bool = True

    def validate(self) -> None:
        if self.left_id == self.right_id:
            raise ValueError("Camera identifiers must be different")

        if self.width <= 0 or self.height <= 0:
            raise ValueError("Invalid camera resolution")

        if self.fps <= 0:
            raise ValueError("FPS must be positive")


@dataclass
class CalibrationConfiguration:
    board_columns: int = 9
    board_rows: int = 6
    square_size: float = 0.025
    minimum_pairs: int = 10
    rectification_alpha: float = 0.0
    maximum_iterations: int = 100
    convergence_epsilon: float = 1e-6

    @property
    def board_size(self) -> tuple[int, int]:
        return self.board_columns, self.board_rows

    def validate(self) -> None:
        if self.board_columns < 3 or self.board_rows < 3:
            raise ValueError("Invalid chessboard dimensions")

        if self.square_size <= 0:
            raise ValueError("Square size must be positive")

        if self.minimum_pairs < 3:
            raise ValueError("At least three image pairs are required")

        if not 0.0 <= self.rectification_alpha <= 1.0:
            raise ValueError("Alpha must be between zero and one")


@dataclass
class MatchingConfiguration:
    min_disparity: int = 0
    num_disparities: int = 128
    block_size: int = 5
    uniqueness_ratio: int = 10
    speckle_window_size: int = 100
    speckle_range: int = 2
    disparity_max_difference: int = 1
    pre_filter_cap: int = 31
    enable_clahe: bool = True
    clahe_clip_limit: float = 2.0
    clahe_grid_size: int = 8
    enable_wls: bool = False
    wls_lambda: float = 8000.0
    wls_sigma: float = 1.5
    left_right_threshold: float = 1.5
    enable_consistency_check: bool = True
    enable_median_filter: bool = True
    minimum_depth: float = 0.15
    maximum_depth: float = 30.0
    minimum_texture: float = 0.0
    point_stride: int = 2

    def validate(self) -> None:
        if self.num_disparities <= 0:
            raise ValueError("Disparity range must be positive")

        if self.num_disparities % 16 != 0:
            raise ValueError(
                "num_disparities must be divisible by 16"
            )

        if self.block_size < 3:
            raise ValueError("Block size must be at least three")

        if self.block_size % 2 == 0:
            raise ValueError("Block size must be odd")

        if self.minimum_depth <= 0:
            raise ValueError("Minimum depth must be positive")

        if self.maximum_depth <= self.minimum_depth:
            raise ValueError("Invalid depth interval")

        if self.point_stride < 1:
            raise ValueError("Point stride must be at least one")

        if self.left_right_threshold <= 0:
            raise ValueError("Consistency threshold must be positive")

        if self.clahe_grid_size < 1:
            raise ValueError("Invalid CLAHE grid size")


@dataclass
class StereoCalibration:
    camera_matrix_left: np.ndarray
    distortion_left: np.ndarray
    camera_matrix_right: np.ndarray
    distortion_right: np.ndarray
    rotation: np.ndarray
    translation: np.ndarray
    essential_matrix: np.ndarray
    fundamental_matrix: np.ndarray
    rectification_left: np.ndarray
    rectification_right: np.ndarray
    projection_left: np.ndarray
    projection_right: np.ndarray
    reprojection_matrix: np.ndarray
    image_size: tuple[int, int]
    rms_left: float = 0.0
    rms_right: float = 0.0
    rms_stereo: float = 0.0

    @property
    def baseline(self) -> float:
        return float(np.linalg.norm(self.translation))

    @property
    def focal_length(self) -> float:
        return float(self.projection_left[0, 0])

    @property
    def principal_point(self) -> tuple[float, float]:
        return (
            float(self.projection_left[0, 2]),
            float(self.projection_left[1, 2]),
        )

    def validate(self) -> None:
        matrix_shapes = {
            "camera_matrix_left": (3, 3),
            "camera_matrix_right": (3, 3),
            "rotation": (3, 3),
            "rectification_left": (3, 3),
            "rectification_right": (3, 3),
            "projection_left": (3, 4),
            "projection_right": (3, 4),
            "reprojection_matrix": (4, 4),
        }

        for name, expected_shape in matrix_shapes.items():
            matrix = getattr(self, name)

            if matrix.shape != expected_shape:
                raise ValueError(
                    f"Invalid shape for {name}: {matrix.shape}"
                )

            if not np.all(np.isfinite(matrix)):
                raise ValueError(f"Non-finite values in {name}")

        for matrix in (
            self.distortion_left,
            self.distortion_right,
            self.translation,
        ):
            if not np.all(np.isfinite(matrix)):
                raise ValueError("Non-finite calibration parameters")

        if self.translation.size != 3:
            raise ValueError("Invalid translation vector")

        if self.baseline <= 0:
            raise ValueError("Baseline must be positive")

        if self.focal_length <= 0:
            raise ValueError("Focal length must be positive")

        if min(self.image_size) <= 0:
            raise ValueError("Invalid calibration resolution")

        if abs(self.projection_right[1, 3]) > abs(
            self.projection_right[0, 3]
        ):
            raise ValueError(
                "This implementation requires horizontal stereo"
            )

        if self.projection_right[0, 3] >= 0:
            raise ValueError(
                "Unexpected camera orientation. Check left/right order."
            )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        ensure_directory(path.parent)
        self.validate()

        with path.open("wb") as file:
            np.savez_compressed(
                file,
                K1=self.camera_matrix_left,
                D1=self.distortion_left,
                K2=self.camera_matrix_right,
                D2=self.distortion_right,
                R=self.rotation,
                T=self.translation,
                E=self.essential_matrix,
                F=self.fundamental_matrix,
                R1=self.rectification_left,
                R2=self.rectification_right,
                P1=self.projection_left,
                P2=self.projection_right,
                Q=self.reprojection_matrix,
                image_size=np.asarray(
                    self.image_size,
                    dtype=np.int32,
                ),
                rms_left=self.rms_left,
                rms_right=self.rms_right,
                rms_stereo=self.rms_stereo,
            )

        LOGGER.info("Calibration saved to %s", path)

    @classmethod
    def load(cls, path: str | Path) -> StereoCalibration:
        path = Path(path)

        if not path.is_file():
            raise FileNotFoundError(path)

        with np.load(path, allow_pickle=False) as data:
            calibration = cls(
                camera_matrix_left=data["K1"],
                distortion_left=data["D1"],
                camera_matrix_right=data["K2"],
                distortion_right=data["D2"],
                rotation=data["R"],
                translation=data["T"],
                essential_matrix=data["E"],
                fundamental_matrix=data["F"],
                rectification_left=data["R1"],
                rectification_right=data["R2"],
                projection_left=data["P1"],
                projection_right=data["P2"],
                reprojection_matrix=data["Q"],
                image_size=tuple(
                    int(v) for v in data["image_size"]
                ),
                rms_left=float(data["rms_left"]),
                rms_right=float(data["rms_right"]),
                rms_stereo=float(data["rms_stereo"]),
            )

        calibration.validate()
        return calibration

    def summary(self) -> dict:
        return {
            "image_width": self.image_size[0],
            "image_height": self.image_size[1],
            "baseline_m": self.baseline,
            "focal_length_px": self.focal_length,
            "principal_point_px": self.principal_point,
            "left_rms_px": self.rms_left,
            "right_rms_px": self.rms_right,
            "stereo_rms_px": self.rms_stereo,
            "translation_m": self.translation.flatten(),
            "rotation_matrix": self.rotation,
            "left_intrinsics": self.camera_matrix_left,
            "right_intrinsics": self.camera_matrix_right,
        }

    @classmethod
    def from_rectified_parameters(
        cls,
        width: int,
        height: int,
        focal_length: float,
        baseline: float,
        cx: Optional[float] = None,
        cy: Optional[float] = None,
    ) -> StereoCalibration:
        if width <= 0 or height <= 0:
            raise ValueError("Invalid image resolution")

        if focal_length <= 0 or baseline <= 0:
            raise ValueError("Invalid camera geometry")

        if cx is None:
            cx = (width - 1) / 2.0

        if cy is None:
            cy = (height - 1) / 2.0

        camera_matrix = np.array(
            [
                [focal_length, 0.0, cx],
                [0.0, focal_length, cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

        rotation = np.eye(3, dtype=np.float64)

        translation = np.array(
            [[-baseline], [0.0], [0.0]],
            dtype=np.float64,
        )

        projection_left = np.column_stack(
            (camera_matrix, np.zeros(3))
        )

        projection_right = projection_left.copy()
        projection_right[0, 3] = -focal_length * baseline

        reprojection = np.array(
            [
                [1.0, 0.0, 0.0, -cx],
                [0.0, 1.0, 0.0, -cy],
                [0.0, 0.0, 0.0, focal_length],
                [0.0, 0.0, 1.0 / baseline, 0.0],
            ],
            dtype=np.float64,
        )

        essential = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, baseline],
                [0.0, -baseline, 0.0],
            ],
            dtype=np.float64,
        )

        inverse_camera = np.linalg.inv(camera_matrix)

        fundamental = (
            inverse_camera.T @ essential @ inverse_camera
        )

        calibration = cls(
            camera_matrix_left=camera_matrix.copy(),
            distortion_left=np.zeros((5, 1)),
            camera_matrix_right=camera_matrix.copy(),
            distortion_right=np.zeros((5, 1)),
            rotation=rotation,
            translation=translation,
            essential_matrix=essential,
            fundamental_matrix=fundamental,
            rectification_left=rotation.copy(),
            rectification_right=rotation.copy(),
            projection_left=projection_left,
            projection_right=projection_right,
            reprojection_matrix=reprojection,
            image_size=(width, height),
        )

        calibration.validate()
        return calibration


@dataclass
class StereoResult:
    left: np.ndarray
    right: np.ndarray
    disparity: np.ndarray
    depth: np.ndarray
    points: np.ndarray
    valid_mask: np.ndarray
    confidence: np.ndarray
    processing_time: float

    @property
    def fps(self) -> float:
        return 1.0 / max(self.processing_time, 1e-9)

    @property
    def valid_ratio(self) -> float:
        return float(np.mean(self.valid_mask))

    def statistics(self) -> dict:
        valid

### 1. `config.py` — 全局参数配置

```python
"""
StereoVision-3D
Global configuration and parameter management.

Dependencies: Python 3.10+, NumPy, OpenCV.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class CameraConfig:
    left_id: int = 0
    right_id: int = 1
    width: int = 1280
    height: int = 720
    fps: int = 30
    buffer_size: int = 1
    auto_exposure: bool = True
    exposure: float = -6.0
    warmup_frames: int = 20


@dataclass
class CalibrationConfig:
    board_columns: int = 9
    board_rows: int = 6
    square_size_m: float = 0.025
    min_samples: int = 12
    target_samples: int = 30
    max_iterations: int = 100
    epsilon: float = 1e-6
    rectification_alpha: float = 0.0

    @property
    def board_size(self):
        return self.board_columns, self.board_rows

    def validate(self):
        if min(self.board_size) < 3:
            raise ValueError("Invalid chessboard dimensions")

        if self.square_size_m <= 0:
            raise ValueError("Square size must be positive")

        if self.min_samples < 3:
            raise ValueError("Insufficient calibration samples")

        if self.target_samples < self.min_samples:
            raise ValueError("Target samples must exceed minimum")


@dataclass
class StereoConfig:
    min_disparity: int = 0
    num_disparities: int = 128
    block_size: int = 5
    uniqueness_ratio: int = 10
    speckle_window_size: int = 100
    speckle_range: int = 2
    disp12_max_diff: int = 1
    pre_filter_cap: int = 31

    enable_clahe: bool = True
    clahe_clip_limit: float = 2.0
    clahe_grid_size: int = 8

    enable_wls: bool = False
    wls_lambda: float = 8000.0
    wls_sigma: float = 1.5

    enable_lr_check: bool = True
    lr_threshold: float = 1.5

    min_depth_m: float = 0.15
    max_depth_m: float = 30.0

    def validate(self):
        if self.num_disparities <= 0:
            raise ValueError("num_disparities must be positive")

        if self.num_disparities % 16 != 0:
            raise ValueError("num_disparities must be divisible by 16")

        if self.block_size < 3 or self.block_size % 2 == 0:
            raise ValueError("block_size must be an odd integer >= 3")

        if not 0 < self.min_depth_m < self.max_depth_m:
            raise ValueError("Invalid depth range")

        if self.lr_threshold <= 0:
            raise ValueError("Invalid consistency threshold")

        if self.clahe_grid_size <= 0:
            raise ValueError("Invalid CLAHE grid size")


@dataclass
class PointCloudConfig:
    pixel_stride: int = 2
    voxel_size_m: float = 0.01
    remove_outliers: bool = True
    neighbor_count: int = 20
    std_ratio: float = 2.0
    estimate_normals: bool = True
    normal_radius_m: float = 0.05
    normal_max_neighbors: int = 30


@dataclass
class VisualizationConfig:
    window_width: int = 1280
    window_height: int = 720
    show_fps: bool = True
    show_crosshair: bool = True
    show_statistics: bool = True
    depth_percentile_low: float = 2.0
    depth_percentile_high: float = 98.0


@dataclass
class SystemConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    calibration: CalibrationConfig = field(
        default_factory=CalibrationConfig
    )
    stereo: StereoConfig = field(default_factory=StereoConfig)
    pointcloud: PointCloudConfig = field(
        default_factory=PointCloudConfig
    )
    visualization: VisualizationConfig = field(
        default_factory=VisualizationConfig
    )

    calibration_file: str = "calibration/stereo_params.npz"
    output_dir: str = "outputs"
    dataset_dir: str = "dataset"

    def validate(self):
        self.stereo.validate()
        self.calibration.validate()

        if self.camera.left_id == self.camera.right_id:
            raise ValueError("Camera IDs must be different")

        if self.camera.width <= 0 or self.camera.height <= 0:
            raise ValueError("Invalid camera resolution")

        if self.camera.fps <= 0:
            raise ValueError("FPS must be positive")

        if self.pointcloud.pixel_stride < 1:
            raise ValueError("Invalid point cloud stride")

        if self.pointcloud.voxel_size_m <= 0:
            raise ValueError("Invalid voxel size")

    def save(self, filename="config.json"):
        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            json.dump(
                asdict(self),
                file,
                indent=4,
                ensure_ascii=False,
            )

    @classmethod
    def load(cls, filename="config.json"):
        path = Path(filename)

        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        section_types = {
            "camera": CameraConfig,
            "calibration": CalibrationConfig,
            "stereo": StereoConfig,
            "pointcloud": PointCloudConfig,
            "visualization": VisualizationConfig,
        }

        for key, section_type in section_types.items():
            if key in data:
                data[key] = section_type(**data[key])

        config = cls(**data)
        config.validate()

        return config


if __name__ == "__main__":
    config = SystemConfig()
    config.validate()
    config.save()
    print("Configuration saved to config.json")
