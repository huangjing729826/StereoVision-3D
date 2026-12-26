"""
End-to-end stereo vision reconstruction pipeline.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from config import SystemConfig
from calibration import CalibrationResult, StereoRectifier
from stereo_matching import StereoMatcher, DisparityResult
from depth_estimation import DepthEstimator, DepthResult
from point_cloud import PointCloudProcessor
from visualization import StereoVisualizer


@dataclass
class PipelineResult:
    left: np.ndarray
    right: np.ndarray
    disparity: DisparityResult
    depth: DepthResult
    timings_ms: dict


class StereoPipeline:
    def __init__(
        self,
        config: SystemConfig,
        calibration: CalibrationResult,
    ):
        config.validate()
        calibration.validate()

        self.config = config
        self.calibration = calibration

        self.rectifier = StereoRectifier(calibration)

        self.matcher = StereoMatcher(
            config.stereo
        )

        self.estimator = DepthEstimator(
            calibration,
            min_depth=config.stereo.min_depth_m,
            max_depth=config.stereo.max_depth_m,
        )

        self.cloud_processor = PointCloudProcessor(
            config.pointcloud
        )

        self.visualizer = StereoVisualizer(
            config.visualization
        )

    @classmethod
    def from_config(cls, config):
        calibration = CalibrationResult.load(
            config.calibration_file
        )

        return cls(config, calibration)

    def process(self, left, right, rectified=False):
        start = time.perf_counter()

        if left is None or right is None:
            raise ValueError("Missing stereo images")

        if left.shape[:2] != right.shape[:2]:
            raise ValueError("Stereo resolution mismatch")

        size = left.shape[1], left.shape[0]

        if size != self.calibration.image_size:
            raise ValueError(
                "Image resolution does not match calibration"
            )

        if rectified:
            rect_left = left
            rect_right = right
            left_valid = None
            right_valid = None

        else:
            rect_left, rect_right = self.rectifier.rectify(
                left,
                right,
            )

            left_valid = self.rectifier.left_valid
            right_valid = self.rectifier.right_valid

        rectified_time = time.perf_counter()

        disparity = self.matcher.compute(
            rect_left,
            rect_right,
            left_valid=left_valid,
            right_valid=right_valid,
        )

        matching_time = time.perf_counter()

        depth = self.estimator.reconstruct(
            disparity
        )

        end = time.perf_counter()

        timings = {
            "rectification_ms": (
                rectified_time - start
            ) * 1000,
            "stereo_matching_ms": (
                matching_time - rectified_time
            ) * 1000,
            "reconstruction_ms": (
                end - matching_time
            ) * 1000,
            "total_ms": (
                end - start
            ) * 1000,
        }

        return PipelineResult(
            left=rect_left,
            right=rect_right,
            disparity=disparity,
            depth=depth,
            timings_ms=timings,
        )

    def process_files(
        self,
        left_path,
        right_path,
        rectified=False,
    ):
        left = cv2.imread(
            str(left_path),
            cv2.IMREAD_COLOR,
        )

        right = cv2.imread(
            str(right_path),
            cv2.IMREAD_COLOR,
        )

        if left is None:
            raise FileNotFoundError(left_path)

        if right is None:
            raise FileNotFoundError(right_path)

        return self.process(
            left,
            right,
            rectified=rectified,
        )

    def create_cloud(self, result, downsample=True):
        points, colors = self.cloud_processor.generate(
            result.depth,
            result.left,
        )

        if downsample:
            points, colors = (
                self.cloud_processor.voxel_downsample(
                    points,
                    colors,
                    self.config.pointcloud.voxel_size_m,
                )
            )

        return points, colors

    def render(self, result, point=None):
        if point is None:
            width, height = self.calibration.image_size
            point = (width // 2, height // 2)

        measurement = self.estimator.measure_region(
            result.depth,
            *point,
        )

        return self.visualizer.dashboard(
            result.left,
            result.disparity,
            result.depth,
            measurement=measurement,
        )

    @staticmethod
    def _save_image(path, image):
        if not cv2.imwrite(str(path), image):
            raise IOError(f"Cannot write image {path}")

    def save_results(
        self,
        result,
        output_directory,
        save_cloud=True,
    ):
        directory = Path(output_directory)

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._save_image(
            directory / "rectified_left.png",
            result.left,
        )

        self._save_image(
            directory / "rectified_right.png",
            result.right,
        )

        self._save_image(
            directory / "disparity_color.png",
            self.visualizer.disparity_map(
                result.disparity.disparity
            ),
        )

        self._save_image(
            directory / "depth_color.png",
            self.visualizer.depth_map(
                result.depth.depth_m
            ),
        )

        self._save_image(
            directory / "confidence.png",
            self.visualizer.confidence_map(
                result.depth.confidence
            ),
        )

        self._save_image(
            directory / "valid_mask.png",
            result.depth.valid_mask.astype(np.uint8) * 255,
        )

        self._save_image(
            directory / "dashboard.png",
            self.render(result),
        )

        alignment = self.rectifier.alignment_preview(
            result.left,
            result.right,
        )

        self._save_image(
            directory / "epipolar_alignment.png",
            alignment,
        )

        np.save(
            directory / "depth_m.npy",
            result.depth.depth_m,
        )

        np.save(
            directory / "disparity_px.npy",
            result.disparity.disparity,
        )

        np.save(
            directory / "confidence.npy",
            result.depth.confidence,
        )

        np.savez_compressed(
            directory / "reconstruction.npz",
            depth_m=result.depth.depth_m,
            disparity_px=result.disparity.disparity,
            points_xyz_m=result.depth.points_xyz,
            valid_mask=result.depth.valid_mask,
            confidence=result.depth.confidence,
            consistency_error_px=(
                result.disparity.consistency_error
            ),
        )

        # Zero represents invalid or unrepresentable depth.
        depth_mm = np.zeros(
            result.depth.depth_m.shape,
            dtype=np.uint16,
        )

        representable = (
            result.depth.valid_mask
            & (result.depth.depth_m <= 65.535)
            & (result.depth.depth_m >= 0.001)
        )

        depth_mm[representable] = np.rint(
            result.depth.depth_m[representable] * 1000
        ).astype(np.uint16)

        self._save_image(
            directory / "depth_mm.png",
            depth_mm,
        )

        metadata = {
            "calibration": self.calibration.summary(),
            "depth": result.depth.statistics(),
            "performance": result.timings_ms,
            "opencv_version": cv2.__version__,
            "numpy_version": np.__version__,
            "coordinate_unit": "meter",
            "disparity_unit": "pixel",
        }

        if save_cloud:
            points, colors = self.create_cloud(result)

            self.cloud_processor.save_ply(
                directory / "point_cloud.ply",
                points,
                colors,
            )

            metadata["point_cloud"] = {
                "point_count": len(points),
                "bounding_box": (
                    self.cloud_processor.bounding_box(
                        points
                    )
                ),
            }

        with (directory / "metadata.json").open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                metadata,
                file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False,
            )

        self.config.save(
            directory / "processing_config.json"
        )

        return metadata

    def batch_process(self, dataset_dir, output_dir):
        dataset_dir = Path(dataset_dir)
        output_dir = Path(output_dir)

        left_dir = dataset_dir / "left"
        right_dir = dataset_dir / "right"

        if not left_dir.is_dir() or not right_dir.is_dir():
            raise FileNotFoundError(
                "Required stereo dataset folders are missing"
            )

        records = []

        for left_path in sorted(left_dir.iterdir()):
            if left_path.suffix.lower() not in {
                ".png", ".jpg", ".jpeg", ".bmp", ".tif"
            }:
                continue

            right_path = right_dir / left_path.name

            if not right_path.is_file():
                records.append({
                    "file": left_path.name,
                    "status": "missing_right_image",
                })
                continue

            try:
                result = self.process_files(
                    left_path,
                    right_path,
                )

                self.save_results(
                    result,
                    output_dir / left_path.name,
                )

                records.append({
                    "file": left_path.name,
                    "status": "success",
                    **result.depth.statistics(),
                    **result.timings_ms,
                })

                print(f"Processed {left_path.name}")

            except (
                ValueError,
                RuntimeError,
                OSError,
                cv2.error,
            ) as error:
                records.append({
                    "file": left_path.name,
                    "status": "failed",
                    "error": str(error),
                })

        output_dir.mkdir(parents=True, exist_ok=True)

        with (output_dir / "batch_report.json").open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                records,
                file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False,
            )

        return records
