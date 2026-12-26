"""
Metric depth reconstruction and geometric measurements.

Coordinate convention:
X increases to the right.
Y increases downward.
Z increases forward.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from calibration import CalibrationResult
from stereo_matching import DisparityResult


@dataclass
class DepthResult:
    depth_m: np.ndarray
    points_xyz: np.ndarray
    valid_mask: np.ndarray
    confidence: np.ndarray

    @property
    def valid_ratio(self):
        return float(np.mean(self.valid_mask))

    def statistics(self):
        values = self.depth_m[self.valid_mask]

        if values.size == 0:
            return {
                "valid_pixels": 0,
                "valid_ratio": 0.0,
                "min_m": None,
                "max_m": None,
                "mean_m": None,
                "median_m": None,
                "std_m": None,
            }

        return {
            "valid_pixels": int(values.size),
            "valid_ratio": self.valid_ratio,
            "min_m": float(np.min(values)),
            "max_m": float(np.max(values)),
            "mean_m": float(np.mean(values)),
            "median_m": float(np.median(values)),
            "std_m": float(np.std(values)),
            "p05_m": float(np.percentile(values, 5)),
            "p95_m": float(np.percentile(values, 95)),
        }


class DepthEstimator:
    def __init__(
        self,
        calibration: CalibrationResult,
        min_depth=0.15,
        max_depth=30.0,
        min_confidence=0.0,
    ):
        calibration.validate()

        if not 0 < min_depth < max_depth:
            raise ValueError("Invalid depth limits")

        if not 0 <= min_confidence <= 1:
            raise ValueError("Invalid confidence threshold")

        self.calibration = calibration
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.min_confidence = min_confidence

        self.fx = float(calibration.P1[0, 0])
        self.fy = float(calibration.P1[1, 1])
        self.cx = float(calibration.P1[0, 2])
        self.cy = float(calibration.P1[1, 2])

        self.baseline = calibration.baseline_m

    def reconstruct(self, result: DisparityResult):
        disparity = result.disparity

        expected_size = self.calibration.image_size

        if disparity.shape[::-1] != expected_size:
            raise ValueError(
                "Disparity and calibration resolution differ"
            )

        safe_disparity = np.where(
            result.valid_mask,
            disparity,
            0.0,
        ).astype(np.float32)

        points = cv2.reprojectImageTo3D(
            safe_disparity,
            self.calibration.Q,
            handleMissingValues=False,
        )

        depth = points[:, :, 2].copy()

        valid = (
            result.valid_mask
            & np.isfinite(points).all(axis=2)
            & (depth >= self.min_depth)
            & (depth <= self.max_depth)
            & (result.confidence >= self.min_confidence)
        )

        depth[~valid] = np.nan
        points[~valid] = np.nan

        confidence = result.confidence.copy()
        confidence[~valid] = 0.0

        return DepthResult(
            depth_m=depth,
            points_xyz=points,
            valid_mask=valid,
            confidence=confidence,
        )

    def disparity_to_depth(self, disparity):
        disparity = np.asarray(
            disparity,
            dtype=np.float64,
        )

        principal_offset = (
            self.calibration.P1[0, 2]
            - self.calibration.P2[0, 2]
        )

        corrected = disparity - principal_offset

        depth = np.full_like(
            corrected,
            np.nan,
            dtype=np.float64,
        )

        valid = (
            np.isfinite(corrected)
            & (corrected > 0)
        )

        np.divide(
            -self.calibration.P2[0, 3],
            corrected,
            out=depth,
            where=valid,
        )

        return depth

    def pixel_to_camera(self, u, v, depth_m):
        if not np.isfinite(depth_m) or depth_m <= 0:
            raise ValueError("Invalid metric depth")

        x = (u - self.cx) * depth_m / self.fx
        y = (v - self.cy) * depth_m / self.fy

        return np.array(
            [x, y, depth_m],
            dtype=np.float64,
        )

    def camera_to_pixel(self, xyz):
        x, y, z = np.asarray(
            xyz,
            dtype=np.float64,
        )

        if not np.all(np.isfinite([x, y, z])) or z <= 0:
            raise ValueError("Point must be in front of camera")

        u = self.fx * x / z + self.cx
        v = self.fy * y / z + self.cy

        return float(u), float(v)

    def measure_region(
        self,
        result: DepthResult,
        x,
        y,
        radius=4,
        minimum_samples=5,
    ):
        if radius < 0:
            raise ValueError("Radius must be non-negative")

        height, width = result.depth_m.shape

        x = int(x)
        y = int(y)

        if not 0 <= x < width or not 0 <= y < height:
            return None

        x1 = max(0, x - radius)
        x2 = min(width, x + radius + 1)
        y1 = max(0, y - radius)
        y2 = min(height, y + radius + 1)

        region = result.depth_m[y1:y2, x1:x2]
        confidence = result.confidence[y1:y2, x1:x2]

        valid = np.isfinite(region)

        if np.count_nonzero(valid) < minimum_samples:
            return None

        values = region[valid]

        median = float(np.median(values))

        deviation = float(
            np.median(np.abs(values - median))
        )

        xyz = self.pixel_to_camera(x, y, median)

        return {
            "pixel": [x, y],
            "depth_m": median,
            "range_m": float(np.linalg.norm(xyz)),
            "xyz_m": xyz.tolist(),
            "median_absolute_deviation_m": deviation,
            "confidence": float(
                np.mean(confidence[valid])
            ),
            "valid_samples": int(values.size),
        }

    def measure_distance(
        self,
        result,
        point_a,
        point_b,
        radius=4,
    ):
        a = self.measure_region(
            result,
            *point_a,
            radius=radius,
        )

        b = self.measure_region(
            result,
            *point_b,
            radius=radius,
        )

        if a is None or b is None:
            return None

        xyz_a = np.asarray(a["xyz_m"])
        xyz_b = np.asarray(b["xyz_m"])

        return {
            "first": a,
            "second": b,
            "distance_m": float(
                np.linalg.norm(xyz_a - xyz_b)
            ),
        }

    def estimate_depth_uncertainty(
        self,
        depth_m,
        disparity_sigma_px=0.5,
    ):
        """
        First-order propagation of assumed disparity uncertainty.
        Calibration errors are not included.
        """

        if disparity_sigma_px < 0:
            raise ValueError("Negative uncertainty")

        depth_m = np.asarray(
            depth_m,
            dtype=np.float64,
        )

        return (
            depth_m ** 2
            * disparity_sigma_px
            / (self.fx * self.baseline)
        )

    @staticmethod
    def fit_plane(points):
        points = np.asarray(
            points,
            dtype=np.float64,
        ).reshape(-1, 3)

        points = points[
            np.isfinite(points).all(axis=1)
        ]

        if len(points) < 3:
            raise ValueError("At least 3 points required")

        centroid = np.mean(points, axis=0)
        centered = points - centroid

        _, singular_values, vectors = np.linalg.svd(
            centered,
            full_matrices=False,
        )

        if singular_values[1] < 1e-10:
            raise ValueError("Degenerate plane input")

        normal = vectors[-1]
        normal /= np.linalg.norm(normal)

        offset = -np.dot(normal, centroid)

        residuals = points @ normal + offset

        return {
            "normal": normal.tolist(),
            "offset": float(offset),
            "centroid": centroid.tolist(),
            "rmse_m": float(
                np.sqrt(np.mean(residuals ** 2))
            ),
        }
