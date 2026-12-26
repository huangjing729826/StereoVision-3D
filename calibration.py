"""
Stereo camera calibration using planar chessboard observations.

All object-space coordinates are expressed in meters.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from config import CalibrationConfig


@dataclass
class CalibrationResult:
    K1: np.ndarray
    D1: np.ndarray
    K2: np.ndarray
    D2: np.ndarray
    R: np.ndarray
    T: np.ndarray
    E: np.ndarray
    F: np.ndarray
    R1: np.ndarray
    R2: np.ndarray
    P1: np.ndarray
    P2: np.ndarray
    Q: np.ndarray
    image_size: tuple
    rms_left: float
    rms_right: float
    rms_stereo: float
    epipolar_error: float

    @property
    def baseline_m(self):
        return float(np.linalg.norm(self.T))

    @property
    def focal_length_px(self):
        return float(self.P1[0, 0])

    def validate(self):
        expected_shapes = {
            "K1": (3, 3),
            "K2": (3, 3),
            "R": (3, 3),
            "R1": (3, 3),
            "R2": (3, 3),
            "P1": (3, 4),
            "P2": (3, 4),
            "Q": (4, 4),
        }

        for name, shape in expected_shapes.items():
            matrix = getattr(self, name)

            if matrix.shape != shape:
                raise ValueError(f"Invalid matrix shape: {name}")

            if not np.all(np.isfinite(matrix)):
                raise ValueError(f"Invalid matrix values: {name}")

        for matrix in (self.D1, self.D2, self.T):
            if not np.all(np.isfinite(matrix)):
                raise ValueError("Invalid calibration coefficients")

        if self.T.size != 3:
            raise ValueError("Translation vector must have 3 values")

        if self.baseline_m <= 1e-8:
            raise ValueError("Invalid stereo baseline")

        if self.focal_length_px <= 0:
            raise ValueError("Invalid focal length")

        if self.P2[0, 3] >= 0:
            raise ValueError(
                "Expected horizontal stereo with the right "
                "camera positioned to the right of the left camera"
            )

        if len(self.image_size) != 2 or min(self.image_size) <= 0:
            raise ValueError("Invalid calibration image size")

    def save(self, filename):
        self.validate()

        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)

        np.savez_compressed(
            path,
            K1=self.K1,
            D1=self.D1,
            K2=self.K2,
            D2=self.D2,
            R=self.R,
            T=self.T,
            E=self.E,
            F=self.F,
            R1=self.R1,
            R2=self.R2,
            P1=self.P1,
            P2=self.P2,
            Q=self.Q,
            image_size=np.asarray(self.image_size),
            rms_left=self.rms_left,
            rms_right=self.rms_right,
            rms_stereo=self.rms_stereo,
            epipolar_error=self.epipolar_error,
        )

    @classmethod
    def load(cls, filename):
        with np.load(filename, allow_pickle=False) as data:
            matrices = {
                name: data[name].copy()
                for name in (
                    "K1", "D1", "K2", "D2",
                    "R", "T", "E", "F",
                    "R1", "R2", "P1", "P2", "Q",
                )
            }

            result = cls(
                **matrices,
                image_size=tuple(
                    int(v) for v in data["image_size"]
                ),
                rms_left=float(data["rms_left"]),
                rms_right=float(data["rms_right"]),
                rms_stereo=float(data["rms_stereo"]),
                epipolar_error=float(data["epipolar_error"]),
            )

        result.validate()
        return result

    def summary(self):
        return {
            "resolution": self.image_size,
            "baseline_m": self.baseline_m,
            "focal_length_px": self.focal_length_px,
            "left_rms_px": self.rms_left,
            "right_rms_px": self.rms_right,
            "stereo_rms_px": self.rms_stereo,
            "mean_epipolar_error_px": self.epipolar_error,
        }


class StereoCalibrator:
    def __init__(self, config: CalibrationConfig):
        self.config = config
        self.config.validate()

        self.object_points = []
        self.left_points = []
        self.right_points = []
        self.image_size = None

        self.criteria = (
            cv2.TERM_CRITERIA_EPS
            | cv2.TERM_CRITERIA_MAX_ITER,
            config.max_iterations,
            config.epsilon,
        )

        self.object_template = self._create_object_points()

    def _create_object_points(self):
        columns, rows = self.config.board_size

        points = np.zeros(
            (columns * rows, 3),
            dtype=np.float32,
        )

        points[:, :2] = np.mgrid[
            0:columns,
            0:rows,
        ].T.reshape(-1, 2)

        points *= self.config.square_size_m

        return points

    @staticmethod
    def grayscale(image):
        if image.ndim == 2:
            return image

        return cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY,
        )

    def detect_corners(self, image):
        gray = self.grayscale(image)

        if hasattr(cv2, "findChessboardCornersSB"):
            found, corners = cv2.findChessboardCornersSB(
                gray,
                self.config.board_size,
                flags=cv2.CALIB_CB_NORMALIZE_IMAGE,
            )

            if found:
                return corners.astype(np.float32)

        flags = (
            cv2.CALIB_CB_ADAPTIVE_THRESH
            | cv2.CALIB_CB_NORMALIZE_IMAGE
        )

        found, corners = cv2.findChessboardCorners(
            gray,
            self.config.board_size,
            flags,
        )

        if not found:
            return None

        return cv2.cornerSubPix(
            gray,
            corners,
            (11, 11),
            (-1, -1),
            self.criteria,
        )

    def add_pair(self, left, right):
        if left.shape[:2] != right.shape[:2]:
            raise ValueError("Stereo image size mismatch")

        size = left.shape[1], left.shape[0]

        if self.image_size is None:
            self.image_size = size

        if size != self.image_size:
            raise ValueError("Inconsistent calibration resolution")

        left_corners = self.detect_corners(left)
        right_corners = self.detect_corners(right)

        if left_corners is None or right_corners is None:
            return False

        # Resolve possible 180-degree differences in corner ordering.
        left_direction = (
            left_corners[-1, 0] - left_corners[0, 0]
        )

        right_direction = (
            right_corners[-1, 0] - right_corners[0, 0]
        )

        if np.dot(left_direction, right_direction) < 0:
            right_corners = right_corners[::-1].copy()

        self.object_points.append(
            self.object_template.copy()
        )

        self.left_points.append(left_corners)
        self.right_points.append(right_corners)

        return True

    def load_dataset(self, root):
        root = Path(root)
        left_dir = root / "left"
        right_dir = root / "right"

        if not left_dir.is_dir() or not right_dir.is_dir():
            raise FileNotFoundError(
                "Expected dataset/left and dataset/right"
            )

        supported = {
            ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"
        }

        accepted = 0

        for left_path in sorted(left_dir.iterdir()):
            if left_path.suffix.lower() not in supported:
                continue

            right_path = right_dir / left_path.name

            if not right_path.is_file():
                continue

            left = cv2.imread(str(left_path))
            right = cv2.imread(str(right_path))

            if left is None or right is None:
                continue

            success = self.add_pair(left, right)

            if success:
                accepted += 1

            print(
                f"{left_path.name} "
                f"{'accepted' if success else 'rejected'}"
            )

        return accepted

    def calibrate(self):
        samples = len(self.object_points)

        if samples < self.config.min_samples:
            raise RuntimeError(
                f"Only {samples} valid calibration pairs. "
                f"At least {self.config.min_samples} required."
            )

        rms_left, K1, D1, _, _ = cv2.calibrateCamera(
            self.object_points,
            self.left_points,
            self.image_size,
            None,
            None,
            criteria=self.criteria,
        )

        rms_right, K2, D2, _, _ = cv2.calibrateCamera(
            self.object_points,
            self.right_points,
            self.image_size,
            None,
            None,
            criteria=self.criteria,
        )

        (
            rms_stereo,
            K1,
            D1,
            K2,
            D2,
            R,
            T,
            E,
            F,
        ) = cv2.stereoCalibrate(
            self.object_points,
            self.left_points,
            self.right_points,
            K1,
            D1,
            K2,
            D2,
            self.image_size,
            criteria=self.criteria,
            flags=cv2.CALIB_FIX_INTRINSIC,
        )

        R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
            K1,
            D1,
            K2,
            D2,
            self.image_size,
            R,
            T,
            flags=cv2.CALIB_ZERO_DISPARITY,
            alpha=self.config.rectification_alpha,
        )

        errors = []

        for left, right in zip(
            self.left_points,
            self.right_points,
        ):
            rect_left = cv2.undistortPoints(
                left,
                K1,
                D1,
                R=R1,
                P=P1,
            )

            rect_right = cv2.undistortPoints(
                right,
                K2,
                D2,
                R=R2,
                P=P2,
            )

            vertical_error = np.abs(
                rect_left[:, 0, 1]
                - rect_right[:, 0, 1]
            )

            errors.extend(vertical_error.tolist())

        result = CalibrationResult(
            K1=K1,
            D1=D1,
            K2=K2,
            D2=D2,
            R=R,
            T=T,
            E=E,
            F=F,
            R1=R1,
            R2=R2,
            P1=P1,
            P2=P2,
            Q=Q,
            image_size=self.image_size,
            rms_left=float(rms_left),
            rms_right=float(rms_right),
            rms_stereo=float(rms_stereo),
            epipolar_error=float(np.mean(errors)),
        )

        result.validate()
        return result


class StereoRectifier:
    def __init__(self, calibration: CalibrationResult):
        calibration.validate()

        self.calibration = calibration

        self.left_map_x, self.left_map_y = (
            cv2.initUndistortRectifyMap(
                calibration.K1,
                calibration.D1,
                calibration.R1,
                calibration.P1,
                calibration.image_size,
                cv2.CV_32FC1,
            )
        )

        self.right_map_x, self.right_map_y = (
            cv2.initUndistortRectifyMap(
                calibration.K2,
                calibration.D2,
                calibration.R2,
                calibration.P2,
                calibration.image_size,
                cv2.CV_32FC1,
            )
        )

        width, height = calibration.image_size

        self.left_valid = self._valid_map(
            self.left_map_x,
            self.left_map_y,
            width,
            height,
        )

        self.right_valid = self._valid_map(
            self.right_map_x,
            self.right_map_y,
            width,
            height,
        )

    @staticmethod
    def _valid_map(map_x, map_y, width, height):
        return (
            (map_x >= 0)
            & (map_x < width - 1)
            & (map_y >= 0)
            & (map_y < height - 1)
        )

    def rectify(self, left, right):
        if left.shape[:2] != right.shape[:2]:
            raise ValueError("Stereo image size mismatch")

        size = left.shape[1], left.shape[0]

        if size != self.calibration.image_size:
            raise ValueError(
                f"Expected {self.calibration.image_size}, "
                f"received {size}"
            )

        rectified_left = cv2.remap(
            left,
            self.left_map_x,
            self.left_map_y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )

        rectified_right = cv2.remap(
            right,
            self.right_map_x,
            self.right_map_y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )

        return rectified_left, rectified_right

    @staticmethod
    def alignment_preview(left, right, spacing=40):
        if spacing <= 0:
            raise ValueError("Spacing must be positive")

        combined = np.hstack((left, right))

        if combined.ndim == 2:
            combined = cv2.cvtColor(
                combined,
                cv2.COLOR_GRAY2BGR,
            )

        height, width = combined.shape[:2]

        for y in range(0, height, spacing):
            cv2.line(
                combined,
                (0, y),
                (width - 1, y),
                (0, 255, 0),
                1,
            )

        return combined


if __name__ == "__main__":
    calibrator = StereoCalibrator(CalibrationConfig())

    count = calibrator.load_dataset("dataset")

    print(f"Valid calibration pairs: {count}")

    result = calibrator.calibrate()
    result.save("calibration/stereo_params.npz")

    for key, value in result.summary().items():
        print(f"{key}: {value}")
