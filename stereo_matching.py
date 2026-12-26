"""
Dense stereo correspondence estimation.

The confidence map is a heuristic consistency score.
It is not a calibrated probability.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from config import StereoConfig


@dataclass
class DisparityResult:
    disparity: np.ndarray
    valid_mask: np.ndarray
    confidence: np.ndarray
    consistency_error: np.ndarray
    right_disparity: np.ndarray | None

    @property
    def valid_ratio(self):
        return float(np.mean(self.valid_mask))

    @property
    def mean_disparity(self):
        values = self.disparity[self.valid_mask]

        if values.size == 0:
            return float("nan")

        return float(np.mean(values))


class StereoMatcher:
    def __init__(self, config: StereoConfig):
        config.validate()

        self.config = config
        self.matcher = self._create_matcher(
            config.min_disparity
        )

        self.right_matcher = None
        self.wls_filter = None

        self.right_min_disparity = (
            -config.min_disparity
            - config.num_disparities
            + 1
        )

        if config.enable_lr_check or config.enable_wls:
            self.right_matcher = self._create_matcher(
                self.right_min_disparity
            )

        if config.enable_wls:
            if not hasattr(cv2, "ximgproc"):
                raise ImportError(
                    "WLS filtering requires OpenCV contrib modules"
                )

            self.right_matcher = (
                cv2.ximgproc.createRightMatcher(
                    self.matcher
                )
            )

            self.right_min_disparity = (
                self.right_matcher.getMinDisparity()
            )

            self.wls_filter = (
                cv2.ximgproc.createDisparityWLSFilter(
                    self.matcher
                )
            )

            self.wls_filter.setLambda(config.wls_lambda)
            self.wls_filter.setSigmaColor(config.wls_sigma)

        self.clahe = cv2.createCLAHE(
            clipLimit=config.clahe_clip_limit,
            tileGridSize=(
                config.clahe_grid_size,
                config.clahe_grid_size,
            ),
        )

    def _create_matcher(self, min_disparity):
        block = self.config.block_size

        return cv2.StereoSGBM_create(
            minDisparity=min_disparity,
            numDisparities=self.config.num_disparities,
            blockSize=block,
            P1=8 * block * block,
            P2=32 * block * block,
            disp12MaxDiff=self.config.disp12_max_diff,
            preFilterCap=self.config.pre_filter_cap,
            uniquenessRatio=self.config.uniqueness_ratio,
            speckleWindowSize=self.config.speckle_window_size,
            speckleRange=self.config.speckle_range,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )

    def preprocess(self, image):
        if image.dtype != np.uint8:
            raise TypeError("Expected uint8 input image")

        if image.ndim == 3:
            gray = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2GRAY,
            )
        elif image.ndim == 2:
            gray = image.copy()
        else:
            raise ValueError("Unsupported image dimensions")

        if self.config.enable_clahe:
            gray = self.clahe.apply(gray)

        return np.ascontiguousarray(gray)

    @staticmethod
    def texture_score(gray):
        grad_x = cv2.Sobel(
            gray,
            cv2.CV_32F,
            1,
            0,
            ksize=3,
        )

        grad_y = cv2.Sobel(
            gray,
            cv2.CV_32F,
            0,
            1,
            ksize=3,
        )

        magnitude = cv2.magnitude(grad_x, grad_y)

        local_texture = cv2.boxFilter(
            magnitude,
            cv2.CV_32F,
            (7, 7),
        )

        return np.clip(
            local_texture / 80.0,
            0.0,
            1.0,
        )

    @staticmethod
    def correspondence_coordinates(disparity):
        height, width = disparity.shape

        rows, columns = np.indices(
            (height, width),
            dtype=np.int32,
        )

        safe_disparity = np.where(
            np.isfinite(disparity),
            disparity,
            0,
        )

        right_columns = np.rint(
            columns - safe_disparity
        ).astype(np.int32)

        inside = (
            (right_columns >= 0)
            & (right_columns < width)
        )

        right_columns = np.clip(
            right_columns,
            0,
            width - 1,
        )

        return rows, right_columns, inside

    def consistency_check(self, left_disp, right_disp):
        rows, columns, inside = (
            self.correspondence_coordinates(left_disp)
        )

        matched = right_disp[rows, columns]

        valid_right = (
            np.isfinite(matched)
            & (matched > self.right_min_disparity - 1)
        )

        error = np.abs(left_disp + matched)

        error[~inside | ~valid_right] = np.inf

        valid = (
            inside
            & valid_right
            & np.isfinite(left_disp)
            & (error <= self.config.lr_threshold)
        )

        return valid, error

    def compute(
        self,
        left,
        right,
        left_valid=None,
        right_valid=None,
    ):
        if left.shape[:2] != right.shape[:2]:
            raise ValueError("Stereo input shapes differ")

        gray_left = self.preprocess(left)
        gray_right = self.preprocess(right)

        required_width = (
            self.config.num_disparities
            + abs(self.config.min_disparity)
            + self.config.block_size
        )

        if gray_left.shape[1] <= required_width:
            raise ValueError(
                "Image width is too small for disparity range"
            )

        left_raw = self.matcher.compute(
            gray_left,
            gray_right,
        )

        right_raw = None
        right_disp = None

        if self.right_matcher is not None:
            right_raw = self.right_matcher.compute(
                gray_right,
                gray_left,
            )

            right_disp = right_raw.astype(
                np.float32
            ) / 16.0

        if self.wls_filter is not None:
            filtered = self.wls_filter.filter(
                left_raw,
                left,
                disparity_map_right=right_raw,
            )

            disparity = filtered.astype(
                np.float32
            ) / 16.0

        else:
            disparity = left_raw.astype(
                np.float32
            ) / 16.0

        valid = (
            np.isfinite(disparity)
            & (disparity >= self.config.min_disparity)
            & (
                disparity
                < self.config.min_disparity
                + self.config.num_disparities
            )
            & (disparity > 0)
        )

        rows, columns, inside = (
            self.correspondence_coordinates(disparity)
        )

        valid &= inside

        if left_valid is not None:
            if left_valid.shape != valid.shape:
                raise ValueError("Invalid left validity mask")

            valid &= left_valid

        if right_valid is not None:
            if right_valid.shape != valid.shape:
                raise ValueError("Invalid right validity mask")

            valid &= right_valid[rows, columns]

        if self.config.enable_lr_check:
            consistent, error = self.consistency_check(
                disparity,
                right_disp,
            )

            valid &= consistent

            consistency_score = np.exp(
                -error / self.config.lr_threshold
            )

        else:
            error = np.full(
                disparity.shape,
                np.nan,
                dtype=np.float32,
            )

            consistency_score = np.ones_like(
                disparity,
                dtype=np.float32,
            )

        texture = self.texture_score(gray_left)

        confidence = (
            consistency_score
            * (0.25 + 0.75 * texture)
        )

        if self.wls_filter is not None:
            wls_confidence = (
                self.wls_filter.getConfidenceMap()
            )

            if wls_confidence is not None:
                confidence *= np.clip(
                    wls_confidence / 255.0,
                    0.0,
                    1.0,
                )

        confidence = confidence.astype(np.float32)
        confidence[~valid] = 0.0

        disparity = disparity.copy()
        disparity[~valid] = np.nan

        return DisparityResult(
            disparity=disparity,
            valid_mask=valid,
            confidence=confidence,
            consistency_error=error,
            right_disparity=right_disp,
        )


class TemporalDisparityFilter:
    """Optional temporal smoothing for mostly static scenes."""

    def __init__(self, alpha=0.65, reset_threshold=3.0):
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")

        self.alpha = alpha
        self.reset_threshold = reset_threshold
        self.previous = None

    def reset(self):
        self.previous = None

    def update(self, disparity):
        current = disparity.astype(
            np.float32,
            copy=True,
        )

        if (
            self.previous is None
            or self.previous.shape != current.shape
        ):
            self.previous = current.copy()
            return current

        stable = (
            np.isfinite(current)
            & np.isfinite(self.previous)
            & (
                np.abs(current - self.previous)
                < self.reset_threshold
            )
        )

        current[stable] = (
            self.alpha * current[stable]
            + (1.0 - self.alpha)
            * self.previous[stable]
        )

        self.previous = current.copy()

        return current
