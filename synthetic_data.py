"""
Synthetic stereo data generator.

Produces rectified image pairs with known disparities
and corresponding metric depth ground truth.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from calibration import CalibrationResult


class SyntheticStereoGenerator:
    def __init__(
        self,
        width=960,
        height=540,
        focal_length=800.0,
        baseline=0.12,
        seed=42,
    ):
        if width < 320 or height < 240:
            raise ValueError("Synthetic resolution is too small")

        if focal_length <= 0 or baseline <= 0:
            raise ValueError("Invalid camera geometry")

        self.width = width
        self.height = height
        self.focal_length = focal_length
        self.baseline = baseline
        self.rng = np.random.default_rng(seed)

    def create_calibration(self):
        fx = self.focal_length
        fy = self.focal_length

        cx = (self.width - 1) / 2
        cy = (self.height - 1) / 2

        K = np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1],
        ], dtype=np.float64)

        D = np.zeros((1, 5), dtype=np.float64)

        R = np.eye(3, dtype=np.float64)

        T = np.array([
            [-self.baseline],
            [0],
            [0],
        ], dtype=np.float64)

        skew_t = np.array([
            [0, 0, 0],
            [0, 0, self.baseline],
            [0, -self.baseline, 0],
        ], dtype=np.float64)

        E = skew_t @ R

        inverse = np.linalg.inv(K)

        F = inverse.T @ E @ inverse

        P1 = np.array([
            [fx, 0, cx, 0],
            [0, fy, cy, 0],
            [0, 0, 1, 0],
        ], dtype=np.float64)

        P2 = P1.copy()
        P2[0, 3] = -fx * self.baseline

        Q = np.array([
            [1, 0, 0, -cx],
            [0, 1, 0, -cy],
            [0, 0, 0, fx],
            [0, 0, 1.0 / self.baseline, 0],
        ], dtype=np.float64)

        return CalibrationResult(
            K1=K.copy(),
            D1=D.copy(),
            K2=K.copy(),
            D2=D.copy(),
            R=R.copy(),
            T=T,
            E=E,
            F=F,
            R1=R.copy(),
            R2=R.copy(),
            P1=P1,
            P2=P2,
            Q=Q,
            image_size=(self.width, self.height),
            rms_left=0.0,
            rms_right=0.0,
            rms_stereo=0.0,
            epipolar_error=0.0,
        )

    def _texture(self, height, width, base_color):
        noise = self.rng.normal(
            0,
            40,
            size=(height, width, 1),
        )

        color = np.asarray(
            base_color,
            dtype=np.float32,
        ).reshape(1, 1, 3)

        texture = np.clip(
            color + noise,
            0,
            255,
        ).astype(np.uint8)

        for _ in range(150):
            center = (
                int(self.rng.integers(0, width)),
                int(self.rng.integers(0, height)),
            )

            radius = int(self.rng.integers(2, 10))

            random_color = tuple(
                int(v)
                for v in self.rng.integers(
                    20,
                    240,
                    size=3,
                )
            )

            cv2.circle(
                texture,
                center,
                radius,
                random_color,
                -1,
            )

        return texture

    @staticmethod
    def _shift(mask, disparity):
        shifted = np.zeros_like(mask)

        if disparity == 0:
            return mask.copy()

        shifted[:, :-disparity] = mask[:, disparity:]

        return shifted

    def generate(self, noise_sigma=1.5):
        h = self.height
        w = self.width

        background_disparity = 16
        middle_disparity = 40
        foreground_disparity = 80

        background = self._texture(
            h,
            w + background_disparity,
            (115, 135, 155),
        )

        left = background[:, :w].copy()

        right = background[
            :,
            background_disparity:
            background_disparity + w,
        ].copy()

        disparity = np.full(
            (h, w),
            background_disparity,
            dtype=np.float32,
        )

        right_disparity = disparity.copy()

        middle_mask = np.zeros(
            (h, w),
            dtype=np.uint8,
        )

        cv2.rectangle(
            middle_mask,
            (int(w * 0.28), int(h * 0.18)),
            (int(w * 0.76), int(h * 0.82)),
            255,
            -1,
        )

        foreground_mask = np.zeros_like(middle_mask)

        cv2.circle(
            foreground_mask,
            (int(w * 0.63), int(h * 0.50)),
            int(min(w, h) * 0.21),
            255,
            -1,
        )

        layers = [
            (
                middle_mask,
                middle_disparity,
                (180, 130, 65),
            ),
            (
                foreground_mask,
                foreground_disparity,
                (45, 160, 210),
            ),
        ]

        for mask, shift, color in layers:
            texture = self._texture(h, w, color)

            left_region = mask > 0
            right_region = self._shift(mask, shift) > 0

            right_texture = self._shift(texture, shift)

            left[left_region] = texture[left_region]

            right[right_region] = right_texture[right_region]

            disparity[left_region] = shift
            right_disparity[right_region] = shift

        y, x = np.indices((h, w))

        matched_x = x - disparity.astype(np.int32)
        inside = (matched_x >= 0) & (matched_x < w)

        matched_x = np.clip(matched_x, 0, w - 1)

        visible = (
            inside
            & (
                right_disparity[y, matched_x]
                == disparity
            )
        )

        depth = (
            self.focal_length
            * self.baseline
            / disparity
        ).astype(np.float32)

        disparity[~visible] = np.nan
        depth[~visible] = np.nan

        if noise_sigma > 0:
            for image in (left, right):
                noise = self.rng.normal(
                    0,
                    noise_sigma,
                    image.shape,
                )

                image[:] = np.clip(
                    image.astype(np.float32) + noise,
                    0,
                    255,
                ).astype(np.uint8)

        return {
            "left": left,
            "right": right,
            "disparity_px": disparity,
            "depth_m": depth,
            "visible_mask": visible,
        }

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        sample = self.generate()

        for name in ("left", "right"):
            success = cv2.imwrite(
                str(directory / f"{name}.png"),
                sample[name],
            )

            if not success:
                raise IOError(f"Cannot save {name}.png")

        np.save(
            directory / "ground_truth_depth.npy",
            sample["depth_m"],
        )

        np.save(
            directory / "ground_truth_disparity.npy",
            sample["disparity_px"],
        )

        self.create_calibration().save(
            directory / "stereo_params.npz"
        )

        return sample


if __name__ == "__main__":
    generator = SyntheticStereoGenerator()
    generator.save("synthetic_dataset")
