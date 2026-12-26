"""
Scientific visualization utilities for stereo reconstruction.
"""

from __future__ import annotations

import time
from collections import deque

import cv2
import numpy as np

from config import VisualizationConfig


class FPSCounter:
    def __init__(self, window=30):
        self.timestamps = deque(maxlen=window)

    def update(self):
        self.timestamps.append(time.perf_counter())

        if len(self.timestamps) < 2:
            return 0.0

        elapsed = (
            self.timestamps[-1]
            - self.timestamps[0]
        )

        if elapsed <= 0:
            return 0.0

        return (len(self.timestamps) - 1) / elapsed


class StereoVisualizer:
    def __init__(self, config: VisualizationConfig):
        self.config = config
        self.fps_counter = FPSCounter()

    @staticmethod
    def normalize(
        values,
        valid_mask=None,
        low_percentile=2,
        high_percentile=98,
        reverse=False,
    ):
        values = np.asarray(
            values,
            dtype=np.float32,
        )

        valid = np.isfinite(values)

        if valid_mask is not None:
            valid &= valid_mask

        output = np.zeros(
            values.shape,
            dtype=np.uint8,
        )

        if not np.any(valid):
            return output

        low, high = np.percentile(
            values[valid],
            [low_percentile, high_percentile],
        )

        if high - low < 1e-8:
            output[valid] = 128
            return output

        normalized = (
            values[valid] - low
        ) / (high - low)

        normalized = np.clip(
            normalized,
            0,
            1,
        )

        if reverse:
            normalized = 1.0 - normalized

        output[valid] = np.rint(
            normalized * 255
        ).astype(np.uint8)

        return output

    def disparity_map(self, disparity):
        valid = np.isfinite(disparity)

        normalized = self.normalize(
            disparity,
            valid_mask=valid,
        )

        color = cv2.applyColorMap(
            normalized,
            cv2.COLORMAP_TURBO,
        )

        color[~valid] = 0
        return color

    def depth_map(self, depth):
        valid = np.isfinite(depth) & (depth > 0)

        normalized = self.normalize(
            depth,
            valid_mask=valid,
            low_percentile=self.config.depth_percentile_low,
            high_percentile=self.config.depth_percentile_high,
            reverse=True,
        )

        color = cv2.applyColorMap(
            normalized,
            cv2.COLORMAP_TURBO,
        )

        color[~valid] = 0

        return color

    @staticmethod
    def confidence_map(confidence):
        normalized = np.clip(
            np.nan_to_num(confidence) * 255,
            0,
            255,
        ).astype(np.uint8)

        color = cv2.applyColorMap(
            normalized,
            cv2.COLORMAP_VIRIDIS,
        )

        color[normalized == 0] = 0

        return color

    @staticmethod
    def draw_text(
        image,
        text,
        position,
        scale=0.65,
        color=(255, 255, 255),
    ):
        cv2.putText(
            image,
            text,
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )

        cv2.putText(
            image,
            text,
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            1,
            cv2.LINE_AA,
        )

    @staticmethod
    def draw_crosshair(image, x, y):
        color = (0, 255, 255)

        cv2.line(
            image,
            (x - 12, y),
            (x + 12, y),
            color,
            2,
        )

        cv2.line(
            image,
            (x, y - 12),
            (x, y + 12),
            color,
            2,
        )

        cv2.circle(
            image,
            (x, y),
            5,
            color,
            1,
        )

    def dashboard(
        self,
        left,
        disparity_result,
        depth_result,
        measurement=None,
    ):
        left = left.copy()

        if left.ndim == 2:
            left = cv2.cvtColor(
                left,
                cv2.COLOR_GRAY2BGR,
            )

        disparity = self.disparity_map(
            disparity_result.disparity
        )

        depth = self.depth_map(
            depth_result.depth_m
        )

        confidence = self.confidence_map(
            depth_result.confidence
        )

        self.draw_text(left, "Rectified Left", (15, 30))
        self.draw_text(disparity, "Disparity", (15, 30))
        self.draw_text(depth, "Depth", (15, 30))
        self.draw_text(confidence, "Confidence", (15, 30))

        if self.config.show_crosshair:
            height, width = left.shape[:2]

            x, y = width // 2, height // 2

            if measurement is not None:
                x, y = measurement["pixel"]

            self.draw_crosshair(left, x, y)
            self.draw_crosshair(depth, x, y)

        if measurement is not None:
            self.draw_text(
                left,
                f"Depth: {measurement['depth_m']:.3f} m",
                (15, 65),
            )

            self.draw_text(
                left,
                f"Range: {measurement['range_m']:.3f} m",
                (15, 95),
            )

        if self.config.show_statistics:
            stats = depth_result.statistics()

            self.draw_text(
                depth,
                f"Valid: {stats['valid_ratio'] * 100:.1f}%",
                (15, 65),
            )

            if stats["median_m"] is not None:
                self.draw_text(
                    depth,
                    f"Median: {stats['median_m']:.3f} m",
                    (15, 95),
                )

        fps = self.fps_counter.update()

        if self.config.show_fps:
            self.draw_text(
                confidence,
                f"FPS: {fps:.1f}",
                (15, 65),
            )

        top = np.hstack((left, disparity))
        bottom = np.hstack((depth, confidence))

        combined = np.vstack((top, bottom))

        return cv2.resize(
            combined,
            (
                self.config.window_width,
                self.config.window_height,
            ),
            interpolation=cv2.INTER_AREA,
        )


class InteractiveMeasurement:
    def __init__(self, image_size, display_size):
        self.image_width, self.image_height = image_size
        self.display_width, self.display_height = display_size

        self.selected_point = None
        self.points = []

    def mouse_callback(
        self,
        event,
        x,
        y,
        flags,
        userdata,
    ):
        if event == cv2.EVENT_RBUTTONDOWN:
            self.selected_point = None
            self.points.clear()
            return

        if event != cv2.EVENT_LBUTTONDOWN:
            return

        panel_width = self.display_width / 2
        panel_height = self.display_height / 2

        local_x = x % panel_width
        local_y = y % panel_height

        pixel_x = int(
            local_x * self.image_width / panel_width
        )

        pixel_y = int(
            local_y * self.image_height / panel_height
        )

        pixel_x = min(
            max(pixel_x, 0),
            self.image_width - 1,
        )

        pixel_y = min(
            max(pixel_y, 0),
            self.image_height - 1,
        )

        self.selected_point = (pixel_x, pixel_y)

        self.points.append(self.selected_point)
        self.points = self.points[-2:]

    def get_current_point(self):
        if self.selected_point is None:
            return (
                self.image_width // 2,
                self.image_height // 2,
            )

        return self.selected_point
