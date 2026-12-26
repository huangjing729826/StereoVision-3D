"""
Dual-camera acquisition and stereo frame management.

Software-based frame pairing cannot guarantee hardware synchronization.
"""

from __future__ import annotations

import time
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from config import CameraConfig


@dataclass
class StereoFrame:
    left: np.ndarray
    right: np.ndarray
    frame_id: int
    timestamp_ns: int
    grab_interval_ms: float

    @property
    def resolution(self):
        height, width = self.left.shape[:2]
        return width, height

    def copy(self):
        return StereoFrame(
            left=self.left.copy(),
            right=self.right.copy(),
            frame_id=self.frame_id,
            timestamp_ns=self.timestamp_ns,
            grab_interval_ms=self.grab_interval_ms,
        )


class StereoCamera:
    def __init__(self, config: CameraConfig):
        self.config = config

        self.left_camera = None
        self.right_camera = None

        self.frame_counter = 0
        self.running = False

        self._lock = threading.Lock()

    def _create_camera(self, camera_id):
        camera = cv2.VideoCapture(camera_id)

        if not camera.isOpened():
            camera.release()
            raise RuntimeError(
                f"Unable to open camera {camera_id}"
            )

        camera.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            self.config.width,
        )

        camera.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            self.config.height,
        )

        camera.set(
            cv2.CAP_PROP_FPS,
            self.config.fps,
        )

        camera.set(
            cv2.CAP_PROP_BUFFERSIZE,
            self.config.buffer_size,
        )

        if not self.config.auto_exposure:
            camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
            camera.set(
                cv2.CAP_PROP_EXPOSURE,
                self.config.exposure,
            )

        return camera

    def open(self):
        if self.running:
            return self

        try:
            self.left_camera = self._create_camera(
                self.config.left_id
            )

            self.right_camera = self._create_camera(
                self.config.right_id
            )

            self.running = True

            for _ in range(self.config.warmup_frames):
                self.read()

            self.frame_counter = 0

        except Exception:
            self.close()
            raise

        return self

    def read(self):
        with self._lock:
            if not self.running:
                raise RuntimeError("Camera is not initialized")

            if not self.left_camera.grab():
                raise RuntimeError("Left camera grab failed")

            left_time = time.perf_counter_ns()

            if not self.right_camera.grab():
                raise RuntimeError("Right camera grab failed")

            right_time = time.perf_counter_ns()

            left_ok, left = self.left_camera.retrieve()
            right_ok, right = self.right_camera.retrieve()

            if not left_ok or not right_ok:
                raise RuntimeError("Frame retrieval failed")

            if left is None or right is None:
                raise RuntimeError("Empty stereo frame")

            if left.shape != right.shape:
                raise ValueError(
                    "Left and right camera resolutions differ"
                )

            self.frame_counter += 1

            return StereoFrame(
                left=left,
                right=right,
                frame_id=self.frame_counter,
                timestamp_ns=time.time_ns(),
                grab_interval_ms=abs(
                    right_time - left_time
                ) / 1e6,
            )

    def get_camera_info(self):
        if not self.running:
            raise RuntimeError("Camera is not initialized")

        properties = {
            "width": cv2.CAP_PROP_FRAME_WIDTH,
            "height": cv2.CAP_PROP_FRAME_HEIGHT,
            "fps": cv2.CAP_PROP_FPS,
            "brightness": cv2.CAP_PROP_BRIGHTNESS,
            "contrast": cv2.CAP_PROP_CONTRAST,
            "exposure": cv2.CAP_PROP_EXPOSURE,
            "gain": cv2.CAP_PROP_GAIN,
        }

        result = {}

        for name, camera in (
            ("left", self.left_camera),
            ("right", self.right_camera),
        ):
            result[name] = {
                key: camera.get(value)
                for key, value in properties.items()
            }

        return result

    @staticmethod
    def save_pair(frame: StereoFrame, directory="dataset"):
        root = Path(directory)
        left_dir = root / "left"
        right_dir = root / "right"

        left_dir.mkdir(parents=True, exist_ok=True)
        right_dir.mkdir(parents=True, exist_ok=True)

        filename = f"{frame.timestamp_ns}.png"

        left_path = left_dir / filename
        right_path = right_dir / filename

        if left_path.exists() or right_path.exists():
            raise FileExistsError(filename)

        if not cv2.imwrite(str(left_path), frame.left):
            raise IOError("Failed to save left frame")

        try:
            if not cv2.imwrite(str(right_path), frame.right):
                raise IOError("Failed to save right frame")
        except Exception:
            left_path.unlink(missing_ok=True)
            raise

        return left_path, right_path

    def close(self):
        with self._lock:
            self.running = False

            if self.left_camera is not None:
                self.left_camera.release()
                self.left_camera = None

            if self.right_camera is not None:
                self.right_camera.release()
                self.right_camera = None

    def __enter__(self):
        return self.open()

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


class StereoStream:
    """Background acquisition with a latest-frame buffer."""

    def __init__(self, camera: StereoCamera):
        self.camera = camera
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._latest = None
        self._thread = None
        self._error = None

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return self

        self.camera.open()
        self._stop.clear()
        self._latest = None
        self._error = None

        self._thread = threading.Thread(
            target=self._capture_loop,
            daemon=True,
        )

        self._thread.start()
        return self

    def _capture_loop(self):
        try:
            while not self._stop.is_set():
                frame = self.camera.read()

                with self._condition:
                    self._latest = frame
                    self._condition.notify_all()

        except Exception as error:
            with self._condition:
                self._error = error
                self._condition.notify_all()

    def get_frame(self, after_id=-1, timeout=3.0):
        with self._condition:
            ready = self._condition.wait_for(
                lambda: (
                    self._error is not None
                    or self._stop.is_set()
                    or (
                        self._latest is not None
                        and self._latest.frame_id > after_id
                    )
                ),
                timeout=timeout,
            )

            if not ready:
                raise TimeoutError("Stereo frame timeout")

            if self._error is not None:
                raise RuntimeError(
                    "Background acquisition failed"
                ) from self._error

            if self._stop.is_set():
                raise RuntimeError("Stream stopped")

            return self._latest.copy()

    def stop(self):
        self._stop.set()

        with self._condition:
            self._condition.notify_all()

        if self._thread is not None:
            self._thread.join(timeout=5.0)

            if self._thread.is_alive():
                raise TimeoutError("Camera worker did not stop")

        self.camera.close()

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop()


if __name__ == "__main__":
    config = CameraConfig()

    with StereoCamera(config) as camera:
        try:
            while True:
                frame = camera.read()

                preview = np.hstack(
                    (frame.left, frame.right)
                )

                preview = cv2.resize(
                    preview,
                    (1280, 360),
                )

                cv2.putText(
                    preview,
                    "S: Save pair | Q: Quit",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )

                cv2.imshow("Stereo Camera", preview)

                key = cv2.waitKey(1) & 0xFF

                if key == ord("s"):
                    print(camera.save_pair(frame))

                elif key in (ord("q"), 27):
                    break

        finally:
            cv2.destroyAllWindows()
