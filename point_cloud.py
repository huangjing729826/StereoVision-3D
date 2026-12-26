"""
Colored point cloud reconstruction and geometry processing.

Basic PLY export requires only NumPy.
Advanced visualization and filtering use optional Open3D.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from config import PointCloudConfig
from depth_estimation import DepthResult


class PointCloudProcessor:
    def __init__(self, config: PointCloudConfig):
        self.config = config

    def generate(
        self,
        depth: DepthResult,
        color_image,
        confidence_threshold=0.0,
    ):
        if color_image.shape[:2] != depth.depth_m.shape:
            raise ValueError("Color and depth dimensions differ")

        if color_image.ndim == 2:
            color_image = cv2.cvtColor(
                color_image,
                cv2.COLOR_GRAY2BGR,
            )

        if color_image.ndim != 3 or color_image.shape[2] != 3:
            raise ValueError("Expected BGR image")

        stride = self.config.pixel_stride

        if stride < 1:
            raise ValueError("Invalid stride")

        points = depth.points_xyz[::stride, ::stride]

        colors = color_image[
            ::stride,
            ::stride,
            ::-1,
        ]

        valid = (
            depth.valid_mask[::stride, ::stride]
            & np.isfinite(points).all(axis=2)
            & (
                depth.confidence[::stride, ::stride]
                >= confidence_threshold
            )
        )

        return (
            np.ascontiguousarray(
                points[valid],
                dtype=np.float32,
            ),
            np.ascontiguousarray(
                colors[valid],
                dtype=np.uint8,
            ),
        )

    @staticmethod
    def validate_cloud(points, colors):
        points = np.asarray(points)
        colors = np.asarray(colors)

        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("Expected Nx3 points")

        if colors.shape != points.shape:
            raise ValueError("Expected Nx3 colors")

        if not np.isfinite(points).all():
            raise ValueError("Point cloud contains invalid values")

        if not np.isfinite(colors).all():
            raise ValueError("Colors contain invalid values")

    @staticmethod
    def voxel_downsample(points, colors, voxel_size=0.01):
        PointCloudProcessor.validate_cloud(points, colors)

        if voxel_size <= 0:
            raise ValueError("Voxel size must be positive")

        if len(points) == 0:
            return points.copy(), colors.copy()

        voxel_indices = np.floor(
            points / voxel_size
        ).astype(np.int64)

        _, inverse = np.unique(
            voxel_indices,
            axis=0,
            return_inverse=True,
        )

        inverse = inverse.reshape(-1)

        counts = np.bincount(inverse)

        downsampled_points = np.column_stack([
            np.bincount(
                inverse,
                weights=points[:, index],
            ) / counts
            for index in range(3)
        ])

        downsampled_colors = np.column_stack([
            np.bincount(
                inverse,
                weights=colors[:, index],
            ) / counts
            for index in range(3)
        ])

        return (
            downsampled_points.astype(np.float32),
            np.clip(
                np.rint(downsampled_colors),
                0,
                255,
            ).astype(np.uint8),
        )

    @staticmethod
    def crop(points, colors, minimum, maximum):
        PointCloudProcessor.validate_cloud(points, colors)

        minimum = np.asarray(minimum, dtype=np.float32)
        maximum = np.asarray(maximum, dtype=np.float32)

        if minimum.shape != (3,) or maximum.shape != (3,):
            raise ValueError("Expected three-dimensional bounds")

        if np.any(minimum > maximum):
            raise ValueError("Invalid bounding box")

        mask = np.all(
            (points >= minimum)
            & (points <= maximum),
            axis=1,
        )

        return points[mask], colors[mask]

    @staticmethod
    def transform(points, matrix):
        points = np.asarray(points, dtype=np.float64)
        matrix = np.asarray(matrix, dtype=np.float64)

        if matrix.shape != (4, 4):
            raise ValueError("Expected 4x4 transformation")

        if not np.allclose(
            matrix[3],
            [0, 0, 0, 1],
        ):
            raise ValueError("Expected affine transformation")

        rotation = matrix[:3, :3]
        translation = matrix[:3, 3]

        return points @ rotation.T + translation

    @staticmethod
    def bounding_box(points):
        if len(points) == 0:
            return None

        minimum = np.min(points, axis=0)
        maximum = np.max(points, axis=0)

        return {
            "minimum_m": minimum.tolist(),
            "maximum_m": maximum.tolist(),
            "dimensions_m": (maximum - minimum).tolist(),
            "center_m": ((minimum + maximum) / 2).tolist(),
        }

    @staticmethod
    def save_ply(filename, points, colors, binary=True):
        PointCloudProcessor.validate_cloud(points, colors)

        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)

        points = np.asarray(points, dtype=np.float32)

        colors = np.clip(
            colors,
            0,
            255,
        ).astype(np.uint8)

        file_format = (
            "binary_little_endian"
            if binary else "ascii"
        )

        header = (
            "ply\n"
            f"format {file_format} 1.0\n"
            "comment StereoVision-3D\n"
            "comment Coordinates in meters\n"
            f"element vertex {len(points)}\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            "end_header\n"
        )

        if binary:
            dtype = np.dtype([
                ("x", "<f4"),
                ("y", "<f4"),
                ("z", "<f4"),
                ("red", "u1"),
                ("green", "u1"),
                ("blue", "u1"),
            ])

            vertices = np.empty(
                len(points),
                dtype=dtype,
            )

            for index, name in enumerate(("x", "y", "z")):
                vertices[name] = points[:, index]

            for index, name in enumerate(
                ("red", "green", "blue")
            ):
                vertices[name] = colors[:, index]

            with path.open("wb") as file:
                file.write(header.encode("ascii"))
                file.write(vertices.tobytes())

        else:
            with path.open("w", encoding="ascii") as file:
                file.write(header)

                for point, color in zip(points, colors):
                    file.write(
                        f"{point[0]:.7f} "
                        f"{point[1]:.7f} "
                        f"{point[2]:.7f} "
                        f"{color[0]} "
                        f"{color[1]} "
                        f"{color[2]}\n"
                    )

        return path

    @staticmethod
    def to_open3d(points, colors):
        import open3d as o3d

        PointCloudProcessor.validate_cloud(points, colors)

        cloud = o3d.geometry.PointCloud()

        cloud.points = o3d.utility.Vector3dVector(
            points.astype(np.float64)
        )

        cloud.colors = o3d.utility.Vector3dVector(
            colors.astype(np.float64) / 255.0
        )

        return cloud

    def advanced_filter(self, points, colors):
        import open3d as o3d

        cloud = self.to_open3d(points, colors)

        cloud = cloud.voxel_down_sample(
            self.config.voxel_size_m
        )

        if (
            self.config.remove_outliers
            and len(cloud.points) > self.config.neighbor_count
        ):
            cloud, _ = cloud.remove_statistical_outlier(
                nb_neighbors=self.config.neighbor_count,
                std_ratio=self.config.std_ratio,
            )

        if (
            self.config.estimate_normals
            and len(cloud.points) >= 3
        ):
            cloud.estimate_normals(
                search_param=o3d.geometry.KDTreeSearchParamHybrid(
                    radius=self.config.normal_radius_m,
                    max_nn=self.config.normal_max_neighbors,
                )
            )

            cloud.orient_normals_towards_camera_location(
                np.zeros(3)
            )

        return cloud

    def visualize(self, points, colors):
        import open3d as o3d

        if len(points) == 0:
            raise ValueError("No valid points to display")

        cloud = self.advanced_filter(points, colors)

        cloud.transform(
            np.array([
                [1, 0, 0, 0],
                [0, -1, 0, 0],
                [0, 0, -1, 0],
                [0, 0, 0, 1],
            ], dtype=np.float64)
        )

        axes = o3d.geometry.TriangleMesh.create_coordinate_frame(
            size=0.2,
        )

        o3d.visualization.draw_geometries(
            [cloud, axes],
            window_name="StereoVision-3D",
            width=1280,
            height=800,
        )
