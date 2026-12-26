"""
Unit tests for stereo geometry, configuration,
synthetic data and reconstruction metrics.

Run with:
python -m unittest test_stereo.py
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from config import SystemConfig, StereoConfig
from calibration import CalibrationResult
from depth_estimation import DepthEstimator
from evaluation import DepthMetrics
from point_cloud import PointCloudProcessor
from stereo_matching import (
    DisparityResult,
    StereoMatcher,
    TemporalDisparityFilter,
)
from synthetic_data import SyntheticStereoGenerator


class TestConfiguration(unittest.TestCase):
    def test_default_config(self):
        config = SystemConfig()
        config.validate()

    def test_invalid_disparities(self):
        config = StereoConfig(
            num_disparities=127
        )

        with self.assertRaises(ValueError):
            config.validate()

    def test_invalid_block_size(self):
        config = StereoConfig(
            block_size=4
        )

        with self.assertRaises(ValueError):
            config.validate()

    def test_config_roundtrip(self):
        config = SystemConfig()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"

            config.save(path)

            loaded = SystemConfig.load(path)

            self.assertEqual(config, loaded)


class TestSyntheticGeometry(unittest.TestCase):
    def setUp(self):
        self.generator = SyntheticStereoGenerator()

        self.calibration = (
            self.generator.create_calibration()
        )

        self.estimator = DepthEstimator(
            self.calibration
        )

    def test_baseline(self):
        self.assertAlmostEqual(
            self.calibration.baseline_m,
            0.12,
            places=6,
        )

    def test_focal_length(self):
        self.assertAlmostEqual(
            self.calibration.focal_length_px,
            800.0,
            places=6,
        )

    def test_disparity_conversion(self):
        disparity = np.array(
            [16, 40, 80],
            dtype=np.float32,
        )

        expected = np.array(
            [6.0, 2.4, 1.2]
        )

        depth = self.estimator.disparity_to_depth(
            disparity
        )

        np.testing.assert_allclose(
            depth,
            expected,
            atol=1e-6,
        )

    def test_invalid_disparity(self):
        values = np.array(
            [0, -1, np.nan]
        )

        depth = self.estimator.disparity_to_depth(
            values
        )

        self.assertTrue(
            np.all(np.isnan(depth))
        )

    def test_projection_roundtrip(self):
        x = 420.0
        y = 230.0
        depth = 2.5

        xyz = self.estimator.pixel_to_camera(
            x,
            y,
            depth,
        )

        u, v = self.estimator.camera_to_pixel(
            xyz
        )

        self.assertAlmostEqual(x, u)
        self.assertAlmostEqual(y, v)

    def test_reprojection_matrix(self):
        width, height = self.calibration.image_size

        disparity = np.full(
            (height, width),
            48.0,
            dtype=np.float32,
        )

        result = DisparityResult(
            disparity=disparity,
            valid_mask=np.ones_like(
                disparity,
                dtype=bool,
            ),
            confidence=np.ones_like(disparity),
            consistency_error=np.zeros_like(disparity),
            right_disparity=None,
        )

        depth = self.estimator.reconstruct(
            result
        )

        np.testing.assert_allclose(
            depth.depth_m,
            2.0,
            atol=1e-5,
        )

    def test_calibration_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stereo.npz"

            self.calibration.save(path)

            loaded = CalibrationResult.load(path)

            np.testing.assert_allclose(
                loaded.Q,
                self.calibration.Q,
            )

            self.assertEqual(
                loaded.image_size,
                self.calibration.image_size,
            )

    def test_reproducible_data(self):
        a = SyntheticStereoGenerator(
            seed=123
        ).generate()

        b = SyntheticStereoGenerator(
            seed=123
        ).generate()

        np.testing.assert_array_equal(
            a["left"],
            b["left"],
        )

        np.testing.assert_array_equal(
            a["right"],
            b["right"],
        )


class TestEvaluation(unittest.TestCase):
    def test_perfect_depth(self):
        truth = np.array([
            [1.0, 2.0],
            [3.0, 4.0],
        ])

        metrics = DepthMetrics.evaluate(
            truth,
            truth,
        )

        self.assertAlmostEqual(
            metrics["rmse_m"],
            0.0,
        )

        self.assertAlmostEqual(
            metrics["delta_1"],
            1.0,
        )

    def test_depth_offset(self):
        truth = np.array(
            [1.0, 2.0, 3.0]
        )

        prediction = truth + 0.2

        metrics = DepthMetrics.evaluate(
            prediction,
            truth,
        )

        self.assertAlmostEqual(
            metrics["mae_m"],
            0.2,
        )

        self.assertAlmostEqual(
            metrics["rmse_m"],
            0.2,
        )

    def test_invalid_ground_truth(self):
        truth = np.zeros(
            (10, 10)
        )

        with self.assertRaises(ValueError):
            DepthMetrics.evaluate(
                truth,
                truth,
            )

    def test_disparity_metrics(self):
        truth = np.array(
            [10.0, 20.0, 30.0]
        )

        prediction = np.array(
            [11.0, 21.0, 31.0]
        )

        metrics = DepthMetrics.evaluate_disparity(
            prediction,
            truth,
        )

        self.assertAlmostEqual(
            metrics["epe_px"],
            1.0,
        )

    def test_incomplete_coverage(self):
        truth = np.array(
            [1.0, 2.0, 3.0, 4.0]
        )

        prediction = np.array(
            [1.0, 2.0, np.nan, np.nan]
        )

        result = DepthMetrics.evaluate(
            prediction,
            truth,
        )

        self.assertAlmostEqual(
            result["coverage"],
            0.5,
        )


class TestPointCloud(unittest.TestCase):
    def setUp(self):
        self.points = np.array([
            [0.000, 0.000, 1.000],
            [0.001, 0.001, 1.001],
            [1.000, 1.000, 2.000],
        ], dtype=np.float32)

        self.colors = np.array([
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
        ], dtype=np.uint8)

    def test_voxel_downsample(self):
        points, colors = (
            PointCloudProcessor.voxel_downsample(
                self.points,
                self.colors,
                voxel_size=0.1,
            )
        )

        self.assertEqual(len(points), 2)
        self.assertEqual(len(colors), 2)

    def test_identity_transform(self):
        result = PointCloudProcessor.transform(
            self.points,
            np.eye(4),
        )

        np.testing.assert_allclose(
            result,
            self.points,
        )

    def test_crop(self):
        points, colors = PointCloudProcessor.crop(
            self.points,
            self.colors,
            minimum=[-0.1, -0.1, 0.5],
            maximum=[0.1, 0.1, 1.5],
        )

        self.assertEqual(len(points), 2)
        self.assertEqual(len(colors), 2)

    def test_ply_export(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cloud.ply"

            PointCloudProcessor.save_ply(
                path,
                self.points,
                self.colors,
            )

            self.assertTrue(path.exists())

            with path.open("rb") as file:
                self.assertEqual(
                    file.readline(),
                    b"ply\n",
                )

    def test_plane_estimation(self):
        points = np.array([
            [0, 0, 2],
            [1, 0, 2],
            [0, 1, 2],
            [1, 1, 2],
        ], dtype=np.float64)

        plane = DepthEstimator.fit_plane(points)

        self.assertLess(
            plane["rmse_m"],
            1e-8,
        )


class TestStereoMatching(unittest.TestCase):
    def test_coordinate_mapping(self):
        disparity = np.full(
            (4, 10),
            2.0,
            dtype=np.float32,
        )

        _, columns, valid = (
            StereoMatcher.correspondence_coordinates(
                disparity
            )
        )

        self.assertEqual(columns[0, 5], 3)
        self.assertFalse(valid[0, 0])
        self.assertTrue(valid[0, 5])

    def test_temporal_filter(self):
        temporal = TemporalDisparityFilter(
            alpha=0.5,
            reset_threshold=5,
        )

        first = np.full(
            (10, 10),
            10.0,
            dtype=np.float32,
        )

        second = np.full(
            (10, 10),
            12.0,
            dtype=np.float32,
        )

        temporal.update(first)

        result = temporal.update(second)

        np.testing.assert_allclose(
            result,
            11.0,
        )

    def test_temporal_discontinuity(self):
        temporal = TemporalDisparityFilter(
            alpha=0.5,
            reset_threshold=3,
        )

        first = np.full(
            (5, 5),
            10.0,
            dtype=np.float32,
        )

        second = np.full(
            (5, 5),
            50.0,
            dtype=np.float32,
        )

        temporal.update(first)

        result = temporal.update(second)

        np.testing.assert_allclose(
            result,
            50.0,
        )

    def test_synthetic_matching_dimensions(self):
        generator = SyntheticStereoGenerator()

        sample = generator.generate()

        matcher = StereoMatcher(
            StereoConfig()
        )

        result = matcher.compute(
            sample["left"],
            sample["right"],
        )

        self.assertEqual(
            result.disparity.shape,
            sample["depth_m"].shape,
        )

        self.assertEqual(
            result.confidence.shape,
            result.disparity.shape,
        )

        self.assertTrue(
            np.all(result.confidence >= 0)
        )

        self.assertTrue(
            np.all(result.confidence <= 1)
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
