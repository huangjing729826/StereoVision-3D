"""
Quantitative evaluation of depth and disparity predictions.

Ground truth must use the same pixel coordinates and units
as the corresponding prediction.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


class DepthMetrics:
    @staticmethod
    def evaluate(
        prediction,
        ground_truth,
        min_depth=0.01,
        max_depth=100.0,
    ):
        prediction = np.asarray(
            prediction,
            dtype=np.float64,
        )

        ground_truth = np.asarray(
            ground_truth,
            dtype=np.float64,
        )

        if prediction.shape != ground_truth.shape:
            raise ValueError("Depth map shape mismatch")

        reference_valid = (
            np.isfinite(ground_truth)
            & (ground_truth >= min_depth)
            & (ground_truth <= max_depth)
        )

        valid = (
            reference_valid
            & np.isfinite(prediction)
            & (prediction > 0)
        )

        if not np.any(valid):
            raise ValueError("No overlapping valid depth pixels")

        pred = prediction[valid]
        truth = ground_truth[valid]

        error = pred - truth
        absolute = np.abs(error)
        squared = error ** 2

        ratio = np.maximum(
            pred / truth,
            truth / pred,
        )

        log_error = np.log(pred) - np.log(truth)

        silog_variance = max(
            float(
                np.mean(log_error ** 2)
                - np.mean(log_error) ** 2
            ),
            0.0,
        )

        return {
            "valid_pixels": int(pred.size),
            "coverage": float(
                pred.size / np.count_nonzero(reference_valid)
            ),
            "mae_m": float(np.mean(absolute)),
            "rmse_m": float(np.sqrt(np.mean(squared))),
            "bias_m": float(np.mean(error)),
            "median_error_m": float(np.median(absolute)),
            "p95_error_m": float(np.percentile(absolute, 95)),
            "absolute_relative": float(
                np.mean(absolute / truth)
            ),
            "squared_relative": float(
                np.mean(squared / truth)
            ),
            "rmse_log": float(
                np.sqrt(np.mean(log_error ** 2))
            ),
            "silog": float(
                100 * np.sqrt(silog_variance)
            ),
            "delta_1": float(np.mean(ratio < 1.25)),
            "delta_2": float(np.mean(ratio < 1.25 ** 2)),
            "delta_3": float(np.mean(ratio < 1.25 ** 3)),
        }

    @staticmethod
    def evaluate_disparity(prediction, truth):
        prediction = np.asarray(
            prediction,
            dtype=np.float64,
        )

        truth = np.asarray(
            truth,
            dtype=np.float64,
        )

        if prediction.shape != truth.shape:
            raise ValueError("Disparity map shape mismatch")

        reference_valid = (
            np.isfinite(truth)
            & (truth > 0)
        )

        valid = (
            reference_valid
            & np.isfinite(prediction)
            & (prediction > 0)
        )

        if not np.any(valid):
            raise ValueError("No valid disparity pixels")

        error = np.abs(
            prediction[valid] - truth[valid]
        )

        relative_error = error / truth[valid]

        return {
            "valid_pixels": int(error.size),
            "coverage": float(
                error.size / np.count_nonzero(reference_valid)
            ),
            "epe_px": float(np.mean(error)),
            "rmse_px": float(
                np.sqrt(np.mean(error ** 2))
            ),
            "bad_1px": float(np.mean(error > 1.0)),
            "bad_2px": float(np.mean(error > 2.0)),
            "bad_3px": float(np.mean(error > 3.0)),
            "d1_error": float(
                np.mean(
                    (error > 3.0)
                    & (relative_error > 0.05)
                )
            ),
        }

    @staticmethod
    def depth_range_analysis(
        prediction,
        truth,
        boundaries=(0.1, 0.5, 1, 2, 5, 10, 20, 50),
    ):
        prediction = np.asarray(prediction)
        truth = np.asarray(truth)

        if prediction.shape != truth.shape:
            raise ValueError("Input dimensions differ")

        if any(
            first >= second
            for first, second in zip(
                boundaries,
                boundaries[1:],
            )
        ):
            raise ValueError("Ranges must be increasing")

        output = []

        for near, far in zip(
            boundaries,
            boundaries[1:],
        ):
            mask = (
                np.isfinite(truth)
                & (truth >= near)
                & (truth < far)
            )

            if not np.any(mask):
                continue

            selected_prediction = prediction[mask]
            selected_truth = truth[mask]

            valid = (
                np.isfinite(selected_prediction)
                & (selected_prediction > 0)
            )

            if not np.any(valid):
                output.append({
                    "near_m": near,
                    "far_m": far,
                    "coverage": 0.0,
                    "valid_pixels": 0,
                })
                continue

            metrics = DepthMetrics.evaluate(
                selected_prediction,
                selected_truth,
                min_depth=near,
                max_depth=far,
            )

            metrics["near_m"] = near
            metrics["far_m"] = far

            output.append(metrics)

        return output


class ExperimentRecorder:
    def __init__(self):
        self.records = []

    def add(self, sample_name, metrics):
        self.records.append({
            "sample": sample_name,
            **metrics,
        })

    def summary(self):
        if not self.records:
            return {}

        keys = set()

        for record in self.records:
            keys.update(record.keys())

        keys.discard("sample")

        summary = {}

        for key in sorted(keys):
            values = [
                float(record[key])
                for record in self.records
                if key in record
                and isinstance(
                    record[key],
                    (float, int, np.number),
                )
                and np.isfinite(record[key])
            ]

            if values:
                summary[key] = {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values)),
                    "minimum": float(np.min(values)),
                    "maximum": float(np.max(values)),
                    "count": len(values),
                }

        return summary

    def save_json(self, filename):
        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            json.dump(
                {
                    "records": self.records,
                    "per_sample_summary": self.summary(),
                },
                file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False,
            )

    def save_csv(self, filename):
        if not self.records:
            raise ValueError("No experimental records")

        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)

        fields = {"sample"}

        for record in self.records:
            fields.update(record.keys())

        fields = ["sample"] + sorted(fields - {"sample"})

        with path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=fields,
            )

            writer.writeheader()
            writer.writerows(self.records)


class MeasurementStatistics:
    def __init__(self):
        self.measurements = []

    def add(self, measured_m, reference_m):
        if not np.isfinite(measured_m):
            raise ValueError("Invalid measured distance")

        if not np.isfinite(reference_m) or reference_m <= 0:
            raise ValueError("Invalid reference distance")

        self.measurements.append(
            (float(measured_m), float(reference_m))
        )

    def calculate(self):
        if not self.measurements:
            raise ValueError("No measurements available")

        data = np.asarray(
            self.measurements,
            dtype=np.float64,
        )

        measured = data[:, 0]
        reference = data[:, 1]

        errors = measured - reference

        return {
            "sample_count": len(measured),
            "bias_m": float(np.mean(errors)),
            "mae_m": float(np.mean(np.abs(errors))),
            "rmse_m": float(
                np.sqrt(np.mean(errors ** 2))
            ),
            "relative_error_percent": float(
                np.mean(
                    np.abs(errors) / reference
                ) * 100
            ),
            "error_std_m": float(np.std(errors)),
            "maximum_absolute_error_m": float(
                np.max(np.abs(errors))
            ),
        }
