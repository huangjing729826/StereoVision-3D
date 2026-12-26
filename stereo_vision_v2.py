"""
StereoVision-3D
Modular binocular stereo reconstruction system.

Example commands:

python stereo_vision.py demo

python stereo_vision.py capture

python stereo_vision.py calibrate

python stereo_vision.py live

python stereo_vision.py image --left left.png --right right.png

python stereo_vision.py batch --dataset dataset

python stereo_vision.py evaluate --prediction depth.npy --truth gt.npy

This implementation is provided without runtime verification.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from config import SystemConfig
from camera import StereoCamera, StereoStream
from calibration import StereoCalibrator, CalibrationResult
from pipeline import StereoPipeline
from evaluation import DepthMetrics
from synthetic_data import SyntheticStereoGenerator
from visualization import InteractiveMeasurement


def timestamp():
    return datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )


def print_json(data):
    print(
        json.dumps(
            data,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )
    )


def load_config(filename):
    if filename is None:
        return SystemConfig()

    return SystemConfig.load(filename)


def run_capture(config, args):
    output = Path(
        args.dataset or config.dataset_dir
    )

    captured = 0

    with StereoCamera(config.camera) as camera:
        print_json(camera.get_camera_info())

        try:
            while True:
                frame = camera.read()

                display = np.hstack(
                    (frame.left, frame.right)
                )

                scale = min(
                    1.0,
                    1600.0 / display.shape[1],
                )

                display = cv2.resize(
                    display,
                    None,
                    fx=scale,
                    fy=scale,
                    interpolation=cv2.INTER_AREA,
                )

                cv2.putText(
                    display,
                    f"Pairs: {captured} | S: Save | Q: Quit",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )

                cv2.imshow(
                    "Stereo Dataset Capture",
                    display,
                )

                key = cv2.waitKey(1) & 0xFF

                if key in (ord("q"), 27):
                    break

                if key == ord("s"):
                    paths = camera.save_pair(
                        frame,
                        output,
                    )

                    captured += 1
                    print(f"Saved {paths}")

                    if (
                        captured
                        >= config.calibration.target_samples
                    ):
                        print("Target sample count reached")
                        break

        finally:
            cv2.destroyAllWindows()


def run_calibration(config, args):
    if args.square_size is not None:
        config.calibration.square_size_m = args.square_size

    if args.columns is not None:
        config.calibration.board_columns = args.columns

    if args.rows is not None:
        config.calibration.board_rows = args.rows

    config.calibration.validate()

    calibrator = StereoCalibrator(
        config.calibration
    )

    count = calibrator.load_dataset(
        args.dataset or config.dataset_dir
    )

    print(f"Accepted stereo pairs: {count}")

    result = calibrator.calibrate()

    result.save(
        args.output or config.calibration_file
    )

    print_json(result.summary())


def run_image(config, args):
    pipeline = StereoPipeline.from_config(config)

    result = pipeline.process_files(
        args.left,
        args.right,
        rectified=args.rectified,
    )

    directory = (
        Path(args.output)
        if args.output
        else Path(config.output_dir) / timestamp()
    )

    metadata = pipeline.save_results(
        result,
        directory,
        save_cloud=not args.no_cloud,
    )

    print_json(metadata)

    if args.show:
        try:
            cv2.imshow(
                "StereoVision-3D",
                pipeline.render(result),
            )

            cv2.waitKey(0)

        finally:
            cv2.destroyAllWindows()

    if args.view_cloud:
        points, colors = pipeline.create_cloud(result)

        pipeline.cloud_processor.visualize(
            points,
            colors,
        )


def run_live(config, args):
    pipeline = StereoPipeline.from_config(config)

    width, height = pipeline.calibration.image_size

    config.camera.width = width
    config.camera.height = height

    interaction = InteractiveMeasurement(
        image_size=(width, height),
        display_size=(
            config.visualization.window_width,
            config.visualization.window_height,
        ),
    )

    window = "StereoVision-3D"

    cv2.namedWindow(
        window,
        cv2.WINDOW_AUTOSIZE,
    )

    cv2.setMouseCallback(
        window,
        interaction.mouse_callback,
    )

    last_frame_id = -1
    paused = False
    result = None

    output = Path(
        args.output or config.output_dir
    )

    camera = StereoCamera(config.camera)

    try:
        with StereoStream(camera) as stream:
            while True:
                if not paused or result is None:
                    frame = stream.get_frame(
                        after_id=last_frame_id,
                    )

                    last_frame_id = frame.frame_id

                    result = pipeline.process(
                        frame.left,
                        frame.right,
                    )

                selected = interaction.get_current_point()

                display = pipeline.render(
                    result,
                    selected,
                )

                if len(interaction.points) == 2:
                    measurement = (
                        pipeline.estimator.measure_distance(
                            result.depth,
                            interaction.points[0],
                            interaction.points[1],
                        )
                    )

                    if measurement is not None:
                        distance = measurement["distance_m"]

                        pipeline.visualizer.draw_text(
                            display,
                            f"3D distance: {distance:.4f} m",
                            (20, display.shape[0] - 55),
                            color=(0, 255, 255),
                        )

                pipeline.visualizer.draw_text(
                    display,
                    "S: Save | P: Pause | C: Cloud | Q: Quit",
                    (20, display.shape[0] - 20),
                    scale=0.55,
                )

                cv2.imshow(window, display)

                key = cv2.waitKey(10) & 0xFF

                if key in (ord("q"), 27):
                    break

                if key == ord("p"):
                    paused = not paused

                elif key == ord("s"):
                    directory = output / timestamp()

                    metadata = pipeline.save_results(
                        result,
                        directory,
                    )

                    print_json(metadata)

                elif key == ord("c"):
                    points, colors = pipeline.create_cloud(
                        result
                    )

                    try:
                        pipeline.cloud_processor.visualize(
                            points,
                            colors,
                        )
                    except (ImportError, ValueError) as error:
                        print(error)

                elif key == ord("m"):
                    measurement = (
                        pipeline.estimator.measure_region(
                            result.depth,
                            *selected,
                        )
                    )

                    if measurement is not None:
                        print_json(measurement)

                elif key == ord("r"):
                    interaction.points.clear()
                    interaction.selected_point = None

    finally:
        cv2.destroyAllWindows()


def run_demo(config, args):
    directory = (
        Path(args.output)
        if args.output
        else Path(config.output_dir)
        / f"synthetic_{timestamp()}"
    )

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    generator = SyntheticStereoGenerator(
        seed=args.seed,
    )

    sample = generator.save(
        directory / "input"
    )

    calibration = generator.create_calibration()

    pipeline = StereoPipeline(
        config,
        calibration,
    )

    result = pipeline.process(
        sample["left"],
        sample["right"],
        rectified=True,
    )

    metadata = pipeline.save_results(
        result,
        directory / "reconstruction",
    )

    depth_metrics = DepthMetrics.evaluate(
        result.depth.depth_m,
        sample["depth_m"],
    )

    disparity_metrics = DepthMetrics.evaluate_disparity(
        result.disparity.disparity,
        sample["disparity_px"],
    )

    report = {
        "dataset": "synthetic",
        "random_seed": args.seed,
        "reconstruction": metadata,
        "depth_metrics": depth_metrics,
        "disparity_metrics": disparity_metrics,
    }

    with (directory / "evaluation.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    print_json(report)

    if args.show:
        try:
            cv2.imshow(
                "Synthetic Stereo Reconstruction",
                pipeline.render(result),
            )

            cv2.waitKey(0)

        finally:
            cv2.destroyAllWindows()


def run_batch(config, args):
    pipeline = StereoPipeline.from_config(config)

    records = pipeline.batch_process(
        args.dataset or config.dataset_dir,
        args.output or config.output_dir,
    )

    successful = sum(
        record["status"] == "success"
        for record in records
    )

    print_json({
        "total": len(records),
        "successful": successful,
        "failed_or_missing": len(records) - successful,
    })


def run_evaluation(args):
    prediction = np.load(
        args.prediction,
        allow_pickle=False,
    )

    truth = np.load(
        args.truth,
        allow_pickle=False,
    )

    if args.metric_type == "depth":
        report = {
            "overall": DepthMetrics.evaluate(
                prediction,
                truth,
            ),
            "distance_ranges": (
                DepthMetrics.depth_range_analysis(
                    prediction,
                    truth,
                )
            ),
        }

    else:
        report = DepthMetrics.evaluate_disparity(
            prediction,
            truth,
        )

    print_json(report)

    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            json.dump(
                report,
                file,
                indent=4,
                allow_nan=False,
            )


def build_parser():
    parser = argparse.ArgumentParser(
        prog="StereoVision-3D",
        description=(
            "Binocular stereo vision and "
            "metric 3D reconstruction"
        ),
    )

    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to JSON configuration",
    )

    parser.add_argument(
        "--calibration",
        type=str,
        default=None,
        help="Path to calibration NPZ file",
    )

    commands = parser.add_subparsers(
        dest="command",
        required=True,
    )

    init = commands.add_parser(
        "init",
        help="Generate default configuration",
    )

    init.add_argument(
        "--output",
        default="config.json",
    )

    capture = commands.add_parser(
        "capture",
        help="Capture calibration image pairs",
    )

    capture.add_argument("--dataset")

    calibrate = commands.add_parser(
        "calibrate",
        help="Estimate stereo camera parameters",
    )

    calibrate.add_argument("--dataset")
    calibrate.add_argument("--output")
    calibrate.add_argument("--columns", type=int)
    calibrate.add_argument("--rows", type=int)

    calibrate.add_argument(
        "--square-size",
        type=float,
        help="Chessboard square side length in meters",
    )

    image = commands.add_parser(
        "image",
        help="Reconstruct a stereo image pair",
    )

    image.add_argument("--left", required=True)
    image.add_argument("--right", required=True)
    image.add_argument("--output")
    image.add_argument("--show", action="store_true")

    image.add_argument(
        "--rectified",
        action="store_true",
    )

    image.add_argument(
        "--no-cloud",
        action="store_true",
    )

    image.add_argument(
        "--view-cloud",
        action="store_true",
    )

    live = commands.add_parser(
        "live",
        help="Real-time stereo reconstruction",
    )

    live.add_argument("--output")

    demo = commands.add_parser(
        "demo",
        help="Run synthetic stereo reconstruction",
    )

    demo.add_argument("--output")
    demo.add_argument("--show", action="store_true")
    demo.add_argument("--seed", type=int, default=42)

    batch = commands.add_parser(
        "batch",
        help="Process multiple stereo pairs",
    )

    batch.add_argument("--dataset")
    batch.add_argument("--output")

    evaluate = commands.add_parser(
        "evaluate",
        help="Evaluate predictions against ground truth",
    )

    evaluate.add_argument(
        "--prediction",
        required=True,
    )

    evaluate.add_argument(
        "--truth",
        required=True,
    )

    evaluate.add_argument(
        "--metric-type",
        choices=["depth", "disparity"],
        default="depth",
    )

    evaluate.add_argument("--output")

    commands.add_parser(
        "info",
        help="Display calibration information",
    )

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    config = load_config(args.config)

    if args.calibration:
        config.calibration_file = args.calibration

    config.validate()

    if args.command == "init":
        config.save(args.output)

    elif args.command == "capture":
        run_capture(config, args)

    elif args.command == "calibrate":
        run_calibration(config, args)

    elif args.command == "image":
        run_image(config, args)

    elif args.command == "live":
        run_live(config, args)

    elif args.command == "demo":
        run_demo(config, args)

    elif args.command == "batch":
        run_batch(config, args)

    elif args.command == "evaluate":
        run_evaluation(args)

    elif args.command == "info":
        calibration = CalibrationResult.load(
            config.calibration_file
        )

        print_json(calibration.summary())

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())

    except KeyboardInterrupt:
        print("\nExecution interrupted.")
        sys.exit(130)

    except (
        FileNotFoundError,
        ValueError,
        RuntimeError,
        IOError,
        ImportError,
        cv2.error,
    ) as error:
        print(
            f"StereoVision-3D error: {error}",
            file=sys.stderr,
        )

        sys.exit(1)
