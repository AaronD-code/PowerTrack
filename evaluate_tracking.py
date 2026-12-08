
import cv2
import csv
import argparse
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("csv_file")
    parser.add_argument("--samples", type=int, default=50)
    args = parser.parse_args()

    # Load the tracked coordinates
    tracked_positions = {}

    with open(args.csv_file, newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            tracked_positions[int(row["frame"])] = (
                int(row["x_pixels"]),
                int(row["y_pixels"])
            )

    if not tracked_positions:
        print("No tracking coordinates found")
        return

    # Open the original video
    capture = cv2.VideoCapture(args.video)

    if not capture.isOpened():
        print("Could not open video")
        return

    capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)

    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    # Check the requested sample size
    if args.samples < 2 or args.samples > total_frames - 1:
        print("Invalid sample size")
        capture.release()
        return

    # Select evenly spaced frames after initialisation
    sample_frames = [
        1 + round(i * (total_frames - 2) / (args.samples - 1))
        for i in range(args.samples)
    ]

    results = []
    errors = []

    cv2.namedWindow(
        "PowerTrack Evaluation",
        cv2.WINDOW_AUTOSIZE
    )

    print(f"Total video frames: {total_frames}")
    print(f"Frames selected for evaluation: {args.samples}")
    print("Click the centre of the pink marker")
    print("Press Enter to confirm each position")
    print("Press Q to cancel the evaluation")

    for index, frame_number in enumerate(sample_frames):
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        success, frame = capture.read()

        if not success:
            print(f"Could not read frame {frame_number}")
            continue

        # Resize the frame without stretching
        height, width = frame.shape[:2]
        scale = min(960 / width, 720 / height)

        display = cv2.resize(
            frame,
            (round(width * scale), round(height * scale))
        )

        selected = []

        # Record the manually selected position
        def select_point(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                selected.clear()
                selected.append((x, y))

        cv2.setMouseCallback(
            "PowerTrack Evaluation",
            select_point
        )

        while True:
            preview = display.copy()

            # Display the evaluation progress
            cv2.putText(
                preview,
                f"Frame {frame_number} - {index + 1}/{len(sample_frames)}",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            # Display the selected point
            if selected:
                cv2.circle(
                    preview,
                    selected[0],
                    4,
                    (255, 0, 0),
                    -1
                )

            cv2.imshow("PowerTrack Evaluation", preview)

            key = cv2.waitKey(20) & 0xFF

            if key == ord("q"):
                capture.release()
                cv2.destroyAllWindows()
                print("Evaluation cancelled")
                return

            if key in (13, 32) and selected:
                break

        # Convert to original frame coordinates
        manual_x = round(
            selected[0][0] * width / display.shape[1]
        )

        manual_y = round(
            selected[0][1] * height / display.shape[0]
        )

        # Check if tracking coordinates exist
        if frame_number not in tracked_positions:
            print(f"No tracked position for frame {frame_number}")

            results.append([
                frame_number,
                manual_x,
                manual_y,
                "",
                "",
                ""
            ])

            continue

        tracked_x, tracked_y = tracked_positions[frame_number]

        # Calculate the positional error
        error = math.hypot(
            tracked_x - manual_x,
            tracked_y - manual_y
        )

        errors.append(error)

        # Store the evaluation result
        results.append([
            frame_number,
            manual_x,
            manual_y,
            tracked_x,
            tracked_y,
            round(error, 2)
        ])

        print(
            f"Frame {frame_number}: "
            f"Error = {error:.2f} pixels"
        )

    capture.release()
    cv2.destroyAllWindows()

    # Save the evaluation results
    output_file = Path(args.csv_file).with_name(
        f"tracking_evaluation_{args.samples}_frames.csv"
    )

    with output_file.open("w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "frame",
            "manual_x",
            "manual_y",
            "tracked_x",
            "tracked_y",
            "error_pixels"
        ])

        writer.writerows(results)

    # Display the evaluation statistics
    print("\nEvaluation results")
    print(f"Total video frames: {total_frames}")
    print(f"Frames sampled: {len(sample_frames)}")
    print(f"Frames manually labelled: {len(results)}")
    print(f"Frames compared: {len(errors)}")

    coverage = len(errors) / total_frames * 100
    print(f"Video coverage: {coverage:.2f}%")

    if errors:
        mean_error = sum(errors) / len(errors)
        maximum_error = max(errors)
        minimum_error = min(errors)

        rmse = math.sqrt(
            sum(error ** 2 for error in errors) / len(errors)
        )

        print(f"Mean error: {mean_error:.2f} pixels")
        print(f"Minimum error: {minimum_error:.2f} pixels")
        print(f"Maximum error: {maximum_error:.2f} pixels")
        print(f"RMSE: {rmse:.2f} pixels")

    print(f"Results saved to: {output_file}")


if __name__ == "__main__":
    main()
