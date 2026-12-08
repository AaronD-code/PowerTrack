
import cv2
import argparse
import csv
from pathlib import Path


def resize_frame(frame):
    # Resize the display without stretching
    height, width = frame.shape[:2]
    scale = min(960 / width, 720 / height)

    return cv2.resize(
        frame,
        (round(width * scale), round(height * scale))
    )


def export_coordinates(video, coordinates, fps):
    # Create the output folder
    output_folder = Path("outputs")
    output_folder.mkdir(exist_ok=True)

    video_name = Path(video).stem
    output_file = output_folder / f"{video_name}_csrt.csv"

    # Save the coordinates
    with output_file.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["frame", "time_seconds", "x_pixels", "y_pixels"])

        for frame, x, y in coordinates:
            time = round(frame / fps, 4) if fps > 0 else ""
            writer.writerow([frame, time, x, y])

    print(f"Coordinates saved to: {output_file}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video", help="Path to the lifting video")
    args = parser.parse_args()

    # Open the selected video
    capture = cv2.VideoCapture(args.video)

    if not capture.isOpened():
        print("Could not open video")
        return

    capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)

    fps = capture.get(cv2.CAP_PROP_FPS)

    print("Video loaded successfully")
    print(f"Frame rate: {fps:.2f}")

    cv2.namedWindow("PowerTrack", cv2.WINDOW_AUTOSIZE)

    # Read the first frame
    success, first_frame = capture.read()

    if not success:
        print("Could not read the first frame")
        capture.release()
        cv2.destroyAllWindows()
        return

    selection_frame = resize_frame(first_frame)

    # Select the object to track
    x, y, w, h = cv2.selectROI(
        "PowerTrack",
        selection_frame,
        showCrosshair=True,
        fromCenter=False
    )

    if w == 0 or h == 0:
        print("No object selected")
        capture.release()
        cv2.destroyAllWindows()
        return

    # Convert to original frame coordinates
    height, width = first_frame.shape[:2]

    bbox = (
        round(x * width / selection_frame.shape[1]),
        round(y * height / selection_frame.shape[0]),
        round(w * width / selection_frame.shape[1]),
        round(h * height / selection_frame.shape[0])
    )

    print(f"Selected object: {bbox}")

    # Initialise the CSRT tracker
    tracker = cv2.TrackerCSRT_create()
    tracker.init(first_frame, bbox)

    # Store tracking coordinates
    coordinates = []
    bar_path = []

    x, y, w, h = bbox
    centre = (x + w // 2, y + h // 2)

    coordinates.append((0, centre[0], centre[1]))
    bar_path.append(centre)

    frame_number = 0
    tracked_frames = 1
    lost_frames = 0

    print("Tracking started")

    # Create the output folder
    output_folder = Path("outputs")
    output_folder.mkdir(exist_ok=True)

    video_name = Path(args.video).stem
    output_video = output_folder / f"{video_name}_analysed.mp4"

    # Set up the video writer
    height, width = first_frame.shape[:2]

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(output_video),
        fourcc,
        fps if fps > 0 else 30,
        (width, height)
    )

    if not writer.isOpened():
        print("Could not create output video")
        capture.release()
        cv2.destroyAllWindows()
        return

    writer.write(first_frame)

    delay = max(1, round(1000 / fps)) if fps > 0 else 33

    while True:
        success, frame = capture.read()

        if not success:
            break

        frame_number += 1

        # Update the tracked object
        tracked, bbox = tracker.update(frame)

        if tracked:
            x, y, w, h = map(int, bbox)

            # Calculate the centre of the object
            centre_x = x + w // 2
            centre_y = y + h // 2
            centre = (centre_x, centre_y)

            # Record the current position
            coordinates.append(
                (frame_number, centre_x, centre_y)
            )

            bar_path.append(centre)
            tracked_frames += 1

            # Draw the tracking box
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                4
            )

            # Draw the centre point
            cv2.circle(
                frame,
                centre,
                10,
                (0, 255, 255),
                -1
            )

            cv2.putText(
                frame,
                "Tracking",
                (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5,
                (0, 255, 0),
                3
            )

            cv2.putText(
                frame,
                f"X: {centre_x} Y: {centre_y}",
                (20, 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (0, 255, 255),
                3
            )

        else:
            lost_frames += 1

            # Break the path when tracking is lost
            bar_path.append(None)

            cv2.putText(
                frame,
                "Tracking lost",
                (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5,
                (0, 0, 255),
                3
            )

        # Draw the bar path
        for i in range(1, len(bar_path)):
            previous = bar_path[i - 1]
            current = bar_path[i]

            if previous is not None and current is not None:
                cv2.line(
                    frame,
                    previous,
                    current,
                    (0, 0, 255),
                    5
                )

        # Save the analysed frame
        writer.write(frame)

        cv2.imshow("PowerTrack", resize_frame(frame))

        # Press Q to close the video
        if cv2.waitKey(delay) & 0xFF == ord("q"):
            break

    # Close the video resources
    capture.release()
    writer.release()
    cv2.destroyAllWindows()

    print(f"Analysed video saved to: {output_video}")

    # Display the tracking results
    print("\nTracking results")
    print(f"Frames analysed: {frame_number + 1}")
    print(f"Successfully tracked: {tracked_frames}")
    print(f"Tracking failures: {lost_frames}")
    print(f"Coordinates recorded: {len(coordinates)}")

    export_coordinates(args.video, coordinates, fps)


if __name__ == "__main__":
    main()
