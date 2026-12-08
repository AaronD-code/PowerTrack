
import cv2
import argparse
import csv
from pathlib import Path


def resize_frame(frame):
    # Resize video to fit the window
    height, width = frame.shape[:2]
    scale = min(960 / width, 720 / height)

    return cv2.resize(
        frame,
        (round(width * scale), round(height * scale))
    )


def export_coordinates(video, coordinates, fps):
    # create output folder if needed
    output_folder = Path("outputs")
    output_folder.mkdir(exist_ok=True)

    video_name = Path(video).stem
    output_file = output_folder / f"{video_name}_csrt.csv"

    # write coords to csv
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

    # Load video
    capture = cv2.VideoCapture(args.video)

    if not capture.isOpened():
        print("Could not open video")
        return

    # fix video orientation
    capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    fps = capture.get(cv2.CAP_PROP_FPS)

    print("Video loaded successfully")
    print(f"Frame rate: {fps:.2f}")

    cv2.namedWindow("PowerTrack", cv2.WINDOW_AUTOSIZE)

    success, first_frame = capture.read()

    if not success:
        print("Could not read the first frame")
        capture.release()
        cv2.destroyAllWindows()
        return

    selection_frame = resize_frame(first_frame)

    # User selects the object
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

    # convert selection back to original frame size
    height, width = first_frame.shape[:2]
    scale_x = width / selection_frame.shape[1]
    scale_y = height / selection_frame.shape[0]

    bbox = (
        round(x * scale_x),
        round(y * scale_y),
        round(w * scale_x),
        round(h * scale_y)
    )

    print(f"Selected object: {bbox}")

    # setup CSRT tracker
    tracker = cv2.TrackerCSRT_create()
    tracker.init(first_frame, bbox)

    x, y, w, h = bbox
    centre = (x + w // 2, y + h // 2)

    # Store starting position
    coordinates = [(0, centre[0], centre[1])]
    bar_path = [centre]

    frame_number = 0
    tracked_frames = 1
    lost_frames = 0

    print("Tracking started")

    output_folder = Path("outputs")
    output_folder.mkdir(exist_ok=True)

    video_name = Path(args.video).stem
    output_video = output_folder / f"{video_name}_analysed.mp4"

    # setup video export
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

        # get new position of the object
        tracked, bbox = tracker.update(frame)

        if tracked:
            x, y, w, h = map(int, bbox)

            # get centre of the box
            centre_x = x + w // 2
            centre_y = y + h // 2
            centre = (centre_x, centre_y)

            coordinates.append((frame_number, centre_x, centre_y))
            bar_path.append(centre)
            tracked_frames += 1

            # Green tracking box
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                4
            )

            # yellow centre point
            cv2.circle(frame, centre, 10, (0, 255, 255), -1)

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

            # leave a gap if tracking is lost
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

        # connect previous points to draw the bar path
        for i in range(1, len(bar_path)):
            previous = bar_path[i - 1]
            current = bar_path[i]

            if previous is not None and current is not None:
                cv2.line(frame, previous, current, (0, 0, 255), 5)

        writer.write(frame)
        cv2.imshow("PowerTrack", resize_frame(frame))

        # press Q to exit
        if cv2.waitKey(delay) & 0xFF == ord("q"):
            break

    # Close everything after processing
    capture.release()
    writer.release()
    cv2.destroyAllWindows()

    print(f"Analysed video saved to: {output_video}")

    # print results
    print("\nTracking results")
    print(f"Frames analysed: {frame_number + 1}")
    print(f"Successfully tracked: {tracked_frames}")
    print(f"Tracking failures: {lost_frames}")
    print(f"Coordinates recorded: {len(coordinates)}")

    export_coordinates(args.video, coordinates, fps)


if __name__ == "__main__":
    main()
