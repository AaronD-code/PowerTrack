import cv2
import argparse


def resize_frame(frame):
    # Resize the display without stretching
    height, width = frame.shape[:2]
    scale = min(960 / width, 720 / height)

    return cv2.resize(
        frame,
        (round(width * scale), round(height * scale))
    )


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

    print("Tracking started")

    delay = max(1, round(1000 / fps)) if fps > 0 else 33

    while True:
        success, frame = capture.read()

        if not success:
            break

        # Update the position of the tracked object
        tracked, bbox = tracker.update(frame)

        if tracked:
            x, y, w, h = map(int, bbox)

            # Draw a box around the tracked object
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                4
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

        else:
            cv2.putText(
                frame,
                "Tracking lost",
                (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5,
                (0, 0, 255),
                3
            )

        cv2.imshow("PowerTrack", resize_frame(frame))

        # Press Q to close the video
        if cv2.waitKey(delay) & 0xFF == ord("q"):
            break

    capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()