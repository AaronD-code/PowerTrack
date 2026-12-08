import cv2
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video", help="Path to the lifting video")
    args = parser.parse_args()

    # Open the selected video
    capture = cv2.VideoCapture(args.video)

    if not capture.isOpened():
        print("Could not open video")
        return

    # Apply the correct video orientation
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

    # Resize the frame for object selection
    height, width = first_frame.shape[:2]
    scale = min(960 / width, 720 / height)

    selection_frame = cv2.resize(
        first_frame,
        (round(width * scale), round(height * scale))
    )

    # Select the object to track
    roi = cv2.selectROI(
        "PowerTrack",
        selection_frame,
        showCrosshair=True,
        fromCenter=False
    )

    x, y, w, h = roi

    if w == 0 or h == 0:
        print("No object selected")
        capture.release()
        cv2.destroyAllWindows()
        return

    # Convert to original frame coordinates
    bbox = (
        round(x * width / selection_frame.shape[1]),
        round(y * height / selection_frame.shape[0]),
        round(w * width / selection_frame.shape[1]),
        round(h * height / selection_frame.shape[0])
    )

    print(f"Selected object: {bbox}")

    delay = max(1, round(1000 / fps)) if fps > 0 else 33

    while True:
        success, frame = capture.read()

        if not success:
            break

        # Resize the display without stretching
        height, width = frame.shape[:2]
        scale = min(960 / width, 720 / height)

        display_frame = cv2.resize(
            frame,
            (round(width * scale), round(height * scale))
        )

        cv2.imshow("PowerTrack", display_frame)

        # Press Q to close the video
        if cv2.waitKey(delay) & 0xFF == ord("q"):
            break

    capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()