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

    # Apply the orientation stored in the video
    capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)

    fps = capture.get(cv2.CAP_PROP_FPS)

    print("Video loaded successfully")
    print(f"Frame rate: {fps:.2f}")

    cv2.namedWindow("PowerTrack", cv2.WINDOW_AUTOSIZE)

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