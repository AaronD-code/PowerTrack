
import argparse
import csv
from pathlib import Path
import cv2
import numpy as np


# original colour based tracking experiment
def find_marker(frame):

    # convert frame to HSV for colour detection
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    lower_pink = np.array([145, 35, 130])
    upper_pink = np.array([175, 190, 255])

    # isolate pink areas in the frame
    mask = cv2.inRange(hsv, lower_pink, upper_pink)

    # remove noise and fill small gaps
    kernel = np.ones((5, 5), np.uint8)

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    # ignore smaller objects
    contours = [c for c in contours if cv2.contourArea(c) >= 450]

    if not contours:
        return None

    # use largest detected area
    contour = max(contours, key=cv2.contourArea)
    moments = cv2.moments(contour)

    if moments['m00'] == 0:
        return None

    # get centre of the marker
    x = round(moments['m10'] / moments['m00'])
    y = round(moments['m01'] / moments['m00'])

    return x, y


def track(video_file):
    capture = cv2.VideoCapture(str(video_file))

    if not capture.isOpened():
        raise RuntimeError(f'Could not open {video_file}')

    fps = capture.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        raise RuntimeError('Could not read video frame rate')

    output = video_file.with_name(video_file.stem + '_coordinates.csv')

    rows = []
    second = 0

    while True:

        # check the video once per second
        capture.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
        success, frame = capture.read()

        if not success:
            break

        point = find_marker(frame)

        if point is not None:
            x, y = point
            print(f'Second {second}: X = {x}, Y = {y}')
        else:
            x, y = '', ''
            print(f'Second {second}: pink marker not detected')

        rows.append([second, x, y])
        second += 1

    capture.release()

    # save recorded coords to csv
    with output.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['second', 'x_pixels', 'y_pixels'])
        writer.writerows(rows)

    print(f'Saved: {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('video', type=Path)
    args = parser.parse_args()
    track(args.video)
