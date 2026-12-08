
# PowerTrack

## About the project

PowerTrack is my fourth-year computing project at TU Dublin. The aim of the project is to investigate how effectively computer vision can track barbell movement in powerlifting videos.

The current prototype allows the user to select a tracking target in a recorded lifting video, track its movement and display the bar path.

## Current features

- Load recorded lifting videos
- Manually select an object to track
- Track movement using OpenCV and CSRT
- Display the bar path and coordinates
- Export coordinates to a CSV file
- Export an analysed video
- Generate a graph of the bar path
- Evaluate tracking accuracy using manually selected points

## Technologies used

- Python 3.12
- OpenCV
- NumPy
- Matplotlib
- Git and GitHub

## Installation

Install the required Python libraries:

```bash
pip install opencv-contrib-python numpy matplotlib
```

## Running the prototype

### Barbell tracking

```bash
python bar_path.py 1000032736.mp4
```

Select the area to track and press Enter to begin tracking.

Press Q to stop the video.

The analysed video and CSV file will be saved in the outputs folder.

### Bar path graph

```bash
python plot_bar_path.py outputs/1000032736_csrt.csv
```

This displays the recorded bar path and saves the graph as a PNG file.

### Tracking evaluation

```bash
python evaluate_tracking.py 1000032736.mp4 outputs/1000032736_csrt.csv --samples 50
```

Click the centre of the marker on each selected frame and press Enter to confirm the position.

The program compares the manual positions against the tracked positions and calculates the positional error.

Press Q to cancel the evaluation.

### Original colour detection experiment

```bash
python track_barbell.py 1000032736.mp4
```

This was the initial experiment developed during Semester 1. It uses HSV colour detection to locate a pink marker and records its position approximately once per second.

## Project files

| File | Description |
|---|---|
| bar_path.py | Main tracking prototype |
| evaluate_tracking.py | Tracking accuracy evaluation |
| plot_bar_path.py | Bar path graph generation |
| track_barbell.py | Original colour detection experiment |

## Initial evaluation results

The prototype was evaluated using 50 manually labelled frames from a 779-frame squat recording.

- Mean error: 11.21 pixels
- Minimum error: 1.00 pixel
- Maximum error: 26.42 pixels
- RMSE: 12.79 pixels

These results relate to one earlier recorded test using a pink marker.

## Current limitations

- The tracking target must be selected manually.
- Tracking can drift away from the intended object.
- Camera angle and lighting may affect tracking accuracy.
- Measurements are currently in pixels rather than physical distances.
- The standalone graph may connect positions across missing frames.
- Further evaluation across squat, bench press and deadlift videos is required.

## Future development

- Improve tracking reliability.
- Investigate automatic barbell detection.
- Test different camera angles and lighting conditions.
- Evaluate the system across all three powerlifting movements.
- Develop a user interface for video analysis.

## Author

Aaron Dignam

TU Dublin - Fourth Year Computing

Supervisor: Kyle Goslin
