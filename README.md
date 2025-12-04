CPU-Only Real-Time Hand Tracking Prototype
Summary

This project tracks a hand in real time using only the CPU. It detects skin, finds the hand’s contour, calculates how close it is to a virtual boundary, and shows the current state on screen (SAFE, WARNING, or DANGER).

How the System Works
Camera → Frame Processing → Visualization → Main Loop

Frame Processing Steps
1. Capture frame
2. Convert to HSV & YCrCb
3. Create skin masks
4. Clean masks with morphology
5. Find contours and pick the biggest one
6. Get the centroid of the hand
7. Measure distance to a rectangle in the center
8. Classify the state (SAFE / WARNING / DANGER)
9. Draw overlays and show FPS
10. Display frame

State Thresholds

SAFE: hand is more than 200px away

WARNING: 100–200px

DANGER: closer than 100px (flashes on screen)

These values work well for 640×480 video but can be changed if needed.

Python Script

The full working script is in hand_tracking.py.
It includes:

Camera setup

Skin detection

Contour and centroid calculation

Distance and state detection

Optional convex hull drawing

Warning flash effect

FPS counter

Command-line options for tuning and testing

How to Run It
1. Set Up the Environment

Install the basics:

pip install opencv-python numpy

2. Run the program

Default settings:

python hand_tracking.py --cam 0 --width 640 --height 480


Run without a display (useful for testing):

python hand_tracking.py --no-display --frames 300


Make the viewing window bigger:

python hand_tracking.py --display-scale 1.5


Explicit display size:

python hand_tracking.py --display-width 1280 --display-height 960

What You’ll See

Hand contour in green

A blue rectangle in the middle

State text (green/yellow/red)

Flashing DANGER warning

FPS in the corner
Press q to quit.

Modules Used
OpenCV

Camera capture

Color conversions

Thresholding and morphology

Contour and hull detection

Drawing overlays

NumPy

Mask and array operations

Distance calculations
