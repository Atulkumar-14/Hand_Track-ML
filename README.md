# CPU-Only Real-Time Hand Tracking Prototype

## Solution Overview

### System Architecture
```
+------------------------------+
|   Camera (cv2.VideoCapture)  |
+--------------+---------------+
               |
               v
+--------------+---------------+
|  Frame Processing Pipeline   |
|  - Color Conversions (HSV,   |
|    YCrCb)                    |
|  - Skin Segmentation         |
|  - Morphological Filtering   |
|  - Contour & Hull Analysis   |
|  - Centroid & Distance Calc  |
|  - State Classification      |
+--------------+---------------+
               |
               v
+--------------+---------------+
| Visualization & UI Overlay   |
| - Hand contour (green)       |
| - Virtual boundary (blue)    |
| - State text (color-coded)   |
| - 2Hz danger flashing        |
| - FPS display                |
+--------------+---------------+
               |
               v
+--------------+---------------+
|       Application Loop       |
|  (Keyboard control, exit)    |
+------------------------------+
```

### Processing Flowchart
```
[Capture Frame] -> [Convert to HSV & YCrCb]
      -> [Skin Masks (thresholds)]
      -> [Combine masks] -> [Morphology: open/close]
      -> [Find contours] -> [Pick largest]
      -> [Centroid via moments]
      -> [Distance to centered rectangle]
      -> [Classify: SAFE/WARNING/DANGER]
      -> [Render overlays + FPS + flash]
      -> [Display] -> [Next frame]
```

### Threshold Rationale
- SAFE (`d > 200px`): hand is comfortably far from the virtual object.
- WARNING (`100 < d ≤ 200px`): approaching boundary; caution prompted.
- DANGER (`d ≤ 100px`): immediate attention; flashing text emphasizes risk.
- Values chosen for typical 640×480 captures. They are configurable for calibration or scaled to frame diagonal if desired.

## Complete Python Implementation
- See `hand_tracking.py` for the full, well-commented script implementing:
  - Camera initialization and graceful teardown
  - HSV/YCrCb skin segmentation
  - Morphological filtering (opening/closing)
  - Contour detection, centroid calculation, optional convex hull display
  - Distance computation to a centered virtual rectangle
  - Three-tier state classification (SAFE/WARNING/DANGER) with 2Hz flashing in DANGER
  - Visualization routines and FPS monitoring
  - CLI switches for resolution, thresholds, hull display, and headless mode

## Execution Instructions

### Environment Setup
1. Create and activate a virtual environment.
2. Install dependencies:
   - `pip install opencv-python>=4.5 numpy>=1.20`

### Launch Command
- Run with default camera and resolution:
  - `python hand_tracking.py --cam 0 --width 640 --height 480`
- Headless test (no windows), process a fixed number of frames:
  - `python hand_tracking.py --no-display --frames 300`
- Make the display window bigger while keeping processing at 640×480:
  - `python hand_tracking.py --width 640 --height 480 --display-scale 1.5`
  - Or set explicit window size: `python hand_tracking.py --display-width 1280 --display-height 960`

### Expected Runtime Behavior
- A window titled `Hand Tracking` displays:
  - Green hand contour (if detected), optional hull outline
  - Blue centered rectangle (30% width, 40% height of frame)
  - Color-coded state text (SAFE green, WARNING yellow, DANGER red)
  - "DANGER DANGER" flashing red at ~2Hz when within danger threshold
  - FPS readout at bottom-left
- Press `q` to exit.
 - You can resize the window manually (WINDOW_NORMAL). Use `--display-scale` or explicit `--display-width/--display-height` for larger viewing without affecting processing FPS.

## Modules and Purpose
- `opencv-python` (OpenCV):
  - Camera capture and backend probing
  - Color space conversion (BGR↔HSV, BGR↔YCrCb)
  - Thresholding (`inRange`), bitwise ops, morphology (opening/closing)
  - Contour detection (`findContours`), convex hull (`convexHull`), moments for centroid
  - Drawing overlays (contours, rectangles, text)
  - Optional face suppression using Haar cascades (local, CPU-only)
- `numpy`:
  - Array handling and simple numeric operations for masks and distance smoothing

## Full Setup for Another System (Windows/Linux/macOS)

### Prerequisites
- Python 3.8+ (tested with 3.11)
- Webcam accessible by the OS

### Create Virtual Environment (Windows PowerShell)
- `python -m venv .venv`
- `.\.venv\Scripts\Activate.ps1`

### Install Dependencies (version-safe)
- `pip install opencv-python==4.7.0.72 "numpy<2"`

Why these versions?
- Some OpenCV wheels are compiled against NumPy 1.x. If your Python environment uses NumPy 2.x, you may see errors like `ImportError: numpy.core.multiarray failed to import`. Pinning `numpy<2` avoids this mismatch.

### Run the App
- Standard:
  - `python hand_tracking.py --width 640 --height 480`
- Force camera index or probe more indices:
  - `python hand_tracking.py --cam 0`
  - `python hand_tracking.py --max-cam-index 10`
- Bigger viewing window without changing processing resolution:
  - `python hand_tracking.py --display-scale 1.5`
  - Or set explicit size: `python hand_tracking.py --display-width 1280 --display-height 960`
- Demo (no camera), useful for CI/testing:
  - `python hand_tracking.py --demo --no-display --frames 300`

### Feature Toggles and Calibration
- Virtual rectangle size:
  - `--rect-width-ratio 0.15 --rect-height-ratio 0.25` (defaults)
- State thresholds (pixels):
  - `--danger 100 --warning 200`
- Distance smoothing (for stable WARNING transitions):
  - `--dist-smooth 0.30`
- Face suppression and simple face avoidance:
  - Suppress faces (default ON): mask out detected face regions
  - Disable if needed: `--no-face-suppress`
  - Exclude top portion of frame (to avoid face area): `--exclude-top-ratio 0.25`
- Visualization:
  - Disable convex hull: `--no-hull`
  - Headless testing: `--no-display`

### Troubleshooting
- Camera won’t open:
  - Close other apps using the camera (Teams/Zoom/Chrome)
  - Windows: `Settings → Privacy & security → Camera` and allow access
  - Try different indices: `--cam 0`, `--cam 1`, or increase probing: `--max-cam-index 10`
- NumPy/OpenCV import errors:
  - Pin: `pip install "numpy<2"`
  - Reinstall OpenCV: `pip install --force-reinstall opencv-python==4.7.0.72`
- False DANGER from face region:
  - Use `--exclude-top-ratio 0.25`
  - Keep face suppression enabled (default); disable via `--no-face-suppress` only if necessary
- Low FPS:
  - Reduce resolution: `--width 320 --height 240`
  - Disable hull: `--no-hull`
  - Use headless testing for pipeline checks: `--no-display`


## Technical Explanations

### Skin Color Segmentation Methodology
- Convert BGR→HSV and BGR→YCrCb.
- HSV thresholds (typical, tuned for general lighting): `H ∈ [0,50]`, `S ∈ [40,170]`, `V ∈ [80,255]`.
- YCrCb thresholds: `Cr ∈ [135,180]`, `Cb ∈ [85,135]`.
- Intersection of masks reduces false positives under varied lighting conditions.

### Morphological Operation Parameters
- Elliptical kernel size `(5,5)`.
- Median blur (5) → opening (1 iteration) → closing (1 iteration).
- Tunable iterations allow balancing mask quality vs CPU load.

### Contour Analysis Approach
- External contours via `cv2.findContours(..., RETR_EXTERNAL, CHAIN_APPROX_SIMPLE)`.
- Select the largest contour and enforce a minimum area ratio (default ≥1% of frame) to reject noise.
- Centroid computed from image moments; optional convex hull drawn for enhanced tracking visualization.

### Distance Calculation Formula
- For point `P(px,py)` and rectangle `[rx1,ry1,rx2,ry2]`:
  - `dx = max(rx1 - px, 0, px - rx2)`
  - `dy = max(ry1 - py, 0, py - ry2)`
  - If inside rectangle (`dx==0 and dy==0`): shortest distance is the minimum to the four sides.
  - Else: Euclidean distance `sqrt(dx^2 + dy^2)` to the boundary.

### FPS Optimization Techniques
- Default capture at 640×480; allow downscaling for slower CPUs.
- Vectorized operations; avoid Python loops in per-pixel work.
- Reuse kernels; use `CHAIN_APPROX_SIMPLE` to reduce contour points.
- Optional hull drawing can be disabled (`--no-hull`) if FPS dips.

### Threshold Calibration Process

### Virtual Boundary Size
- Default rectangle size is smaller for improved usability: width ratio `0.20`, height ratio `0.30` of the frame.
- Customize via CLI:
  - `--rect-width-ratio 0.20`
  - `--rect-height-ratio 0.30`
- Start with spec values (100/200 px).
- Optionally expose CLI to scale thresholds by frame diagonal for resolution independence.
- Adjust empirically using the on-screen state and distance readouts (headless mode prints diagnostic summaries every 30 frames).