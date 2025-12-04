#!/usr/bin/env python3
import argparse
import math
import time
from collections import deque

import cv2
import numpy as np

FACE_CASCADE = None


def init_camera(index: int, width: int, height: int):
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
        cap = cv2.VideoCapture(index, backend)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, 30)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None:
                return cap
        cap.release()
    return None


def probe_cameras(preferred_index: int, width: int, height: int, max_index: int = 5):
    tried = set()
    order = []
    if preferred_index is not None:
        order.append(preferred_index)
        tried.add(preferred_index)
    for i in range(0, max_index + 1):
        if i not in tried:
            order.append(i)
    for idx in order:
        cap = init_camera(idx, width, height)
        if cap is not None:
            return cap, idx
    return None, None


def init_face_cascade():
    global FACE_CASCADE
    if FACE_CASCADE is None:
        try:
            FACE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        except Exception:
            FACE_CASCADE = None


def detect_faces(frame_bgr: np.ndarray):
    init_face_cascade()
    if FACE_CASCADE is None:
        return []
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, flags=cv2.CASCADE_SCALE_IMAGE, minSize=(60, 60))
    return faces


def segment_skin(frame_bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)

    lower_hsv = np.array([0, 40, 80], dtype=np.uint8)
    upper_hsv = np.array([50, 170, 255], dtype=np.uint8)
    mask_hsv = cv2.inRange(hsv, lower_hsv, upper_hsv)

    lower_ycrcb = np.array([0, 135, 85], dtype=np.uint8)
    upper_ycrcb = np.array([255, 180, 135], dtype=np.uint8)
    mask_ycrcb = cv2.inRange(ycrcb, lower_ycrcb, upper_ycrcb)

    mask = cv2.bitwise_and(mask_hsv, mask_ycrcb)
    return mask


def morph_filter(mask: np.ndarray, kernel_size: int = 5, iterations_open: int = 1, iterations_close: int = 1) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    mask = cv2.medianBlur(mask, 5)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=iterations_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=iterations_close)
    return mask


def find_hand_contour(mask_clean: np.ndarray, min_area_ratio: float, frame_area: int):
    contours, _ = cv2.findContours(mask_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < min_area_ratio * frame_area:
        return None
    return largest


def compute_centroid(contour):
    m = cv2.moments(contour)
    if m["m00"] == 0:
        return None
    cx = int(m["m10"] / m["m00"])
    cy = int(m["m01"] / m["m00"])
    return (cx, cy)


def point_rect_distance(px: int, py: int, rx1: int, ry1: int, rx2: int, ry2: int) -> float:
    dx = max(rx1 - px, 0, px - rx2)
    dy = max(ry1 - py, 0, py - ry2)
    if dx == 0 and dy == 0:
        return float(min(px - rx1, rx2 - px, py - ry1, ry2 - py))
    return math.hypot(dx, dy)


def classify_distance(distance: float, danger_thr: float, warning_thr: float):
    if distance <= danger_thr:
        return "DANGER"
    if distance <= warning_thr:
        return "WARNING"
    return "SAFE"


def should_flash(t: float, freq: float = 2.0) -> bool:
    return int(t * freq) % 2 == 0


def draw_overlays(frame: np.ndarray,
                  hand_contour,
                  rect: tuple,
                  state: str,
                  centroid,
                  fps: float,
                  flash_on: bool,
                  show_hull: bool = False):
    h, w = frame.shape[:2]
    rx1, ry1, rx2, ry2 = rect

    if hand_contour is not None:
        cv2.drawContours(frame, [hand_contour], -1, (0, 255, 0), 2)
        if show_hull:
            hull = cv2.convexHull(hand_contour)
            cv2.polylines(frame, [hull], True, (0, 200, 0), 1)
        if centroid:
            cv2.circle(frame, centroid, 4, (0, 255, 0), -1)

    cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (255, 0, 0), 2)

    color_map = {
        "SAFE": (0, 255, 0),
        "WARNING": (0, 255, 255),
        "DANGER": (0, 0, 255)
    }
    state_color = color_map.get(state, (255, 255, 255))
    cv2.putText(frame, f"STATE: {state}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, state_color, 2, cv2.LINE_AA)

    if state == "DANGER" and flash_on:
        cv2.putText(frame, "DANGER DANGER", (int(w * 0.25), int(h * 0.5)), cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 0, 255), 3, cv2.LINE_AA)

    cv2.putText(frame, f"FPS: {fps:.1f}", (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return frame


def centered_rectangle(w: int, h: int, width_ratio: float = 0.15, height_ratio: float = 0.25):
    rw = int(width_ratio * w)
    rh = int(height_ratio * h)
    cx = w // 2
    cy = h // 2
    rx1 = cx - rw // 2
    ry1 = cy - rh // 2
    rx2 = cx + rw // 2
    ry2 = cy + rh // 2
    return (rx1, ry1, rx2, ry2)


def run(args):
    width = args.width
    height = args.height
    danger_thr = args.danger
    warning_thr = args.warning
    min_area_ratio = args.min_area_ratio

    cap = None
    cam_idx = None
    if not args.demo:
        cap, cam_idx = probe_cameras(args.cam, width, height, args.max_cam_index)
        if cap is None:
            raise RuntimeError("Failed to open camera. Close other apps using the camera, check Windows privacy settings, try --cam N, or use --demo.")

    fps_ma = 0.0
    alpha = 0.15
    times = deque(maxlen=120)
    frame_count = 0

    rect = centered_rectangle(width, height, args.rect_width_ratio, args.rect_height_ratio)
    rx1, ry1, rx2, ry2 = rect
    frame_area = width * height

    danger_enter_time = None
    dist_smooth = None

    frame_idx = 0
    title = "Hand Tracking" if cam_idx is None else f"Hand Tracking (cam {cam_idx})"
    if not args.no_display:
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    while True:
        t0 = time.perf_counter()
        if args.demo:
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            center_x = int((math.sin(frame_idx * 0.05) * 0.4 + 0.5) * width)
            center_y = int((math.cos(frame_idx * 0.04) * 0.3 + 0.5) * height)
            axes = (int(0.12 * width), int(0.20 * height))
            hsv_color = np.uint8([[[15, 120, 200]]])
            bgr_color = cv2.cvtColor(hsv_color, cv2.COLOR_HSV2BGR)[0, 0].tolist()
            cv2.ellipse(frame, (center_x, center_y), axes, 0, 0, 360, bgr_color, -1)
            ok = True
        else:
            ok, frame = cap.read()
        if not ok or frame is None:
            break

        if frame.shape[1] != width or frame.shape[0] != height:
            frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)

        mask = segment_skin(frame)
        if args.exclude_top_ratio > 0.0:
            cut = int(args.exclude_top_ratio * height)
            if cut > 0:
                mask[:cut, :] = 0
        if not args.no_face_suppress:
            faces = detect_faces(frame)
            for (fx, fy, fw, fh) in faces:
                cv2.rectangle(mask, (fx, fy), (fx + fw, fy + fh), 0, -1)
        mask_clean = morph_filter(mask)
        contour = find_hand_contour(mask_clean, min_area_ratio, frame_area)
        centroid = compute_centroid(contour) if contour is not None else None

        if centroid is not None:
            dist = point_rect_distance(centroid[0], centroid[1], rx1, ry1, rx2, ry2)
        else:
            dist = float('inf')

        if np.isfinite(dist):
            if dist_smooth is None or not np.isfinite(dist_smooth):
                dist_smooth = dist
            else:
                dist_smooth = args.dist_smooth * dist + (1.0 - args.dist_smooth) * dist_smooth
        used_distance = dist_smooth if (dist_smooth is not None and np.isfinite(dist_smooth)) else dist
        state = classify_distance(used_distance, danger_thr, warning_thr)

        if state == "DANGER":
            if danger_enter_time is None:
                danger_enter_time = time.time()
        else:
            danger_enter_time = None

        t1 = time.perf_counter()
        dt = t1 - t0
        inst_fps = 1.0 / dt if dt > 0 else 0.0
        fps_ma = alpha * inst_fps + (1 - alpha) * fps_ma
        times.append(dt)
        frame_count += 1
        frame_idx += 1

        flash_on = False
        if state == "DANGER":
            flash_on = should_flash(time.time(), freq=2.0)

        if not args.no_display:
            draw_overlays(frame, contour, rect, state, centroid, fps_ma, flash_on, show_hull=not args.no_hull)
            if args.display_scale != 1.0 or (args.display_width and args.display_height):
                dw = args.display_width if args.display_width else int(width * args.display_scale)
                dh = args.display_height if args.display_height else int(height * args.display_scale)
                display_frame = cv2.resize(frame, (dw, dh), interpolation=cv2.INTER_NEAREST)
                cv2.imshow(title, display_frame)
                cv2.resizeWindow(title, dw, dh)
            else:
                cv2.imshow(title, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
        else:
            if frame_count % 30 == 0:
                ds = dist_smooth if (dist_smooth is not None and np.isfinite(dist_smooth)) else float('nan')
                print(f"[no-display] frame={frame_count} fps={fps_ma:.1f} state={state} dist={dist:.1f} dist_smooth={ds:.1f}")

        if args.frames is not None and frame_count >= args.frames:
            break

    if cap is not None:
        cap.release()
    if not args.no_display:
        cv2.destroyAllWindows()

    if len(times) > 0:
        avg_fps = 1.0 / (sum(times) / len(times))
        print(f"Average FPS: {avg_fps:.1f}")


def parse_args():
    p = argparse.ArgumentParser(description="CPU-only real-time hand tracking with local CV techniques")
    p.add_argument("--cam", type=int, default=0, help="Camera index (default 0)")
    p.add_argument("--width", type=int, default=640, help="Capture width")
    p.add_argument("--height", type=int, default=480, help="Capture height")
    p.add_argument("--danger", type=float, default=100.0, help="Danger threshold in pixels (≤ this => DANGER)")
    p.add_argument("--warning", type=float, default=200.0, help="Warning threshold in pixels (≤ this => WARNING)")
    p.add_argument("--min-area-ratio", type=float, default=0.01, help="Minimum hand area ratio vs frame to accept contour")
    p.add_argument("--no-hull", action="store_true", help="Disable convex hull visualization")
    p.add_argument("--no-display", action="store_true", help="Run without GUI display for headless testing")
    p.add_argument("--frames", type=int, default=None, help="Process N frames then exit (useful for tests)")
    p.add_argument("--demo", action="store_true", help="Run synthetic demo without camera (use with --no-display for CI)")
    p.add_argument("--max-cam-index", type=int, default=5, help="Probe camera indices up to this value if preferred index fails")
    p.add_argument("--rect-width-ratio", type=float, default=0.15, help="Virtual rectangle width ratio of frame (0-1)")
    p.add_argument("--rect-height-ratio", type=float, default=0.25, help="Virtual rectangle height ratio of frame (0-1)")
    p.add_argument("--display-scale", type=float, default=1.0, help="Scale factor for display window (visual only)")
    p.add_argument("--display-width", type=int, default=None, help="Explicit display window width (visual only)")
    p.add_argument("--display-height", type=int, default=None, help="Explicit display window height (visual only)")
    p.add_argument("--dist-smooth", type=float, default=0.30, help="EMA smoothing factor for distance (0-1)")
    p.add_argument("--exclude-top-ratio", type=float, default=0.20, help="Exclude top portion of frame from detection (0-1)")
    p.add_argument("--no-face-suppress", action="store_true", help="Disable face suppression using Haar cascade")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args)