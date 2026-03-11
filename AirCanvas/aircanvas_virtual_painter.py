"""
AirCanvas – Virtual Painter (Air Drawing)
Draw on screen in real-time using your index finger via webcam.

Controls:
  - Index finger up only   → Draw
  - Index + middle finger  → Select color / brush width (no drawing)
  - Press '+' / '='        → Increase brush width
  - Press '-'              → Decrease brush width
  - Press 'c'              → Clear canvas
  - Press 'q'              → Quit
"""

import cv2
import numpy as np
import mediapipe as mp
from collections import deque

# ── Webcam Setup ──────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)

# ── MediaPipe Hands Setup ────────────────────────────────────────────────────
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6,
    model_complexity=0,  # lighter model = faster
)

# ── Color Palette ─────────────────────────────────────────────────────────────
BAR_H = 80
SWATCH_SIZE = 40
SWATCH_PAD = 8
SWATCH_Y = 20
COLORS = [
    ("Blue",    (255, 80, 40)),
    ("Green",   (60, 200, 60)),
    ("Red",     (50, 50, 255)),
    ("Yellow",  (0, 230, 255)),
    ("Orange",  (0, 165, 255)),
    ("Purple",  (180, 50, 180)),
    ("Pink",    (170, 80, 255)),
    ("Cyan",    (255, 220, 50)),
    ("White",   (240, 240, 240)),
    ("Eraser",  (0, 0, 0)),
]
ERASER_THICKNESS = 40
MIN_BRUSH = 2
MAX_BRUSH = 40
SMOOTHING = 4

# ── State ─────────────────────────────────────────────────────────────────────
draw_color = COLORS[0][1]
brush_thickness = 6
prev_x, prev_y = 0, 0
canvas = None
smooth_pts = deque(maxlen=SMOOTHING)

# Pre-compute swatch centres (avoids recalculating every frame)
SWATCH_CENTRES = []
for _i in range(len(COLORS)):
    _cx = 20 + _i * (SWATCH_SIZE + SWATCH_PAD) + SWATCH_SIZE // 2
    _cy = SWATCH_Y + SWATCH_SIZE // 2
    SWATCH_CENTRES.append((_cx, _cy))

# Toolbar overlay — drawn once, cached, redrawn only when state changes
_toolbar_cache = None
_toolbar_state = None  # (active_color, brush_thickness, frame_w)


# ── Helpers ───────────────────────────────────────────────────────────────────
def fingers_up(lm):
    """Return booleans for [thumb, index, middle, ring, pinky]."""
    up = [lm[4].x < lm[3].x]  # thumb
    for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)):
        up.append(lm[tip].y < lm[pip].y)
    return up


def build_toolbar(w_f, active_color, thickness):
    """Render toolbar onto a transparent-style BGRA layer (cached)."""
    bar = np.zeros((BAR_H, w_f, 3), dtype=np.uint8)
    bar[:] = (30, 30, 30)

    # Bottom edge
    bar[BAR_H - 1, :] = (70, 70, 70)

    # Color swatches
    for i, (label, color) in enumerate(COLORS):
        cx, cy = SWATCH_CENTRES[i]
        swatch_color = color if color != (0, 0, 0) else (80, 80, 80)
        cv2.circle(bar, (cx, cy), SWATCH_SIZE // 2, swatch_color, -1, cv2.LINE_AA)

        if color == active_color:
            cv2.circle(bar, (cx, cy), SWATCH_SIZE // 2 + 4, (255, 255, 255), 2, cv2.LINE_AA)

        if label == "Eraser":
            cv2.line(bar, (cx - 7, cy - 7), (cx + 7, cy + 7), (200, 200, 200), 2, cv2.LINE_AA)
            cv2.line(bar, (cx + 7, cy - 7), (cx - 7, cy + 7), (200, 200, 200), 2, cv2.LINE_AA)

        txt_sz = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.3, 1)[0]
        cv2.putText(bar, label, (cx - txt_sz[0] // 2, cy + SWATCH_SIZE // 2 + 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, (170, 170, 170), 1, cv2.LINE_AA)

    # Brush panel (right side)
    px1 = w_f - 150
    py1 = 8
    cv2.rectangle(bar, (px1, py1), (w_f - 10, BAR_H - 8), (55, 55, 55), -1)
    cv2.rectangle(bar, (px1, py1), (w_f - 10, BAR_H - 8), (90, 90, 90), 1, cv2.LINE_AA)

    cv2.putText(bar, "BRUSH", (px1 + 8, py1 + 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (140, 140, 140), 1, cv2.LINE_AA)
    cv2.putText(bar, f"{thickness}px", (px1 + 65, py1 + 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)

    # Width bar
    bx1, bx2, by = px1 + 8, w_f - 18, py1 + 30
    cv2.line(bar, (bx1, by), (bx2, by), (80, 80, 80), 3, cv2.LINE_AA)
    frac = (thickness - MIN_BRUSH) / (MAX_BRUSH - MIN_BRUSH)
    fill_x = int(bx1 + frac * (bx2 - bx1))
    bc = active_color if active_color != (0, 0, 0) else (180, 180, 180)
    cv2.line(bar, (bx1, by), (fill_x, by), bc, 3, cv2.LINE_AA)
    cv2.circle(bar, (fill_x, by), 5, (255, 255, 255), -1, cv2.LINE_AA)

    # Preview dot
    pc = active_color if active_color != (0, 0, 0) else (180, 180, 180)
    cv2.circle(bar, (px1 + 70, py1 + 50), max(2, min(thickness // 2, 14)), pc, -1, cv2.LINE_AA)

    cv2.putText(bar, "- / +", (px1 + 50, BAR_H - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.28, (100, 100, 100), 1, cv2.LINE_AA)

    return bar


def smooth_point(x, y, buf):
    """Running average for smoother coordinates."""
    buf.append((x, y))
    n = len(buf)
    return int(sum(p[0] for p in buf) / n), int(sum(p[1] for p in buf) / n)


# ── Main Loop ─────────────────────────────────────────────────────────────────
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    if canvas is None:
        canvas = np.zeros((h, w, 3), dtype=np.uint8)

    # Downscale for MediaPipe → much faster hand detection
    small = cv2.resize(frame, (640, 360))
    rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_small)

    cursor_x, cursor_y = -1, -1
    is_select = False
    is_eraser = draw_color == (0, 0, 0)
    mode = ""

    if results.multi_hand_landmarks:
        lm = results.multi_hand_landmarks[0].landmark
        up = fingers_up(lm)

        # Landmarks are normalised 0-1, so scale to full frame size
        ix = int(lm[8].x * w)
        iy = int(lm[8].y * h)

        # ── Selection Mode ────────────────────────────────────────────
        if up[1] and up[2]:
            prev_x, prev_y = 0, 0
            smooth_pts.clear()
            is_select = True
            mode = "SELECT"
            cursor_x, cursor_y = ix, iy

            if iy < BAR_H:
                for i, (_, color) in enumerate(COLORS):
                    scx, scy = SWATCH_CENTRES[i]
                    if (ix - scx) ** 2 + (iy - scy) ** 2 < (SWATCH_SIZE // 2 + 6) ** 2:
                        draw_color = color
                        is_eraser = color == (0, 0, 0)
                        break

        # ── Drawing Mode ──────────────────────────────────────────────
        elif up[1] and not up[2]:
            mode = "DRAW"
            thickness = ERASER_THICKNESS if is_eraser else brush_thickness

            sx, sy = smooth_point(ix, iy, smooth_pts)
            cursor_x, cursor_y = sx, sy

            if prev_x == 0 and prev_y == 0:
                prev_x, prev_y = sx, sy

            cv2.line(canvas, (prev_x, prev_y), (sx, sy), draw_color, thickness, cv2.LINE_AA)
            cv2.circle(canvas, (sx, sy), thickness // 2, draw_color, -1, cv2.LINE_AA)
            prev_x, prev_y = sx, sy

        else:
            prev_x, prev_y = 0, 0
            smooth_pts.clear()

    # ── Merge canvas with frame (no full-frame copy) ──────────────────────
    gray_canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, inv_mask = cv2.threshold(gray_canvas, 10, 255, cv2.THRESH_BINARY_INV)
    inv_mask_3ch = cv2.cvtColor(inv_mask, cv2.COLOR_GRAY2BGR)
    frame = cv2.bitwise_and(frame, inv_mask_3ch)
    cv2.add(frame, canvas, dst=frame)

    # ── Toolbar (cached — only redrawn when state changes) ────────────────
    state_key = (draw_color, brush_thickness, w)
    if _toolbar_cache is None or _toolbar_state != state_key:
        _toolbar_cache = build_toolbar(w, draw_color, brush_thickness)
        _toolbar_state = state_key

    # Blend toolbar onto top of frame (ROI only, not full frame copy)
    roi = frame[0:BAR_H, 0:w]
    cv2.addWeighted(_toolbar_cache, 0.85, roi, 0.15, 0, dst=roi)

    # ── Cursor ────────────────────────────────────────────────────────────
    if cursor_x >= 0:
        if is_select:
            cv2.circle(frame, (cursor_x, cursor_y), 16, (255, 255, 255), 2, cv2.LINE_AA)
        elif is_eraser:
            cv2.circle(frame, (cursor_x, cursor_y), ERASER_THICKNESS // 2, (180, 180, 180), 1, cv2.LINE_AA)
        else:
            r = max(2, brush_thickness // 2)
            cv2.circle(frame, (cursor_x, cursor_y), r, draw_color, -1, cv2.LINE_AA)
            cv2.circle(frame, (cursor_x, cursor_y), r + 3, (255, 255, 255), 1, cv2.LINE_AA)

    # ── Mode badge (tiny, no frame copy) ──────────────────────────────────
    if mode:
        badge_color = (60, 180, 60) if mode == "DRAW" else (200, 160, 40)
        tw = cv2.getTextSize(mode, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0][0]
        bx = w - tw - 35
        by = BAR_H + 12
        cv2.rectangle(frame, (bx - 6, by - 12), (bx + tw + 6, by + 4), badge_color, -1)
        cv2.putText(frame, mode, (bx, by),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.imshow("AirCanvas", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord("c"):
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
    if key in (ord("+"), ord("=")):
        brush_thickness = min(brush_thickness + 2, MAX_BRUSH)
    if key == ord("-"):
        brush_thickness = max(brush_thickness - 2, MIN_BRUSH)

# ── Cleanup ───────────────────────────────────────────────────────────────────
cap.release()
cv2.destroyAllWindows()
