# AirCanvas – Virtual Painter (Air Drawing) ✋🎨

A real-time webcam application that lets you **draw on the screen using your index finger**, built with **OpenCV** and **MediaPipe Hands**.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green?logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Hands-orange)

## Features

- **Air Drawing** — draw freely by raising your index finger
- **Selection Mode** — raise index + middle finger to pick colors without drawing
- **10 Colors** — Blue, Green, Red, Yellow, Orange, Purple, Pink, Cyan, White, Eraser
- **Adjustable Brush Size** — change width with `+` / `-` keys (2px – 40px)
- **Smooth Drawing** — coordinate smoothing and anti-aliased lines for clean strokes
- **Modern UI** — dark toolbar with circular color swatches, brush width slider, and mode badge
- **Optimized Performance** — downscaled hand detection, cached toolbar, lightweight model

## Demo

| Gesture | Action |
|---|---|
| ☝️ Index finger up | Draw on canvas |
| ✌️ Index + middle finger | Select color / mode (no drawing) |
| `+` / `=` key | Increase brush width |
| `-` key | Decrease brush width |
| `c` key | Clear canvas |
| `q` key | Quit |

## Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/AirCanvas.git
cd AirCanvas

# Install dependencies
pip install -r requirements.txt
```

> **Note:** MediaPipe requires Python 3.8–3.12. Python 3.13+ is not yet supported.

## Usage

```bash
python aircanvas_virtual_painter.py
```

A webcam window will open. Use hand gestures to draw!

## Requirements

- Python 3.8 – 3.12
- Webcam
- Libraries: `opencv-python`, `mediapipe`, `numpy`

## How It Works

1. Captures webcam video and detects a single hand using MediaPipe Hands
2. Tracks the index finger tip (landmark 8) for drawing position
3. Detects finger states to switch between drawing and selection modes
4. Maintains a separate NumPy canvas layer merged with the webcam feed
5. Toolbar with color swatches and brush controls rendered as an overlay

## License

MIT
