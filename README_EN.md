# LiteBOS

**LiteBOS** is a lightweight Background-Oriented Schlieren (BOS) visualization project built with Python, OpenCV, and a camera or HDMI capture device.

The current V20.1 implementation captures a reference background frame, computes the absolute difference between the live frame and the reference, and applies grayscale conversion, Gaussian smoothing, CLAHE, gain adjustment, and optional color mapping. It is intended for qualitative visualization and educational demonstrations.

## Features

- Live camera capture (default request: 1280 × 720)
- Reference background capture
- Frame-difference visualization and image enhancement
- GRAY, JET, TURBO, and HOT display modes
- ROI selection and enlarged region display
- Original-frame picture-in-picture
- Separate keyboard-controlled parameter panel
- MP4 recording

## Requirements

- Windows 10/11 recommended
- Python 3.11+
- NumPy
- OpenCV-Python
- A camera or HDMI capture device supported by OpenCV

## Install and run

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python LiteBOS.py
```

Press `SPACE` to capture the reference background after the camera view and experiment setup are stable. See [README.md](README.md) for the full Chinese documentation and keyboard shortcuts.

## Important limitations

This version is a qualitative image-difference visualization tool. Its enhanced intensity and pseudocolor output are not calibrated measurements of temperature, concentration, velocity, or refractive index. A difference image alone does not prove that a chemical reaction has occurred.

## License

This project is licensed under the [MIT License](LICENSE). You may use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the software, provided that the copyright notice and permission notice are included in all copies or substantial portions of the software. The software is provided "AS IS", without warranty of any kind.
