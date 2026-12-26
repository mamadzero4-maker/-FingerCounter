
# FingerCounter

A real-time hand detection and finger counting application built with Python, OpenCV, and MediaPipe.

## Overview

FingerCounter uses a webcam to detect human hands, track 21 hand landmarks, and estimate the number of raised fingers in real time.

## Features

- Real-time hand detection using a webcam
- Hand landmark detection and visualization
- Finger counting
- Support for detecting up to two hands
- Live display of detected hands and raised fingers

## Technologies Used

- Python 3.14
- OpenCV
- MediaPipe

## Project Structure

```text
FingerCounter/
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
└── hand_landmarker.task
```

## Requirements

- Python 3.14
- A working webcam
- The MediaPipe hand landmark model

## Installation

1. Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
cd FingerCounter
```

2. Create a virtual environment:

```bash
python -m venv .venv
```

3. Activate the virtual environment:

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

4. Install dependencies:

```bash
pip install -r requirements.txt
```

5. Make sure `hand_landmarker.task` is available in the project directory.

## Usage

Run the application:

```bash
python main.py
```

Show your hand in front of the webcam.

Press `Q` to close the application.

## Notes

- Finger counting is based on hand landmark positions.
- Counting accuracy may vary depending on hand orientation and camera position.
- A webcam is required.

## License

License information will be added before the public release.
