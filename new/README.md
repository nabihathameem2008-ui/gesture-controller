# AI Hand Gesture Recognition System

Real-time hand gesture control system using computer vision and MediaPipe.

## Features

- **8 Hand Gestures** with different actions
- **Real-time Detection** using MediaPipe
- **Voice Feedback** with pyttsx3
- **Volume Control** on Windows
- **Visual Interface** with OpenCV
- **System Integration** (opens apps, websites)

## Supported Gestures

| Gesture | Action |
|---------|--------|
| ð Thumbs Up | Increase Volume |
| ð Thumbs Down | Decrease Volume |
| â Index Up | Open YouTube |
| â Index Down | Open Instagram |
| â Fist | Open WhatsApp Web |
| ð Hang Loose | Open Camera App |
| ð Call End | Exit Application |
| â High Five | Open Calculator |

## Installation

1. Install Python dependencies:
```bash
pip install -r requirements.txt
```

2. Run the application:
```bash
python gesture_control.py
```

## Requirements

- Python 3.7+
- Webcam
- Windows (for volume control)
- Internet connection (for web links)

## Controls

- Show hand gestures to camera to trigger actions
- Press 'Q' to quit the application
- 2.5 second cooldown between actions

## Configuration

Edit the `CONFIG` dictionary in `gesture_control.py` to adjust:
- Camera settings
- Detection confidence
- Cooldown time
- Voice feedback
