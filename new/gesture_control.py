"""
AI-BASED HAND GESTURE RECOGNITION SYSTEM
Real-time Multi-Gesture App Control
Tech: OpenCV + MediaPipe + pyttsx3 (TTS)
"""

import cv2
import mediapipe as mp
import webbrowser
import time
import numpy as np
import threading
import platform
import subprocess
import sys
import os
from collections import deque

# OPTIONAL: Text-to-Speech (voice feedback)
try:
    import pyttsx3
    TTS_ENGINE = pyttsx3.init()
    TTS_ENGINE.setProperty("rate", 175)
    TTS_AVAILABLE = True
except Exception:
    TTS_AVAILABLE = False
    print("[INFO] pyttsx3 not found - voice feedback disabled.")

# OPTIONAL: Volume control
OS_NAME = platform.system()   # 'Windows' | 'Darwin' | 'Linux'

try:
    if OS_NAME == "Windows":
        from ctypes import cast, POINTER
        from comtypes import CLSCTX_ALL
        from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
        devices = AudioUtilities.GetSpeakers()
        interface = devices.Activate(IAudioEndpointVolume.iid, CLSCTX_ALL, None)
        VOLUME_CTL = cast(interface, POINTER(IAudioEndpointVolume))
        VOLUME_SUPPORT = True
    else:
        VOLUME_SUPPORT = False
except Exception:
    VOLUME_SUPPORT = False
    print("[INFO] Volume control not available on this system.")

# CONFIGURATION
CONFIG = {
    "camera_index":        0,  # Change to 1 for laptop camera if mobile opens at 0
    "frame_width":         1280,
    "frame_height":        720,
    "detection_confidence": 0.75,
    "tracking_confidence":  0.6,
    "cooldown_seconds":    4.0,  # Increased to prevent multiple triggers
    "gesture_hold_frames": 12,   # More frames for stability
    "voice_feedback":      True,
    "volume_step":         0.08,
}

# Customizable Gesture -> Action mapping
GESTURE_ACTIONS = {
    "THUMBS_UP":    {"label": "Increase Volume",    "emoji": "1"},
    "THUMBS_DOWN":  {"label": "Decrease Volume",    "emoji": "2"},
    "INDEX_UP":     {"label": "Open YouTube",       "emoji": "3"},
    "INDEX_DOWN":   {"label": "Open Instagram",     "emoji": "4"},
    "PEACE":        {"label": "Open WhatsApp",      "emoji": "5"},
    "FIST":         {"label": "Open WhatsApp",      "emoji": "6"},
    "HANG_LOOSE":   {"label": "Open Camera",        "emoji": "7"},
    "HIGH_FIVE":    {"label": "Open Calculator",    "emoji": "8"},
}

# UI Color Palette (BGR)
COLORS = {
    "bg_dark":      (15,  15,  15),
    "accent":       (0,   210, 120),
    "accent2":      (0,   160, 255),
    "warning":      (0,   165, 255),
    "danger":       (60,  60,  220),
    "text_white":   (240, 240, 240),
    "text_gray":    (160, 160, 160),
    "panel":        (28,  28,  28),
    "green":        (34,  180, 60),
    "yellow":       (30,  210, 230),
    "THUMBS_UP":    (34,  200, 80),
    "THUMBS_DOWN":  (60,  80,  220),
    "INDEX_UP":     (0,   210, 120),
    "INDEX_DOWN":   (0,   160, 255),
    "FIST":         (60,  60,  220),
    "HANG_LOOSE":   (30,  210, 230),
    "HIGH_FIVE":    (34,  180, 60),
    "NONE":         (120, 120, 120),
}

# MEDIAPIPE SETUP - Using Tasks API for 0.10.x
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe import Image, ImageFormat
import mediapipe as mp

# Download model if not present
import tempfile
MODEL_PATH = os.path.join(tempfile.gettempdir(), "hand_landmarker.task")
if not os.path.exists(MODEL_PATH):
    print("[INFO] Downloading hand landmarker model...")
    import urllib.request
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    urllib.request.urlretrieve(url, MODEL_PATH)
    print("[INFO] Model downloaded.")

# Setup hand landmarker with video mode for tracking
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=CONFIG["detection_confidence"],
    min_hand_presence_confidence=CONFIG["tracking_confidence"],
    min_tracking_confidence=CONFIG["tracking_confidence"],
)
HAND_DETECTOR = HandLandmarker.create_from_options(options)

# Hand landmark connections for drawing (same as old API)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),  # Index
    (0, 9), (9, 10), (10, 11), (11, 12),  # Middle
    (0, 13), (13, 14), (14, 15), (15, 16),  # Ring
    (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky
]

# Drawing specs
LANDMARK_SPEC = {"color": (0, 220, 130), "thickness": 2, "radius": 4}
CONNECTION_SPEC = {"color": (0, 160, 255), "thickness": 2}

def draw_landmarks(frame, landmarks, width, height):
    """Draw hand landmarks on frame."""
    points = []
    for lm in landmarks:
        x = int(lm.x * width)
        y = int(lm.y * height)
        points.append((x, y))
        cv2.circle(frame, (x, y), LANDMARK_SPEC["radius"], LANDMARK_SPEC["color"], LANDMARK_SPEC["thickness"])

    # Draw connections
    for start, end in HAND_CONNECTIONS:
        if start < len(points) and end < len(points):
            cv2.line(frame, points[start], points[end], CONNECTION_SPEC["color"], CONNECTION_SPEC["thickness"])

# GESTURE DETECTION ENGINE
def finger_states(lm):
    """Returns dict of extended fingers."""
    # Check if finger is extended by comparing distance from wrist
    # Extended finger: tip is significantly further from wrist than MCP
    wrist = lm[0]

    def is_extended(tip_idx, mcp_idx):
        tip_dist = ((lm[tip_idx].x - wrist.x)**2 + (lm[tip_idx].y - wrist.y)**2)**0.5
        mcp_dist = ((lm[mcp_idx].x - wrist.x)**2 + (lm[mcp_idx].y - wrist.y)**2)**0.5
        return tip_dist > mcp_dist * 1.2

    index = is_extended(8, 5)   # Index tip (8) vs MCP (5)
    middle = is_extended(12, 9) # Middle tip (12) vs MCP (9)
    ring = is_extended(16, 13)  # Ring tip (16) vs MCP (13)
    pinky = is_extended(20, 17) # Pinky tip (20) vs MCP (17)

    # Thumb detection
    thumb_tip = lm[4]
    thumb_mcp = lm[2]
    thumb_dist = ((thumb_tip.x - wrist.x)**2 + (thumb_tip.y - wrist.y)**2)**0.5
    thumb_mcp_dist = ((thumb_mcp.x - wrist.x)**2 + (thumb_mcp.y - wrist.y)**2)**0.5
    thumb_extended = thumb_dist > thumb_mcp_dist * 1.3

    # Thumb direction
    thumb_up = thumb_extended and thumb_tip.y < wrist.y - 0.05
    thumb_down = thumb_extended and thumb_tip.y > wrist.y + 0.05

    return {
        "thumb_extended": thumb_extended,
        "thumb_up": thumb_up,
        "thumb_down": thumb_down,
        "index":  index,
        "middle": middle,
        "ring":   ring,
        "pinky":  pinky,
    }

def finger_direction(lm, tip_idx, pip_idx):
    """Returns if finger is pointing up or down based on tip vs pip y position."""
    return "up" if lm[tip_idx].y < lm[pip_idx].y else "down"

def classify_gesture(lm):
    """Classifies hand landmarks into gesture classes."""
    fs = finger_states(lm)
    t_up   = fs["thumb_up"]
    t_down = fs["thumb_down"]
    t_ext  = fs["thumb_extended"]
    idx    = fs["index"]
    mid    = fs["middle"]
    rng    = fs["ring"]
    pnk    = fs["pinky"]

    wrist_y = lm[0].y

    # PEACE (Victory sign) - index and middle extended, ring/pinky/thumb curled
    # Use distance from wrist to determine finger extension
    wrist = lm[0]

    def is_finger_extended(tip_idx, pip_idx):
        tip_dist = ((lm[tip_idx].x - wrist.x)**2 + (lm[tip_idx].y - wrist.y)**2)**0.5
        pip_dist = ((lm[pip_idx].x - wrist.x)**2 + (lm[pip_idx].y - wrist.y)**2)**0.5
        return tip_dist > pip_dist * 1.1

    index_ext = is_finger_extended(8, 6)   # Index extended
    middle_ext = is_finger_extended(12, 10) # Middle extended
    ring_curled = not is_finger_extended(16, 14)  # Ring curled
    pinky_curled = not is_finger_extended(20, 18)  # Pinky curled
    thumb_curled = not t_ext  # Thumb curled

    if index_ext and middle_ext and ring_curled and pinky_curled and thumb_curled:
        return "PEACE"

    # FIST - all fingers curled (check first to avoid misclassification)
    # All finger tips should be closer to wrist than their PIP joints
    index_curled = lm[8].y > lm[6].y   # tip below PIP
    middle_curled = lm[12].y > lm[10].y
    ring_curled = lm[16].y > lm[14].y
    pinky_curled = lm[20].y > lm[18].y
    thumb_curled = not t_ext

    if index_curled and middle_curled and ring_curled and pinky_curled and thumb_curled:
        return "FIST"

    # THUMBS UP - only thumb extended and pointing up
    if not idx and not mid and not rng and not pnk:
        if t_up and lm[4].y < lm[2].y:
            return "THUMBS_UP"

    # THUMBS DOWN - only thumb extended and pointing down
    if not idx and not mid and not rng and not pnk:
        if t_down and lm[4].y > lm[2].y:
            return "THUMBS_DOWN"

    # HIGH FIVE (Open Palm) - all fingers extended including thumb
    if idx and mid and rng and pnk and t_ext:
        return "HIGH_FIVE"

    # INDEX UP - only index extended and pointing up
    if idx and not mid and not rng and not pnk:
        if finger_direction(lm, 8, 6) == "up":  # Index tip (8) vs PIP (6)
            return "INDEX_UP"

    # INDEX DOWN - only index extended and pointing down
    if idx and not mid and not rng and not pnk:
        if finger_direction(lm, 8, 6) == "down":  # Index tip (8) vs PIP (6)
            return "INDEX_DOWN"

    # HANG LOOSE (Shaka)
    if t_up and not idx and not mid and not rng and pnk:
        return "HANG_LOOSE"

    return "NONE"

# ACTION EXECUTOR
current_volume = 0.5

# TTS setup with single engine instance
_tts_lock = threading.Lock()

def speak(text):
    """Non-blocking TTS voice feedback."""
    if not TTS_AVAILABLE or not CONFIG["voice_feedback"]:
        return
    def _speak():
        try:
            with _tts_lock:
                TTS_ENGINE.say(text)
                TTS_ENGINE.runAndWait()
        except Exception:
            pass
    threading.Thread(target=_speak, daemon=True).start()

def set_volume(delta):
    """Adjust system volume by delta (+/-)."""
    global current_volume
    current_volume = max(0.0, min(1.0, current_volume + delta))

    if VOLUME_SUPPORT and OS_NAME == "Windows":
        try:
            VOLUME_CTL.SetMasterVolumeLevelScalar(current_volume, None)
            return True
        except Exception:
            pass

    if OS_NAME == "Darwin":
        vol = int(current_volume * 100)
        os.system(f"osascript -e 'set volume output volume {vol}'")
        return True

    if OS_NAME == "Linux":
        vol = int(current_volume * 100)
        os.system(f"amixer -D pulse sset Master {vol}%")
        return True

    return False

def open_camera_app():
    """Opens the default camera application."""
    if OS_NAME == "Windows":
        subprocess.Popen("start microsoft.windows.camera:", shell=True)
    elif OS_NAME == "Darwin":
        subprocess.Popen(["open", "-a", "Photo Booth"])
    else:
        for cam_app in ["cheese", "guvcview", "kamoso"]:
            try:
                subprocess.Popen([cam_app])
                return
            except FileNotFoundError:
                continue

def open_calculator():
    """Opens the system calculator."""
    if OS_NAME == "Windows":
        subprocess.Popen("calc.exe")
    elif OS_NAME == "Darwin":
        subprocess.Popen(["open", "-a", "Calculator"])
    else:
        for calc in ["gnome-calculator", "kcalc", "xcalc"]:
            try:
                subprocess.Popen([calc])
                return
            except FileNotFoundError:
                continue

def execute_action(gesture):
    """Maps gesture -> action and executes it."""
    if gesture == "THUMBS_UP":
        ok  = set_volume(+CONFIG["volume_step"])
        pct = int(current_volume * 100)
        msg = f"Volume increased to {pct}%"
        speak(f"Volume increased to {pct} percent")
        return True, msg

    elif gesture == "THUMBS_DOWN":
        ok  = set_volume(-CONFIG["volume_step"])
        pct = int(current_volume * 100)
        msg = f"Volume decreased to {pct}%"
        speak(f"Volume decreased to {pct} percent")
        return True, msg

    elif gesture == "INDEX_UP":
        webbrowser.open_new_tab("https://www.youtube.com")
        speak("Opening YouTube")
        return True, "Opening YouTube"

    elif gesture == "INDEX_DOWN":
        webbrowser.open_new_tab("https://www.instagram.com")
        speak("Opening Instagram")
        return True, "Opening Instagram"

    elif gesture == "PEACE":
        webbrowser.open_new_tab("https://web.whatsapp.com")
        speak("Opening WhatsApp")
        return True, "Opening WhatsApp"

    elif gesture == "HANG_LOOSE":
        open_camera_app()
        speak("Opening Camera")
        return True, "Opening Camera App"

    elif gesture == "HIGH_FIVE":
        open_calculator()
        speak("Opening Calculator")
        return True, "Opening Calculator"

    return False, ""

# UI DRAWING ENGINE
def alpha_rect(img, x, y, w, h, color, alpha=0.65):
    """Semi-transparent filled rectangle."""
    sub    = img[y:y+h, x:x+w]
    rect   = np.full_like(sub, color[::-1] if len(color) == 3 else color)
    cv2.addWeighted(rect, alpha, sub, 1 - alpha, 0, sub)
    img[y:y+h, x:x+w] = sub

def rounded_box(img, x, y, w, h, r, color, alpha=0.65, border=None):
    """Rounded semi-transparent box with optional border."""
    overlay = img.copy()
    cv2.rectangle(overlay, (x+r, y), (x+w-r, y+h), color, -1)
    cv2.rectangle(overlay, (x, y+r), (x+w, y+h-r), color, -1)
    for cx, cy in [(x+r, y+r), (x+w-r, y+r), (x+r, y+h-r), (x+w-r, y+h-r)]:
        cv2.circle(overlay, (cx, cy), r, color, -1)
    cv2.addWeighted(overlay, alpha, img, 1-alpha, 0, img)
    if border:
        cv2.rectangle(img, (x, y), (x+w, y+h), border, 1)

def draw_gesture_badge(img, gesture, x, y):
    """Draws the animated gesture badge."""
    color = COLORS.get(gesture, COLORS["NONE"])
    info  = GESTURE_ACTIONS.get(gesture, {"emoji": "?", "label": "Unknown"})
    emoji = info["emoji"]
    label = info["label"]

    rounded_box(img, x, y, 420, 70, 12, color, alpha=0.25, border=color)
    cv2.rectangle(img, (x, y+5), (x+4, y+65), color, -1)

    cv2.putText(img, gesture.replace("_", " "),
                (x+15, y+30), cv2.FONT_HERSHEY_SIMPLEX,
                0.75, color, 2, cv2.LINE_AA)
    cv2.putText(img, label,
                (x+15, y+58), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, COLORS["text_gray"], 1, cv2.LINE_AA)

def draw_volume_bar(img, x, y, volume):
    """Draws a vertical volume indicator bar."""
    bar_h = 120
    bar_w = 18
    filled = int(bar_h * volume)
    rounded_box(img, x, y, bar_w, bar_h, 4, (30,30,30), alpha=0.8)
    fill_y = y + bar_h - filled
    if filled > 0:
        cv2.rectangle(img, (x, fill_y), (x+bar_w, y+bar_h),
                      COLORS["accent"], -1)
    cv2.putText(img, f"{int(volume*100)}%",
                (x-8, y+bar_h+18), cv2.FONT_HERSHEY_SIMPLEX,
                0.42, COLORS["text_gray"], 1, cv2.LINE_AA)
    cv2.putText(img, "VOL",
                (x-2, y-8), cv2.FONT_HERSHEY_SIMPLEX,
                0.38, COLORS["text_gray"], 1, cv2.LINE_AA)

def draw_gesture_guide(img, x, y):
    """Renders the gesture reference card."""
    card_h = len(GESTURE_ACTIONS) * 28 + 45
    rounded_box(img, x, y, 270, card_h, 10, (20,20,20), alpha=0.75)

    cv2.putText(img, "GESTURE GUIDE",
                (x+10, y+22), cv2.FONT_HERSHEY_SIMPLEX,
                0.52, COLORS["accent"], 1, cv2.LINE_AA)
    cv2.line(img, (x+8, y+28), (x+262, y+28), COLORS["accent"], 1)

    gestures_list = [
        ("1: Thumbs Up",     "Volume Up"),
        ("2: Thumbs Down",   "Volume Down"),
        ("3: Index Up",      "YouTube"),
        ("4: Index Down",    "Instagram"),
        ("5: Peace",         "WhatsApp"),
        ("7: Hang Loose",    "Camera"),
        ("8: High Five",     "Calculator"),
    ]
    for i, (gesture, action) in enumerate(gestures_list):
        yy = y + 45 + i * 28
        cv2.putText(img, gesture,
                    (x+10, yy), cv2.FONT_HERSHEY_SIMPLEX,
                    0.44, COLORS["text_white"], 1, cv2.LINE_AA)
        cv2.putText(img, f"-> {action}",
                    (x+145, yy), cv2.FONT_HERSHEY_SIMPLEX,
                    0.44, COLORS["accent2"], 1, cv2.LINE_AA)

def draw_confidence_ring(img, cx, cy, conf, gesture):
    """Draws an animated confidence ring around detected hand center."""
    color  = COLORS.get(gesture, COLORS["NONE"])
    radius = 40
    angle  = int(360 * conf)
    cv2.circle(img, (cx, cy), radius, (50,50,50), 3)
    if angle > 0:
        cv2.ellipse(img, (cx, cy), (radius, radius), -90, 0, angle, color, 3)

def draw_fps(img, fps, x, y):
    """Draws FPS counter."""
    cv2.putText(img, f"FPS: {fps:.0f}",
                (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, COLORS["text_gray"], 1, cv2.LINE_AA)

def draw_status_pill(img, text, color, x, y):
    """Small pill-shaped status badge."""
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    pad = 8
    rounded_box(img, x, y, tw + pad*2, th + pad*2, 6, color, alpha=0.5)
    cv2.putText(img, text,
                (x+pad, y+th+pad-2), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, COLORS["text_white"], 1, cv2.LINE_AA)

def draw_action_flash(img, message, alpha_val, h, w):
    """Full-width action confirmation flash banner."""
    if alpha_val <= 0:
        return
    overlay = img.copy()
    cv2.rectangle(overlay, (0, h//2 - 40), (w, h//2 + 40),
                  COLORS["accent"], -1)
    cv2.addWeighted(overlay, alpha_val * 0.6, img, 1 - alpha_val * 0.6, 0, img)
    cv2.putText(img, message,
                (w//2 - len(message)*8, h//2 + 12),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                (255, 255, 255), 2, cv2.LINE_AA)

# MAIN APPLICATION LOOP
def main():
    print("=" * 65)
    print("  AI HAND GESTURE RECOGNITION SYSTEM")
    print("  All 8 gestures active | Real-time | Voice feedback")
    print()
    print("  CONTROLS:")
    print("    1: Thumbs Up     -> Volume Up")
    print("    2: Thumbs Down   -> Volume Down")
    print("    3: Index Up      -> YouTube")
    print("    4: Index Down    -> Instagram")
    print("    5: Peace         -> WhatsApp")
    print("    7: Hang Loose    -> Camera App")
    print("    8: High Five     -> Calculator")
    print()
    print("  Press Q to quit")
    print("=" * 65)

    # Camera Init
    cap = cv2.VideoCapture(CONFIG["camera_index"])
    if not cap.isOpened():
        print("[ERROR] Webcam not accessible. Change camera_index in CONFIG.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CONFIG["frame_width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CONFIG["frame_height"])
    cap.set(cv2.CAP_PROP_FPS, 30)

    # State
    gesture_buffer    = deque(maxlen=CONFIG["gesture_hold_frames"])
    last_trigger_time = 0
    last_gesture      = "NONE"
    stable_gesture    = "NONE"
    action_flash_msg  = ""
    action_flash_t    = 0
    fps_counter       = deque(maxlen=30)
    prev_time         = time.time()

    speak("Gesture control system started")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Frame capture failed.")
            break

        frame = cv2.flip(frame, 1)   # mirror
        h, w  = frame.shape[:2]

        # FPS Calculation
        now = time.time()
        fps_counter.append(1.0 / max(now - prev_time, 1e-5))
        prev_time = now
        fps = np.mean(fps_counter)

        # MediaPipe Hand Processing
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = Image(image_format=ImageFormat.SRGB, data=rgb)

        # Process frame with timestamp for video mode
        timestamp_ms = int(now * 1000)
        results = HAND_DETECTOR.detect_for_video(mp_image, timestamp_ms)

        raw_gesture = "NONE"
        hand_center = None

        if results.hand_landmarks:
            for hand_landmarks in results.hand_landmarks:
                draw_landmarks(frame, hand_landmarks, w, h)

                raw_gesture = classify_gesture(hand_landmarks)

                xs = [p.x * w for p in hand_landmarks]
                ys = [p.y * h for p in hand_landmarks]
                hand_center = (int(np.mean(xs)), int(np.mean(ys)))

                draw_confidence_ring(frame, *hand_center, 0.9, raw_gesture)

        # Gesture Stabilization (debounce)
        gesture_buffer.append(raw_gesture)
        if len(gesture_buffer) == CONFIG["gesture_hold_frames"]:
            if len(set(gesture_buffer)) == 1:
                stable_gesture = gesture_buffer[0]
            else:
                stable_gesture = "NONE"
        else:
            stable_gesture = "NONE"

        # Cooldown & Trigger
        cooldown_left = max(0.0, CONFIG["cooldown_seconds"] - (now - last_trigger_time))

        # Require NO gesture (NONE) between triggers to prevent spam
        gesture_ready = (last_gesture == "NONE" or stable_gesture == "NONE" or stable_gesture != last_gesture)

        if stable_gesture != "NONE" and cooldown_left == 0 and gesture_ready:
            last_trigger_time = now
            last_gesture      = stable_gesture

            success, msg = execute_action(stable_gesture)

            if success and msg:
                action_flash_msg = msg
                action_flash_t   = now
                print(f"[ACTION] {stable_gesture} -> {msg}")
                # Clear buffer and reset last_gesture to require NONE between triggers
                gesture_buffer.clear()
                last_gesture = "NONE"

        # Action Flash Banner
        flash_age   = now - action_flash_t
        flash_alpha = max(0.0, 1.0 - flash_age / 1.2)
        draw_action_flash(frame, action_flash_msg, flash_alpha, h, w)

        # Subtle dark gradient header
        rounded_box(frame, 0, 0, w, 68, 0, (10,10,10), alpha=0.55)
        cv2.putText(frame,
                    "AI Hand Gesture Control System",
                    (18, 44), cv2.FONT_HERSHEY_SIMPLEX,
                    1.1, COLORS["accent"], 2, cv2.LINE_AA)

        # Gesture Badge
        draw_gesture_badge(frame, stable_gesture if stable_gesture != "NONE"
                           else last_gesture, 12, 80)

        # Cooldown bar
        if cooldown_left > 0:
            bar_fill = int((1 - cooldown_left / CONFIG["cooldown_seconds"]) * (w - 24))
            cv2.rectangle(frame, (12, 160), (12 + bar_fill, 168),
                          COLORS["accent2"], -1)
            cv2.rectangle(frame, (12, 160), (w - 12, 168),
                          (60, 60, 60), 1)

        # Volume Bar
        draw_volume_bar(frame, w - 45, 90, current_volume)

        # Gesture Guide
        draw_gesture_guide(frame, w - 285, h - 310)

        # Status Pills
        hand_detected = results.hand_landmarks is not None and len(results.hand_landmarks) > 0
        draw_status_pill(frame,
                         "HAND DETECTED" if hand_detected else "NO HAND",
                         COLORS["green"] if hand_detected else (80, 80, 80),
                         12, h - 45)

        tts_label = "VOICE ON" if (TTS_AVAILABLE and CONFIG["voice_feedback"]) else "VOICE OFF"
        draw_status_pill(frame, tts_label,
                         COLORS["accent2"] if TTS_AVAILABLE else (80,80,80),
                         180, h - 45)

        # FPS
        draw_fps(frame, fps, w - 105, h - 10)

        # Quit hint
        cv2.putText(frame, "Q = Quit",
                    (w - 100, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, COLORS["text_gray"], 1, cv2.LINE_AA)

        # Show
        cv2.imshow("AI Hand Gesture Control System", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q'), 27):
            print("[INFO] Quit key pressed.")
            break

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Session ended cleanly.")

if __name__ == "__main__":
    main()
