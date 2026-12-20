#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
live_record_train_reco.py — All-in-One Live Facial Expression Recorder, On-Device Trainer
& Real-Time Recognizer for Raspberry Pi 5 + MediaPipe + Sense HAT (and Laptop/macOS).

End-to-End Live Personalization Flow (100% Controllable via Sense HAT Joystick OR Keyboard):
  1. SETUP_COUNT : Choose number of expression classes (default 4, range 2..8) via UP/DOWN,
                   toggle built-in 'neutral' resting class via LEFT/RIGHT, confirm via MIDDLE.
  2. SETUP_NAMES : Spell each expression name with the Sense HAT joystick character wheel
                   (UP/DOWN select char, MIDDLE short = append char, LEFT = backspace,
                   RIGHT = jump alphabet group, MIDDLE long 0.75s = confirm full name)
                   AND/OR type directly with a standard keyboard (+ ENTER to confirm).
  3. RECORDING   : Capture a compact corpus (~25 face frames/expression @ 0.30s) with live
                   MediaPipe Face Mesh preview and automatic face-presence gating (never
                   captures frames without a detected face!).
  4. TRAINING    : Fit a Standardized L2 Multinomial Logistic Regression head on the 52
                   ARKit Face Blendshapes (or normalized landmarks / hybrid) in ~10 ms on
                   Raspberry Pi 5, save `.fer_head.npz` + `.classes.json`, and jump straight
                   into live recognition.
  5. LIVE_INFER  : Real-time facial expression recognition (~30-60 FPS on Pi 5) with live
                   Face Mesh contours, bounding box, Top-3 driving Facial Action Units
                   (blendshape explainability), Sense HAT 8x8 emoticons, Neutral/Unknown
                   open-set rejection, and live iterative personalization:
                     - [+] / Joystick MIDDLE short : Boost any weak expression (+10 frames)
                                                     or add a brand-new expression live!
                     - [T] / Joystick MIDDLE long  : Instant retrain (~10 ms)
                     - [ / ] / Joystick LEFT/RIGHT : Live Unknown rejection threshold

Example Usage:
  python3 live_record_train_reco.py
  python3 live_record_train_reco.py --classes happy sad surprise wink --neutral
  python3 live_record_train_reco.py --laptop --features blendshapes -n 20
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import queue
import select
import struct
import sys
import threading
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# Resolve paths relative to this script so it works from any working directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
WORKSPACE_DIR = os.path.abspath(os.path.join(PROJECT_DIR, ".."))
COMMON_DIR = os.path.join(WORKSPACE_DIR, "common")
EMOTICONS_DIR = os.path.join(PROJECT_DIR, "emoticons")

for p in (COMMON_DIR, SCRIPT_DIR):
    if os.path.exists(p) and p not in sys.path:
        sys.path.insert(0, p)

from cameras import CVCamera, PICamera, CameraConfig
from fer_fast_adapt import (
    DEFAULT_LANDMARKER_PATH,
    DEFAULT_MODELS_DIR,
    FERLinearHead,
    FaceFeatureExtractor,
    NEUTRAL_CLASS_NAMES,
    draw_face_mesh_fast,
    train_fer_head,
)


# ---------------------------------------------------------------------------
# Constants & Defaults
# ---------------------------------------------------------------------------
DEFAULT_NUM_CLASSES = 4
MIN_CLASSES = 2
MAX_CLASSES = 8
DEFAULT_PRESET_NAMES = ["happy", "sad", "angry", "surprise", "wink", "cheeky", "fear", "disgust"]
DEFAULT_IMAGES_PER_CLASS = 25
DEFAULT_BOOST_IMAGES = 10
DEFAULT_CAPTURE_INTERVAL = 0.30
DEFAULT_CONF_THRESHOLD = 0.55
DEFAULT_OOD_THRESHOLD = 2.60
LONG_PRESS_SEC = 0.75          # Well below boot-selector's 3.0s hold-to-stop!
AUTO_REPEAT_DELAY = 0.38
AUTO_REPEAT_RATE = 0.13

CHAR_ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789_-"
CHAR_GROUP_JUMPS = [0, 9, 18, 26, 36]  # a, j, s, 0, _

# Linux evdev constants for Sense HAT joystick (matches boot_selector/boot-selector.py)
SENSE_HAT_EVDEV_NAME = "Raspberry Pi Sense HAT Joystick"
EV_KEY = 0x01
EVENT_FORMAT = "llHHI"
EVENT_SIZE = struct.calcsize(EVENT_FORMAT)
STATE_RELEASE = 0
STATE_PRESS = 1
EVDEV_KEY_MAP = {
    103: "up",
    108: "down",
    105: "left",
    106: "right",
    28: "middle",
}
ROTATION_MAP = {
    0: {"up": "up", "down": "down", "left": "left", "right": "right", "middle": "middle"},
    90: {"up": "left", "down": "right", "left": "down", "right": "up", "middle": "middle"},
    180: {"up": "down", "down": "up", "left": "right", "right": "left", "middle": "middle"},
    270: {"up": "right", "down": "left", "left": "up", "right": "down", "middle": "middle"},
}

# Bilingual keyword -> 8x8 emoticon PNG mapping for Sense HAT LED matrix
EMOTICON_KEYWORDS: List[Tuple[Tuple[str, ...], str]] = [
    (("happy", "feliz", "alegre", "sonrisa", "smile", "joy", "contento"), "smiley.png"),
    (("sad", "triste", "pena", "cry", "llor", "apena"), "sad.png"),
    (("surprise", "sorpresa", "asombro", "wow", "shock", "susto"), "surprise.png"),
    (("angry", "enfado", "enfadado", "ira", "rabia", "mad", "hmmm", "serio", "frown"), "hmmm.png"),
    (("neutral", "neutro", "normal", "blank", "calm", "nada", "background", "fondo"), "blank.png"),
    (("cheeky", "guino", "guiño", "wink", "broma", "lengua", "tongue", "pillo"), "cheeky.png"),
    (("embarrased", "embarrassed", "verg", "sonrojo", "shy", "timido"), "embarrased.png"),
    (("puppy", "ternura", "ojitos", "cute", "mimos"), "puppy_eyes.png"),
]

# Compact 4x5 LED glyphs for 8x8 Sense HAT matrix (rows 0..4, cols 2..5)
GLYPHS_4X5: Dict[str, List[str]] = {
    "0": ["1111", "1001", "1001", "1001", "1111"],
    "1": ["0110", "0010", "0010", "0010", "0111"],
    "2": ["1111", "0001", "1111", "1000", "1111"],
    "3": ["1111", "0001", "0111", "0001", "1111"],
    "4": ["1001", "1001", "1111", "0001", "0001"],
    "5": ["1111", "1000", "1111", "0001", "1111"],
    "6": ["1111", "1000", "1111", "1001", "1111"],
    "7": ["1111", "0001", "0010", "0100", "0100"],
    "8": ["1111", "1001", "1111", "1001", "1111"],
    "9": ["1111", "1001", "1111", "0001", "1111"],
    "A": ["0110", "1001", "1111", "1001", "1001"],
    "B": ["1110", "1001", "1110", "1001", "1110"],
    "C": ["0111", "1000", "1000", "1000", "0111"],
    "D": ["1110", "1001", "1001", "1001", "1110"],
    "E": ["1111", "1000", "1110", "1000", "1111"],
    "F": ["1111", "1000", "1110", "1000", "1000"],
    "G": ["0111", "1000", "1011", "1001", "0111"],
    "H": ["1001", "1001", "1111", "1001", "1001"],
    "I": ["0111", "0010", "0010", "0010", "0111"],
    "J": ["0011", "0001", "0001", "1001", "0110"],
    "K": ["1001", "1010", "1100", "1010", "1001"],
    "L": ["1000", "1000", "1000", "1000", "1111"],
    "M": ["1001", "1111", "1111", "1001", "1001"],
    "N": ["1001", "1101", "1011", "1001", "1001"],
    "O": ["0110", "1001", "1001", "1001", "0110"],
    "P": ["1110", "1001", "1110", "1000", "1000"],
    "Q": ["0110", "1001", "1001", "1010", "0101"],
    "R": ["1110", "1001", "1110", "1010", "1001"],
    "S": ["0111", "1000", "0110", "0001", "1110"],
    "T": ["1111", "0100", "0100", "0100", "0100"],
    "U": ["1001", "1001", "1001", "1001", "0110"],
    "V": ["1001", "1001", "1001", "0110", "0110"],
    "W": ["1001", "1001", "1111", "1111", "1001"],
    "X": ["1001", "0110", "0110", "1001", "1001"],
    "Y": ["1001", "1001", "0110", "0010", "0010"],
    "Z": ["1111", "0001", "0110", "1000", "1111"],
    "_": ["0000", "0000", "0000", "0000", "1111"],
    "-": ["0000", "0000", "1111", "0000", "0000"],
    "+": ["0000", "0100", "1110", "0100", "0000"],
    "?": ["1110", "0001", "0110", "0000", "0100"],
    "OK": ["0001", "0010", "1010", "0100", "0000"],
}


def detect_raspberry_pi() -> bool:
    try:
        if os.path.exists("/sys/firmware/devicetree/base/model"):
            with open("/sys/firmware/devicetree/base/model", "r", encoding="utf-8", errors="ignore") as f:
                if "raspberry pi" in f.read().lower():
                    return True
    except Exception:
        pass
    return platform.machine().startswith(("aarch64", "armv")) and platform.system() == "Linux"


def load_sensehat_defaults() -> Tuple[int, bool]:
    candidates = [
        os.path.join(WORKSPACE_DIR, "boot_selector", "boot-modes.json"),
        os.path.expanduser("~/boot-modes.json"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    cfg = json.load(f).get("sensehat", {})
                rot = int(cfg.get("rotation", 180))
                if rot not in ROTATION_MAP:
                    rot = 180
                low_light = bool(cfg.get("low_light", True))
                return rot, low_light
            except Exception:
                pass
    return 180, True


def find_sensehat_joystick_device() -> Optional[str]:
    for evdev in sorted(glob.glob("/sys/class/input/event*")):
        name_path = os.path.join(evdev, "device", "name")
        try:
            with open(name_path, "r", encoding="utf-8") as f:
                if f.read().strip() == SENSE_HAT_EVDEV_NAME:
                    return os.path.join("/dev/input", os.path.basename(evdev))
        except OSError:
            continue
    return None


def resolve_emoticon_for_label(label: str) -> Optional[str]:
    """Matches an expression label (English or Spanish) to an 8x8 PNG in `FER_mediapipe/emoticons/`."""
    low = label.lower().strip()
    for keywords, filename in EMOTICON_KEYWORDS:
        if any(k in low for k in keywords):
            path = os.path.join(EMOTICONS_DIR, filename)
            if os.path.isfile(path):
                return path
    return None


# ---------------------------------------------------------------------------
# Non-blocking Sense HAT LED Matrix Controller (Glyphs + 8x8 Emoticons)
# ---------------------------------------------------------------------------
class AsyncSenseHatLED:
    """Non-blocking Sense HAT 8x8 LED feedback supporting glyphs, progress bars, solid colors, and 8x8 PNG emoticons."""

    def __init__(self, enabled: bool = True, rotation: int = 180, low_light: bool = True):
        self.sense = None
        self.rotation = rotation if rotation in ROTATION_MAP else 180
        self._queue: queue.Queue = queue.Queue(maxsize=1)
        self._last_state = None
        self._emoticon_cache: Dict[str, List[Tuple[int, int, int]]] = {}

        if enabled:
            try:
                from sense_hat import SenseHat

                self.sense = SenseHat()
                self.sense.set_rotation(self.rotation)
                self.sense.low_light = low_light
                self.sense.clear()
            except Exception as e:
                print(f"ℹ️ Sense HAT LED matrix unavailable ({e}). Continuing without LEDs.")
                self.sense = None

        if self.sense is not None:
            threading.Thread(target=self._worker, daemon=True).start()

    def _submit(self, cmd: tuple):
        if self.sense is None or cmd == self._last_state:
            return
        self._last_state = cmd
        try:
            while not self._queue.empty():
                self._queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self._queue.put_nowait(cmd)
        except queue.Full:
            pass

    def show_glyph(
        self,
        symbol: str,
        rgb: Tuple[int, int, int],
        progress: Optional[float] = None,
        bar_rgb: Tuple[int, int, int] = (180, 180, 180),
    ):
        p_quant = None if progress is None else int(round(max(0.0, min(1.0, progress)) * 8))
        self._submit(("glyph", symbol.upper(), rgb, p_quant, bar_rgb))

    def show_emoticon(self, png_path: str):
        self._submit(("emoticon", png_path))

    def set_solid(self, rgb: Tuple[int, int, int]):
        self._submit(("solid", rgb))

    def clear(self):
        self._last_state = None
        if self.sense is not None:
            try:
                self.sense.clear()
            except Exception:
                pass

    def _load_emoticon_pixels(self, png_path: str) -> Optional[List[Tuple[int, int, int]]]:
        if png_path in self._emoticon_cache:
            return self._emoticon_cache[png_path]
        img = cv2.imread(png_path, cv2.IMREAD_COLOR)
        if img is None:
            return None
        if img.shape[0] != 8 or img.shape[1] != 8:
            img = cv2.resize(img, (8, 8), interpolation=cv2.INTER_NEAREST)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pixels = [tuple(int(v) for v in rgb[r, c]) for r in range(8) for c in range(8)]
        self._emoticon_cache[png_path] = pixels
        return pixels

    def _worker(self):
        off = (0, 0, 0)
        while True:
            cmd = self._queue.get()
            try:
                if cmd[0] == "solid":
                    self.sense.clear(cmd[1])
                elif cmd[0] == "emoticon":
                    pixels = self._load_emoticon_pixels(cmd[1])
                    if pixels is not None:
                        self.sense.set_pixels(pixels)
                elif cmd[0] == "glyph":
                    _, symbol, rgb, lit_cols, bar_rgb = cmd
                    pixels = [off] * 64
                    glyph = GLYPHS_4X5.get(symbol, GLYPHS_4X5.get("?"))
                    for r, row_str in enumerate(glyph):
                        for c, ch in enumerate(row_str):
                            if ch == "1":
                                pixels[r * 8 + (c + 2)] = rgb
                    if lit_cols is not None:
                        for c in range(max(0, min(8, lit_cols))):
                            pixels[7 * 8 + c] = bar_rgb
                    self.sense.set_pixels(pixels)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Unified Sense HAT Joystick + Standard Keyboard Input Controller
# ---------------------------------------------------------------------------
class DualInputController:
    """Fuses Sense HAT Joystick (non-grabbing evdev + 0.75s long-press + auto-repeat) with OpenCV keyboard."""

    def __init__(self, sense_enabled: bool = True, rotation: int = 180):
        self.rotation = rotation if rotation in ROTATION_MAP else 180
        self.has_joystick = False
        self._stick_dev = find_sensehat_joystick_device() if sense_enabled else None
        self._events: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._last_evdev_ts = 0.0
        self._middle_press_ts: Optional[float] = None
        self._middle_long_fired = False
        self._thread: Optional[threading.Thread] = None

        if self._stick_dev:
            self.has_joystick = True
            self._thread = threading.Thread(target=self._evdev_loop, daemon=True)
            self._thread.start()
            print(f"🕹️  Sense HAT Joystick active ({self._stick_dev}, rotation={self.rotation}°)")

    def _evdev_loop(self):
        try:
            fd = os.open(self._stick_dev, os.O_RDONLY | os.O_NONBLOCK)
        except OSError as e:
            print(f"ℹ️ Could not open Sense HAT joystick ({e}). Falling back to keyboard.")
            self.has_joystick = False
            return

        held_dir: Optional[str] = None
        held_dir_start = 0.0
        last_repeat = 0.0

        try:
            while not self._stop.is_set():
                r, _, _ = select.select([fd], [], [], 0.03)
                now = time.monotonic()

                if r:
                    while True:
                        try:
                            raw = os.read(fd, EVENT_SIZE)
                        except BlockingIOError:
                            break
                        except OSError:
                            return
                        if len(raw) != EVENT_SIZE:
                            break
                        _, _, ev_type, code, value = struct.unpack(EVENT_FORMAT, raw)
                        if ev_type != EV_KEY or code not in EVDEV_KEY_MAP:
                            continue

                        now = time.monotonic()
                        with self._lock:
                            self._last_evdev_ts = now

                        logical_dir = ROTATION_MAP[self.rotation][EVDEV_KEY_MAP[code]]

                        if logical_dir == "middle":
                            if value == STATE_PRESS:
                                with self._lock:
                                    self._middle_press_ts = now
                                    self._middle_long_fired = False
                            elif value == STATE_RELEASE:
                                with self._lock:
                                    was_long = self._middle_long_fired
                                    was_pressed = self._middle_press_ts is not None
                                    self._middle_press_ts = None
                                    self._middle_long_fired = False
                                if was_pressed and not was_long:
                                    self._events.put(("middle_short", None))
                        else:
                            if value == STATE_PRESS:
                                held_dir = logical_dir
                                held_dir_start = now
                                last_repeat = now
                                self._events.put(("dir", logical_dir))
                            elif value == STATE_RELEASE:
                                if held_dir == logical_dir:
                                    held_dir = None

                fire_long = False
                with self._lock:
                    if (
                        self._middle_press_ts is not None
                        and not self._middle_long_fired
                        and (now - self._middle_press_ts) >= LONG_PRESS_SEC
                    ):
                        self._middle_long_fired = True
                        fire_long = True
                if fire_long:
                    self._events.put(("middle_long", None))

                if held_dir is not None and (now - held_dir_start) >= AUTO_REPEAT_DELAY:
                    if (now - last_repeat) >= AUTO_REPEAT_RATE:
                        last_repeat = now
                        self._events.put(("dir", held_dir))
        finally:
            try:
                os.close(fd)
            except OSError:
                pass

    def get_middle_hold_progress(self) -> float:
        with self._lock:
            if self._middle_press_ts is None:
                return 0.0
            if self._middle_long_fired:
                return 1.0
            return min(1.0, max(0.0, (time.monotonic() - self._middle_press_ts) / LONG_PRESS_SEC))

    def poll_events(self, wait_ms: int = 15) -> List[Tuple[str, Optional[str]]]:
        events: List[Tuple[str, Optional[str]]] = []
        while True:
            try:
                events.append(self._events.get_nowait())
            except queue.Empty:
                break

        raw_key = cv2.waitKeyEx(max(1, wait_ms))
        if raw_key == -1:
            return events

        with self._lock:
            recent_evdev = self.has_joystick and ((time.monotonic() - self._last_evdev_ts) < 0.16)

        up_codes = {65362, 63232, 2490368, 0}
        down_codes = {65364, 63233, 2621440, 1}
        left_codes = {65361, 63234, 2424832, 2}
        right_codes = {65363, 63235, 2555904, 3}

        if raw_key in up_codes:
            if not recent_evdev:
                events.append(("dir", "up"))
            return events
        if raw_key in down_codes:
            if not recent_evdev:
                events.append(("dir", "down"))
            return events
        if raw_key in left_codes:
            if not recent_evdev:
                events.append(("dir", "left"))
            return events
        if raw_key in right_codes:
            if not recent_evdev:
                events.append(("dir", "right"))
            return events

        low = raw_key & 0xFF
        if low in (13, 10):
            if not recent_evdev:
                events.append(("kbd_enter", None))
        elif low == 9:  # Tab -> laptop equivalent of Middle Long Press
            events.append(("middle_long", None))
        elif low in (8, 127):
            events.append(("backspace", None))
        elif low == 27:
            events.append(("escape", None))
        elif 32 <= low <= 126:
            events.append(("char", chr(low)))

        return events

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)


# ---------------------------------------------------------------------------
# Asynchronous Live Face Detection & FER Inference Worker
# ---------------------------------------------------------------------------
class AsyncFERWorker:
    """
    Runs MediaPipe FaceLandmarker continuously in the background (so both recording
    previews and live inference stay silky smooth at 30+ FPS!).
    When a trained FERLinearHead is attached, also computes EMA-smoothed expression
    probabilities, Unknown/Neutral rejection, and Top-3 driving facial blendshapes.
    """

    def __init__(self, extractor: FaceFeatureExtractor, ema_alpha: float = 0.65):
        self.extractor = extractor
        self.ema_alpha = ema_alpha
        self._head_lock = threading.Lock()
        self._head: Optional[FERLinearHead] = None
        self._conf_threshold = DEFAULT_CONF_THRESHOLD
        self._use_ood = True
        self._frame_queue: queue.Queue = queue.Queue(maxsize=1)
        self._result_lock = threading.Lock()
        self._running = True
        self._ema_probs: Optional[np.ndarray] = None
        self._ema_bbox: Optional[np.ndarray] = None
        self._frame_seq = 0

        self.latest_result = {
            "seq": 0,
            "face_detected": False,
            "features": None,
            "blendshapes": None,
            "landmarks_norm_xy": None,
            "bbox": None,
            "latency_ms": 0.0,
            "display_label": "No face",
            "raw_label": "No face",
            "pred_idx": 0,
            "confidence": 0.0,
            "z_dist": 0.0,
            "is_unknown": False,
            "is_neutral": False,
            "reject_reason": "",
            "probs": np.zeros((0,), dtype=np.float32),
            "top_aus": [],
        }

        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def set_head(self, head: Optional[FERLinearHead]):
        with self._head_lock:
            self._head = head
            self._ema_probs = None
            if head is not None:
                self._conf_threshold = head.conf_threshold

    def set_thresholds(self, conf_threshold: float, use_ood: bool = True):
        with self._head_lock:
            self._conf_threshold = conf_threshold
            self._use_ood = use_ood

    def submit_rgb(self, rgb_frame: np.ndarray):
        if not self._running:
            return
        try:
            while not self._frame_queue.empty():
                self._frame_queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self._frame_queue.put_nowait(rgb_frame)
        except queue.Full:
            pass

    def get_result(self) -> dict:
        with self._result_lock:
            return dict(self.latest_result)

    def _loop(self):
        while self._running:
            try:
                rgb_frame = self._frame_queue.get(timeout=0.08)
            except queue.Empty:
                continue

            try:
                ext = self.extractor.extract(rgb_frame)
                self._frame_seq += 1

                with self._head_lock:
                    head = self._head
                    conf_thr = self._conf_threshold
                    use_ood = self._use_ood

                if not ext["face_detected"]:
                    self._ema_bbox = None
                    with self._result_lock:
                        self.latest_result = {
                            "seq": self._frame_seq,
                            "face_detected": False,
                            "features": None,
                            "blendshapes": None,
                            "landmarks_norm_xy": None,
                            "bbox": None,
                            "latency_ms": ext["latency_ms"],
                            "display_label": "No face",
                            "raw_label": "No face",
                            "pred_idx": 0,
                            "confidence": 0.0,
                            "z_dist": 0.0,
                            "is_unknown": False,
                            "is_neutral": False,
                            "reject_reason": "",
                            "probs": np.zeros((len(head.class_names) if head else 0,), dtype=np.float32),
                            "top_aus": [],
                        }
                    continue

                raw_bbox = np.array(ext["face_bbox"], dtype=np.float32)
                if self._ema_bbox is None:
                    self._ema_bbox = raw_bbox
                else:
                    self._ema_bbox = 0.50 * raw_bbox + 0.50 * self._ema_bbox
                smooth_bbox = tuple(int(v) for v in self._ema_bbox)

                out = {
                    "seq": self._frame_seq,
                    "face_detected": True,
                    "features": ext["features"],
                    "blendshapes": ext["blendshapes"],
                    "landmarks_norm_xy": ext["landmarks_norm_xy"],
                    "bbox": smooth_bbox,
                    "latency_ms": ext["latency_ms"],
                    "display_label": "Face ready",
                    "raw_label": "Face ready",
                    "pred_idx": 0,
                    "confidence": 0.0,
                    "z_dist": 0.0,
                    "is_unknown": False,
                    "is_neutral": False,
                    "reject_reason": "",
                    "probs": np.zeros((0,), dtype=np.float32),
                    "top_aus": [],
                }

                if head is not None and ext["features"] is not None:
                    pred = head.predict(
                        ext["features"],
                        blendshapes=ext["blendshapes"],
                        conf_threshold=conf_thr,
                        use_ood_rejection=use_ood,
                    )
                    probs = pred["probs"]
                    if self._ema_probs is None or len(self._ema_probs) != len(probs):
                        self._ema_probs = probs.copy()
                    else:
                        self._ema_probs = self.ema_alpha * probs + (1.0 - self.ema_alpha) * self._ema_probs

                    pred_idx = int(np.argmax(self._ema_probs))
                    max_prob = float(self._ema_probs[pred_idx])
                    raw_label = head.class_names[pred_idx]
                    is_neutral = raw_label.lower() in NEUTRAL_CLASS_NAMES
                    is_unknown = False
                    reject_reason = ""
                    if not is_neutral and conf_thr > 0.0:
                        if max_prob < conf_thr:
                            is_unknown = True
                            reject_reason = f"{max_prob * 100:.0f}% < {conf_thr * 100:.0f}%"
                        elif use_ood:
                            ceil = max(head.ood_dist_threshold, float(head.dist_ceilings[pred_idx]))
                            if pred["z_dist"] > ceil:
                                is_unknown = True
                                reject_reason = f"z={pred['z_dist']:.2f} > {ceil:.2f}"

                    out.update(
                        {
                            "display_label": "Unknown" if is_unknown else raw_label,
                            "raw_label": raw_label,
                            "pred_idx": pred_idx,
                            "confidence": max_prob * 100.0,
                            "z_dist": pred["z_dist"],
                            "is_unknown": is_unknown,
                            "is_neutral": is_neutral,
                            "reject_reason": reject_reason,
                            "probs": self._ema_probs.copy(),
                            "top_aus": pred["top_aus"],
                        }
                    )

                with self._result_lock:
                    self.latest_result = out
            except Exception as e:
                print(f"⚠️ FER worker warning: {e}")

    def stop(self):
        self._running = False


# ---------------------------------------------------------------------------
# HUD & Visual Helpers
# ---------------------------------------------------------------------------
def build_palette(classes: List[str]) -> Dict[str, Tuple[int, int, int]]:
    vivid_bgr = [
        (80, 230, 60),    # Emerald Green
        (255, 180, 35),   # Sky Blue
        (60, 115, 255),   # Coral Red-Orange
        (230, 85, 220),   # Magenta Purple
        (0, 220, 255),    # Golden Yellow
        (240, 230, 40),   # Cyan
        (120, 200, 255),  # Peach
        (180, 255, 140),  # Mint
    ]
    pal: Dict[str, Tuple[int, int, int]] = {}
    ci = 0
    for c in classes:
        if c.lower() in NEUTRAL_CLASS_NAMES:
            pal[c] = (155, 160, 170)
        else:
            pal[c] = vivid_bgr[ci % len(vivid_bgr)]
            ci += 1
    pal["Unknown"] = (0, 175, 255)
    pal["No face"] = (120, 120, 130)
    return pal


def bgr_to_rgb(bgr: Tuple[int, int, int], scale: float = 0.80) -> Tuple[int, int, int]:
    return (
        int(np.clip(bgr[2] * scale, 0, 255)),
        int(np.clip(bgr[1] * scale, 0, 255)),
        int(np.clip(bgr[0] * scale, 0, 255)),
    )


def draw_glass(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int, alpha: float = 0.76, fill: int = 18):
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return
    roi = frame[y1:y2, x1:x2]
    glass = np.full_like(roi, fill)
    cv2.addWeighted(glass, alpha, roi, 1.0 - alpha, 0, dst=roi)


def draw_centered_text(
    img: np.ndarray, text: str, cx: int, y: int, font: int, scale: float, color: Tuple[int, int, int], thickness: int = 1
):
    (tw, _), _ = cv2.getTextSize(text, font, scale, thickness)
    cv2.putText(img, text, (cx - tw // 2, y), font, scale, color, thickness, cv2.LINE_AA)


def draw_hold_bar(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int, progress: float, label: str):
    if progress <= 0.01:
        return
    cv2.rectangle(frame, (x1, y1), (x2, y2), (55, 55, 55), -1)
    fx = x1 + int((x2 - x1) * min(1.0, progress))
    col = (80, 240, 100) if progress >= 0.95 else (0, 210, 255)
    cv2.rectangle(frame, (x1, y1), (fx, y2), col, -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), col, 1)
    draw_centered_text(frame, label, (x1 + x2) // 2, y1 - 6, cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1)


def draw_corner_brackets(img: np.ndarray, bbox: Tuple[int, int, int, int], color: Tuple[int, int, int]):
    x1, y1, x2, y2 = bbox
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
    cl_x = min(24, max(8, (x2 - x1) // 4))
    cl_y = min(24, max(8, (y2 - y1) // 4))
    for (px, py, dx, dy) in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
        cv2.line(img, (px, py), (px + dx * cl_x, py), color, 3, cv2.LINE_AA)
        cv2.line(img, (px, py), (px, py + dy * cl_y), color, 3, cv2.LINE_AA)


def draw_footer(frame: np.ndarray, text: str):
    h, w = frame.shape[:2]
    draw_glass(frame, 0, h - 28, w, h, alpha=0.80, fill=14)
    cv2.putText(frame, text, (10, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)


def _short_au_name(name: str) -> str:
    return name.replace("Left", "L").replace("Right", "R")


def render_setup_count_ui(
    frame: np.ndarray,
    num_classes: int,
    include_neutral: bool,
    hold_progress: float,
    has_joystick: bool,
):
    h, w = frame.shape[:2]
    draw_glass(frame, 0, 0, w, h, alpha=0.52, fill=12)

    card_w = min(560, w - 32)
    card_h = min(315, h - 66)
    x1 = (w - card_w) // 2
    y1 = (h - card_h - 20) // 2
    x2, y2 = x1 + card_w, y1 + card_h
    cx = w // 2

    draw_glass(frame, x1, y1, x2, y2, alpha=0.86, fill=20)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 195, 50), 2)

    draw_centered_text(frame, "FER LIVE PERSONALIZATION - STEP 1/2", cx, y1 + 34, cv2.FONT_HERSHEY_DUPLEX, 0.65, (255, 200, 60), 1)
    draw_centered_text(frame, "Select Number of Facial Expressions", cx, y1 + 64, cv2.FONT_HERSHEY_SIMPLEX, 0.54, (225, 225, 225), 1)

    box_w, box_h = 150, 74
    bx1, by1 = cx - box_w // 2, y1 + 84
    cv2.rectangle(frame, (bx1, by1), (bx1 + box_w, by1 + box_h), (38, 42, 52), -1)
    cv2.rectangle(frame, (bx1, by1), (bx1 + box_w, by1 + box_h), (80, 230, 120), 2)
    draw_centered_text(frame, str(num_classes), cx, by1 + 52, cv2.FONT_HERSHEY_DUPLEX, 1.6, (90, 245, 130), 2)
    draw_centered_text(frame, "^ UP (+1)", cx + box_w // 2 + 65, by1 + 26, cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 230, 255), 1)
    draw_centered_text(frame, "v DOWN (-1)", cx + box_w // 2 + 72, by1 + 58, cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 230, 255), 1)

    neu_y = by1 + box_h + 36
    neu_col = (80, 235, 110) if include_neutral else (130, 130, 145)
    draw_centered_text(
        frame,
        f"<  Include 'neutral' resting class: {'ON' if include_neutral else 'OFF'}  >",
        cx,
        neu_y,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        neu_col,
        1,
    )

    total_cls = num_classes + (1 if include_neutral else 0)
    presets_preview = ", ".join(DEFAULT_PRESET_NAMES[:num_classes])
    draw_centered_text(
        frame,
        f"Total: {total_cls} classes | Quick-Start presets: {presets_preview[:36]}",
        cx,
        neu_y + 28,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (190, 195, 210),
        1,
    )

    draw_hold_bar(frame, x1 + 40, y2 - 34, x2 - 40, y2 - 18, hold_progress, "HOLD -> QUICK START (PRESET EXPRESSIONS)")

    if has_joystick:
        footer = "[UP/DN] Classes | [LT/RT] Neutral | [MID] Name Expressions | [HOLD MID] Quick Start"
    else:
        footer = "[UP/DN] Classes | [LT/RT] Neutral | [ENTER] Name Expressions | [TAB] Quick Start | [Q] Quit"
    draw_footer(frame, footer)


def render_setup_name_ui(
    frame: np.ndarray,
    class_idx: int,
    total_expr_classes: int,
    existing_names: List[str],
    buffer_text: str,
    char_idx: int,
    hold_progress: float,
    has_joystick: bool,
    is_adding_new: bool = False,
):
    h, w = frame.shape[:2]
    draw_glass(frame, 0, 0, w, h, alpha=0.55, fill=12)

    card_w = min(590, w - 24)
    card_h = min(350, h - 56)
    x1 = (w - card_w) // 2
    y1 = (h - card_h - 18) // 2
    x2, y2 = x1 + card_w, y1 + card_h
    cx = w // 2

    draw_glass(frame, x1, y1, x2, y2, alpha=0.88, fill=20)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (80, 225, 255), 2)

    title = "ADD NEW EXPRESSION (LIVE)" if is_adding_new else f"NAME EXPRESSION {class_idx + 1} OF {total_expr_classes} (STEP 2/2)"
    draw_centered_text(frame, title, cx, y1 + 32, cv2.FONT_HERSHEY_DUPLEX, 0.62, (80, 225, 255), 1)

    if existing_names:
        draw_centered_text(frame, ("Named: " + ", ".join(existing_names[-5:]))[:64], cx, y1 + 56, cv2.FONT_HERSHEY_SIMPLEX, 0.44, (175, 215, 180), 1)

    tb_x1, tb_y1, tb_x2, tb_y2 = x1 + 36, y1 + 72, x2 - 36, y1 + 124
    cv2.rectangle(frame, (tb_x1, tb_y1), (tb_x2, tb_y2), (32, 36, 44), -1)
    cv2.rectangle(frame, (tb_x1, tb_y1), (tb_x2, tb_y2), (90, 240, 120), 2)
    blink = "_" if int(time.monotonic() * 2.4) % 2 == 0 else " "
    default_hint = DEFAULT_PRESET_NAMES[class_idx] if (not is_adding_new and class_idx < len(DEFAULT_PRESET_NAMES)) else f"expr_{len(existing_names) + 1}"
    shown = (buffer_text + blink) if buffer_text else f"(default: {default_hint})"
    txt_col = (245, 250, 245) if buffer_text else (130, 135, 145)
    cv2.putText(frame, shown, (tb_x1 + 14, tb_y1 + 36), cv2.FONT_HERSHEY_DUPLEX, 0.82, txt_col, 1, cv2.LINE_AA)

    wheel_y = y1 + 190
    draw_centered_text(
        frame,
        "Joystick Character Wheel (or type directly on Keyboard)",
        cx,
        wheel_y - 42,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (200, 205, 215),
        1,
    )

    n_alpha = len(CHAR_ALPHABET)
    slot_w = min(56, (card_w - 60) // 9)
    for offset in range(-4, 5):
        idx = (char_idx + offset) % n_alpha
        ch = CHAR_ALPHABET[idx]
        sx = cx + offset * slot_w
        if offset == 0:
            cv2.rectangle(frame, (sx - 24, wheel_y - 30), (sx + 24, wheel_y + 20), (45, 130, 75), -1)
            cv2.rectangle(frame, (sx - 24, wheel_y - 30), (sx + 24, wheel_y + 20), (90, 255, 130), 2)
            draw_centered_text(frame, ch.upper(), sx, wheel_y + 6, cv2.FONT_HERSHEY_DUPLEX, 0.95, (255, 255, 255), 2)
        else:
            fade = max(85, 210 - abs(offset) * 35)
            draw_centered_text(frame, ch.upper(), sx, wheel_y + 2, cv2.FONT_HERSHEY_SIMPLEX, 0.62, (fade, fade, fade), 1)

    hint_y = wheel_y + 52
    draw_centered_text(
        frame,
        "MID Tap: Append Char   |   LEFT: Backspace   |   RIGHT: Jump (A/J/S/0/_)",
        cx,
        hint_y,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (210, 220, 235),
        1,
    )
    draw_centered_text(
        frame,
        "HOLD MID (0.75s) or [ENTER]: Confirm Expression Name",
        cx,
        hint_y + 24,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (80, 240, 120),
        1,
    )

    draw_hold_bar(frame, x1 + 48, y2 - 30, x2 - 48, y2 - 14, hold_progress, "CONFIRMING EXPRESSION NAME...")

    if has_joystick:
        footer = "[UP/DN] Pick Char | [MID] Add Char | [HOLD MID] Confirm | [LT] Del | [RT] Jump"
    else:
        footer = "Type Name + [ENTER] Confirm | [UP/DN]+[TAB] Sim Stick | [BKSP] Del | [ESC] Cancel"
    draw_footer(frame, footer)


def render_recording_ui(
    frame: np.ndarray,
    class_name: str,
    class_idx: int,
    total_classes: int,
    accent_bgr: Tuple[int, int, int],
    rec_state: str,
    captured: int,
    target: int,
    face_detected: bool,
    flash_active: bool,
    hold_progress: float,
    is_boost: bool = False,
):
    h, w = frame.shape[:2]

    if flash_active:
        cv2.rectangle(frame, (3, 3), (w - 4, h - 4), (80, 255, 110), 6)
    elif rec_state == "RECORDING":
        b_col = (50, 60, 245) if face_detected else (0, 175, 255)
        cv2.rectangle(frame, (3, 3), (w - 4, h - 4), b_col, 3)

    card_w = min(440, w - 24)
    card_h = 126
    x0, y0 = 12, 12
    draw_glass(frame, x0, y0, x0 + card_w, y0 + card_h, alpha=0.80)
    cv2.rectangle(frame, (x0, y0), (x0 + 6, y0 + card_h), accent_bgr, -1)

    prefix = "BOOST:" if is_boost else f"EXPR {class_idx + 1}/{total_classes}:"
    cv2.putText(
        frame, f"{prefix} {class_name.upper()}", (x0 + 18, y0 + 28),
        cv2.FONT_HERSHEY_DUPLEX, 0.66, accent_bgr, 1, cv2.LINE_AA,
    )

    st_col = (70, 85, 255) if rec_state == "RECORDING" else (255, 200, 60)
    cv2.circle(frame, (x0 + 24, y0 + 49), 5, st_col, -1, cv2.LINE_AA)
    neu_tip = "  (Relaxed resting face)" if class_name.lower() in NEUTRAL_CLASS_NAMES else ""
    cv2.putText(
        frame, f"{rec_state}{neu_tip}", (x0 + 36, y0 + 54),
        cv2.FONT_HERSHEY_SIMPLEX, 0.49, st_col, 1, cv2.LINE_AA,
    )

    bar_x1, bar_x2, bar_y1, bar_y2 = x0 + 18, x0 + card_w - 18, y0 + 68, y0 + 84
    cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), (55, 55, 55), -1)
    fx = bar_x1 + int((bar_x2 - bar_x1) * min(1.0, captured / max(1, target)))
    if fx > bar_x1:
        cv2.rectangle(frame, (bar_x1, bar_y1), (fx, bar_y2), accent_bgr, -1)

    face_txt = "Face: DETECTED" if face_detected else "Face: NOT FOUND!"
    face_col = (90, 235, 110) if face_detected else (60, 145, 255)
    cv2.putText(frame, f"Captured: {captured}/{target}", (x0 + 18, y0 + 108), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(frame, face_txt, (x0 + card_w - 175, y0 + 108), cv2.FONT_HERSHEY_SIMPLEX, 0.48, face_col, 1, cv2.LINE_AA)

    hint = ""
    if not face_detected:
        hint = "NO FACE DETECTED - Look toward camera (capture paused automatically)"
        h_col = (0, 175, 255)
    elif rec_state == "PREVIEW":
        hint = f"Make '{class_name}' expression -> Press [MID] or [S] to Record"
        h_col = st_col
    else:
        h_col = st_col

    if hint:
        bw = min(w - 30, 560)
        cx1, cy1 = (w - bw) // 2, h - 90
        draw_glass(frame, cx1, cy1, cx1 + bw, cy1 + 44, alpha=0.82)
        cv2.rectangle(frame, (cx1, cy1), (cx1 + bw, cy1 + 44), h_col, 1)
        draw_centered_text(frame, hint, w // 2, cy1 + 28, cv2.FONT_HERSHEY_SIMPLEX, 0.47, (245, 245, 245), 1)

    draw_hold_bar(frame, w // 2 - 180, h - 116, w // 2 + 180, h - 100, hold_progress, "HOLD -> TRAIN NOW")
    draw_footer(frame, "[MID/S] Rec/Pause | [UP/SPC] Snap | [LT/R] Redo | [RT/N] Next | [HOLD/T] Train Now")


def render_inference_ui(
    frame: np.ndarray,
    result: dict,
    head: FERLinearHead,
    palette: Dict[str, Tuple[int, int, int]],
    cam_fps: float,
    conf_threshold: float,
    show_mesh: bool,
    show_bbox: bool,
    mirror_preview: bool,
    toast_text: str,
    hold_progress: float,
):
    h, w = frame.shape[:2]
    face_ok = result["face_detected"]
    disp_label = result["display_label"]
    conf = result["confidence"]
    probs = result["probs"]
    bbox = result["bbox"]
    lms = result["landmarks_norm_xy"]
    latency_ms = result["latency_ms"]
    is_unknown = result["is_unknown"]
    is_neutral = result["is_neutral"]
    top_aus = result["top_aus"]

    if not face_ok:
        primary_col = (130, 135, 145)
    elif is_unknown:
        primary_col = (0, 175, 255)
    elif is_neutral:
        primary_col = (165, 170, 180)
    else:
        primary_col = palette.get(disp_label, (80, 230, 120))

    # 1. Face Mesh Contours Overlay
    if face_ok and show_mesh and lms is not None:
        draw_face_mesh_fast(frame, lms, accent_bgr=primary_col, mirror=mirror_preview)

    # 2. Top-left Dashboard dimensions
    labels = head.class_names
    num_shown = min(5, len(labels))
    card_w = min(355, int(w * 0.56))
    card_h = 116 + num_shown * 23
    x0, y0 = 12, 12

    # 3. Face Bounding Box + Floating Tag
    if face_ok and show_bbox and bbox is not None:
        bx1, by1, bx2, by2 = bbox
        if mirror_preview:
            bx1, bx2 = w - bx2, w - bx1
        draw_corner_brackets(frame, (bx1, by1, bx2, by2), primary_col)
        tag = f"UNKNOWN ({result['raw_label']}?)" if is_unknown else f"{disp_label.upper()} {conf:.0f}%"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_DUPLEX, 0.54, 1)
        tx1, ty1 = bx1, max(4, by1 - th - 12)
        if tx1 < (x0 + card_w + 8) and ty1 < (y0 + card_h + 8):
            tx1 = max(bx1, bx2 - tw - 16)
            if tx1 < (x0 + card_w + 8) and ty1 < (y0 + card_h + 8):
                ty1 = min(h - 36 - th - 10, by2 + 4)
        cv2.rectangle(frame, (tx1, ty1), (min(w - 4, tx1 + tw + 16), ty1 + th + 10), primary_col, -1)
        cv2.putText(frame, tag, (tx1 + 8, ty1 + th + 4), cv2.FONT_HERSHEY_DUPLEX, 0.54, (15, 15, 15), 1, cv2.LINE_AA)

    # 4. Top-left Glass Dashboard
    draw_glass(frame, x0, y0, x0 + card_w, y0 + card_h, alpha=0.78)
    cv2.rectangle(frame, (x0, y0), (x0 + card_w, y0 + card_h), primary_col, 1, cv2.LINE_AA)

    if not face_ok:
        hdr = "NO FACE DETECTED"
    elif is_unknown:
        hdr = f"UNKNOWN ({result['raw_label']}?)"
    else:
        hdr = f"{disp_label.upper()} ({conf:.1f}%)"
    cv2.putText(frame, hdr, (x0 + 12, y0 + 27), cv2.FONT_HERSHEY_DUPLEX, 0.58, primary_col, 1, cv2.LINE_AA)

    thr_str = "OFF" if conf_threshold <= 0.0 else f"{conf_threshold * 100:.0f}%"
    cv2.putText(
        frame,
        f"Cam {cam_fps:.0f}FPS | MP {latency_ms:.1f}ms | Rej:{thr_str}",
        (x0 + 12, y0 + 47),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (210, 210, 215),
        1,
        cv2.LINE_AA,
    )
    val_str = f"Val:{head.val_acc:.0f}%" if head.val_acc is not None else "Few-Shot"
    cv2.putText(
        frame,
        f"zDist:{result['z_dist']:.2f} | {val_str} | Train:{head.train_time_sec * 1000:.0f}ms",
        (x0 + 12, y0 + 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (170, 200, 215),
        1,
        cv2.LINE_AA,
    )

    # Top-3 driving facial blendshapes (AU explainability)
    if face_ok and top_aus:
        au_str = "AU: " + " | ".join(f"{_short_au_name(n)[:11]}:{v:.2f}" for n, v in top_aus[:2])
    else:
        au_str = f"Features: {head.feature_mode}"
    cv2.putText(frame, au_str[:46], (x0 + 12, y0 + 83), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (190, 235, 200), 1, cv2.LINE_AA)

    # Probability bars
    if len(probs) == len(labels):
        order = np.argsort(probs)[::-1][:num_shown]
        bar_max_w = card_w - 144
        for rank, idx in enumerate(order):
            lbl = labels[idx]
            p_val = float(probs[idx])
            n_f = head.num_frames_per_class.get(lbl, 0)
            c_bgr = palette.get(lbl, (200, 200, 200))
            ry = y0 + 106 + rank * 23

            cv2.putText(
                frame,
                f"{lbl[:9]:9s}[{n_f:2d}]",
                (x0 + 10, ry),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.41,
                (245, 245, 245) if rank == 0 else (175, 175, 180),
                1,
                cv2.LINE_AA,
            )
            bx1 = x0 + 124
            cv2.rectangle(frame, (bx1, ry - 10), (bx1 + bar_max_w, ry + 3), (50, 50, 55), -1)
            fw = max(2, int(bar_max_w * np.clip(p_val, 0.0, 1.0)))
            cv2.rectangle(frame, (bx1, ry - 10), (bx1 + fw, ry + 3), c_bgr, -1)
            cv2.putText(frame, f"{p_val * 100:3.0f}%", (bx1 + bar_max_w - 34, ry), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (255, 255, 255), 1, cv2.LINE_AA)

    if toast_text:
        tw_box = min(w - 30, 560)
        tx1, ty1 = (w - tw_box) // 2, h - 76
        draw_glass(frame, tx1, ty1, tx1 + tw_box, ty1 + 36, alpha=0.84, fill=22)
        cv2.rectangle(frame, (tx1, ty1), (tx1 + tw_box, ty1 + 36), (80, 240, 110), 1)
        draw_centered_text(frame, toast_text, w // 2, ty1 + 23, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 255, 235), 1)

    draw_hold_bar(frame, w // 2 - 170, h - 104, w // 2 + 170, h - 88, hold_progress, "HOLD -> RETRAIN MODEL NOW")
    draw_footer(frame, "[MID/+] Boost/Add Expr | [HOLD/T] Retrain | [LT/RT] Rej Thr | [UP/B/F] View | [Q] Quit")


def render_boost_select_ui(
    frame: np.ndarray,
    options: List[str],
    counts: Dict[str, int],
    selected_idx: int,
    palette: Dict[str, Tuple[int, int, int]],
):
    h, w = frame.shape[:2]
    draw_glass(frame, 0, 0, w, h, alpha=0.55, fill=10)

    row_h = 34
    max_visible = max(4, (h - 160) // row_h)
    start_idx = 0
    if len(options) > max_visible:
        start_idx = max(0, min(selected_idx - max_visible // 2, len(options) - max_visible))
    visible = options[start_idx : start_idx + max_visible]

    card_w = min(450, w - 36)
    card_h = 92 + len(visible) * row_h
    x1, y1 = (w - card_w) // 2, (h - card_h - 14) // 2
    x2, y2 = x1 + card_w, y1 + card_h

    draw_glass(frame, x1, y1, x2, y2, alpha=0.90, fill=20)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (80, 230, 255), 2)
    draw_centered_text(frame, "BOOST EXPRESSION OR ADD NEW", w // 2, y1 + 32, cv2.FONT_HERSHEY_DUPLEX, 0.60, (80, 230, 255), 1)
    draw_centered_text(frame, "Select an expression to capture extra samples", w // 2, y1 + 54, cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 205, 215), 1)

    for vis_pos, opt in enumerate(visible):
        idx = start_idx + vis_pos
        ry1 = y1 + 68 + vis_pos * row_h
        ry2 = ry1 + row_h - 4
        is_sel = idx == selected_idx
        is_add = opt == "__ADD_NEW__"
        if is_sel:
            cv2.rectangle(frame, (x1 + 16, ry1), (x2 - 16, ry2), (45, 110, 75), -1)
            cv2.rectangle(frame, (x1 + 16, ry1), (x2 - 16, ry2), (90, 255, 130), 1)

        if is_add:
            label = "+ ADD BRAND-NEW EXPRESSION..."
            col = (90, 255, 150) if is_sel else (110, 220, 140)
        else:
            label = f"{opt}   ({counts.get(opt, 0)} frames)"
            col = (255, 255, 255) if is_sel else palette.get(opt, (210, 210, 210))

        cv2.putText(frame, ("> " if is_sel else "  ") + label, (x1 + 28, ry1 + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 1, cv2.LINE_AA)

    draw_footer(frame, "[UP/DN] Select | [MID/ENTER] Capture & Retrain | [LT/ESC] Cancel")


# ---------------------------------------------------------------------------
# Camera & Helper Utilities
# ---------------------------------------------------------------------------
def stop_camera_safely(cam):
    for method_name in ("stop", "close"):
        fn = getattr(cam, method_name, None)
        if callable(fn):
            try:
                fn()
            except Exception:
                pass


def save_frame_jpeg(bgr_frame: np.ndarray, dataset_dir: str, class_name: str, counter: int):
    folder = os.path.join(dataset_dir, "train", class_name)
    os.makedirs(folder, exist_ok=True)
    ts = datetime.now().strftime("%H%M%S")
    cv2.imwrite(os.path.join(folder, f"{class_name}_{ts}_{counter:04d}.jpg"), bgr_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])


def sanitize_name(raw: str, existing: List[str], fallback: str) -> str:
    clean = "".join(c for c in raw.strip().lower().replace(" ", "_") if c in CHAR_ALPHABET)
    if not clean:
        clean = fallback
    base = clean
    suffix = 2
    while clean in existing:
        clean = f"{base}_{suffix}"
        suffix += 1
    return clean


# ---------------------------------------------------------------------------
# Main Interactive Application
# ---------------------------------------------------------------------------
def main():
    default_rot, default_low_light = load_sensehat_defaults()

    parser = argparse.ArgumentParser(
        description="Live On-Device FER (MediaPipe) Record -> Train -> Recognize Demo for Raspberry Pi 5 + Sense HAT."
    )
    parser.add_argument("--classes", nargs="+", default=None, help="Optional expression list to skip setup wizard")
    parser.add_argument(
        "--neutral",
        dest="include_neutral",
        action="store_true",
        default=True,
        help="Include 'neutral' resting expression by default (default: ON)",
    )
    parser.add_argument("--no-neutral", dest="include_neutral", action="store_false", help="Disable default 'neutral' class")
    parser.add_argument(
        "--features",
        choices=["blendshapes", "landmarks", "hybrid"],
        default="blendshapes",
        help="Facial feature set (default: blendshapes [52-D ARKit, fastest & highest accuracy])",
    )
    parser.add_argument("-n", "--num-images", type=int, default=DEFAULT_IMAGES_PER_CLASS, help="Frames per expression (default: 25)")
    parser.add_argument("--boost-images", type=int, default=DEFAULT_BOOST_IMAGES, help="Extra frames per live boost (default: 10)")
    parser.add_argument("--interval", type=float, default=DEFAULT_CAPTURE_INTERVAL, help="Auto-capture interval in seconds (default: 0.30)")
    parser.add_argument("--conf-threshold", type=float, default=DEFAULT_CONF_THRESHOLD, help="Initial Unknown rejection threshold (0=OFF, default: 0.55)")
    parser.add_argument("--landmarker", type=str, default=DEFAULT_LANDMARKER_PATH, help="Path to MediaPipe face_landmarker.task")
    parser.add_argument("--output-dir", type=str, default=DEFAULT_MODELS_DIR, help="Output directory for saved .fer_head.npz models")
    parser.add_argument("--save-dataset", action="store_true", help="Also save captured JPEGs under FER_mediapipe/data/")
    parser.add_argument("--cam-index", type=int, default=0, help="OpenCV webcam index on laptop/macOS (default: 0)")
    parser.add_argument("--raspi", action="store_true", help="Force Raspberry Pi Picamera2 mode")
    parser.add_argument("--laptop", action="store_true", help="Force Laptop/macOS OpenCV webcam mode")
    parser.add_argument("--swap-rb", action="store_true", help="Swap Red/Blue channels if colors look inverted")
    parser.add_argument("--no-mirror", action="store_true", help="Disable mirrored selfie preview")
    parser.add_argument("--sense-rotation", type=int, choices=[0, 90, 180, 270], default=default_rot, help=f"Sense HAT rotation (default: {default_rot})")
    parser.add_argument("--no-sensehat", action="store_true", help="Disable Sense HAT LEDs and joystick")
    args = parser.parse_args()

    on_raspi = detect_raspberry_pi()
    if args.raspi:
        on_raspi = True
    elif args.laptop:
        on_raspi = False

    sense_enabled = on_raspi and (not args.no_sensehat)

    print("=====================================================================")
    print(" 😊 FER MEDIAPIPE LIVE: RECORD -> ON-DEVICE TRAIN -> RECOGNIZE (PI 5)")
    print("=====================================================================")
    print(f" 🖥️  Platform   : {'Raspberry Pi (Picamera2)' if on_raspi else 'Laptop / macOS (OpenCV Webcam)'}")
    print(f" 🧬 Features   : {args.features} (MediaPipe FaceLandmarker)")
    print(f" 📸 Capture    : {args.num_images} frames/expr @ {args.interval:.2f}s | Boost: +{args.boost_images}")
    print("=====================================================================")

    # 1. Initialize Sense HAT LEDs, Dual Input Controller & MediaPipe FaceLandmarker
    sense_led = AsyncSenseHatLED(enabled=sense_enabled, rotation=args.sense_rotation, low_light=default_low_light)
    inputs = DualInputController(sense_enabled=sense_enabled, rotation=args.sense_rotation)
    extractor = FaceFeatureExtractor(landmarker_path=args.landmarker, feature_mode=args.features)
    fer_worker = AsyncFERWorker(extractor=extractor, ema_alpha=0.65)

    # 2. Initialize Camera
    res_key = "large" if on_raspi else "highres"
    cam_config = CameraConfig(FPS=30, resolution=res_key)
    cam = PICamera(recording_res=cam_config.resolution) if on_raspi else CVCamera(recording_res=cam_config.resolution, index_cam=args.cam_index)
    cam.start()

    if not on_raspi:
        got_frame = False
        for _ in range(15):
            if cam.read_frame() is not None:
                got_frame = True
                break
            time.sleep(0.05)
        if not got_frame and args.cam_index == 0:
            stop_camera_safely(cam)
            cam = CVCamera(recording_res=cam_config.resolution, index_cam=1)
            cam.start()
            for _ in range(15):
                if cam.read_frame() is not None:
                    got_frame = True
                    break
                time.sleep(0.05)
        if not got_frame:
            print("❌ Could not read frames from webcam. Check permissions or --cam-index.")
            fer_worker.stop()
            extractor.close()
            stop_camera_safely(cam)
            inputs.stop()
            sys.exit(1)

    window_title = "FER MediaPipe Live Personalization"
    # Mirror preview by default for faces (natural mirror UX when making facial expressions!)
    mirror_preview = not args.no_mirror

    dataset_dir = os.path.join(PROJECT_DIR, "data", f"live_fer_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    saved_counters: Dict[str, int] = {}

    # -----------------------------------------------------------------------
    # Application State
    # -----------------------------------------------------------------------
    num_expr_classes = DEFAULT_NUM_CLASSES
    include_neutral = bool(args.include_neutral)
    classes: List[str] = []
    class_features: Dict[str, List[np.ndarray]] = {}
    palette: Dict[str, Tuple[int, int, int]] = {}

    if args.classes:
        for idx_c, raw_c in enumerate(args.classes):
            fb = DEFAULT_PRESET_NAMES[idx_c] if idx_c < len(DEFAULT_PRESET_NAMES) else f"expr_{idx_c + 1}"
            classes.append(sanitize_name(raw_c, classes, fb))
        if include_neutral and not any(c.lower() in NEUTRAL_CLASS_NAMES for c in classes):
            classes.append("neutral")
        if len(classes) < 2:
            print("❌ Provide at least 2 expression classes.")
            fer_worker.stop()
            extractor.close()
            stop_camera_safely(cam)
            inputs.stop()
            sys.exit(1)
        palette = build_palette(classes)
        app_state = "RECORDING"
    else:
        app_state = "SETUP_COUNT"

    name_idx = 0
    name_buffer = ""
    char_idx = 0
    adding_new_live = False

    rec_class_idx = 0
    rec_mode = "PREVIEW"
    rec_captured = 0
    rec_target = max(4, args.num_images)
    rec_last_snap = 0.0
    rec_last_seq = -1
    rec_flash_until = 0.0
    is_boost_capture = False
    boost_target_class = ""

    head: Optional[FERLinearHead] = None
    conf_threshold = float(args.conf_threshold)
    show_mesh = True
    show_bbox = True
    toast_text = ""
    toast_until = 0.0
    boost_sel_idx = 0
    ready_banner_until = 0.0

    fps_t0 = time.perf_counter()
    fps_frames = 0
    cam_fps = 30.0
    fps_wait_ms = max(1, int(1000 / cam_config.FPS))

    def begin_recording_class(cls_name: str, target_count: int, is_boost: bool = False):
        nonlocal rec_mode, rec_captured, rec_target, is_boost_capture, boost_target_class, rec_last_snap, rec_last_seq
        is_boost_capture = is_boost
        boost_target_class = cls_name
        rec_captured = 0
        rec_target = target_count
        rec_mode = "RECORDING" if is_boost else "PREVIEW"
        rec_last_snap = time.perf_counter() - args.interval if is_boost else 0.0
        rec_last_seq = -1
        if not is_boost:
            class_features[cls_name] = []
        else:
            class_features.setdefault(cls_name, [])
        fer_worker.set_head(None)
        print(f"📸 {'Boosting' if is_boost else 'Recording'} expression '{cls_name}' (target: {target_count} face frames)")

    def run_training_and_enter_inference():
        nonlocal app_state, head, palette, toast_text, toast_until, ready_banner_until
        valid = {c: v for c, v in class_features.items() if len(v) > 0}
        if len(valid) < 2:
            toast_text = "Need at least 2 expressions with detected faces!"
            toast_until = time.perf_counter() + 3.0
            app_state = "RECORDING"
            return

        head = train_fer_head(
            class_features=valid,
            feature_mode=args.features,
            feature_names=extractor.blendshape_names,
            reg_c=1.0,
            conf_threshold=conf_threshold,
            ood_dist_threshold=DEFAULT_OOD_THRESHOLD,
        )
        palette = build_palette(head.class_names)
        saved = head.save(output_dir=args.output_dir, model_key="FER_MediaPipe_Live")

        val_txt = f"Val Acc: {head.val_acc:.1f}%" if head.val_acc is not None else f"Method: {head.method}"
        print(
            f"✅ Adapted {len(head.class_names)} expressions ({head.class_names}) in "
            f"{head.train_time_sec * 1000:.1f} ms | {val_txt} -> {saved['head_path']}"
        )

        fer_worker.set_head(head)
        fer_worker.set_thresholds(conf_threshold, True)
        sense_led.show_glyph("OK", (0, 220, 70))
        toast_text = f"Trained in {head.train_time_sec * 1000:.0f}ms | {val_txt} | Saved .fer_head.npz"
        toast_until = time.perf_counter() + 4.0
        ready_banner_until = time.perf_counter() + 1.0
        app_state = "LIVE_INFERENCE"

    if app_state == "RECORDING":
        begin_recording_class(classes[0], max(4, args.num_images), is_boost=False)

    # -----------------------------------------------------------------------
    # Main Interactive Event Loop
    # -----------------------------------------------------------------------
    try:
        while True:
            raw_frame = cam.read_frame()
            if raw_frame is None:
                time.sleep(0.02)
                continue

            bgr_raw = cv2.cvtColor(raw_frame, cv2.COLOR_RGB2BGR) if args.swap_rb else raw_frame
            rgb_raw = cv2.cvtColor(bgr_raw, cv2.COLOR_BGR2RGB)
            display_frame = cv2.flip(bgr_raw, 1) if mirror_preview else bgr_raw.copy()

            # Submit latest RGB frame to non-blocking MediaPipe worker during recording & inference
            if app_state in ("RECORDING", "LIVE_INFERENCE"):
                fer_worker.submit_rgb(rgb_raw)
            res = fer_worker.get_result()

            now = time.perf_counter()
            fps_frames += 1
            if (now - fps_t0) >= 0.5:
                cam_fps = fps_frames / (now - fps_t0)
                fps_t0 = now
                fps_frames = 0

            hold_prog = inputs.get_middle_hold_progress()
            events = inputs.poll_events(wait_ms=fps_wait_ms)

            # ===================== STATE 1: SETUP_COUNT =====================
            if app_state == "SETUP_COUNT":
                sense_led.show_glyph(str(num_expr_classes), (0, 180, 255))
                render_setup_count_ui(display_frame, num_expr_classes, include_neutral, hold_prog, inputs.has_joystick)
                cv2.imshow(window_title, display_frame)

                for ev_type, ev_val in events:
                    if ev_type == "escape" or (ev_type == "char" and ev_val and ev_val.lower() == "q"):
                        return
                    elif ev_type == "dir" and ev_val == "up":
                        num_expr_classes = min(MAX_CLASSES, num_expr_classes + 1)
                    elif ev_type == "dir" and ev_val == "down":
                        num_expr_classes = max(MIN_CLASSES, num_expr_classes - 1)
                    elif ev_type == "dir" and ev_val in ("left", "right"):
                        include_neutral = not include_neutral
                    elif ev_type == "char" and ev_val and ev_val.lower() in ("n", "b"):
                        include_neutral = not include_neutral
                    elif ev_type == "char" and ev_val and ev_val.isdigit():
                        d = int(ev_val)
                        if MIN_CLASSES <= d <= MAX_CLASSES:
                            num_expr_classes = d
                    elif ev_type in ("middle_short", "kbd_enter"):
                        classes = []
                        class_features.clear()
                        name_idx = 0
                        name_buffer = ""
                        char_idx = 0
                        adding_new_live = False
                        app_state = "SETUP_NAMES"
                        break
                    elif ev_type == "middle_long":
                        classes = list(DEFAULT_PRESET_NAMES[:num_expr_classes])
                        if include_neutral and not any(c.lower() in NEUTRAL_CLASS_NAMES for c in classes):
                            classes.append("neutral")
                        class_features.clear()
                        palette = build_palette(classes)
                        rec_class_idx = 0
                        begin_recording_class(classes[0], max(4, args.num_images), is_boost=False)
                        app_state = "RECORDING"
                        break

            # ===================== STATE 2: SETUP_NAMES =====================
            elif app_state == "SETUP_NAMES":
                sel_char = CHAR_ALPHABET[char_idx]
                sense_led.show_glyph(sel_char.upper(), (80, 220, 255), progress=hold_prog if hold_prog > 0.05 else None, bar_rgb=(0, 230, 80))
                render_setup_name_ui(
                    frame=display_frame,
                    class_idx=name_idx,
                    total_expr_classes=num_expr_classes,
                    existing_names=classes,
                    buffer_text=name_buffer,
                    char_idx=char_idx,
                    hold_progress=hold_prog,
                    has_joystick=inputs.has_joystick,
                    is_adding_new=adding_new_live,
                )
                cv2.imshow(window_title, display_frame)

                def _confirm_name():
                    nonlocal name_idx, name_buffer, char_idx, app_state, rec_class_idx, palette, adding_new_live
                    fb = DEFAULT_PRESET_NAMES[name_idx] if (not adding_new_live and name_idx < len(DEFAULT_PRESET_NAMES)) else f"expr_{len(classes) + 1}"
                    final_name = sanitize_name(name_buffer, classes, fb)
                    classes.append(final_name)
                    sense_led.show_glyph("OK", (0, 220, 70))
                    print(f"🏷️  Confirmed expression name: '{final_name}'")
                    name_buffer = ""
                    char_idx = 0

                    if adding_new_live:
                        adding_new_live = False
                        palette = build_palette(classes)
                        begin_recording_class(final_name, max(6, args.num_images), is_boost=True)
                        app_state = "RECORDING"
                    else:
                        name_idx += 1
                        if name_idx >= num_expr_classes:
                            if include_neutral and not any(c.lower() in NEUTRAL_CLASS_NAMES for c in classes):
                                classes.append("neutral")
                            palette = build_palette(classes)
                            rec_class_idx = 0
                            begin_recording_class(classes[0], max(4, args.num_images), is_boost=False)
                            app_state = "RECORDING"

                for ev_type, ev_val in events:
                    if ev_type == "escape":
                        if adding_new_live and head is not None:
                            adding_new_live = False
                            fer_worker.set_head(head)
                            app_state = "LIVE_INFERENCE"
                            break
                        return
                    elif ev_type == "dir" and ev_val == "up":
                        char_idx = (char_idx - 1) % len(CHAR_ALPHABET)
                    elif ev_type == "dir" and ev_val == "down":
                        char_idx = (char_idx + 1) % len(CHAR_ALPHABET)
                    elif ev_type == "dir" and ev_val == "left":
                        name_buffer = name_buffer[:-1]
                    elif ev_type == "dir" and ev_val == "right":
                        nxt = [j for j in CHAR_GROUP_JUMPS if j > char_idx]
                        char_idx = nxt[0] if nxt else CHAR_GROUP_JUMPS[0]
                    elif ev_type == "backspace":
                        name_buffer = name_buffer[:-1]
                    elif ev_type == "middle_short":
                        if len(name_buffer) < 18:
                            name_buffer += CHAR_ALPHABET[char_idx]
                    elif ev_type in ("middle_long", "kbd_enter"):
                        _confirm_name()
                        break
                    elif ev_type == "char" and ev_val:
                        ch = "_" if ev_val == " " else ev_val.lower()
                        if ch in CHAR_ALPHABET and len(name_buffer) < 18:
                            name_buffer += ch
                            char_idx = CHAR_ALPHABET.index(ch)

            # ===================== STATE 3: RECORDING =====================
            elif app_state == "RECORDING":
                cur_cls = boost_target_class if is_boost_capture else classes[rec_class_idx]
                accent = palette.get(cur_cls, (80, 230, 60))
                face_ok = res["face_detected"] and (res["features"] is not None)

                # Draw live face mesh during recording so user sees tracking quality immediately
                if face_ok and res["landmarks_norm_xy"] is not None:
                    draw_face_mesh_fast(display_frame, res["landmarks_norm_xy"], accent_bgr=accent, mirror=mirror_preview)

                # Auto-capture gated cleanly on fresh face detection
                if (
                    rec_mode == "RECORDING"
                    and face_ok
                    and res["seq"] != rec_last_seq
                    and (now - rec_last_snap) >= args.interval
                ):
                    class_features.setdefault(cur_cls, []).append(res["features"].copy())
                    rec_captured += 1
                    rec_last_snap = now
                    rec_last_seq = res["seq"]
                    rec_flash_until = now + 0.12
                    if args.save_dataset:
                        cnt = saved_counters.get(cur_cls, 0) + 1
                        saved_counters[cur_cls] = cnt
                        save_frame_jpeg(bgr_raw, dataset_dir, cur_cls, cnt)

                prog = rec_captured / max(1, rec_target)
                if rec_mode == "RECORDING":
                    led_col = (210, 30, 30) if face_ok else (190, 120, 0)
                    sense_led.show_glyph(str(min(9, rec_class_idx + 1)), led_col, progress=prog, bar_rgb=(0, 220, 80))
                else:
                    sense_led.show_glyph(str(min(9, rec_class_idx + 1)), (30, 110, 220), progress=prog, bar_rgb=(200, 180, 40))

                render_recording_ui(
                    frame=display_frame,
                    class_name=cur_cls,
                    class_idx=rec_class_idx,
                    total_classes=len(classes),
                    accent_bgr=accent,
                    rec_state=rec_mode,
                    captured=rec_captured,
                    target=rec_target,
                    face_detected=face_ok,
                    flash_active=(now < rec_flash_until),
                    hold_progress=hold_prog,
                    is_boost=is_boost_capture,
                )
                cv2.imshow(window_title, display_frame)

                advance_class = rec_captured >= rec_target

                for ev_type, ev_val in events:
                    if ev_type == "escape" or (ev_type == "char" and ev_val and ev_val.lower() == "q"):
                        if is_boost_capture and head is not None:
                            is_boost_capture = False
                            fer_worker.set_head(head)
                            app_state = "LIVE_INFERENCE"
                            break
                        return
                    elif ev_type in ("middle_short", "kbd_enter") or (ev_type == "char" and ev_val and ev_val.lower() in ("s", "p")):
                        if rec_mode == "RECORDING":
                            rec_mode = "PREVIEW"
                        else:
                            rec_mode = "RECORDING"
                            rec_last_snap = now - args.interval
                    elif (ev_type == "dir" and ev_val == "up") or (ev_type == "char" and ev_val == " "):
                        if face_ok:
                            class_features.setdefault(cur_cls, []).append(res["features"].copy())
                            rec_captured += 1
                            rec_last_snap = now
                            rec_last_seq = res["seq"]
                            rec_flash_until = now + 0.14
                            if args.save_dataset:
                                cnt = saved_counters.get(cur_cls, 0) + 1
                                saved_counters[cur_cls] = cnt
                                save_frame_jpeg(bgr_raw, dataset_dir, cur_cls, cnt)
                            if rec_captured >= rec_target:
                                advance_class = True
                    elif (ev_type == "dir" and ev_val == "left") or (ev_type == "char" and ev_val and ev_val.lower() == "r"):
                        if not is_boost_capture:
                            class_features[cur_cls] = []
                        rec_captured = 0
                        rec_mode = "PREVIEW"
                        print(f"🔄 Redoing capture for '{cur_cls}'")
                    elif (ev_type == "dir" and ev_val == "right") or (ev_type == "char" and ev_val and ev_val.lower() == "n"):
                        if rec_captured >= 2 or is_boost_capture:
                            advance_class = True
                    elif ev_type == "middle_long" or (ev_type == "char" and ev_val and ev_val.lower() == "t"):
                        run_training_and_enter_inference()
                        advance_class = False
                        break
                    elif ev_type == "char" and ev_val and ev_val.lower() == "m":
                        mirror_preview = not mirror_preview

                if advance_class and app_state == "RECORDING":
                    sense_led.show_glyph("OK", (0, 220, 70))
                    if is_boost_capture:
                        is_boost_capture = False
                        run_training_and_enter_inference()
                    else:
                        rec_class_idx += 1
                        if rec_class_idx >= len(classes):
                            run_training_and_enter_inference()
                        else:
                            begin_recording_class(classes[rec_class_idx], max(4, args.num_images), is_boost=False)

            # ===================== STATE 4: LIVE_INFERENCE =====================
            elif app_state == "LIVE_INFERENCE":
                assert head is not None

                # Update Sense HAT LEDs (8x8 Emoticon if matched, else color/glyph!)
                if now >= ready_banner_until:
                    if not res["face_detected"]:
                        sense_led.set_solid((0, 0, 0))
                    elif res["is_unknown"]:
                        sense_led.show_glyph("?", (200, 120, 0))
                    else:
                        emo_png = resolve_emoticon_for_label(res["display_label"])
                        if emo_png is not None:
                            sense_led.show_emoticon(emo_png)
                        else:
                            c_bgr = palette.get(res["display_label"], (0, 200, 100))
                            sense_led.show_glyph(res["display_label"][0].upper(), bgr_to_rgb(c_bgr, scale=0.9))

                active_toast = toast_text if now < toast_until else ""
                render_inference_ui(
                    frame=display_frame,
                    result=res,
                    head=head,
                    palette=palette,
                    cam_fps=cam_fps,
                    conf_threshold=conf_threshold,
                    show_mesh=show_mesh,
                    show_bbox=show_bbox,
                    mirror_preview=mirror_preview,
                    toast_text=active_toast,
                    hold_progress=hold_prog,
                )
                cv2.imshow(window_title, display_frame)

                for ev_type, ev_val in events:
                    if ev_type == "escape" or (ev_type == "char" and ev_val and ev_val.lower() == "q"):
                        return
                    elif ev_type in ("middle_short", "kbd_enter") or (ev_type == "char" and ev_val in ("+", "=")):
                        boost_sel_idx = 0
                        app_state = "BOOST_SELECT"
                        break
                    elif ev_type == "middle_long" or (ev_type == "char" and ev_val and ev_val.lower() == "t"):
                        run_training_and_enter_inference()
                        break
                    elif (ev_type == "dir" and ev_val == "left") or (ev_type == "char" and ev_val == "["):
                        conf_threshold = 0.0 if conf_threshold <= 0.40 else round(conf_threshold - 0.05, 2)
                        fer_worker.set_thresholds(conf_threshold, True)
                        toast_text = f"Unknown Rejection Threshold: {'OFF' if conf_threshold == 0 else f'{conf_threshold * 100:.0f}%'}"
                        toast_until = now + 2.0
                    elif (ev_type == "dir" and ev_val == "right") or (ev_type == "char" and ev_val == "]"):
                        conf_threshold = 0.40 if conf_threshold == 0.0 else min(0.85, round(conf_threshold + 0.05, 2))
                        fer_worker.set_thresholds(conf_threshold, True)
                        toast_text = f"Unknown Rejection Threshold: {conf_threshold * 100:.0f}%"
                        toast_until = now + 2.0
                    elif ev_type == "dir" and ev_val == "up":
                        # Cycle overlay: Mesh+BBox -> BBox Only -> Clean
                        if show_mesh and show_bbox:
                            show_mesh, show_bbox = False, True
                        elif not show_mesh and show_bbox:
                            show_mesh, show_bbox = False, False
                        else:
                            show_mesh, show_bbox = True, True
                    elif ev_type == "dir" and ev_val == "down":
                        mirror_preview = not mirror_preview
                    elif ev_type == "char" and ev_val:
                        c_low = ev_val.lower()
                        if c_low == "b":
                            show_bbox = not show_bbox
                        elif c_low == "f":
                            show_mesh = not show_mesh
                        elif c_low == "m":
                            mirror_preview = not mirror_preview

            # ===================== STATE 5: BOOST_SELECT =====================
            elif app_state == "BOOST_SELECT":
                assert head is not None
                options = list(head.class_names) + ["__ADD_NEW__"]
                boost_sel_idx = boost_sel_idx % len(options)
                sym = "+" if options[boost_sel_idx] == "__ADD_NEW__" else str(min(9, boost_sel_idx + 1))
                sense_led.show_glyph(sym, (80, 230, 255))

                render_boost_select_ui(display_frame, options, head.num_frames_per_class, boost_sel_idx, palette)
                cv2.imshow(window_title, display_frame)

                for ev_type, ev_val in events:
                    if ev_type == "escape" or (ev_type == "dir" and ev_val == "left"):
                        app_state = "LIVE_INFERENCE"
                        break
                    elif ev_type == "char" and ev_val and ev_val.lower() == "q":
                        return
                    elif ev_type == "dir" and ev_val == "up":
                        boost_sel_idx = (boost_sel_idx - 1) % len(options)
                    elif ev_type == "dir" and ev_val == "down":
                        boost_sel_idx = (boost_sel_idx + 1) % len(options)
                    elif ev_type in ("middle_short", "kbd_enter"):
                        chosen = options[boost_sel_idx]
                        if chosen == "__ADD_NEW__":
                            adding_new_live = True
                            name_buffer = ""
                            char_idx = 0
                            app_state = "SETUP_NAMES"
                        else:
                            begin_recording_class(chosen, max(4, args.boost_images), is_boost=True)
                            app_state = "RECORDING"
                        break

    except KeyboardInterrupt:
        print("\n🛑 Interrupted by user.")
    finally:
        print("\n🧹 Shutting down FER live personalization system...")
        fer_worker.stop()
        extractor.close()
        inputs.stop()
        stop_camera_safely(cam)
        sense_led.clear()
        cv2.destroyAllWindows()
        print("👋 Done!")


if __name__ == "__main__":
    main()
