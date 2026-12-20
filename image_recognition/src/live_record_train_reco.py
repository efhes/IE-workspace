#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
live_record_train_reco.py — All-in-One Live Record, On-Device Train & Real-Time Recognition
Designed for Raspberry Pi 5 + Sense HAT Joystick (and Laptop/macOS with standard keyboard).

End-to-End Live Personalization Flow (100% Controllable via Sense HAT Joystick OR Keyboard):
  1. SETUP_COUNT : Choose number of object classes (default 4, range 2..8) via UP/DOWN,
                   toggle built-in 'background' class via LEFT/RIGHT, confirm via MIDDLE.
  2. SETUP_NAMES : Spell each class name with the Sense HAT joystick character wheel
                   (UP/DOWN select char, MIDDLE short = append char, LEFT = backspace,
                   RIGHT = jump alphabet group, MIDDLE long 0.75s = confirm full name)
                   AND/OR type directly with a standard keyboard (+ ENTER to confirm).
  3. RECORDING   : Capture a compact corpus (~25 imgs/class @ 0.35s) while a background
                   thread extracts MobileNetV2 FP16 TFLite embeddings in real time.
  4. TRAINING    : Fit L2-regularized Multinomial Logistic Regression on the cached
                   1280-D embeddings (<0.5 s on Raspberry Pi 5!), save `.head.npz` +
                   `.classes.json`, and seamlessly transition to live inference.
  5. LIVE_INFER  : Real-time recognition (~30-60 FPS on Pi 5) with Analytical CAM
                   bounding boxes, Unknown/Background open-set rejection, and live
                   iterative personalization:
                     - [+] / Joystick MIDDLE short : Boost any weak class (+10 frames)
                                                     or add a brand-new class live!
                     - [T] / Joystick MIDDLE long  : Instant retrain (<0.5 s)
                     - [ / ] / Joystick LEFT/RIGHT : Live Unknown rejection threshold

Example Usage:
  python3 live_record_train_reco.py
  python3 live_record_train_reco.py --classes taza movil llaves --background
  python3 live_record_train_reco.py --laptop --num-images 20 --boost-images 8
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

# Resolve paths relative to this script so it runs cleanly from any working directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
WORKSPACE_DIR = os.path.abspath(os.path.join(PROJECT_DIR, ".."))
COMMON_DIR = os.path.join(WORKSPACE_DIR, "common")

for p in (COMMON_DIR, SCRIPT_DIR):
    if os.path.exists(p) and p not in sys.path:
        sys.path.insert(0, p)

from cameras import CVCamera, PICamera, CameraConfig
from fast_adapt import (
    DEFAULT_BACKBONE_PATH,
    DEFAULT_MODELS_DIR,
    LinearProbeHead,
    MobileNetV2Backbone,
    train_linear_head,
)


# ---------------------------------------------------------------------------
# Constants & Defaults
# ---------------------------------------------------------------------------
DEFAULT_NUM_CLASSES = 4
MIN_CLASSES = 2
MAX_CLASSES = 8
DEFAULT_IMAGES_PER_CLASS = 25
DEFAULT_BOOST_IMAGES = 10
DEFAULT_CAPTURE_INTERVAL = 0.35
DEFAULT_NUM_VIEWS = 3          # Original + HFlip + 84% Center Zoom
DEFAULT_CONF_THRESHOLD = 0.55  # Open-set Unknown rejection probability threshold
DEFAULT_SIM_THRESHOLD = 0.38   # Open-set Unknown cosine similarity floor
BLUR_THRESHOLD = 45.0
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
STATE_HOLD = 2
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
    """Auto-detects whether the script is running on a Raspberry Pi."""
    try:
        if os.path.exists("/sys/firmware/devicetree/base/model"):
            with open("/sys/firmware/devicetree/base/model", "r", encoding="utf-8", errors="ignore") as f:
                if "raspberry pi" in f.read().lower():
                    return True
    except Exception:
        pass
    return platform.machine().startswith(("aarch64", "armv")) and platform.system() == "Linux"


def load_sensehat_defaults() -> Tuple[int, bool]:
    """Reads rotation & low_light defaults from boot_selector/boot-modes.json if available."""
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
    """Finds the Linux evdev path for the Raspberry Pi Sense HAT Joystick."""
    for evdev in sorted(glob.glob("/sys/class/input/event*")):
        name_path = os.path.join(evdev, "device", "name")
        try:
            with open(name_path, "r", encoding="utf-8") as f:
                if f.read().strip() == SENSE_HAT_EVDEV_NAME:
                    return os.path.join("/dev/input", os.path.basename(evdev))
        except OSError:
            continue
    return None


# ---------------------------------------------------------------------------
# Non-blocking Sense HAT LED Matrix Controller
# ---------------------------------------------------------------------------
class AsyncSenseHatLED:
    """Non-blocking Sense HAT 8x8 LED matrix feedback worker (symbols + progress bar + solid color)."""

    def __init__(self, enabled: bool = True, rotation: int = 180, low_light: bool = True):
        self.sense = None
        self.rotation = rotation if rotation in ROTATION_MAP else 180
        self._queue: queue.Queue = queue.Queue(maxsize=1)
        self._last_state = None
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
        """Displays a 4x5 character/icon plus an optional bottom-row progress bar (0..1)."""
        p_quant = None if progress is None else int(round(max(0.0, min(1.0, progress)) * 8))
        self._submit(("glyph", symbol.upper(), rgb, p_quant, bar_rgb))

    def set_solid(self, rgb: Tuple[int, int, int]):
        self._submit(("solid", rgb))

    def clear(self):
        self._last_state = None
        if self.sense is not None:
            try:
                self.sense.clear()
            except Exception:
                pass

    def _worker(self):
        off = (0, 0, 0)
        while True:
            cmd = self._queue.get()
            try:
                if cmd[0] == "solid":
                    self.sense.clear(cmd[1])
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
    """
    Fuses Sense HAT Joystick (non-grabbing evdev with rotation, auto-repeat, and
    0.75s long-press detection) with OpenCV keyboard events (`cv2.waitKeyEx`),
    automatically suppressing kernel-forwarded duplicate Arrow/Enter keystrokes.
    """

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

                # Check middle long-press threshold continuously while held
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

                # Smooth directional auto-repeat while joystick is held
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
        """Returns 0.0..1.0 progress while Sense HAT middle button is being held."""
        with self._lock:
            if self._middle_press_ts is None:
                return 0.0
            if self._middle_long_fired:
                return 1.0
            return min(1.0, max(0.0, (time.monotonic() - self._middle_press_ts) / LONG_PRESS_SEC))

    def poll_events(self, wait_ms: int = 15) -> List[Tuple[str, Optional[str]]]:
        """
        Polls both Sense HAT joystick events and OpenCV keyboard events.
        Returns a list of `(event_type, value)` tuples:
          - `("dir", "up" | "down" | "left" | "right")`
          - `("middle_short", None)`   (Sense HAT middle tap)
          - `("middle_long", None)`    (Sense HAT middle hold >=0.75s, or Keyboard Tab)
          - `("kbd_enter", None)`      (Keyboard Enter/Return)
          - `("backspace", None)`      (Keyboard Backspace)
          - `("escape", None)`         (Keyboard ESC)
          - `("char", ch)`             (Printable ASCII char from keyboard)
        """
        events: List[Tuple[str, Optional[str]]] = []
        while True:
            try:
                events.append(self._events.get_nowait())
            except queue.Empty:
                break

        raw_key = cv2.waitKeyEx(max(1, wait_ms))
        if raw_key == -1:
            return events

        # Check whether this OpenCV key is likely a kernel-forwarded duplicate from Sense HAT evdev
        with self._lock:
            recent_evdev = self.has_joystick and ((time.monotonic() - self._last_evdev_ts) < 0.16)

        # Cross-platform Arrow key codes (Linux X11/Wayland, macOS Cocoa, legacy OpenCV)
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
        if low in (13, 10):  # Enter / Return
            if not recent_evdev:
                events.append(("kbd_enter", None))
        elif low == 9:  # Tab -> convenient laptop equivalent of Middle Long Press
            events.append(("middle_long", None))
        elif low in (8, 127):  # Backspace / Delete
            events.append(("backspace", None))
        elif low == 27:  # ESC
            events.append(("escape", None))
        elif 32 <= low <= 126:
            events.append(("char", chr(low)))

        return events

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)


# ---------------------------------------------------------------------------
# Background Embedding Extractor (Runs During Capture!)
# ---------------------------------------------------------------------------
class AsyncEmbeddingExtractor:
    """
    Extracts MobileNetV2 embeddings on a background thread as frames are recorded,
    so by the time recording finishes, training takes <0.5 seconds!
    Supports per-class generation tags so pressing 'Redo' discards stale queued frames.
    """

    def __init__(self, backbone: MobileNetV2Backbone, num_views: int = DEFAULT_NUM_VIEWS):
        self.backbone = backbone
        self.num_views = num_views
        self._queue: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._embeddings: Dict[str, List[np.ndarray]] = {}
        self._generations: Dict[str, int] = {}
        self._pending = 0
        self._stop = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def reset_class(self, class_name: str):
        with self._lock:
            self._generations[class_name] = self._generations.get(class_name, 0) + 1
            self._embeddings[class_name] = []

    def reset_all(self):
        with self._lock:
            for k in list(self._generations.keys()):
                self._generations[k] += 1
            self._embeddings.clear()

    def submit_frame(self, class_name: str, rgb_frame: np.ndarray):
        with self._lock:
            gen = self._generations.get(class_name, 0)
            self._generations[class_name] = gen
            self._embeddings.setdefault(class_name, [])
            self._pending += 1
        self._queue.put((class_name, gen, rgb_frame.copy()))

    def pending_count(self) -> int:
        with self._lock:
            return self._pending

    def class_count(self, class_name: str) -> int:
        with self._lock:
            return len(self._embeddings.get(class_name, []))

    def snapshot_embeddings(self) -> Dict[str, List[np.ndarray]]:
        with self._lock:
            return {k: list(v) for k, v in self._embeddings.items()}

    def _loop(self):
        while not self._stop:
            try:
                item = self._queue.get(timeout=0.05)
            except queue.Empty:
                continue
            class_name, gen, rgb_frame = item
            try:
                with self._lock:
                    still_valid = self._generations.get(class_name, 0) == gen
                if still_valid:
                    emb_views = self.backbone.extract_views(rgb_frame, num_views=self.num_views)
                    with self._lock:
                        if self._generations.get(class_name, 0) == gen:
                            self._embeddings.setdefault(class_name, []).append(emb_views)
            except Exception as e:
                print(f"⚠️ Embedding extraction warning for '{class_name}': {e}")
            finally:
                with self._lock:
                    self._pending = max(0, self._pending - 1)
                self._queue.task_done()

    def stop(self):
        self._stop = True


# ---------------------------------------------------------------------------
# Asynchronous Live Inference Worker (Zero-Stutter Camera + Analytical CAM)
# ---------------------------------------------------------------------------
class LiveInferenceWorker:
    """Runs backbone + LinearProbeHead asynchronously with EMA probability & bbox smoothing."""

    def __init__(self, backbone: MobileNetV2Backbone, head: LinearProbeHead, ema_alpha: float = 0.65):
        self.backbone = backbone
        self.ema_alpha = ema_alpha
        self._head_lock = threading.Lock()
        self._head = head
        self._conf_threshold = head.conf_threshold
        self._use_sim_rejection = True
        self._frame_queue: queue.Queue = queue.Queue(maxsize=1)
        self._result_lock = threading.Lock()
        self._running = True
        self._paused = False
        self._ema_probs: Optional[np.ndarray] = None
        self._ema_bbox: Optional[np.ndarray] = None

        self.latest_result = self._empty_result(head)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    @staticmethod
    def _empty_result(head: LinearProbeHead) -> dict:
        return {
            "display_label": "Warming up...",
            "raw_label": "Warming up...",
            "pred_idx": 0,
            "confidence": 0.0,
            "cos_sim": 0.0,
            "is_unknown": False,
            "is_background": False,
            "reject_reason": "",
            "probs": np.zeros(len(head.class_names), dtype=np.float32),
            "bbox": None,
            "cam_map": None,
            "latency_ms": 0.0,
        }

    def update_head(self, new_head: LinearProbeHead):
        with self._head_lock:
            self._head = new_head
            self._ema_probs = None
            self._ema_bbox = None
        with self._result_lock:
            self.latest_result = self._empty_result(new_head)

    def set_thresholds(self, conf_threshold: float, use_sim_rejection: bool):
        with self._head_lock:
            self._conf_threshold = conf_threshold
            self._use_sim_rejection = use_sim_rejection

    def set_paused(self, paused: bool):
        self._paused = paused
        if paused:
            try:
                while not self._frame_queue.empty():
                    self._frame_queue.get_nowait()
            except queue.Empty:
                pass

    def submit_rgb(self, rgb_frame: np.ndarray):
        if not self._running or self._paused:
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
            if self._paused:
                time.sleep(0.03)
                continue
            try:
                rgb_frame = self._frame_queue.get(timeout=0.08)
            except queue.Empty:
                continue

            try:
                with self._head_lock:
                    head = self._head
                    conf_thr = self._conf_threshold
                    use_sim = self._use_sim_rejection

                h, w = rgb_frame.shape[:2]
                conv_map, gap, latency_ms = self.backbone.extract_conv_and_gap(rgb_frame)
                pred = head.predict_from_conv_and_gap(
                    conv_map, gap, conf_threshold=conf_thr, use_sim_rejection=use_sim
                )

                probs = pred["probs"]
                if self._ema_probs is None or len(self._ema_probs) != len(probs):
                    self._ema_probs = probs.copy()
                else:
                    self._ema_probs = self.ema_alpha * probs + (1.0 - self.ema_alpha) * self._ema_probs

                pred_idx = int(np.argmax(self._ema_probs))
                max_prob = float(self._ema_probs[pred_idx])
                raw_label = head.class_names[pred_idx]
                is_background = raw_label.lower() in ("background", "fondo", "none", "empty")
                is_unknown = False
                reject_reason = ""
                if not is_background and conf_thr > 0.0:
                    if max_prob < conf_thr:
                        is_unknown = True
                        reject_reason = f"{max_prob * 100:.0f}% < {conf_thr * 100:.0f}%"
                    elif use_sim:
                        floor = min(head.sim_threshold, float(head.sim_floors[pred_idx]))
                        if pred["cos_sim"] < floor:
                            is_unknown = True
                            reject_reason = f"sim {pred['cos_sim']:.2f} < {floor:.2f}"

                display_label = "Unknown" if is_unknown else raw_label

                # Analytical CAM for the EMA-selected class
                cam_map = np.dot(conv_map, head.W[:, pred_idx])
                cam_map = np.maximum(cam_map, 0.0)
                max_v = float(np.max(cam_map))
                if max_v > 1e-6:
                    cam_map = (cam_map / max_v).astype(np.float32)

                smooth_bbox = None
                if not is_unknown and not is_background:
                    raw_bbox = extract_bbox_from_cam(cam_map, w, h, threshold=0.45)
                    if raw_bbox is not None:
                        raw_arr = np.array(raw_bbox, dtype=np.float32)
                        if self._ema_bbox is None:
                            self._ema_bbox = raw_arr
                        else:
                            self._ema_bbox = 0.45 * raw_arr + 0.55 * self._ema_bbox
                        smooth_bbox = tuple(int(v) for v in self._ema_bbox)

                with self._result_lock:
                    self.latest_result = {
                        "display_label": display_label,
                        "raw_label": raw_label,
                        "pred_idx": pred_idx,
                        "confidence": max_prob * 100.0,
                        "cos_sim": pred["cos_sim"],
                        "is_unknown": is_unknown,
                        "is_background": is_background,
                        "reject_reason": reject_reason,
                        "probs": self._ema_probs.copy(),
                        "bbox": smooth_bbox,
                        "cam_map": cam_map,
                        "latency_ms": latency_ms,
                    }
            except Exception as e:
                print(f"⚠️ Inference worker warning: {e}")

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
    color_idx = 0
    for c in classes:
        if c.lower() in ("background", "fondo", "none", "empty"):
            pal[c] = (145, 150, 160)
        else:
            pal[c] = vivid_bgr[color_idx % len(vivid_bgr)]
            color_idx += 1
    pal["Unknown"] = (0, 175, 255)
    pal["Warming up..."] = (0, 200, 255)
    return pal


def bgr_to_rgb(bgr: Tuple[int, int, int], scale: float = 0.75) -> Tuple[int, int, int]:
    return (
        int(np.clip(bgr[2] * scale, 0, 255)),
        int(np.clip(bgr[1] * scale, 0, 255)),
        int(np.clip(bgr[0] * scale, 0, 255)),
    )


def estimate_sharpness(bgr_frame: np.ndarray) -> float:
    small = cv2.resize(bgr_frame, (160, 120), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def extract_bbox_from_cam(
    cam_map: np.ndarray, frame_w: int, frame_h: int, threshold: float = 0.45
) -> Optional[Tuple[int, int, int, int]]:
    cam_resized = cv2.resize(cam_map, (frame_w, frame_h), interpolation=cv2.INTER_CUBIC)
    mask = (cam_resized >= threshold).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 0.015 * (frame_w * frame_h):
        return None
    x, y, bw, bh = cv2.boundingRect(largest)
    pad_x, pad_y = int(0.06 * bw), int(0.06 * bh)
    return (
        max(10, x - pad_x),
        max(10, y - pad_y),
        min(frame_w - 10, x + bw + pad_x),
        min(frame_h - 10, y + bh + pad_y),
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
    cl_x = min(26, max(8, (x2 - x1) // 4))
    cl_y = min(26, max(8, (y2 - y1) // 4))
    for (px, py, dx, dy) in [
        (x1, y1, 1, 1),
        (x2, y1, -1, 1),
        (x1, y2, 1, -1),
        (x2, y2, -1, -1),
    ]:
        cv2.line(img, (px, py), (px + dx * cl_x, py), color, 3, cv2.LINE_AA)
        cv2.line(img, (px, py), (px, py + dy * cl_y), color, 3, cv2.LINE_AA)


def draw_footer(frame: np.ndarray, text: str):
    h, w = frame.shape[:2]
    draw_glass(frame, 0, h - 28, w, h, alpha=0.80, fill=14)
    cv2.putText(frame, text, (10, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)


def render_setup_count_ui(
    frame: np.ndarray,
    num_classes: int,
    include_bg: bool,
    hold_progress: float,
    has_joystick: bool,
):
    h, w = frame.shape[:2]
    draw_glass(frame, 0, 0, w, h, alpha=0.52, fill=12)

    card_w = min(560, w - 32)
    card_h = min(310, h - 68)
    x1 = (w - card_w) // 2
    y1 = (h - card_h - 20) // 2
    x2, y2 = x1 + card_w, y1 + card_h
    cx = w // 2

    draw_glass(frame, x1, y1, x2, y2, alpha=0.86, fill=20)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 195, 50), 2)

    draw_centered_text(frame, "LIVE PERSONALIZATION - STEP 1/2", cx, y1 + 34, cv2.FONT_HERSHEY_DUPLEX, 0.68, (255, 200, 60), 1)
    draw_centered_text(frame, "Select Number of Object Classes", cx, y1 + 64, cv2.FONT_HERSHEY_SIMPLEX, 0.54, (225, 225, 225), 1)

    # Big selector box
    box_w, box_h = 150, 74
    bx1, by1 = cx - box_w // 2, y1 + 84
    cv2.rectangle(frame, (bx1, by1), (bx1 + box_w, by1 + box_h), (38, 42, 52), -1)
    cv2.rectangle(frame, (bx1, by1), (bx1 + box_w, by1 + box_h), (80, 230, 120), 2)
    draw_centered_text(frame, str(num_classes), cx, by1 + 52, cv2.FONT_HERSHEY_DUPLEX, 1.6, (90, 245, 130), 2)
    draw_centered_text(frame, "^ UP (+1)", cx + box_w // 2 + 65, by1 + 26, cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 230, 255), 1)
    draw_centered_text(frame, "v DOWN (-1)", cx + box_w // 2 + 72, by1 + 58, cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 230, 255), 1)

    # Background toggle row
    bg_y = by1 + box_h + 36
    bg_col = (80, 235, 110) if include_bg else (130, 130, 145)
    bg_txt = f"<  Include 'background' class: {'ON' if include_bg else 'OFF'}  >"
    draw_centered_text(frame, bg_txt, cx, bg_y, cv2.FONT_HERSHEY_SIMPLEX, 0.56, bg_col, 1)

    total_cls = num_classes + (1 if include_bg else 0)
    draw_centered_text(
        frame,
        f"Total classes to train: {total_cls}  |  Unknown OOD Rejection: ON",
        cx,
        bg_y + 28,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (190, 195, 210),
        1,
    )

    draw_hold_bar(frame, x1 + 40, y2 - 34, x2 - 40, y2 - 18, hold_progress, "HOLD -> QUICK START (DEFAULT NAMES)")

    if has_joystick:
        footer = "[UP/DN] Classes | [LT/RT] Background | [MID] Name Classes | [HOLD MID] Quick Start"
    else:
        footer = "[UP/DN] Classes | [LT/RT] Background | [ENTER] Name Classes | [TAB] Quick Start | [Q] Quit"
    draw_footer(frame, footer)


def render_setup_name_ui(
    frame: np.ndarray,
    class_idx: int,
    total_obj_classes: int,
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

    if is_adding_new:
        title = "ADD NEW CLASS (LIVE PERSONALIZATION)"
    else:
        title = f"NAME CLASS {class_idx + 1} OF {total_obj_classes}  (STEP 2/2)"
    draw_centered_text(frame, title, cx, y1 + 32, cv2.FONT_HERSHEY_DUPLEX, 0.64, (80, 225, 255), 1)

    if existing_names:
        prev_str = "Named: " + ", ".join(existing_names[-5:])
        draw_centered_text(frame, prev_str[:64], cx, y1 + 56, cv2.FONT_HERSHEY_SIMPLEX, 0.44, (175, 215, 180), 1)

    # Active text input box
    tb_x1, tb_y1, tb_x2, tb_y2 = x1 + 36, y1 + 72, x2 - 36, y1 + 124
    cv2.rectangle(frame, (tb_x1, tb_y1), (tb_x2, tb_y2), (32, 36, 44), -1)
    cv2.rectangle(frame, (tb_x1, tb_y1), (tb_x2, tb_y2), (90, 240, 120), 2)
    blink = "_" if int(time.monotonic() * 2.4) % 2 == 0 else " "
    shown = (buffer_text + blink) if buffer_text else f"(default: obj_{class_idx + 1})"
    txt_col = (245, 250, 245) if buffer_text else (130, 135, 145)
    cv2.putText(frame, shown, (tb_x1 + 14, tb_y1 + 36), cv2.FONT_HERSHEY_DUPLEX, 0.82, txt_col, 1, cv2.LINE_AA)

    # Character wheel around char_idx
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

    # Hints inside card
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
        "HOLD MID (0.75s) or [ENTER]: Confirm Complete Name",
        cx,
        hint_y + 24,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (80, 240, 120),
        1,
    )

    draw_hold_bar(frame, x1 + 48, y2 - 30, x2 - 48, y2 - 14, hold_progress, "CONFIRMING CLASS NAME...")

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
    embedded: int,
    target: int,
    sharpness: float,
    flash_active: bool,
    hold_progress: float,
    is_boost: bool = False,
):
    h, w = frame.shape[:2]

    if flash_active:
        cv2.rectangle(frame, (3, 3), (w - 4, h - 4), (80, 255, 110), 6)
    elif rec_state == "RECORDING":
        cv2.rectangle(frame, (3, 3), (w - 4, h - 4), (50, 60, 245), 3)

    # Subtle framing corner guides
    mx = int(w * 0.20)
    by1, by2 = max(int(h * 0.18), 146), min(h - int(h * 0.18), h - 98)
    bx1, bx2 = mx, w - mx
    if by2 > by1 + 50 and bx2 > bx1 + 50:
        c_len = 22
        g_col = accent_bgr if rec_state == "RECORDING" else (180, 180, 180)
        for (px, py, dx, dy) in [(bx1, by1, 1, 1), (bx2, by1, -1, 1), (bx1, by2, 1, -1), (bx2, by2, -1, -1)]:
            cv2.line(frame, (px, py), (px + dx * c_len, py), g_col, 2, cv2.LINE_AA)
            cv2.line(frame, (px, py), (px, py + dy * c_len), g_col, 2, cv2.LINE_AA)

    # Top-left HUD card
    card_w = min(440, w - 24)
    card_h = 128
    x0, y0 = 12, 12
    draw_glass(frame, x0, y0, x0 + card_w, y0 + card_h, alpha=0.80)
    cv2.rectangle(frame, (x0, y0), (x0 + 6, y0 + card_h), accent_bgr, -1)

    prefix = "BOOST CLASS:" if is_boost else f"CLASS {class_idx + 1}/{total_classes}:"
    cv2.putText(
        frame, f"{prefix} {class_name.upper()}", (x0 + 18, y0 + 28),
        cv2.FONT_HERSHEY_DUPLEX, 0.66, accent_bgr, 1, cv2.LINE_AA,
    )

    st_col = (70, 85, 255) if rec_state == "RECORDING" else (255, 200, 60)
    cv2.circle(frame, (x0 + 24, y0 + 49), 5, st_col, -1, cv2.LINE_AA)
    bg_tip = "  (Empty scene!)" if class_name.lower() in ("background", "fondo") else ""
    cv2.putText(
        frame, f"{rec_state}{bg_tip}", (x0 + 36, y0 + 54),
        cv2.FONT_HERSHEY_SIMPLEX, 0.50, st_col, 1, cv2.LINE_AA,
    )

    # Progress bar
    bar_x1, bar_x2, bar_y1, bar_y2 = x0 + 18, x0 + card_w - 18, y0 + 68, y0 + 84
    cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), (55, 55, 55), -1)
    frac = min(1.0, captured / max(1, target))
    fx = bar_x1 + int((bar_x2 - bar_x1) * frac)
    if fx > bar_x1:
        cv2.rectangle(frame, (bar_x1, bar_y1), (fx, bar_y2), accent_bgr, -1)

    sharp_ok = sharpness >= BLUR_THRESHOLD
    sharp_col = (90, 235, 110) if sharp_ok else (60, 145, 255)
    cv2.putText(
        frame, f"Captured: {captured}/{target}  (Emb: {embedded})", (x0 + 18, y0 + 109),
        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1, cv2.LINE_AA,
    )
    cv2.putText(
        frame, f"Focus: {'OK' if sharp_ok else 'BLUR'}", (x0 + card_w - 115, y0 + 109),
        cv2.FONT_HERSHEY_SIMPLEX, 0.46, sharp_col, 1, cv2.LINE_AA,
    )

    if rec_state == "PREVIEW":
        hint = f"Show '{class_name}' -> Press [MID] or [S] to Auto-Record"
        bw = min(w - 36, 540)
        cx1, cy1 = (w - bw) // 2, h - 92
        draw_glass(frame, cx1, cy1, cx1 + bw, cy1 + 46, alpha=0.82)
        cv2.rectangle(frame, (cx1, cy1), (cx1 + bw, cy1 + 46), st_col, 1)
        draw_centered_text(frame, hint, w // 2, cy1 + 29, cv2.FONT_HERSHEY_SIMPLEX, 0.50, (245, 245, 245), 1)

    draw_hold_bar(frame, w // 2 - 180, h - 118, w // 2 + 180, h - 102, hold_progress, "HOLD -> TRAIN NOW")

    footer = "[MID/S] Rec/Pause | [UP/SPC] Snap | [LT/R] Redo | [RT/N] Next | [HOLD/T] Train Now"
    draw_footer(frame, footer)


def render_status_modal(frame: np.ndarray, title: str, subtitle: str, accent: Tuple[int, int, int], progress: float = -1.0):
    h, w = frame.shape[:2]
    draw_glass(frame, 0, 0, w, h, alpha=0.55, fill=10)
    bw, bh = min(520, w - 32), 150
    x1, y1 = (w - bw) // 2, (h - bh) // 2
    draw_glass(frame, x1, y1, x1 + bw, y1 + bh, alpha=0.90, fill=20)
    cv2.rectangle(frame, (x1, y1), (x1 + bw, y1 + bh), accent, 2)
    draw_centered_text(frame, title, w // 2, y1 + 48, cv2.FONT_HERSHEY_DUPLEX, 0.72, accent, 1)
    draw_centered_text(frame, subtitle, w // 2, y1 + 84, cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 235, 235), 1)
    if progress >= 0.0:
        px1, px2, py1, py2 = x1 + 36, x1 + bw - 36, y1 + 108, y1 + 124
        cv2.rectangle(frame, (px1, py1), (px2, py2), (55, 55, 55), -1)
        fx = px1 + int((px2 - px1) * min(1.0, max(0.0, progress)))
        cv2.rectangle(frame, (px1, py1), (fx, py2), accent, -1)


def render_inference_ui(
    frame: np.ndarray,
    result: dict,
    head: LinearProbeHead,
    palette: Dict[str, Tuple[int, int, int]],
    cam_fps: float,
    conf_threshold: float,
    show_bbox: bool,
    show_heatmap: bool,
    toast_text: str,
    hold_progress: float,
):
    h, w = frame.shape[:2]
    disp_label = result["display_label"]
    conf = result["confidence"]
    probs = result["probs"]
    bbox = result["bbox"]
    cam_map = result["cam_map"]
    latency_ms = result["latency_ms"]
    is_unknown = result["is_unknown"]
    is_bg = result["is_background"]

    primary_col = palette.get(disp_label, (80, 230, 120))
    if is_unknown:
        primary_col = (0, 175, 255)
    elif is_bg:
        primary_col = (150, 155, 165)

    # 1. Optional Analytical CAM Heatmap
    if show_heatmap and cam_map is not None and not is_bg:
        cam_full = cv2.resize(cam_map, (w, h), interpolation=cv2.INTER_LINEAR)
        hm_u8 = np.clip(cam_full * 255.0, 0, 255).astype(np.uint8)
        hm_bgr = cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET)
        cv2.addWeighted(hm_bgr, 0.35, frame, 0.65, 0, dst=frame)

    # 2. Top-left HUD Card dimensions
    labels = head.class_names
    num_shown = min(5, len(labels))
    card_w = min(345, int(w * 0.54))
    card_h = 98 + num_shown * 24
    x0, y0 = 12, 12

    # 3. Spatial Bounding Box (suppressed cleanly on Unknown / Background)
    if show_bbox and bbox is not None and not is_unknown and not is_bg:
        draw_corner_brackets(frame, bbox, primary_col)
        bx1, by1, bx2, by2 = bbox
        tag = f"{disp_label.upper()} {conf:.0f}%"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_DUPLEX, 0.56, 1)
        tx1, ty1 = bx1, max(4, by1 - th - 12)
        if tx1 < (x0 + card_w + 8) and ty1 < (y0 + card_h + 8):
            tx1 = max(bx1, bx2 - tw - 16)
            if tx1 < (x0 + card_w + 8) and ty1 < (y0 + card_h + 8):
                ty1 = min(h - 36 - th - 10, by2 + 4)
        cv2.rectangle(frame, (tx1, ty1), (min(w - 4, tx1 + tw + 16), ty1 + th + 10), primary_col, -1)
        cv2.putText(frame, tag, (tx1 + 8, ty1 + th + 4), cv2.FONT_HERSHEY_DUPLEX, 0.56, (15, 15, 15), 1, cv2.LINE_AA)

    # 4. Top-left Glass Dashboard
    draw_glass(frame, x0, y0, x0 + card_w, y0 + card_h, alpha=0.76)
    cv2.rectangle(frame, (x0, y0), (x0 + card_w, y0 + card_h), primary_col, 1, cv2.LINE_AA)

    hdr = f"UNKNOWN ({result['raw_label']}?)" if is_unknown else f"{disp_label.upper()} ({conf:.1f}%)"
    cv2.putText(frame, hdr, (x0 + 12, y0 + 27), cv2.FONT_HERSHEY_DUPLEX, 0.60, primary_col, 1, cv2.LINE_AA)

    thr_str = "OFF" if conf_threshold <= 0.0 else f"{conf_threshold * 100:.0f}%"
    cv2.putText(
        frame,
        f"Cam {cam_fps:.0f}FPS | Net {latency_ms:.1f}ms | Rej:{thr_str}",
        (x0 + 12, y0 + 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (210, 210, 215),
        1,
        cv2.LINE_AA,
    )
    val_str = f"Val:{head.val_acc:.0f}%" if head.val_acc is not None else "Few-Shot"
    cv2.putText(
        frame,
        f"Sim:{result['cos_sim']:.2f} | {val_str} | Train:{head.train_time_sec:.2f}s",
        (x0 + 12, y0 + 66),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.41,
        (170, 200, 215),
        1,
        cv2.LINE_AA,
    )

    if len(probs) == len(labels):
        order = np.argsort(probs)[::-1][:num_shown]
        bar_max_w = card_w - 142
        for rank, idx in enumerate(order):
            lbl = labels[idx]
            p_val = float(probs[idx])
            n_f = head.num_frames_per_class.get(lbl, 0)
            c_bgr = palette.get(lbl, (200, 200, 200))
            ry = y0 + 90 + rank * 24

            cv2.putText(
                frame,
                f"{lbl[:9]:9s}[{n_f:2d}]",
                (x0 + 10, ry),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (245, 245, 245) if rank == 0 else (175, 175, 180),
                1,
                cv2.LINE_AA,
            )
            bx1 = x0 + 122
            cv2.rectangle(frame, (bx1, ry - 10), (bx1 + bar_max_w, ry + 3), (50, 50, 55), -1)
            fw = max(2, int(bar_max_w * np.clip(p_val, 0.0, 1.0)))
            cv2.rectangle(frame, (bx1, ry - 10), (bx1 + fw, ry + 3), c_bgr, -1)
            cv2.putText(
                frame, f"{p_val * 100:3.0f}%", (bx1 + bar_max_w - 34, ry),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA,
            )

    # 5. Optional Toast Banner
    if toast_text:
        tw_box = min(w - 30, 560)
        tx1, ty1 = (w - tw_box) // 2, h - 76
        draw_glass(frame, tx1, ty1, tx1 + tw_box, ty1 + 36, alpha=0.84, fill=22)
        cv2.rectangle(frame, (tx1, ty1), (tx1 + tw_box, ty1 + 36), (80, 240, 110), 1)
        draw_centered_text(frame, toast_text, w // 2, ty1 + 23, cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 255, 235), 1)

    draw_hold_bar(frame, w // 2 - 170, h - 104, w // 2 + 170, h - 88, hold_progress, "HOLD -> RETRAIN MODEL NOW")

    footer = "[MID/+] Boost/Add Class | [HOLD/T] Retrain | [LT/RT] Rej Thr | [UP/B/H] View | [Q] Quit"
    draw_footer(frame, footer)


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
    card_w = min(440, w - 36)
    card_h = min(h - 60, 96 + len(options) * row_h)
    x1, y1 = (w - card_w) // 2, (h - card_h - 14) // 2
    x2, y2 = x1 + card_w, y1 + card_h

    draw_glass(frame, x1, y1, x2, y2, alpha=0.90, fill=20)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (80, 230, 255), 2)
    draw_centered_text(frame, "BOOST CLASS OR ADD NEW", w // 2, y1 + 32, cv2.FONT_HERSHEY_DUPLEX, 0.62, (80, 230, 255), 1)
    draw_centered_text(frame, "Select a class to capture extra samples", w // 2, y1 + 54, cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 205, 215), 1)

    for idx, opt in enumerate(options):
        ry1 = y1 + 68 + idx * row_h
        ry2 = ry1 + row_h - 4
        is_sel = idx == selected_idx
        is_add = opt == "__ADD_NEW__"
        if is_sel:
            cv2.rectangle(frame, (x1 + 16, ry1), (x2 - 16, ry2), (45, 110, 75), -1)
            cv2.rectangle(frame, (x1 + 16, ry1), (x2 - 16, ry2), (90, 255, 130), 1)

        if is_add:
            label = "+ ADD BRAND-NEW CLASS..."
            col = (90, 255, 150) if is_sel else (110, 220, 140)
        else:
            n_f = counts.get(opt, 0)
            label = f"{opt}   ({n_f} frames)"
            col = (255, 255, 255) if is_sel else palette.get(opt, (210, 210, 210))

        prefix = "> " if is_sel else "  "
        cv2.putText(frame, prefix + label, (x1 + 28, ry1 + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 1, cv2.LINE_AA)

    draw_footer(frame, "[UP/DN] Select | [MID/ENTER] Capture & Retrain | [LT/ESC] Cancel")


# ---------------------------------------------------------------------------
# Camera & Persistence Utilities
# ---------------------------------------------------------------------------
def stop_camera_safely(cam):
    for method_name in ("stop", "close"):
        fn = getattr(cam, method_name, None)
        if callable(fn):
            try:
                fn()
            except Exception:
                pass


def save_frame_jpeg(bgr_frame: np.ndarray, dataset_dir: str, class_name: str, counter: int, max_side: int = 640):
    folder = os.path.join(dataset_dir, "train", class_name)
    os.makedirs(folder, exist_ok=True)
    h, w = bgr_frame.shape[:2]
    longest = max(h, w)
    out = bgr_frame
    if max_side > 0 and longest > max_side:
        scale = max_side / float(longest)
        out = cv2.resize(bgr_frame, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    ts = datetime.now().strftime("%H%M%S")
    cv2.imwrite(os.path.join(folder, f"{class_name}_{ts}_{counter:04d}.jpg"), out, [int(cv2.IMWRITE_JPEG_QUALITY), 90])


def sanitize_class_name(raw: str, existing: List[str], fallback_idx: int) -> str:
    clean = "".join(c for c in raw.strip().lower().replace(" ", "_") if c in CHAR_ALPHABET)
    if not clean:
        clean = f"obj_{fallback_idx}"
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
        description="Live On-Device Record -> Train -> Recognize Demo for Raspberry Pi 5 + Sense HAT."
    )
    parser.add_argument("--classes", nargs="+", default=None, help="Optional class list to skip setup wizard")
    parser.add_argument(
        "--background",
        dest="include_background",
        action="store_true",
        default=True,
        help="Include 'background' class by default (default: ON)",
    )
    parser.add_argument(
        "--no-background",
        dest="include_background",
        action="store_false",
        help="Disable default 'background' class",
    )
    parser.add_argument("-n", "--num-images", type=int, default=DEFAULT_IMAGES_PER_CLASS, help="Images per class (default: 25)")
    parser.add_argument("--boost-images", type=int, default=DEFAULT_BOOST_IMAGES, help="Extra images per live boost (default: 10)")
    parser.add_argument("--interval", type=float, default=DEFAULT_CAPTURE_INTERVAL, help="Auto-capture interval in seconds (default: 0.35)")
    parser.add_argument("--views", type=int, choices=[1, 2, 3], default=DEFAULT_NUM_VIEWS, help="Augmented embedding views per frame (1..3, default: 3)")
    parser.add_argument("--conf-threshold", type=float, default=DEFAULT_CONF_THRESHOLD, help="Initial Unknown rejection threshold (0=OFF, default: 0.55)")
    parser.add_argument("--backbone", type=str, default=DEFAULT_BACKBONE_PATH, help="Cached MobileNetV2 FP16 TFLite backbone path")
    parser.add_argument("--output-dir", type=str, default=DEFAULT_MODELS_DIR, help="Output directory for saved .head.npz models")
    parser.add_argument("--save-dataset", action="store_true", help="Also save captured raw JPEGs under image_recognition/data/")
    parser.add_argument("--export-keras", action="store_true", help="Also export a standalone .keras model after training")
    parser.add_argument("--cam-index", type=int, default=0, help="OpenCV webcam index on laptop/macOS (default: 0)")
    parser.add_argument("--raspi", action="store_true", help="Force Raspberry Pi Picamera2 mode")
    parser.add_argument("--laptop", action="store_true", help="Force Laptop/macOS OpenCV webcam mode")
    parser.add_argument("--swap-rb", action="store_true", help="Swap Red/Blue channels if colors look inverted")
    parser.add_argument("--no-mirror", action="store_true", help="Disable mirrored preview on laptop webcam")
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
    print(" ⚡ LIVE RECORD -> ON-DEVICE TRAIN -> REAL-TIME RECOGNIZER (PI 5)")
    print("=====================================================================")
    print(f" 🖥️  Platform  : {'Raspberry Pi (Picamera2)' if on_raspi else 'Laptop / macOS (OpenCV Webcam)'}")
    print(f" 🧠 Backbone  : {args.backbone}")
    print(f" 📸 Capture   : {args.num_images} imgs/class @ {args.interval:.2f}s | Boost: +{args.boost_images} | Views: {args.views}x")
    print("=====================================================================")

    # 1. Initialize Sense HAT LEDs & Dual Input Controller
    sense_led = AsyncSenseHatLED(enabled=sense_enabled, rotation=args.sense_rotation, low_light=default_low_light)
    inputs = DualInputController(sense_enabled=sense_enabled, rotation=args.sense_rotation)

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
            stop_camera_safely(cam)
            inputs.stop()
            sys.exit(1)

    window_title = "Live Personalization: Record -> Train -> Recognize"
    mirror_preview = (not on_raspi) and (not args.no_mirror)

    # 3. Load (or auto-download & cache once) the MobileNetV2 FP16 TFLite Backbone
    #    Show a live status overlay on the camera window if first-time export takes a few seconds!
    backbone_holder: List[Optional[MobileNetV2Backbone]] = [None]
    backbone_error: List[Optional[Exception]] = [None]
    backbone_status = ["Loading MobileNetV2 TFLite backbone..."]

    def _load_backbone_bg():
        try:
            backbone_holder[0] = MobileNetV2Backbone(
                backbone_path=args.backbone,
                num_threads=4,
                status_cb=lambda msg: backbone_status.__setitem__(0, msg),
            )
        except Exception as exc:
            backbone_error[0] = exc

    loader_thread = threading.Thread(target=_load_backbone_bg, daemon=True)
    loader_thread.start()
    sense_led.show_glyph("+", (180, 70, 220))

    while loader_thread.is_alive():
        raw = cam.read_frame()
        if raw is not None:
            bgr = cv2.cvtColor(raw, cv2.COLOR_RGB2BGR) if args.swap_rb else raw
            disp = cv2.flip(bgr, 1) if mirror_preview else bgr.copy()
            render_status_modal(disp, "PREPARING VISION BACKBONE", backbone_status[0], (180, 110, 255))
            cv2.imshow(window_title, disp)
        for ev_type, ev_val in inputs.poll_events(wait_ms=25):
            if ev_type == "escape" or (ev_type == "char" and ev_val and ev_val.lower() == "q"):
                stop_camera_safely(cam)
                inputs.stop()
                sense_led.clear()
                cv2.destroyAllWindows()
                sys.exit(0)

    if backbone_error[0] is not None or backbone_holder[0] is None:
        print(f"❌ Failed to initialize MobileNetV2 backbone: {backbone_error[0]}")
        stop_camera_safely(cam)
        inputs.stop()
        sense_led.clear()
        cv2.destroyAllWindows()
        sys.exit(1)

    backbone = backbone_holder[0]
    extractor = AsyncEmbeddingExtractor(backbone=backbone, num_views=args.views)

    # Optional dataset folder if --save-dataset is requested
    dataset_dir = os.path.join(
        PROJECT_DIR, "data", f"live_dataset_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    saved_img_counters: Dict[str, int] = {}

    # -----------------------------------------------------------------------
    # Application State Variables
    # -----------------------------------------------------------------------
    num_obj_classes = DEFAULT_NUM_CLASSES
    include_bg = bool(args.include_background)
    classes: List[str] = []
    palette: Dict[str, Tuple[int, int, int]] = {}

    if args.classes:
        for idx_c, raw_c in enumerate(args.classes, start=1):
            classes.append(sanitize_class_name(raw_c, classes, idx_c))
        if include_bg and not any(c.lower() in ("background", "fondo") for c in classes):
            classes.append("background")
        if len(classes) < 2:
            print("❌ Provide at least 2 classes.")
            stop_camera_safely(cam)
            inputs.stop()
            sys.exit(1)
        palette = build_palette(classes)
        app_state = "RECORDING"
    else:
        app_state = "SETUP_COUNT"

    # Setup-names state
    name_idx = 0
    name_buffer = ""
    char_idx = 0
    adding_new_class_live = False

    # Recording state
    rec_class_idx = 0
    rec_mode = "PREVIEW"  # PREVIEW | RECORDING
    rec_captured_this_class = 0
    rec_target_this_class = max(4, args.num_images)
    rec_last_snap = 0.0
    rec_flash_until = 0.0
    is_boost_capture = False
    boost_target_class = ""

    # Training & Inference state
    head: Optional[LinearProbeHead] = None
    infer_worker: Optional[LiveInferenceWorker] = None
    conf_threshold = float(args.conf_threshold)
    show_bbox = True
    show_heatmap = False
    toast_text = ""
    toast_until = 0.0
    boost_sel_idx = 0
    ready_banner_until = 0.0

    # FPS counter
    fps_t0 = time.perf_counter()
    fps_frames = 0
    cam_fps = 30.0
    fps_wait_ms = max(1, int(1000 / cam_config.FPS))

    def start_training_flow():
        nonlocal app_state, head, infer_worker, palette, toast_text, toast_until, ready_banner_until
        if infer_worker is not None:
            infer_worker.set_paused(True)
        app_state = "TRAINING"

    def run_training_and_enter_inference(frame_bgr_display: np.ndarray):
        nonlocal app_state, head, infer_worker, palette, toast_text, toast_until, ready_banner_until

        # Drain background embedding queue smoothly while keeping the window responsive
        total_pending = max(1, extractor.pending_count())
        while extractor.pending_count() > 0:
            rem = extractor.pending_count()
            prog = 1.0 - (rem / float(total_pending))
            sense_led.show_glyph("+", (180, 60, 220), progress=prog)
            disp = frame_bgr_display.copy()
            render_status_modal(
                disp,
                "EXTRACTING FEATURES...",
                f"Finishing {rem} frame(s) on MobileNetV2 TFLite",
                (200, 120, 255),
                progress=prog,
            )
            cv2.imshow(window_title, disp)
            cv2.waitKey(10)

        # Show adapting status
        disp = frame_bgr_display.copy()
        render_status_modal(disp, "TRAINING LINEAR HEAD...", "Fitting L2 Multinomial Classifier on 1280-D embeddings", (80, 230, 140), progress=0.85)
        cv2.imshow(window_title, disp)
        cv2.waitKey(1)

        emb_snapshot = extractor.snapshot_embeddings()
        valid_classes = [c for c, v in emb_snapshot.items() if len(v) > 0]
        if len(valid_classes) < 2:
            toast_text = "Need at least 2 classes with frames to train!"
            toast_until = time.perf_counter() + 3.0
            app_state = "RECORDING"
            return

        head = train_linear_head(
            class_embeddings=emb_snapshot,
            reg_c=1.0,
            conf_threshold=conf_threshold,
            sim_threshold=DEFAULT_SIM_THRESHOLD,
            img_size=backbone.img_size,
            backbone_name=os.path.basename(backbone.backbone_path),
        )
        palette = build_palette(head.class_names)

        saved = head.save(output_dir=args.output_dir, model_key="MobileNetV2_Live")
        val_txt = f"Val Acc: {head.val_acc:.1f}%" if head.val_acc is not None else f"Method: {head.method}"
        print(
            f"✅ Adapted {len(head.class_names)} classes ({head.class_names}) in {head.train_time_sec:.3f}s | "
            f"{val_txt} -> {saved['head_path']}"
        )

        if args.export_keras:
            keras_out = os.path.splitext(saved["head_path"])[0].replace(".head", "") + ".keras"
            try:
                head.export_keras(keras_out)
                print(f"💾 Also exported standalone Keras 3 model: {keras_out}")
            except Exception as ke:
                print(f"⚠️ Optional Keras export skipped ({ke})")

        if infer_worker is None:
            infer_worker = LiveInferenceWorker(backbone=backbone, head=head, ema_alpha=0.65)
        else:
            infer_worker.update_head(head)
            infer_worker.set_thresholds(conf_threshold, True)
            infer_worker.set_paused(False)

        sense_led.show_glyph("OK", (0, 220, 70))
        toast_text = f"Trained in {head.train_time_sec:.2f}s | {val_txt} | Saved .head.npz"
        toast_until = time.perf_counter() + 4.0
        ready_banner_until = time.perf_counter() + 1.1
        app_state = "LIVE_INFERENCE"

    def begin_recording_class(cls_name: str, target_count: int, is_boost: bool = False):
        nonlocal rec_mode, rec_captured_this_class, rec_target_this_class, is_boost_capture, boost_target_class, rec_last_snap
        is_boost_capture = is_boost
        boost_target_class = cls_name
        rec_captured_this_class = 0
        rec_target_this_class = target_count
        rec_mode = "RECORDING" if is_boost else "PREVIEW"
        rec_last_snap = time.perf_counter() - args.interval if is_boost else 0.0
        if not is_boost:
            extractor.reset_class(cls_name)
        print(f"📸 {'Boosting' if is_boost else 'Recording'} class '{cls_name}' (target: {target_count} imgs)")

    if app_state == "RECORDING":
        begin_recording_class(classes[0], max(4, args.num_images), is_boost=False)

    # -----------------------------------------------------------------------
    # Main UI & Camera Event Loop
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
                sense_led.show_glyph(str(num_obj_classes), (0, 180, 255))
                render_setup_count_ui(display_frame, num_obj_classes, include_bg, hold_prog, inputs.has_joystick)
                cv2.imshow(window_title, display_frame)

                for ev_type, ev_val in events:
                    if ev_type == "escape" or (ev_type == "char" and ev_val and ev_val.lower() == "q"):
                        return
                    elif ev_type == "dir" and ev_val == "up":
                        num_obj_classes = min(MAX_CLASSES, num_obj_classes + 1)
                    elif ev_type == "dir" and ev_val == "down":
                        num_obj_classes = max(MIN_CLASSES, num_obj_classes - 1)
                    elif ev_type == "dir" and ev_val in ("left", "right"):
                        include_bg = not include_bg
                    elif ev_type == "char" and ev_val and ev_val.lower() == "b":
                        include_bg = not include_bg
                    elif ev_type == "char" and ev_val and ev_val.isdigit():
                        d = int(ev_val)
                        if MIN_CLASSES <= d <= MAX_CLASSES:
                            num_obj_classes = d
                    elif ev_type in ("middle_short", "kbd_enter"):
                        classes = []
                        name_idx = 0
                        name_buffer = ""
                        char_idx = 0
                        adding_new_class_live = False
                        app_state = "SETUP_NAMES"
                        break
                    elif ev_type == "middle_long":
                        # Quick-start with default class names!
                        classes = [f"obj_{i + 1}" for i in range(num_obj_classes)]
                        if include_bg:
                            classes.append("background")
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
                    total_obj_classes=num_obj_classes,
                    existing_names=classes,
                    buffer_text=name_buffer,
                    char_idx=char_idx,
                    hold_progress=hold_prog,
                    has_joystick=inputs.has_joystick,
                    is_adding_new=adding_new_class_live,
                )
                cv2.imshow(window_title, display_frame)

                def _confirm_current_name():
                    nonlocal name_idx, name_buffer, char_idx, app_state, rec_class_idx, palette, adding_new_class_live
                    final_name = sanitize_class_name(name_buffer, classes, len(classes) + 1)
                    classes.append(final_name)
                    sense_led.show_glyph("OK", (0, 220, 70))
                    print(f"🏷️  Confirmed class name: '{final_name}'")
                    name_buffer = ""
                    char_idx = 0

                    if adding_new_class_live:
                        adding_new_class_live = False
                        palette = build_palette(classes)
                        begin_recording_class(final_name, max(6, args.num_images), is_boost=True)
                        app_state = "RECORDING"
                    else:
                        name_idx += 1
                        if name_idx >= num_obj_classes:
                            if include_bg and not any(c.lower() in ("background", "fondo") for c in classes):
                                classes.append("background")
                            palette = build_palette(classes)
                            rec_class_idx = 0
                            begin_recording_class(classes[0], max(4, args.num_images), is_boost=False)
                            app_state = "RECORDING"

                for ev_type, ev_val in events:
                    if ev_type == "escape":
                        if adding_new_class_live:
                            adding_new_class_live = False
                            if infer_worker is not None:
                                infer_worker.set_paused(False)
                            app_state = "LIVE_INFERENCE"
                            break
                        else:
                            return
                    elif ev_type == "dir" and ev_val == "up":
                        char_idx = (char_idx - 1) % len(CHAR_ALPHABET)
                    elif ev_type == "dir" and ev_val == "down":
                        char_idx = (char_idx + 1) % len(CHAR_ALPHABET)
                    elif ev_type == "dir" and ev_val == "left":
                        name_buffer = name_buffer[:-1]
                    elif ev_type == "dir" and ev_val == "right":
                        # Jump to next alphabet section (a -> j -> s -> 0 -> _ -> a)
                        next_jumps = [j for j in CHAR_GROUP_JUMPS if j > char_idx]
                        char_idx = next_jumps[0] if next_jumps else CHAR_GROUP_JUMPS[0]
                    elif ev_type == "backspace":
                        name_buffer = name_buffer[:-1]
                    elif ev_type == "middle_short":
                        if len(name_buffer) < 18:
                            name_buffer += CHAR_ALPHABET[char_idx]
                    elif ev_type in ("middle_long", "kbd_enter"):
                        _confirm_current_name()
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
                sharpness = estimate_sharpness(bgr_raw)

                # Auto-capture timer
                if rec_mode == "RECORDING" and (now - rec_last_snap) >= args.interval:
                    extractor.submit_frame(cur_cls, rgb_raw)
                    rec_captured_this_class += 1
                    rec_last_snap = now
                    rec_flash_until = now + 0.12
                    if args.save_dataset:
                        cnt = saved_img_counters.get(cur_cls, 0) + 1
                        saved_img_counters[cur_cls] = cnt
                        save_frame_jpeg(bgr_raw, dataset_dir, cur_cls, cnt)

                # Sense HAT LED status
                prog = rec_captured_this_class / max(1, rec_target_this_class)
                if rec_mode == "RECORDING":
                    sense_led.show_glyph(str(min(9, rec_class_idx + 1)), (210, 30, 30), progress=prog, bar_rgb=(0, 220, 80))
                else:
                    sense_led.show_glyph(str(min(9, rec_class_idx + 1)), (30, 110, 220), progress=prog, bar_rgb=(200, 180, 40))

                render_recording_ui(
                    frame=display_frame,
                    class_name=cur_cls,
                    class_idx=rec_class_idx,
                    total_classes=len(classes),
                    accent_bgr=accent,
                    rec_state=rec_mode,
                    captured=rec_captured_this_class,
                    embedded=extractor.class_count(cur_cls),
                    target=rec_target_this_class,
                    sharpness=sharpness,
                    flash_active=(now < rec_flash_until),
                    hold_progress=hold_prog,
                    is_boost=is_boost_capture,
                )
                cv2.imshow(window_title, display_frame)

                # Did we finish target frames for this class?
                advance_class = rec_captured_this_class >= rec_target_this_class

                for ev_type, ev_val in events:
                    if ev_type == "escape" or (ev_type == "char" and ev_val and ev_val.lower() == "q"):
                        if is_boost_capture and head is not None:
                            is_boost_capture = False
                            if infer_worker is not None:
                                infer_worker.set_paused(False)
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
                        extractor.submit_frame(cur_cls, rgb_raw)
                        rec_captured_this_class += 1
                        rec_last_snap = now
                        rec_flash_until = now + 0.14
                        if args.save_dataset:
                            cnt = saved_img_counters.get(cur_cls, 0) + 1
                            saved_img_counters[cur_cls] = cnt
                            save_frame_jpeg(bgr_raw, dataset_dir, cur_cls, cnt)
                        if rec_captured_this_class >= rec_target_this_class:
                            advance_class = True
                    elif (ev_type == "dir" and ev_val == "left") or (ev_type == "char" and ev_val and ev_val.lower() == "r"):
                        if not is_boost_capture:
                            extractor.reset_class(cur_cls)
                        rec_captured_this_class = 0
                        rec_mode = "PREVIEW"
                        print(f"🔄 Redoing capture for '{cur_cls}'")
                    elif (ev_type == "dir" and ev_val == "right") or (ev_type == "char" and ev_val and ev_val.lower() == "n"):
                        if rec_captured_this_class >= 2 or is_boost_capture:
                            advance_class = True
                    elif ev_type == "middle_long" or (ev_type == "char" and ev_val and ev_val.lower() == "t"):
                        start_training_flow()
                        advance_class = False
                        break
                    elif ev_type == "char" and ev_val and ev_val.lower() == "m":
                        mirror_preview = not mirror_preview

                if advance_class and app_state == "RECORDING":
                    sense_led.show_glyph("OK", (0, 220, 70))
                    if is_boost_capture:
                        is_boost_capture = False
                        start_training_flow()
                    else:
                        rec_class_idx += 1
                        if rec_class_idx >= len(classes):
                            start_training_flow()
                        else:
                            begin_recording_class(classes[rec_class_idx], max(4, args.num_images), is_boost=False)

            # ===================== STATE 4: TRAINING =====================
            elif app_state == "TRAINING":
                run_training_and_enter_inference(display_frame)

            # ===================== STATE 5: LIVE_INFERENCE =====================
            elif app_state == "LIVE_INFERENCE":
                assert head is not None and infer_worker is not None
                infer_worker.submit_rgb(rgb_raw)
                res = infer_worker.get_result()

                # Mirror bounding box / heatmap horizontally only when preview is mirrored
                disp_res = dict(res)
                if mirror_preview:
                    fh, fw = display_frame.shape[:2]
                    if disp_res["bbox"] is not None:
                        x1, y1, x2, y2 = disp_res["bbox"]
                        disp_res["bbox"] = (fw - x2, y1, fw - x1, y2)
                    if disp_res["cam_map"] is not None:
                        disp_res["cam_map"] = cv2.flip(disp_res["cam_map"], 1)

                # Update Sense HAT LEDs
                if now >= ready_banner_until:
                    if disp_res["is_unknown"]:
                        sense_led.show_glyph("?", (200, 120, 0))
                    elif disp_res["is_background"]:
                        sense_led.set_solid((16, 18, 22))
                    else:
                        c_bgr = palette.get(disp_res["display_label"], (0, 200, 100))
                        scale = 0.45 if disp_res["confidence"] < 65.0 else 0.85
                        sense_led.set_solid(bgr_to_rgb(c_bgr, scale=scale))

                active_toast = toast_text if now < toast_until else ""
                render_inference_ui(
                    frame=display_frame,
                    result=disp_res,
                    head=head,
                    palette=palette,
                    cam_fps=cam_fps,
                    conf_threshold=conf_threshold,
                    show_bbox=show_bbox,
                    show_heatmap=show_heatmap,
                    toast_text=active_toast,
                    hold_progress=hold_prog,
                )
                cv2.imshow(window_title, display_frame)

                for ev_type, ev_val in events:
                    if ev_type == "escape" or (ev_type == "char" and ev_val and ev_val.lower() == "q"):
                        return
                    elif ev_type in ("middle_short", "kbd_enter") or (ev_type == "char" and ev_val in ("+", "=")):
                        # Open Boost / Add New Class menu
                        boost_sel_idx = 0
                        infer_worker.set_paused(True)
                        app_state = "BOOST_SELECT"
                        break
                    elif ev_type == "middle_long" or (ev_type == "char" and ev_val and ev_val.lower() == "t"):
                        start_training_flow()
                        break
                    elif (ev_type == "dir" and ev_val == "left") or (ev_type == "char" and ev_val == "["):
                        conf_threshold = 0.0 if conf_threshold <= 0.40 else round(conf_threshold - 0.05, 2)
                        infer_worker.set_thresholds(conf_threshold, True)
                        toast_text = f"Unknown Rejection Threshold: {'OFF' if conf_threshold == 0 else f'{conf_threshold * 100:.0f}%'}"
                        toast_until = now + 2.0
                    elif (ev_type == "dir" and ev_val == "right") or (ev_type == "char" and ev_val == "]"):
                        conf_threshold = 0.40 if conf_threshold == 0.0 else min(0.85, round(conf_threshold + 0.05, 2))
                        infer_worker.set_thresholds(conf_threshold, True)
                        toast_text = f"Unknown Rejection Threshold: {conf_threshold * 100:.0f}%"
                        toast_until = now + 2.0
                    elif ev_type == "dir" and ev_val == "up":
                        # Cycle overlay modes smoothly with joystick UP: BBox -> BBox+CAM -> Clean
                        if show_bbox and not show_heatmap:
                            show_heatmap = True
                        elif show_bbox and show_heatmap:
                            show_bbox, show_heatmap = False, False
                        else:
                            show_bbox, show_heatmap = True, False
                    elif ev_type == "dir" and ev_val == "down":
                        mirror_preview = not mirror_preview
                    elif ev_type == "char" and ev_val:
                        c_low = ev_val.lower()
                        if c_low == "b":
                            show_bbox = not show_bbox
                        elif c_low == "h":
                            show_heatmap = not show_heatmap
                        elif c_low == "m":
                            mirror_preview = not mirror_preview

            # ===================== STATE 6: BOOST_SELECT =====================
            elif app_state == "BOOST_SELECT":
                assert head is not None and infer_worker is not None
                options = list(head.class_names) + ["__ADD_NEW__"]
                boost_sel_idx = boost_sel_idx % len(options)
                sym = "+" if options[boost_sel_idx] == "__ADD_NEW__" else str(min(9, boost_sel_idx + 1))
                sense_led.show_glyph(sym, (80, 230, 255))

                render_boost_select_ui(
                    frame=display_frame,
                    options=options,
                    counts=head.num_frames_per_class,
                    selected_idx=boost_sel_idx,
                    palette=palette,
                )
                cv2.imshow(window_title, display_frame)

                for ev_type, ev_val in events:
                    if ev_type == "escape" or (ev_type == "dir" and ev_val == "left"):
                        infer_worker.set_paused(False)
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
                            adding_new_class_live = True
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
        print("\n🧹 Shutting down live personalization system...")
        if infer_worker is not None:
            infer_worker.stop()
        extractor.stop()
        inputs.stop()
        stop_camera_safely(cam)
        sense_led.clear()
        cv2.destroyAllWindows()
        print("👋 Done!")


if __name__ == "__main__":
    main()
