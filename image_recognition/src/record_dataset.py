#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
record_dataset.py — Dual-Platform Custom Image Dataset Recorder (Raspberry Pi & Laptop/macOS)
Compatible with the Keras 3 / TFLite Transfer Learning Lab Notebook
(`Práctica_Deep_Learning_Transfer_learning_tutorial.ipynb`) and `demo-other-model.py`.

Key Features:
  1. Dual-Platform Auto-Detection (Raspberry Pi vs. Laptop/macOS):
     - Automatically detects Raspberry Pi (`PICamera` via Picamera2 + optional `SenseHat` LED feedback)
       or Laptop/MacBook built-in webcam (`CVCamera(index_cam=0)` with automatic index-1 fallback).
     - Resolves `../common` and default dataset output paths relative to this script's location
       so it runs reliably from any working directory.
  2. Ready-to-Train Keras 3 / Colab Dataset Structure:
     - Records 4 or 5 custom object classes (default: `bottle`, `mouse`, `pencilcase`, `raspberry`,
       `background`) into clean `train/<class>/` and `val/<class>/` folders expected by
       `lab_utils.setup_dataset()` and `keras.utils.image_dataset_from_directory()`.
     - Saves clean raw frames (never burning HUD graphics into training images), resized cleanly
       for lightweight storage (~640px max side) and automatically exports a ready-to-upload
       `new_dataset.zip` archive for fast Google Drive upload into Colab Run 2.
  3. Anti-Leakage Train/Val Split & Quality Guidance:
     - Default `block` split records the training burst first, then prompts a brief pause to
       vary object angle/distance/background before recording the validation burst (preventing
       near-duplicate frame leakage across splits). Also supports `--split-mode random`.
     - Live Laplacian focus/sharpness meter + progress bar + interactive controls:
       `[S]` Start/Resume Auto-Capture | `[P]` Pause | `[SPACE]` Manual Single Snap |
       `[R]` Redo Current Class | `[N]` Finish Class Early | `[M]` Mirror Preview | `[Q]` Quit.

Example Usage:
  python3 record_dataset.py
  python3 record_dataset.py --classes bottle mouse pencilcase raspberry --num-images 60
  python3 record_dataset.py --classes bottle mouse pencilcase raspberry background --interval 0.4
  python3 record_dataset.py --laptop --cam-index 0 --output ../data/my_custom_dataset
"""

import os
import sys
import json
import time
import shutil
import random
import zipfile
import platform
import argparse
import threading
import queue
from datetime import datetime

import cv2
import numpy as np

# Resolve paths relative to this script so it works from any working directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
COMMON_DIR = os.path.abspath(os.path.join(PROJECT_DIR, "..", "common"))

for p in (COMMON_DIR, SCRIPT_DIR):
    if os.path.exists(p) and p not in sys.path:
        sys.path.insert(0, p)

from cameras import CVCamera, PICamera, CameraConfig


# ---------------------------------------------------------------------------
# Default Lab Configuration (Edit here or override via CLI arguments)
# ---------------------------------------------------------------------------
# 5 classes by default (4 desk objects + 'background' so real-time inference
# handles empty scenes cleanly). Remove 'background' or pass `--classes` for 4 classes.
DEFAULT_CLASSES = ["bottle", "mouse", "pencilcase", "raspberry", "background"]
DEFAULT_DATASET_DIR = os.path.join(PROJECT_DIR, "data", "new_dataset")
DEFAULT_NUM_IMAGES_PER_CLASS = 60     # 60 imgs @ 0.5s = 30s/class (~2.5 min for 5 classes)
DEFAULT_TRAIN_PERCENTAGE = 75         # 75% train (45) / 25% val (15) per class
DEFAULT_CAPTURE_INTERVAL = 0.5        # Seconds between automatic captures
DEFAULT_SAVE_MAX_SIDE = 640           # Keeps .zip lightweight (~10-18 MB) for fast Drive upload
DEFAULT_JPEG_QUALITY = 92
BLUR_THRESHOLD = 45.0                 # Laplacian variance heuristic for live sharpness indicator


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


class AsyncSenseHatStatus:
    """Non-blocking SenseHAT LED matrix status indicator on Raspberry Pi."""

    def __init__(self, enabled: bool = True):
        self.sense = None
        self._queue = queue.Queue(maxsize=1)
        if enabled:
            try:
                from sense_hat import SenseHat
                self.sense = SenseHat()
                self.sense.set_rotation(0)
                self.sense.clear()
            except Exception as e:
                print(f"ℹ️ SenseHAT not detected ({e}). Continuing without LED matrix.")
                self.sense = None

        if self.sense is not None:
            threading.Thread(target=self._worker, daemon=True).start()

    def set_rgb(self, rgb: tuple):
        if self.sense is None:
            return
        try:
            while not self._queue.empty():
                self._queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self._queue.put_nowait(rgb)
        except queue.Full:
            pass

    def clear(self):
        if self.sense is not None:
            try:
                self.sense.clear()
            except Exception:
                pass

    def _worker(self):
        last_rgb = None
        while True:
            rgb = self._queue.get()
            if rgb != last_rgb:
                try:
                    self.sense.clear(rgb)
                    last_rgb = rgb
                except Exception:
                    pass


def build_class_palette(classes: list) -> dict:
    """Assigns high-contrast, distinct BGR colors for HUD visual feedback."""
    vivid_bgr = [
        (80, 225, 60),    # Vivid Emerald Green
        (255, 180, 35),   # Electric Sky Blue
        (55, 115, 255),   # Coral Red-Orange
        (230, 85, 220),   # Magenta Purple
        (0, 215, 255),    # Golden Yellow
        (240, 230, 40),   # Cyan
    ]
    return {cls: vivid_bgr[i % len(vivid_bgr)] for i, cls in enumerate(classes)}


def estimate_sharpness(bgr_frame: np.ndarray) -> float:
    """Fast Laplacian variance focus score on a downscaled grayscale copy (<0.5 ms)."""
    small = cv2.resize(bgr_frame, (160, 120), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def resize_for_storage(bgr_frame: np.ndarray, max_side: int) -> np.ndarray:
    """Proportionally downscales frame if larger than max_side to keep dataset ZIP compact."""
    if max_side <= 0:
        return bgr_frame
    h, w = bgr_frame.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return bgr_frame
    scale = max_side / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(bgr_frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


def draw_glass_rect(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int, alpha: float = 0.72, fill: int = 18):
    """Draws a semi-transparent dark glass panel onto `frame` in-place."""
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return
    roi = frame[y1:y2, x1:x2]
    glass = np.full_like(roi, fill)
    cv2.addWeighted(glass, alpha, roi, 1.0 - alpha, 0, dst=roi)


def render_recorder_hud(
    display_frame: np.ndarray,
    class_name: str,
    class_idx: int,
    total_classes: int,
    accent_bgr: tuple,
    state: str,
    recorded_count: int,
    target_total: int,
    target_train: int,
    split_mode: str,
    sharpness: float,
    flash_active: bool,
    status_hint: str,
    mirror_preview: bool,
):
    """Renders a clean, high-contrast OpenCV recording HUD without modifying the raw capture buffer."""
    h, w = display_frame.shape[:2]

    # Optional flash border on frame capture or red border while recording
    if flash_active:
        cv2.rectangle(display_frame, (3, 3), (w - 4, h - 4), (80, 255, 110), 6)
    elif state == "RECORDING":
        cv2.rectangle(display_frame, (3, 3), (w - 4, h - 4), (50, 60, 240), 3)
    elif state == "VAL_PROMPT":
        cv2.rectangle(display_frame, (3, 3), (w - 4, h - 4), (0, 210, 255), 4)

    # Subtle framing guide brackets centered in the open viewport (never colliding with HUD cards)
    margin_x = int(w * 0.18)
    by1 = max(int(h * 0.16), 146)
    by2 = min(h - int(h * 0.16), h - 102)
    bx1, bx2 = margin_x, w - margin_x
    if by2 > by1 + 60 and bx2 > bx1 + 60:
        corner = max(16, min(28, (by2 - by1) // 6))
        guide_col = (190, 190, 190) if state != "RECORDING" else accent_bgr
        for (cx, cy, dx, dy) in [
            (bx1, by1, 1, 1),
            (bx2, by1, -1, 1),
            (bx1, by2, 1, -1),
            (bx2, by2, -1, -1),
        ]:
            cv2.line(display_frame, (cx, cy), (cx + dx * corner, cy), guide_col, 2, cv2.LINE_AA)
            cv2.line(display_frame, (cx, cy), (cx, cy + dy * corner), guide_col, 2, cv2.LINE_AA)

    # 1. Top-Left Info Dashboard Card
    card_w = min(430, w - 24)
    card_h = 128
    x0, y0 = 12, 12
    draw_glass_rect(display_frame, x0, y0, x0 + card_w, y0 + card_h, alpha=0.78)
    cv2.rectangle(display_frame, (x0, y0), (x0 + 6, y0 + card_h), accent_bgr, -1)

    # Class Header
    header_txt = f"CLASS {class_idx + 1}/{total_classes}: {class_name.upper()}"
    cv2.putText(
        display_frame, header_txt, (x0 + 18, y0 + 28),
        cv2.FONT_HERSHEY_DUPLEX, 0.70, accent_bgr, 1, cv2.LINE_AA,
    )

    # State & Split Phase Pill (drawn with crisp cv2.circle dot — OpenCV putText is ASCII-only)
    if split_mode == "block":
        phase = "TRAIN SPLIT" if recorded_count < target_train else "VAL SPLIT"
    else:
        phase = "SHUFFLED SPLIT"

    state_colors = {
        "PREVIEW": (255, 200, 60),
        "RECORDING": (70, 85, 255),
        "PAUSED": (0, 215, 255),
        "VAL_PROMPT": (0, 215, 255),
        "DONE": (80, 235, 90),
    }
    st_col = state_colors.get(state, (220, 220, 220))
    cv2.circle(display_frame, (x0 + 24, y0 + 49), 5, st_col, -1, cv2.LINE_AA)
    st_label = f"{state}  |  {phase}"
    cv2.putText(
        display_frame, st_label, (x0 + 36, y0 + 54),
        cv2.FONT_HERSHEY_SIMPLEX, 0.52, st_col, 1, cv2.LINE_AA,
    )

    # Progress Bar
    bar_x1 = x0 + 18
    bar_x2 = x0 + card_w - 18
    bar_y1 = y0 + 68
    bar_y2 = y0 + 84
    cv2.rectangle(display_frame, (bar_x1, bar_y1), (bar_x2, bar_y2), (55, 55, 55), -1)
    frac = min(1.0, recorded_count / max(1, target_total))
    fill_x = bar_x1 + int((bar_x2 - bar_x1) * frac)
    if fill_x > bar_x1:
        cv2.rectangle(display_frame, (bar_x1, bar_y1), (fill_x, bar_y2), accent_bgr, -1)

    # Train/Val divider marker on the progress bar (in block mode)
    if split_mode == "block" and 0 < target_train < target_total:
        div_x = bar_x1 + int((bar_x2 - bar_x1) * (target_train / float(target_total)))
        cv2.line(display_frame, (div_x, bar_y1 - 3), (div_x, bar_y2 + 3), (255, 255, 255), 2)

    # Counts + Sharpness Telemetry
    sharp_ok = sharpness >= BLUR_THRESHOLD
    sharp_txt = f"Focus: {'SHARP' if sharp_ok else 'BLURRY'} ({sharpness:.0f})"
    sharp_col = (90, 235, 110) if sharp_ok else (60, 140, 255)
    count_txt = f"Captured: {recorded_count}/{target_total}"
    cv2.putText(
        display_frame, count_txt, (x0 + 18, y0 + 108),
        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 1, cv2.LINE_AA,
    )
    cv2.putText(
        display_frame, sharp_txt, (x0 + 210, y0 + 108),
        cv2.FONT_HERSHEY_SIMPLEX, 0.48, sharp_col, 1, cv2.LINE_AA,
    )

    # 2. Center Banner for Preview / Pause / Val Transition / Done
    if status_hint:
        banner_w = min(w - 40, 580)
        banner_h = 52
        cx1 = (w - banner_w) // 2
        cy1 = h - 94
        draw_glass_rect(display_frame, cx1, cy1, cx1 + banner_w, cy1 + banner_h, alpha=0.80)
        cv2.rectangle(display_frame, (cx1, cy1), (cx1 + banner_w, cy1 + banner_h), st_col, 1)
        (tw, th), _ = cv2.getTextSize(status_hint, cv2.FONT_HERSHEY_SIMPLEX, 0.54, 1)
        tx = cx1 + max(10, (banner_w - tw) // 2)
        ty = cy1 + (banner_h + th) // 2
        cv2.putText(
            display_frame, status_hint, (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX, 0.54, (245, 245, 245), 1, cv2.LINE_AA,
        )

    # 3. Bottom Control Bar
    footer_h = 30
    draw_glass_rect(display_frame, 0, h - footer_h, w, h, alpha=0.76, fill=14)
    mirror_tag = "ON" if mirror_preview else "OFF"
    footer_txt = (
        f"[S] Auto-Rec  [P] Pause  [SPACE] Snap  [R] Redo  [N] Next  [M] Mirror:{mirror_tag}  [Q] Quit"
    )
    cv2.putText(
        display_frame, footer_txt, (12, h - 9),
        cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 220, 220), 1, cv2.LINE_AA,
    )


def save_class_images(
    recorded_frames: list,
    class_name: str,
    dataset_dir: str,
    train_pct: int,
    split_mode: str,
    save_max_side: int,
    jpeg_quality: int,
    overwrite: bool,
    seed: int = 42,
) -> tuple:
    """
    Saves captured raw BGR frames into `<dataset_dir>/train/<class_name>/` and
    `<dataset_dir>/val/<class_name>/` (Keras `image_dataset_from_directory` layout).
    Returns `(n_train_saved, n_val_saved)`.
    """
    train_dir = os.path.join(dataset_dir, "train", class_name)
    val_dir = os.path.join(dataset_dir, "val", class_name)

    for folder in (train_dir, val_dir):
        if overwrite and os.path.isdir(folder):
            shutil.rmtree(folder)
        os.makedirs(folder, exist_ok=True)

    total = len(recorded_frames)
    if total == 0:
        return 0, 0

    frames = list(recorded_frames)
    if split_mode == "random":
        rng = random.Random(seed)
        rng.shuffle(frames)

    n_train = max(1, int(round(total * (train_pct / 100.0))))
    if total >= 2 and n_train >= total:
        n_train = total - 1

    train_frames = frames[:n_train]
    val_frames = frames[n_train:]

    timestamp_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]

    for idx, frame in enumerate(train_frames, start=1):
        out_img = resize_for_storage(frame, save_max_side)
        fname = f"{class_name}_{timestamp_tag}_{idx:04d}.jpg"
        cv2.imwrite(os.path.join(train_dir, fname), out_img, encode_params)

    for idx, frame in enumerate(val_frames, start=1):
        out_img = resize_for_storage(frame, save_max_side)
        fname = f"{class_name}_{timestamp_tag}_{n_train + idx:04d}.jpg"
        cv2.imwrite(os.path.join(val_dir, fname), out_img, encode_params)

    print(
        f"💾 Saved class '{class_name}': {len(train_frames)} train -> {train_dir} | "
        f"{len(val_frames)} val -> {val_dir}"
    )
    return len(train_frames), len(val_frames)


def create_dataset_zip(dataset_dir: str) -> str:
    """Packages `train/` and `val/` into `<dataset_dir>.zip` for one-file Google Drive upload."""
    clean_dir = os.path.normpath(dataset_dir)
    zip_path = clean_dir + ".zip"
    root_name = os.path.basename(clean_dir)

    file_count = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for split in ("train", "val"):
            split_path = os.path.join(clean_dir, split)
            if not os.path.isdir(split_path):
                continue
            for dirpath, _, filenames in os.walk(split_path):
                for fn in sorted(filenames):
                    if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                        full_path = os.path.join(dirpath, fn)
                        rel_path = os.path.relpath(full_path, clean_dir)
                        zf.write(full_path, arcname=os.path.join(root_name, rel_path))
                        file_count += 1

        meta_path = os.path.join(clean_dir, "dataset_info.json")
        if os.path.exists(meta_path):
            zf.write(meta_path, arcname=os.path.join(root_name, "dataset_info.json"))

    size_mb = os.path.getsize(zip_path) / (1024 * 1024)
    print(f"📦 Packaged {file_count} images into ZIP archive ({size_mb:.2f} MB): {zip_path}")
    return zip_path


def record_single_class(
    cam,
    window_title: str,
    class_name: str,
    class_idx: int,
    total_classes: int,
    accent_bgr: tuple,
    target_total: int,
    target_train: int,
    interval: float,
    split_mode: str,
    fps_wait_ms: int,
    swap_rb: bool,
    mirror_preview: bool,
    sense_status: AsyncSenseHatStatus,
):
    """
    Interactive preview + recording state machine for a single class.
    Returns `(recorded_frames, aborted_by_user, mirror_preview)`.
    """
    recorded_frames = []
    state = "PREVIEW"   # PREVIEW -> RECORDING -> (VAL_PROMPT) -> RECORDING -> DONE
    last_capture_time = 0.0
    flash_until = 0.0
    val_prompt_shown = False

    if sense_status is not None:
        sense_status.set_rgb((0, 60, 140))  # Blue = Ready

    print(f"\n📸 [{class_idx + 1}/{total_classes}] Preparing to record class: '{class_name}'")
    print("   Press 's' for auto-capture, SPACE for manual snap, 'p' to pause, 'r' to redo, 'q' to quit.")

    while True:
        raw_frame = cam.read_frame()
        if raw_frame is None:
            time.sleep(0.03)
            continue

        # Both CVCamera (OpenCV) and PICamera (libcamera RGB888) deliver BGR byte order.
        # Optional --swap-rb allows inverting if a custom camera config uses RGB order.
        bgr_raw = cv2.cvtColor(raw_frame, cv2.COLOR_RGB2BGR) if swap_rb else raw_frame

        now = time.perf_counter()
        sharpness = estimate_sharpness(bgr_raw)

        # In block split mode, pause cleanly at the Train -> Val boundary so students
        # vary angle/distance/background instead of leaking identical frames into val/
        if (
            split_mode == "block"
            and state == "RECORDING"
            and not val_prompt_shown
            and len(recorded_frames) >= target_train
            and target_train < target_total
        ):
            state = "VAL_PROMPT"
            val_prompt_shown = True
            if sense_status is not None:
                sense_status.set_rgb((160, 120, 0))  # Amber = Change pose for Val split
            print(
                f"   ↪️ Reached {target_train} TRAIN images for '{class_name}'. "
                "Vary angle/distance/background, then press 's' (or SPACE) for VAL split!"
            )

        # Auto-capture timer
        if state == "RECORDING" and (now - last_capture_time) >= interval:
            recorded_frames.append(np.ascontiguousarray(bgr_raw.copy(), dtype=np.uint8))
            last_capture_time = now
            flash_until = now + 0.14
            if len(recorded_frames) >= target_total:
                state = "DONE"
                if sense_status is not None:
                    sense_status.set_rgb((0, 160, 40))  # Green = Class complete

        # Prepare display copy (optionally mirrored for laptop usability; NEVER mirror saved frame!)
        display_frame = cv2.flip(bgr_raw, 1) if mirror_preview else bgr_raw.copy()

        if state == "PREVIEW":
            hint = f"Position '{class_name}' -> Press [S] Auto-Rec or [SPACE] Snap"
        elif state == "VAL_PROMPT":
            hint = "TRAIN DONE! Vary angle/background -> Press [S] for VAL split"
        elif state == "PAUSED":
            hint = "PAUSED - Adjust object/lighting, then press [S] or [P] to resume"
        elif state == "DONE":
            hint = f"Class '{class_name}' complete ({len(recorded_frames)} images)! Saving..."
        else:
            hint = ""

        render_recorder_hud(
            display_frame=display_frame,
            class_name=class_name,
            class_idx=class_idx,
            total_classes=total_classes,
            accent_bgr=accent_bgr,
            state=state,
            recorded_count=len(recorded_frames),
            target_total=target_total,
            target_train=target_train,
            split_mode=split_mode,
            sharpness=sharpness,
            flash_active=(now < flash_until),
            status_hint=hint,
            mirror_preview=mirror_preview,
        )

        cv2.imshow(window_title, display_frame)

        if state == "DONE":
            cv2.waitKey(550)
            return recorded_frames, False, mirror_preview

        key = cv2.waitKey(fps_wait_ms) & 0xFF

        if key == ord("q") or key == 27:  # 'q' or ESC
            return recorded_frames, True, mirror_preview

        elif key == ord("s"):
            if state in ("PREVIEW", "PAUSED", "VAL_PROMPT"):
                state = "RECORDING"
                last_capture_time = now - interval  # Trigger first snap immediately
                if sense_status is not None:
                    sense_status.set_rgb((180, 20, 20))  # Red = Recording

        elif key == ord("p"):
            if state == "RECORDING":
                state = "PAUSED"
                if sense_status is not None:
                    sense_status.set_rgb((160, 120, 0))
            elif state in ("PAUSED", "VAL_PROMPT"):
                state = "RECORDING"
                last_capture_time = now
                if sense_status is not None:
                    sense_status.set_rgb((180, 20, 20))

        elif key == ord(" "):  # Manual single snapshot
            if len(recorded_frames) < target_total:
                recorded_frames.append(np.ascontiguousarray(bgr_raw.copy(), dtype=np.uint8))
                last_capture_time = now
                flash_until = now + 0.16
                if state == "VAL_PROMPT":
                    state = "PAUSED"
                if len(recorded_frames) >= target_total:
                    state = "DONE"
                    if sense_status is not None:
                        sense_status.set_rgb((0, 160, 40))

        elif key == ord("r"):  # Redo current class from 0
            recorded_frames.clear()
            state = "PREVIEW"
            val_prompt_shown = False
            if sense_status is not None:
                sense_status.set_rgb((0, 60, 140))
            print(f"   🔄 Restarted recording for class '{class_name}'.")

        elif key == ord("n"):  # Finish current class early and move to next
            if len(recorded_frames) > 0:
                print(f"   ⏭️ Finishing '{class_name}' early with {len(recorded_frames)} images.")
            else:
                print(f"   ⏭️ Skipping '{class_name}' (0 images captured).")
            return recorded_frames, False, mirror_preview

        elif key == ord("m"):  # Toggle mirror preview (display only)
            mirror_preview = not mirror_preview


def stop_camera_safely(cam):
    """Safely stops and releases both CVCamera and PICamera instances."""
    for method_name in ("stop", "close"):
        fn = getattr(cam, method_name, None)
        if callable(fn):
            try:
                fn()
            except Exception:
                pass


def main():
    parser = argparse.ArgumentParser(
        description="Dual-platform (Raspberry Pi & Laptop/macOS) custom image dataset recorder for Keras 3 / TFLite."
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=DEFAULT_CLASSES,
        help="List of 4 or 5 class names to record (default: bottle mouse pencilcase raspberry background)",
    )
    parser.add_argument(
        "-o", "--output",
        type=str,
        default=DEFAULT_DATASET_DIR,
        help=f"Output dataset root directory (default: {DEFAULT_DATASET_DIR})",
    )
    parser.add_argument(
        "-n", "--num-images",
        type=int,
        default=DEFAULT_NUM_IMAGES_PER_CLASS,
        help=f"Target images per class (default: {DEFAULT_NUM_IMAGES_PER_CLASS})",
    )
    parser.add_argument(
        "--train-pct",
        type=int,
        default=DEFAULT_TRAIN_PERCENTAGE,
        help=f"Percentage of images placed in train/ vs val/ (default: {DEFAULT_TRAIN_PERCENTAGE})",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=DEFAULT_CAPTURE_INTERVAL,
        help=f"Seconds between auto-captured frames (default: {DEFAULT_CAPTURE_INTERVAL}s)",
    )
    parser.add_argument(
        "--split-mode",
        choices=["block", "random"],
        default="block",
        help="'block' pauses between Train & Val bursts to avoid duplicate-frame leakage (default); 'random' shuffles frames.",
    )
    parser.add_argument(
        "--max-side",
        type=int,
        default=DEFAULT_SAVE_MAX_SIDE,
        help=f"Max width/height in pixels for saved JPEGs (0 = keep native resolution, default: {DEFAULT_SAVE_MAX_SIDE})",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing images inside train/<class> and val/<class> instead of appending.",
    )
    parser.add_argument(
        "--no-zip",
        action="store_true",
        help="Skip creating the ready-to-upload .zip archive after recording.",
    )
    parser.add_argument("--cam-index", type=int, default=0, help="OpenCV webcam index on laptop/macOS (default: 0)")
    parser.add_argument("--raspi", action="store_true", help="Force Raspberry Pi Picamera2 mode")
    parser.add_argument("--laptop", action="store_true", help="Force Laptop/macOS OpenCV webcam mode")
    parser.add_argument("--swap-rb", action="store_true", help="Swap Red/Blue channels if colors appear inverted")
    parser.add_argument("--no-mirror", action="store_true", help="Disable mirrored preview on laptop webcam")
    args = parser.parse_args()

    # Validate arguments
    classes = [c.strip().replace(" ", "_") for c in args.classes if c.strip()]
    if len(classes) < 2:
        print("❌ Please provide at least 2 class names (recommended: 4 or 5 classes).")
        sys.exit(1)

    train_pct = max(50, min(90, args.train_pct))
    target_total = max(4, args.num_images)
    target_train = max(1, int(round(target_total * (train_pct / 100.0))))
    target_val = max(1, target_total - target_train)

    on_raspi = detect_raspberry_pi()
    if args.raspi:
        on_raspi = True
    elif args.laptop:
        on_raspi = False

    resolution_key = "large" if on_raspi else "highres"
    cam_config = CameraConfig(FPS=30, resolution=resolution_key)
    fps_wait_ms = max(1, int(1000 / cam_config.FPS))
    dataset_dir = os.path.abspath(args.output)

    print("=====================================================================")
    print(" 📸 CUSTOM IMAGE DATASET RECORDER (KERAS 3 / TFLITE LAB PIPELINE)")
    print("=====================================================================")
    print(f" 🖥️  Platform Mode : {'Raspberry Pi (Picamera2)' if on_raspi else 'Laptop / macOS (OpenCV Webcam)'}")
    print(f" 🏷️  Classes ({len(classes)})   : {classes}")
    print(f" 🖼️  Per Class     : {target_total} imgs ({target_train} train [{train_pct}%] / {target_val} val [{100 - train_pct}%])")
    print(f" ⏱️  Auto Interval : {args.interval:.2f}s  |  Split Mode: {args.split_mode}")
    print(f" 📂 Output Folder : {dataset_dir}")
    print("=====================================================================")

    # Initialize Camera
    sense_status = None
    if on_raspi:
        cam = PICamera(recording_res=cam_config.resolution)
        sense_status = AsyncSenseHatStatus(enabled=True)
    else:
        cam = CVCamera(recording_res=cam_config.resolution, index_cam=args.cam_index)

    cam.start()

    # Warm-up & automatic fallback on Laptop/macOS if camera index 0 returns no frame
    if not on_raspi:
        got_frame = False
        for _ in range(15):
            if cam.read_frame() is not None:
                got_frame = True
                break
            time.sleep(0.05)

        if not got_frame and args.cam_index == 0:
            print("ℹ️ Camera index 0 returned no frame; trying camera index 1...")
            stop_camera_safely(cam)
            cam = CVCamera(recording_res=cam_config.resolution, index_cam=1)
            cam.start()
            for _ in range(15):
                if cam.read_frame() is not None:
                    got_frame = True
                    break
                time.sleep(0.05)

        if not got_frame:
            print(
                "❌ Could not read frames from webcam.\n"
                "   • On macOS: check System Settings -> Privacy & Security -> Camera for your terminal/IDE.\n"
                "   • Try specifying a different device index with `--cam-index 1`."
            )
            stop_camera_safely(cam)
            sys.exit(1)

    window_title = "Image Recognition Dataset Recorder"
    palette = build_class_palette(classes)
    mirror_preview = (not on_raspi) and (not args.no_mirror)

    summary_counts = {}
    aborted = False

    try:
        for idx, cls_name in enumerate(classes):
            frames, aborted, mirror_preview = record_single_class(
                cam=cam,
                window_title=window_title,
                class_name=cls_name,
                class_idx=idx,
                total_classes=len(classes),
                accent_bgr=palette[cls_name],
                target_total=target_total,
                target_train=target_train,
                interval=args.interval,
                split_mode=args.split_mode,
                fps_wait_ms=fps_wait_ms,
                swap_rb=args.swap_rb,
                mirror_preview=mirror_preview,
                sense_status=sense_status,
            )

            if len(frames) > 0:
                n_tr, n_va = save_class_images(
                    recorded_frames=frames,
                    class_name=cls_name,
                    dataset_dir=dataset_dir,
                    train_pct=train_pct,
                    split_mode=args.split_mode,
                    save_max_side=args.max_side,
                    jpeg_quality=DEFAULT_JPEG_QUALITY,
                    overwrite=args.overwrite,
                )
                summary_counts[cls_name] = {"train": n_tr, "val": n_va, "total": n_tr + n_va}

            if aborted:
                print("\n⚠️ Recording interrupted by user ('q'). Saving any captured classes so far...")
                break

        # Write dataset metadata & optional ready-to-upload ZIP archive
        if summary_counts:
            os.makedirs(dataset_dir, exist_ok=True)
            meta = {
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "platform": "raspberry_pi" if on_raspi else platform.system().lower(),
                "classes": sorted(summary_counts.keys()),
                "split_mode": args.split_mode,
                "train_percentage": train_pct,
                "capture_interval_sec": args.interval,
                "saved_max_side_px": args.max_side,
                "counts": summary_counts,
            }
            meta_path = os.path.join(dataset_dir, "dataset_info.json")
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2, ensure_ascii=False)

            print("\n✅ DATASET RECORDING SUMMARY:")
            grand_train, grand_val = 0, 0
            for cls_name, cnt in summary_counts.items():
                grand_train += cnt["train"]
                grand_val += cnt["val"]
                print(f"   • {cls_name:16s}: {cnt['train']:3d} train | {cnt['val']:3d} val  (total: {cnt['total']})")
            print(f"   --------------------------------------------------")
            print(f"   • {'TOTAL':16s}: {grand_train:3d} train | {grand_val:3d} val  (total: {grand_train + grand_val})")

            zip_path = None
            if not args.no_zip:
                zip_path = create_dataset_zip(dataset_dir)

            print("\n🚀 Next Step (Colab Run 2):")
            if zip_path:
                print(f"   1. Upload '{os.path.basename(zip_path)}' to Google Drive (e.g. /MyDrive/image_recognition/data/).")
                print(f"   2. Set CONFIG['DATA_SOURCE'] = '/content/drive/MyDrive/image_recognition/data/{os.path.basename(zip_path)}'")
            else:
                print(f"   1. Upload folder '{dataset_dir}' to Google Drive.")
                print("   2. Set CONFIG['DATA_SOURCE'] to that Drive folder path in Step 0.C.")
            print("   3. Re-run the notebook from Step 0.C downward!")

            # Show final completion screen until user presses 'q' or ESC (if not already aborted)
            if not aborted:
                if sense_status is not None:
                    sense_status.set_rgb((0, 160, 40))
                while True:
                    raw_frame = cam.read_frame()
                    if raw_frame is None:
                        break
                    bgr_raw = cv2.cvtColor(raw_frame, cv2.COLOR_RGB2BGR) if args.swap_rb else raw_frame
                    disp = cv2.flip(bgr_raw, 1) if mirror_preview else bgr_raw.copy()
                    render_recorder_hud(
                        display_frame=disp,
                        class_name="ALL DONE",
                        class_idx=len(classes) - 1,
                        total_classes=len(classes),
                        accent_bgr=(80, 235, 90),
                        state="DONE",
                        recorded_count=grand_train + grand_val,
                        target_total=grand_train + grand_val,
                        target_train=grand_train,
                        split_mode=args.split_mode,
                        sharpness=estimate_sharpness(bgr_raw),
                        flash_active=False,
                        status_hint="Dataset saved & zipped! Press [Q] or [ESC] to exit",
                        mirror_preview=mirror_preview,
                    )
                    cv2.imshow(window_title, disp)
                    k = cv2.waitKey(fps_wait_ms) & 0xFF
                    if k in (ord("q"), 27):
                        break
    finally:
        if sense_status is not None:
            sense_status.clear()
        stop_camera_safely(cam)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
