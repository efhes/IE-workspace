#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
har_fast_adapt.py — Ultra-Light On-Device Hand Gesture Transfer Learning Engine
Designed for Raspberry Pi 5 + MediaPipe HandLandmarker (`hand_landmarker.task`).

Pretrained Hand Gesture Backbones (MobileNet-equivalent for Hand Landmarks):
  1. `mediapipe_embedder` (Primary in `auto` mode):
     Google MediaPipe's official pretrained `gesture_embedder.tflite` (128-D deep hand
     gesture embedding extracted once from `gesture_recognizer.task`, cached offline at
     `HAR_mediapipe/models/backbones/gesture_embedder.tflite`), fused with 104-D
     invariant 3D Hand Biomechanics (232-D total).
  2. `asl_hybrid` (Automatic 100%-offline fallback & local pretrained backbone):
     Reuses the local pretrained Sign-Language Alphabet CNN (`poses.weights.h5`, trained
     on 27 ASL letters) via a pure-NumPy forward pass through its penultimate 32-D layer
     on canonical centered/scaled 2D hand coordinates, fused with 104-D invariant 3D Hand
     Biomechanics (136-D total; 98.9% accuracy on `data/new_dataset`, ~7 ms training!).
  3. Also supports explicit `--backbone asl` (32-D) or `--backbone biomechanics` (104-D).

Features:
  - Standardized L2 Multinomial Logistic Regression head (~5-15 ms training on Pi 5),
    with automatic Nearest-Centroid fallback for ultra-few-shot (<3 frames/class).
  - Dual open-set rejection: optional `'rest'`/`'neutral'` class + Unknown rejection via
    Softmax confidence threshold and standardized RMS z-distance (`z_dist`).
  - Instant finger extension explainability (`T I M R P` extended/curled state) + fast
    pure-OpenCV 21-point hand skeleton drawing (<0.2 ms).
  - Saves compact `<gestures>-HAR_MediaPipe_Live.har_head.npz` (~10-35 KB) + `.classes.json`.
"""

from __future__ import annotations

import io
import json
import math
import os
import threading
import time
import urllib.request
import warnings
import zipfile
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import h5py
import numpy as np
from sklearn.linear_model import LogisticRegression


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DEFAULT_MODELS_DIR = os.path.join(PROJECT_DIR, "models")
DEFAULT_BACKBONE_DIR = os.path.join(DEFAULT_MODELS_DIR, "backbones")
DEFAULT_HAND_LANDMARKER_PATH = os.path.join(DEFAULT_MODELS_DIR, "hand_landmarker.task")
DEFAULT_GESTURE_EMBEDDER_PATH = os.path.join(DEFAULT_BACKBONE_DIR, "gesture_embedder.tflite")
DEFAULT_ASL_WEIGHTS_PATH = os.path.join(DEFAULT_MODELS_DIR, "poses.weights.h5")
DEFAULT_ASL_H5_FALLBACK = os.path.join(DEFAULT_MODELS_DIR, "poses.h5")

MEDIAPIPE_GESTURE_TASK_URLS = [
    "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/latest/gesture_recognizer.task",
    "https://storage.googleapis.com/mediapipe-tasks/gesture_recognizer/gesture_recognizer.task",
]

NEUTRAL_GESTURE_NAMES = {"rest", "reposo", "neutral", "neutro", "none", "nada", "background", "fondo", "idle"}

# MediaPipe 21-point Hand Skeleton Topology
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # Index
    (5, 9), (9, 10), (10, 11), (11, 12),     # Middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # Ring
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky + Palm base
]
FINGER_CHAINS = [
    (0, 1, 2, 3, 4),     # Thumb
    (0, 5, 6, 7, 8),     # Index
    (0, 9, 10, 11, 12),  # Middle
    (0, 13, 14, 15, 16), # Ring
    (0, 17, 18, 19, 20), # Pinky
]
FINGER_TIPS = [4, 8, 12, 16, 20]
FINGER_SHORT_NAMES = ["T", "I", "M", "R", "P"]


def _create_tflite_interpreter(model_path: str, num_threads: int = 2):
    try:
        from ai_edge_litert.interpreter import Interpreter as LiteRTInterpreter
        return LiteRTInterpreter(model_path=model_path, num_threads=num_threads)
    except ImportError:
        import tensorflow as tf

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, message=".*tf.lite.Interpreter is deprecated.*")
            return tf.lite.Interpreter(model_path=model_path, num_threads=num_threads)


def ensure_mediapipe_gesture_embedder(
    embedder_path: str = DEFAULT_GESTURE_EMBEDDER_PATH,
    status_cb: Optional[Callable[[str], None]] = None,
    timeout_sec: float = 15.0,
) -> Optional[str]:
    """
    Ensures Google MediaPipe's pretrained `gesture_embedder.tflite` (~1.4 MB, 128-D)
    is cached locally. On first run, downloads `gesture_recognizer.task` and extracts
    the inner `gesture_embedder.tflite`. Returns path on success, or None if offline.
    """
    if os.path.isfile(embedder_path) and os.path.getsize(embedder_path) > 50_000:
        return embedder_path

    os.makedirs(os.path.dirname(os.path.abspath(embedder_path)), exist_ok=True)
    if status_cb:
        status_cb("Downloading MediaPipe pretrained gesture embedder (one-time)...")
    print("🔧 First-time setup: downloading MediaPipe pretrained gesture_embedder.tflite...")

    last_err = None
    for url in MEDIAPIPE_GESTURE_TASK_URLS:
        try:
            with urllib.request.urlopen(url, timeout=timeout_sec) as resp:
                bundle_bytes = resp.read()

            # gesture_recognizer.task is a ZIP containing hand_gesture_recognizer.task (also a ZIP)
            embedder_bytes = _find_tflite_in_nested_zip(bundle_bytes, "gesture_embedder.tflite")
            if embedder_bytes is None:
                raise RuntimeError("gesture_embedder.tflite not found inside gesture_recognizer.task bundle")

            tmp_path = embedder_path + ".tmp"
            with open(tmp_path, "wb") as f:
                f.write(embedder_bytes)
            os.replace(tmp_path, embedder_path)

            size_mb = len(embedder_bytes) / (1024.0 * 1024.0)
            print(f"✅ Cached MediaPipe pretrained gesture_embedder.tflite ({size_mb:.2f} MB): {embedder_path}")
            return embedder_path
        except Exception as e:
            last_err = e

    print(f"ℹ️ Could not fetch MediaPipe gesture_embedder.tflite ({last_err}). Using local pretrained ASL + 3D Biomechanics backbone.")
    return None


def _find_tflite_in_nested_zip(raw_bytes: bytes, target_suffix: str) -> Optional[bytes]:
    """Recursively searches a MediaPipe `.task` ZIP bundle for an embedded `.tflite` file."""
    try:
        with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zf:
            for name in zf.namelist():
                if name.endswith(target_suffix):
                    return zf.read(name)
            for name in zf.namelist():
                if name.endswith((".task", ".zip")):
                    found = _find_tflite_in_nested_zip(zf.read(name), target_suffix)
                    if found is not None:
                        return found
    except zipfile.BadZipFile:
        return None
    return None


class MediaPipeGestureEmbedder:
    """
    Runs Google MediaPipe's pretrained `gesture_embedder.tflite` (128-D) in <0.5 ms
    on `(hand [1,21,3], handedness [1,1], world_hand [1,21,3])`.
    """

    def __init__(self, embedder_path: str, num_threads: int = 2):
        self.embedder_path = embedder_path
        self._lock = threading.Lock()
        self.interpreter = _create_tflite_interpreter(embedder_path, num_threads=num_threads)
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        self.dim = int(self.output_details[0]["shape"][-1])

    def embed(
        self,
        hand_norm_3d: np.ndarray,
        world_hand_3d: np.ndarray,
        handedness_score: float,
    ) -> np.ndarray:
        hand_in = hand_norm_3d.astype(np.float32).reshape(1, 21, 3)
        world_in = world_hand_3d.astype(np.float32).reshape(1, 21, 3)
        h_in = np.array([[float(handedness_score)]], dtype=np.float32)

        with self._lock:
            for det in self.input_details:
                name = det["name"].lower()
                shape = tuple(det["shape"])
                if "world" in name:
                    val = world_in
                elif "handed" in name or shape == (1, 1):
                    val = h_in
                else:
                    val = hand_in
                self.interpreter.set_tensor(det["index"], val.astype(det["dtype"], copy=False))
            self.interpreter.invoke()
            out = np.array(self.interpreter.get_tensor(self.output_details[0]["index"]), dtype=np.float32).reshape(-1)
        return out


class PretrainedASLBackbone:
    """
    Pure-NumPy penultimate-layer (32-D) feature extractor loaded directly from the local
    pretrained Sign-Language Alphabet CNN (`HAR_mediapipe/models/poses.weights.h5` / `poses.h5`).
    Zero TensorFlow/Keras runtime needed (<0.05 ms/frame), canonicalized for position & scale invariance!
    """

    def __init__(self, weights_path: str = DEFAULT_ASL_WEIGHTS_PATH):
        self.weights_path = weights_path
        self.conv_w: Optional[np.ndarray] = None  # (5, 16)
        self.conv_b: Optional[np.ndarray] = None  # (16,)
        self.d1_w: Optional[np.ndarray] = None    # (672, 32)
        self.d1_b: Optional[np.ndarray] = None    # (32,)
        self.dim = 32
        self._load_weights()

    def _load_weights(self):
        candidates = [self.weights_path, DEFAULT_ASL_WEIGHTS_PATH, DEFAULT_ASL_H5_FALLBACK]
        for path in candidates:
            if not path or not os.path.isfile(path):
                continue
            try:
                with h5py.File(path, "r") as f:
                    if "layers" in f and "conv2d" in f["layers"] and "dense" in f["layers"]:
                        self.conv_w = np.array(f["layers/conv2d/vars/0"], dtype=np.float32)[:, 0, 0, :]
                        self.conv_b = np.array(f["layers/conv2d/vars/1"], dtype=np.float32)
                        self.d1_w = np.array(f["layers/dense/vars/0"], dtype=np.float32)
                        self.d1_b = np.array(f["layers/dense/vars/1"], dtype=np.float32)
                        self.weights_path = path
                        return
                    elif "model_weights" in f:
                        mw = f["model_weights"]
                        cw = mw["conv2d/conv2d/kernel:0"]
                        cb = mw["conv2d/conv2d/bias:0"]
                        dw = mw["dense/dense/kernel:0"]
                        db = mw["dense/dense/bias:0"]
                        self.conv_w = np.array(cw, dtype=np.float32)[:, 0, 0, :]
                        self.conv_b = np.array(cb, dtype=np.float32)
                        self.d1_w = np.array(dw, dtype=np.float32)
                        self.d1_b = np.array(db, dtype=np.float32)
                        self.weights_path = path
                        return
            except Exception:
                continue
        raise FileNotFoundError(
            f"Could not load pretrained ASL weights from {DEFAULT_ASL_WEIGHTS_PATH} or {DEFAULT_ASL_H5_FALLBACK}."
        )

    def embed(self, pts2d_math: np.ndarray) -> np.ndarray:
        """
        Canonicalizes 21 `(x, 1-y)` hand landmarks to centered `(0.5, 0.5)` + standard span `0.20`
        (providing position & distance invariance) and runs `Conv2D(16, (5,1), relu) -> Dense(32, relu)`.
        """
        x = np.asarray(pts2d_math, dtype=np.float32).copy()
        c = x.mean(axis=0, keepdims=True)
        span = max(float(np.max(np.linalg.norm(x - c, axis=1))), 1e-5)
        x = (x - c) * (0.20 / span) + 0.5

        padded = np.pad(x, ((2, 2), (0, 0)), mode="constant")
        out = np.zeros((21, 2, 16), dtype=np.float32)
        for t in range(5):
            out += padded[t : t + 21, :, None] * self.conv_w[t][None, None, :]
        out = np.maximum(out + self.conv_b[None, None, :], 0.0)
        return np.maximum(out.reshape(-1) @ self.d1_w + self.d1_b, 0.0).astype(np.float32)


def compute_hand_biomechanics(pts3d: np.ndarray) -> Tuple[np.ndarray, List[bool]]:
    """
    Computes a 104-D position-, scale-, and aspect-invariant 3D hand representation
    (preserving 3D orientation so directional gestures like left/right/up/down/stop work!):
      - 63-D wrist-centered, palm-scale-normalized 3D coordinates (21 x 3)
      - 15-D finger joint bending cosines (3 joints x 5 fingers)
      - 10-D pairwise fingertip distances
      - 5-D fingertip-to-wrist + 5-D fingertip-to-palm-center distances
      - 6-D 3D palm up-axis & palm normal unit vectors
    Also returns `fingers_extended` (5 booleans for `[Thumb, Index, Middle, Ring, Pinky]`).
    """
    p = pts3d.astype(np.float32) - pts3d[0:1].astype(np.float32)
    palm_scale = float(np.linalg.norm(p[9])) + float(np.linalg.norm(p[5] - p[17])) * 0.5
    if palm_scale < 1e-6:
        palm_scale = 1.0
    pn = p / palm_scale  # (21, 3)

    angles: List[float] = []
    fingers_extended: List[bool] = []
    for f_idx, chain in enumerate(FINGER_CHAINS):
        f_cos = []
        for i in range(3):
            v1 = pn[chain[i + 1]] - pn[chain[i]]
            v2 = pn[chain[i + 2]] - pn[chain[i + 1]]
            cos_val = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6))
            angles.append(cos_val)
            f_cos.append(cos_val)
        # Straight finger: adjacent bone vectors nearly parallel (cos close to +1.0)
        if f_idx == 0:  # Thumb has wider natural angle at CMC
            fingers_extended.append(f_cos[1] > 0.72 and f_cos[2] > 0.72)
        else:
            fingers_extended.append(f_cos[1] > 0.65 and f_cos[2] > 0.60)

    tip_dists = [
        float(np.linalg.norm(pn[FINGER_TIPS[i]] - pn[FINGER_TIPS[j]]))
        for i in range(5)
        for j in range(i + 1, 5)
    ]
    palm_center = np.mean(pn[[0, 5, 9, 13, 17]], axis=0)
    tip_wrist = [float(np.linalg.norm(pn[t])) for t in FINGER_TIPS]
    tip_palm = [float(np.linalg.norm(pn[t] - palm_center)) for t in FINGER_TIPS]

    v_up = pn[9] / (np.linalg.norm(pn[9]) + 1e-6)
    v_across = pn[5] - pn[17]
    v_norm = np.cross(v_up, v_across)
    v_norm = v_norm / (np.linalg.norm(v_norm) + 1e-6)

    feat = np.concatenate(
        [
            pn.reshape(-1),
            np.array(angles + tip_dists + tip_wrist + tip_palm, dtype=np.float32),
            v_up.astype(np.float32),
            v_norm.astype(np.float32),
        ]
    ).astype(np.float32)
    return feat, fingers_extended


def compute_hand_bbox(
    landmarks_norm_xy: np.ndarray,
    frame_w: int,
    frame_h: int,
    pad_frac: float = 0.14,
) -> Tuple[int, int, int, int]:
    xs = landmarks_norm_xy[:, 0] * float(frame_w)
    ys = landmarks_norm_xy[:, 1] * float(frame_h)
    x1, x2 = float(np.min(xs)), float(np.max(xs))
    y1, y2 = float(np.min(ys)), float(np.max(ys))
    bw, bh = max(20.0, x2 - x1), max(20.0, y2 - y1)
    px, py = bw * pad_frac, bh * pad_frac
    return (
        max(6, int(round(x1 - px))),
        max(6, int(round(y1 - py))),
        min(frame_w - 6, int(round(x2 + px))),
        min(frame_h - 6, int(round(y2 + py))),
    )


def draw_hand_skeleton_fast(
    bgr_frame: np.ndarray,
    landmarks_norm_xy: np.ndarray,
    accent_bgr: Tuple[int, int, int] = (80, 235, 160),
    mirror: bool = False,
):
    """Draws a crisp 21-point hand skeleton with highlighted fingertips in <0.2 ms."""
    if landmarks_norm_xy is None or len(landmarks_norm_xy) < 21:
        return
    h, w = bgr_frame.shape[:2]
    xs = (1.0 - landmarks_norm_xy[:, 0]) if mirror else landmarks_norm_xy[:, 0]
    ys = landmarks_norm_xy[:, 1]
    pts = np.column_stack((np.round(xs * w), np.round(ys * h))).astype(np.int32)

    bone_col = tuple(int(c * 0.80) for c in accent_bgr)
    for a, b in HAND_CONNECTIONS:
        cv2.line(bgr_frame, tuple(pts[a]), tuple(pts[b]), bone_col, 2, cv2.LINE_AA)

    for idx in range(21):
        pt = tuple(pts[idx])
        if idx in FINGER_TIPS:
            cv2.circle(bgr_frame, pt, 5, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(bgr_frame, pt, 5, accent_bgr, 2, cv2.LINE_AA)
        elif idx == 0:
            cv2.circle(bgr_frame, pt, 5, accent_bgr, -1, cv2.LINE_AA)
        else:
            cv2.circle(bgr_frame, pt, 3, (230, 230, 230), -1, cv2.LINE_AA)


class HandFeatureExtractor:
    """
    Thread-safe MediaPipe HandLandmarker + Pretrained Hand Gesture Backbone extractor.
    Supports:
      - `auto`: MediaPipe pretrained `gesture_embedder.tflite` (128-D) + 3D Biomechanics (104-D),
                falling back automatically offline to `asl_hybrid` (ASL `poses.weights.h5` 32-D + 104-D).
      - `mediapipe`: MediaPipe `gesture_embedder.tflite` (128-D) + 3D Biomechanics (104-D)
      - `asl_hybrid`: Local pretrained ASL `poses.weights.h5` (32-D) + 3D Biomechanics (104-D)
      - `asl`: Local pretrained ASL `poses.weights.h5` (32-D) only
      - `biomechanics`: 3D Hand Biomechanics (104-D) only
    """

    def __init__(
        self,
        landmarker_path: str = DEFAULT_HAND_LANDMARKER_PATH,
        backbone_mode: str = "auto",
        embedder_path: str = DEFAULT_GESTURE_EMBEDDER_PATH,
        asl_weights_path: str = DEFAULT_ASL_WEIGHTS_PATH,
        status_cb: Optional[Callable[[str], None]] = None,
    ):
        if not os.path.isfile(landmarker_path):
            raise FileNotFoundError(f"MediaPipe HandLandmarker not found at '{landmarker_path}'.")
        self.landmarker_path = landmarker_path
        self._lock = threading.Lock()
        self.mp_embedder: Optional[MediaPipeGestureEmbedder] = None
        self.asl_backbone: Optional[PretrainedASLBackbone] = None
        self.active_backbone = backbone_mode

        # Resolve pretrained backbone(s)
        if backbone_mode in ("auto", "mediapipe"):
            emb_file = ensure_mediapipe_gesture_embedder(embedder_path, status_cb=status_cb)
            if emb_file is not None:
                try:
                    self.mp_embedder = MediaPipeGestureEmbedder(emb_file, num_threads=2)
                    self.active_backbone = "mediapipe_embedder+bio"
                except Exception as e:
                    print(f"⚠️ Could not initialize MediaPipe gesture_embedder ({e}). Falling back to local ASL backbone.")
                    self.mp_embedder = None

        if self.mp_embedder is None and backbone_mode in ("auto", "mediapipe", "asl_hybrid", "asl"):
            try:
                self.asl_backbone = PretrainedASLBackbone(asl_weights_path)
                self.active_backbone = "asl_poses" if backbone_mode == "asl" else "asl_poses+bio"
            except Exception as e:
                print(f"⚠️ Local ASL weights unavailable ({e}). Using pure 3D Hand Biomechanics.")
                self.active_backbone = "biomechanics"
        elif backbone_mode == "biomechanics":
            self.active_backbone = "biomechanics"

        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        base_options = mp_python.BaseOptions(model_asset_path=landmarker_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=1,
            min_hand_detection_confidence=0.45,
            min_tracking_confidence=0.45,
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        print(f"🧠 Hand Backbone Ready: {self.active_backbone}")

    def extract(self, rgb_frame: np.ndarray) -> dict:
        t0 = time.perf_counter()
        h, w = rgb_frame.shape[:2]
        mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_frame))

        with self._lock:
            result = self.detector.detect(mp_img)

        hand_lms = getattr(result, "hand_landmarks", None)
        if not hand_lms:
            return {
                "hand_detected": False,
                "features": None,
                "landmarks_norm_xy": None,
                "hand_bbox": None,
                "handedness": "",
                "fingers_extended": [],
                "latency_ms": (time.perf_counter() - t0) * 1000.0,
            }

        hl = hand_lms[0][:21]
        world_lms = getattr(result, "hand_world_landmarks", None)
        wl = world_lms[0][:21] if world_lms and len(world_lms) > 0 else hl

        hand_label = "Right"
        hand_score = 1.0
        handed_list = getattr(result, "handedness", None)
        if handed_list and len(handed_list) > 0 and len(handed_list[0]) > 0:
            hand_label = str(handed_list[0][0].category_name)
            # MediaPipe gesture_embedder expects handedness scalar (Right=1.0, Left=0.0)
            hand_score = 1.0 if hand_label.lower() == "right" else 0.0

        lm_draw = np.array([[float(l.x), float(l.y)] for l in hl], dtype=np.float32)
        lm_math = np.array([[float(l.x), float(1.0 - l.y)] for l in hl], dtype=np.float32)
        lm_norm_3d = np.array([[float(l.x), float(l.y), float(l.z)] for l in hl], dtype=np.float32)
        lm_world_3d = np.array([[float(l.x), float(l.y), float(l.z)] for l in wl], dtype=np.float32)

        hand_bbox = compute_hand_bbox(lm_draw, w, h)
        bio_vec, fingers_extended = compute_hand_biomechanics(lm_world_3d)

        if self.active_backbone == "mediapipe_embedder+bio" and self.mp_embedder is not None:
            mp_emb = self.mp_embedder.embed(lm_norm_3d, lm_world_3d, hand_score)
            feat = np.concatenate([mp_emb, bio_vec], axis=0).astype(np.float32)
        elif self.active_backbone == "asl_poses+bio" and self.asl_backbone is not None:
            asl_emb = self.asl_backbone.embed(lm_math)
            feat = np.concatenate([asl_emb, bio_vec], axis=0).astype(np.float32)
        elif self.active_backbone == "asl_poses" and self.asl_backbone is not None:
            feat = self.asl_backbone.embed(lm_math)
        else:
            feat = bio_vec

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "hand_detected": True,
            "features": feat,
            "landmarks_norm_xy": lm_draw,
            "hand_bbox": hand_bbox,
            "handedness": hand_label,
            "fingers_extended": fingers_extended,
            "latency_ms": latency_ms,
        }

    def close(self):
        try:
            self.detector.close()
        except Exception:
            pass


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    denom = float(np.sum(exps))
    if denom <= 1e-12:
        return np.full_like(logits, 1.0 / len(logits), dtype=np.float32)
    return (exps / denom).astype(np.float32)


@dataclass
class HARLinearHead:
    """Lightweight trained hand gesture linear classifier + standardized OOD Unknown rejection."""

    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    W: np.ndarray
    b: np.ndarray
    class_names: List[str]
    centroids_z: np.ndarray
    dist_ceilings: np.ndarray
    backbone_name: str = "asl_poses+bio"
    conf_threshold: float = 0.55
    ood_dist_threshold: float = 2.60
    val_acc: Optional[float] = None
    train_time_sec: float = 0.0
    method: str = "logreg_l2"
    num_frames_per_class: Dict[str, int] = field(default_factory=dict)

    def predict(
        self,
        features: np.ndarray,
        conf_threshold: Optional[float] = None,
        use_ood_rejection: bool = True,
    ) -> dict:
        x = np.asarray(features, dtype=np.float32)
        z = (x - self.scaler_mean) / self.scaler_scale
        logits = z @ self.W + self.b
        probs = _softmax(logits)

        pred_idx = int(np.argmax(probs))
        raw_label = self.class_names[pred_idx]
        max_prob = float(probs[pred_idx])

        diff = z - self.centroids_z[pred_idx]
        z_dist = float(np.sqrt(np.mean(diff * diff)))

        thr = self.conf_threshold if conf_threshold is None else float(conf_threshold)
        is_neutral = raw_label.lower() in NEUTRAL_GESTURE_NAMES
        is_unknown = False
        reject_reason = ""

        if not is_neutral and thr > 0.0:
            if max_prob < thr:
                is_unknown = True
                reject_reason = f"{max_prob * 100:.0f}% < {thr * 100:.0f}%"
            elif use_ood_rejection:
                ceil = max(self.ood_dist_threshold, float(self.dist_ceilings[pred_idx]))
                if z_dist > ceil:
                    is_unknown = True
                    reject_reason = f"ood z={z_dist:.2f} > {ceil:.2f}"

        return {
            "probs": probs,
            "pred_idx": pred_idx,
            "raw_label": raw_label,
            "display_label": "Unknown" if is_unknown else raw_label,
            "confidence": max_prob * 100.0,
            "z_dist": z_dist,
            "is_neutral": is_neutral,
            "is_unknown": is_unknown,
            "reject_reason": reject_reason,
        }

    def save(
        self,
        output_dir: str = DEFAULT_MODELS_DIR,
        model_key: str = "HAR_MediaPipe_Live",
    ) -> Dict[str, str]:
        os.makedirs(output_dir, exist_ok=True)
        root_classes = "_".join(c.replace(" ", "") for c in self.class_names)
        if len(root_classes) > 72:
            root_classes = f"{len(self.class_names)}gest_" + root_classes[:56]
        base_name = f"{root_classes}-{model_key}"

        head_path = os.path.join(output_dir, f"{base_name}.har_head.npz")
        classes_path = os.path.join(output_dir, f"{base_name}.classes.json")

        np.savez_compressed(
            head_path,
            scaler_mean=self.scaler_mean.astype(np.float32),
            scaler_scale=self.scaler_scale.astype(np.float32),
            W=self.W.astype(np.float32),
            b=self.b.astype(np.float32),
            centroids_z=self.centroids_z.astype(np.float32),
            dist_ceilings=self.dist_ceilings.astype(np.float32),
            class_names=np.array(self.class_names, dtype=object),
            backbone_name=np.array([self.backbone_name], dtype=object),
            conf_threshold=np.array([self.conf_threshold], dtype=np.float32),
            ood_dist_threshold=np.array([self.ood_dist_threshold], dtype=np.float32),
            val_acc=np.array([-1.0 if self.val_acc is None else float(self.val_acc)], dtype=np.float32),
            train_time_sec=np.array([self.train_time_sec], dtype=np.float32),
            method=np.array([self.method], dtype=object),
        )

        meta = {
            "class_names": list(self.class_names),
            "num_classes": len(self.class_names),
            "backbone_name": self.backbone_name,
            "feature_dim": int(self.W.shape[0]),
            "model_key": model_key,
            "head_file": os.path.basename(head_path),
            "method": self.method,
            "conf_threshold": float(self.conf_threshold),
            "ood_dist_threshold": float(self.ood_dist_threshold),
            "val_acc": None if self.val_acc is None else round(float(self.val_acc), 2),
            "train_time_sec": round(float(self.train_time_sec), 4),
            "num_frames_per_class": dict(self.num_frames_per_class),
        }
        with open(classes_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

        return {"head_path": head_path, "classes_path": classes_path}

    @classmethod
    def load(cls, head_path: str) -> "HARLinearHead":
        data = np.load(head_path, allow_pickle=True)
        val_acc_raw = float(data["val_acc"][0]) if "val_acc" in data else -1.0
        return cls(
            scaler_mean=np.asarray(data["scaler_mean"], dtype=np.float32),
            scaler_scale=np.asarray(data["scaler_scale"], dtype=np.float32),
            W=np.asarray(data["W"], dtype=np.float32),
            b=np.asarray(data["b"], dtype=np.float32),
            class_names=[str(x) for x in data["class_names"].tolist()],
            centroids_z=np.asarray(data["centroids_z"], dtype=np.float32),
            dist_ceilings=np.asarray(data["dist_ceilings"], dtype=np.float32),
            backbone_name=str(data["backbone_name"][0]) if "backbone_name" in data else "asl_poses+bio",
            conf_threshold=float(data["conf_threshold"][0]) if "conf_threshold" in data else 0.55,
            ood_dist_threshold=float(data["ood_dist_threshold"][0]) if "ood_dist_threshold" in data else 2.60,
            val_acc=None if val_acc_raw < 0 else val_acc_raw,
            train_time_sec=float(data["train_time_sec"][0]) if "train_time_sec" in data else 0.0,
            method=str(data["method"][0]) if "method" in data else "logreg_l2",
        )


def _fit_standardized_linear(
    X: np.ndarray,
    y: np.ndarray,
    num_classes: int,
    reg_c: float = 1.0,
    use_logreg: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    mean = np.mean(X, axis=0, dtype=np.float64).astype(np.float32)
    std = np.std(X, axis=0, dtype=np.float64).astype(np.float32)
    scale = np.where(std < 1e-4, 1.0, std).astype(np.float32)
    Z = (X - mean) / scale

    counts = np.bincount(y, minlength=num_classes)
    if use_logreg and np.min(counts) >= 3:
        clf = LogisticRegression(
            C=reg_c,
            max_iter=300,
            solver="lbfgs",
            class_weight="balanced",
        )
        clf.fit(Z, y)
        if num_classes == 2 and clf.coef_.shape[0] == 1:
            w_bin = clf.coef_[0].astype(np.float32)
            b_bin = float(clf.intercept_[0])
            W = np.stack([-0.5 * w_bin, 0.5 * w_bin], axis=1).astype(np.float32)
            b = np.array([-0.5 * b_bin, 0.5 * b_bin], dtype=np.float32)
        else:
            W = clf.coef_.T.astype(np.float32)
            b = clf.intercept_.astype(np.float32)
        return mean, scale, W, b, "logreg_l2"

    # Ultra-few-shot fallback (<3 frames/class)
    D = Z.shape[1]
    W = np.zeros((D, num_classes), dtype=np.float32)
    b = np.zeros((num_classes,), dtype=np.float32)
    tau = 1.0 / max(1.0, math.sqrt(float(D)))
    for c in range(num_classes):
        mask = y == c
        if np.any(mask):
            mu = Z[mask].mean(axis=0)
            W[:, c] = mu * tau
            b[c] = -0.5 * float(np.dot(mu, mu)) * tau
    return mean, scale, W, b, "centroid_fewshot"


def train_har_head(
    class_features: Dict[str, List[np.ndarray]],
    backbone_name: str = "asl_poses+bio",
    reg_c: float = 1.0,
    conf_threshold: float = 0.55,
    ood_dist_threshold: float = 2.60,
) -> HARLinearHead:
    """
    Trains a HARLinearHead on per-class lists of extracted hand gesture embeddings:
      1. Anti-leakage block hold-out validation (last 20% of frames/class) -> honest Val Acc.
      2. Final fit on 100% of frames.
      3. Standardized centroids & per-class RMS z-distance ceilings for Unknown rejection.
    """
    t0 = time.perf_counter()

    valid_classes = sorted([c for c, feats in class_features.items() if len(feats) > 0])
    if len(valid_classes) < 2:
        raise ValueError(f"Need at least 2 gesture classes with detected hands (got {len(valid_classes)}).")

    num_classes = len(valid_classes)
    num_frames_per_class = {c: len(class_features[c]) for c in valid_classes}

    # --- Step 1: Anti-leakage block hold-out validation estimate ---
    val_acc: Optional[float] = None
    if all(len(class_features[c]) >= 5 for c in valid_classes):
        X_tr_list, y_tr_list = [], []
        X_va_list, y_va_list = [], []
        for idx, cls_name in enumerate(valid_classes):
            feats = class_features[cls_name]
            n_val = max(1, int(round(len(feats) * 0.20)))
            n_tr = len(feats) - n_val
            X_tr_list.append(np.stack(feats[:n_tr], axis=0))
            y_tr_list.append(np.full(n_tr, idx, dtype=np.int32))
            X_va_list.append(np.stack(feats[n_tr:], axis=0))
            y_va_list.append(np.full(n_val, idx, dtype=np.int32))

        X_tr = np.concatenate(X_tr_list, axis=0).astype(np.float32)
        y_tr = np.concatenate(y_tr_list, axis=0)
        X_va = np.concatenate(X_va_list, axis=0).astype(np.float32)
        y_va = np.concatenate(y_va_list, axis=0)

        m_v, s_v, W_v, b_v, _ = _fit_standardized_linear(X_tr, y_tr, num_classes=num_classes, reg_c=reg_c)
        Z_va = (X_va - m_v) / s_v
        preds_va = np.argmax(Z_va @ W_v + b_v, axis=-1)
        val_acc = float(np.mean(preds_va == y_va) * 100.0)

    # --- Step 2: Fit final classifier on 100% of captured frames ---
    X_all_list, y_all_list = [], []
    for idx, cls_name in enumerate(valid_classes):
        arr = np.stack(class_features[cls_name], axis=0).astype(np.float32)
        X_all_list.append(arr)
        y_all_list.append(np.full(len(arr), idx, dtype=np.int32))

    X_all = np.concatenate(X_all_list, axis=0)
    y_all = np.concatenate(y_all_list, axis=0)

    min_frames = min(num_frames_per_class.values())
    mean, scale, W, b, method = _fit_standardized_linear(
        X_all, y_all, num_classes=num_classes, reg_c=reg_c, use_logreg=(min_frames >= 3)
    )

    # --- Step 3: Per-class standardized centroids & adaptive RMS z-distance ceilings ---
    Z_all = (X_all - mean) / scale
    D = Z_all.shape[1]
    centroids_z = np.zeros((num_classes, D), dtype=np.float32)
    dist_ceilings = np.full((num_classes,), ood_dist_threshold, dtype=np.float32)

    for idx in range(num_classes):
        z_cls = Z_all[y_all == idx]
        c_z = np.mean(z_cls, axis=0, dtype=np.float32)
        centroids_z[idx] = c_z
        if len(z_cls) >= 4:
            rms_d = np.sqrt(np.mean((z_cls - c_z) ** 2, axis=1))
            p95 = float(np.percentile(rms_d, 95))
            dist_ceilings[idx] = float(np.clip(p95 * 1.65 + 0.55, 1.80, 4.20))

    train_time_sec = time.perf_counter() - t0

    return HARLinearHead(
        scaler_mean=mean,
        scaler_scale=scale,
        W=W,
        b=b,
        class_names=valid_classes,
        centroids_z=centroids_z,
        dist_ceilings=dist_ceilings,
        backbone_name=backbone_name,
        conf_threshold=conf_threshold,
        ood_dist_threshold=ood_dist_threshold,
        val_acc=val_acc,
        train_time_sec=train_time_sec,
        method=method,
        num_frames_per_class=num_frames_per_class,
    )
