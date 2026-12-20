#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fer_fast_adapt.py — Ultra-Light On-Device Facial Expression Adaptation Engine
Designed for Raspberry Pi 5 + MediaPipe FaceLandmarker (`face_landmarker.task`).

Key Architecture:
  1. Uses the local MediaPipe `face_landmarker.task` (zero internet download, zero
     TensorFlow/Keras training overhead!) to extract per-frame:
       - 52 ARKit semantic Face Blendshapes (pose-, scale-, aspect-, and lighting-invariant
         Action Unit coefficients in [0, 1]), AND
       - 478 2D facial landmarks normalized via L0 (translation) + Size + Rotation.
  2. Default mode (`blendshapes`, 52-D) fits a Standardized L2 Multinomial Logistic
     Regression head in ~5-15 ms on CPU (or Nearest-Centroid fallback for <3 frames/class).
  3. Provides dual open-set rejection: optional `'neutral'` resting class + Unknown
     rejection via both Softmax confidence threshold and standardized RMS z-distance
     from training expression centroids.
  4. Computes zero-cost Facial Action Unit explainability (Top-3 active blendshapes
     driving the current prediction) + fast OpenCV face contours & bounding box.
  5. Saves compact `<classes>-FER_MediaPipe_Live.fer_head.npz` (~10-40 KB) + `.classes.json`.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DEFAULT_MODELS_DIR = os.path.join(PROJECT_DIR, "models")
DEFAULT_LANDMARKER_PATH = os.path.join(DEFAULT_MODELS_DIR, "face_landmarker.task")

NEUTRAL_CLASS_NAMES = {"neutral", "neutro", "normal", "blank", "calm", "none", "background", "fondo", "nada"}

# Standard MediaPipe FaceMesh contour loops for ultra-fast pure-OpenCV drawing (<0.3 ms)
FACE_OVAL_IDX = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
]
LIPS_OUTER_IDX = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
LIPS_INNER_IDX = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
LEFT_EYE_IDX = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE_IDX = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
LEFT_BROW_IDX = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
RIGHT_BROW_IDX = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
NOSE_BRIDGE_IDX = [168, 6, 197, 195, 5, 4, 1, 19, 94, 2]
LEFT_IRIS_IDX = [468, 469, 470, 471, 472]
RIGHT_IRIS_IDX = [473, 474, 475, 476, 477]


def normalize_landmarks_l0_size_rot(
    pts_xy: np.ndarray,
    aspect_ratio: float = 1.0,
    target_dist: float = 0.25,
    left_eye_idx: int = 33,
    right_eye_idx: int = 263,
) -> np.ndarray:
    """
    Applies aspect-ratio correction + geometric invariance pipeline:
      1. L0 translation (Landmark 0 at origin)
      2. Scale normalization (distance from L0 to centroid == target_dist)
      3. In-plane roll alignment (eye line 33->263 horizontal)
    Returns flat float32 vector of shape `(956,)`.
    """
    pts = np.asarray(pts_xy, dtype=np.float32).copy()
    if pts.shape != (478, 2) or not np.all(np.isfinite(pts)):
        return np.zeros((956,), dtype=np.float32)

    # Convert to isotropic square metric coordinates so 4:3 (Pi) and 16:9 (Laptop) match
    pts[:, 0] *= float(aspect_ratio)

    # 1. L0 Translation
    pts -= pts[0].copy()

    # 2. Scale / camera-distance normalization
    centroid = np.mean(pts, axis=0, dtype=np.float32)
    dist = float(np.linalg.norm(centroid))
    if np.isfinite(dist) and dist > 1e-6:
        pts *= float(target_dist) / dist

    # 3. In-plane head roll alignment
    dx = float(pts[right_eye_idx, 0] - pts[left_eye_idx, 0])
    dy = float(pts[right_eye_idx, 1] - pts[left_eye_idx, 1])
    if abs(dx) > 1e-6 or abs(dy) > 1e-6:
        angle = math.atan2(dy, dx)
        cos_a = float(math.cos(-angle))
        sin_a = float(math.sin(-angle))
        rot_x = pts[:, 0] * cos_a - pts[:, 1] * sin_a
        rot_y = pts[:, 0] * sin_a + pts[:, 1] * cos_a
        pts[:, 0] = rot_x
        pts[:, 1] = rot_y

    return pts.reshape(-1).astype(np.float32)


def compute_face_bbox(
    landmarks_norm_xy: np.ndarray,
    frame_w: int,
    frame_h: int,
    pad_frac: float = 0.08,
) -> Tuple[int, int, int, int]:
    """Computes a padded pixel bounding box `(x1, y1, x2, y2)` from normalized `[0, 1]` `(x, y)` landmarks."""
    xs = landmarks_norm_xy[:, 0] * float(frame_w)
    ys = landmarks_norm_xy[:, 1] * float(frame_h)
    x1, x2 = float(np.min(xs)), float(np.max(xs))
    y1, y2 = float(np.min(ys)), float(np.max(ys))
    bw, bh = x2 - x1, y2 - y1
    px, py = bw * pad_frac, bh * pad_frac
    return (
        max(6, int(round(x1 - px))),
        max(6, int(round(y1 - py * 1.4))),
        min(frame_w - 6, int(round(x2 + px))),
        min(frame_h - 6, int(round(y2 + py))),
    )


def draw_face_mesh_fast(
    bgr_frame: np.ndarray,
    landmarks_norm_xy: np.ndarray,
    accent_bgr: Tuple[int, int, int] = (80, 235, 160),
    mirror: bool = False,
):
    """Draws clean, high-contrast facial contours (oval, brows, eyes, nose, lips, irises) in <0.3 ms."""
    if landmarks_norm_xy is None or len(landmarks_norm_xy) < 468:
        return
    h, w = bgr_frame.shape[:2]
    xs = (1.0 - landmarks_norm_xy[:, 0]) if mirror else landmarks_norm_xy[:, 0]
    ys = landmarks_norm_xy[:, 1]
    pts = np.column_stack((np.round(xs * w), np.round(ys * h))).astype(np.int32)

    def _poly(idxs: List[int], color: Tuple[int, int, int], closed: bool = True, thickness: int = 1):
        if max(idxs) >= len(pts):
            return
        cv2.polylines(bgr_frame, [pts[idxs]], closed, color, thickness, cv2.LINE_AA)

    soft_col = tuple(int(c * 0.65) for c in accent_bgr)
    _poly(FACE_OVAL_IDX, soft_col, closed=True, thickness=1)
    _poly(LEFT_BROW_IDX, accent_bgr, closed=False, thickness=2)
    _poly(RIGHT_BROW_IDX, accent_bgr, closed=False, thickness=2)
    _poly(LEFT_EYE_IDX, (235, 235, 110), closed=True, thickness=1)
    _poly(RIGHT_EYE_IDX, (235, 235, 110), closed=True, thickness=1)
    _poly(NOSE_BRIDGE_IDX, soft_col, closed=False, thickness=1)
    _poly(LIPS_OUTER_IDX, accent_bgr, closed=True, thickness=2)
    _poly(LIPS_INNER_IDX, (240, 240, 240), closed=True, thickness=1)

    if len(pts) >= 478:
        cv2.circle(bgr_frame, tuple(pts[468]), 2, (80, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(bgr_frame, tuple(pts[473]), 2, (80, 255, 255), -1, cv2.LINE_AA)


class FaceFeatureExtractor:
    """
    Thread-safe wrapper around MediaPipe FaceLandmarker (`face_landmarker.task`)
    producing 52 ARKit Blendshapes + 478 normalized 2D landmarks in ~9-15 ms/frame.
    """

    def __init__(
        self,
        landmarker_path: str = DEFAULT_LANDMARKER_PATH,
        feature_mode: str = "blendshapes",
    ):
        if not os.path.isfile(landmarker_path):
            raise FileNotFoundError(
                f"MediaPipe FaceLandmarker model not found at '{landmarker_path}'."
            )
        self.landmarker_path = landmarker_path
        self.feature_mode = feature_mode
        self._lock = threading.Lock()
        self.blendshape_names: List[str] = []

        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        base_options = mp_python.BaseOptions(model_asset_path=landmarker_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False,
            num_faces=1,
        )
        self.detector = vision.FaceLandmarker.create_from_options(options)

    def extract(self, rgb_frame: np.ndarray) -> dict:
        """
        Runs MediaPipe FaceLandmarker on an RGB uint8 frame `(H, W, 3)` and returns:
          - `face_detected`: bool
          - `features`: 1D float32 feature vector (52-D blendshapes, 956-D landmarks, or 1008-D hybrid)
          - `blendshapes`: `(52,)` float32 array (or None)
          - `blendshape_names`: list of 52 ARKit blendshape names
          - `landmarks_norm_xy`: `(478, 2)` float32 in image `[0, 1]` coords (y downward for drawing)
          - `face_bbox`: `(x1, y1, x2, y2)` in pixel coords (or None)
          - `latency_ms`: extraction time in ms
        """
        t0 = time.perf_counter()
        h, w = rgb_frame.shape[:2]
        mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_frame))

        with self._lock:
            result = self.detector.detect(mp_img)

        latency_ms = (time.perf_counter() - t0) * 1000.0

        face_lms = getattr(result, "face_landmarks", None)
        if not face_lms:
            return {
                "face_detected": False,
                "features": None,
                "blendshapes": None,
                "blendshape_names": self.blendshape_names,
                "landmarks_norm_xy": None,
                "face_bbox": None,
                "latency_ms": latency_ms,
            }

        first_face = face_lms[0]
        n_pts = min(len(first_face), 478)
        lm_draw = np.zeros((478, 2), dtype=np.float32)
        lm_math = np.zeros((478, 2), dtype=np.float32)
        for i in range(n_pts):
            lm = first_face[i]
            lm_draw[i, 0] = lm.x
            lm_draw[i, 1] = lm.y
            lm_math[i, 0] = lm.x
            lm_math[i, 1] = 1.0 - lm.y

        face_bbox = compute_face_bbox(lm_draw[:n_pts], w, h)

        # Extract 52 ARKit Blendshapes (skipping index 0 '_neutral' only if needed; keeping all 52 preserves standard indexing)
        bs_list = getattr(result, "face_blendshapes", None)
        if bs_list and len(bs_list) > 0:
            cats = bs_list[0]
            bs_scores = np.array([float(c.score) for c in cats], dtype=np.float32)
            if not self.blendshape_names:
                self.blendshape_names = [str(c.category_name) for c in cats]
        else:
            bs_scores = np.zeros((52,), dtype=np.float32)

        if self.feature_mode == "blendshapes":
            feat_vec = bs_scores
        elif self.feature_mode == "landmarks":
            feat_vec = normalize_landmarks_l0_size_rot(lm_math, aspect_ratio=float(w) / max(1.0, float(h)))
        else:  # "hybrid"
            nlm = normalize_landmarks_l0_size_rot(lm_math, aspect_ratio=float(w) / max(1.0, float(h)))
            feat_vec = np.concatenate([bs_scores, nlm], axis=0).astype(np.float32)

        return {
            "face_detected": True,
            "features": feat_vec,
            "blendshapes": bs_scores,
            "blendshape_names": self.blendshape_names,
            "landmarks_norm_xy": lm_draw,
            "face_bbox": face_bbox,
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
class FERLinearHead:
    """
    Lightweight trained facial expression classifier + standardized OOD rejection
    and per-blendshape explainability.
    """

    scaler_mean: np.ndarray              # (D,) float32
    scaler_scale: np.ndarray             # (D,) float32
    W: np.ndarray                        # (D, C) float32 (operates on standardized z)
    b: np.ndarray                        # (C,) float32
    class_names: List[str]
    centroids_z: np.ndarray              # (C, D) standardized class centroids
    dist_ceilings: np.ndarray            # (C,) per-class RMS z-distance ceiling for OOD rejection
    feature_mode: str = "blendshapes"
    feature_names: List[str] = field(default_factory=list)
    conf_threshold: float = 0.55
    ood_dist_threshold: float = 2.60
    val_acc: Optional[float] = None
    train_time_sec: float = 0.0
    method: str = "logreg_l2"
    num_frames_per_class: Dict[str, int] = field(default_factory=dict)

    def predict(
        self,
        features: np.ndarray,
        blendshapes: Optional[np.ndarray] = None,
        conf_threshold: Optional[float] = None,
        use_ood_rejection: bool = True,
    ) -> dict:
        """
        Runs classification (<0.1 ms), checks Neutral / Unknown open-set rejection,
        and extracts the Top-3 driving facial blendshapes (AU explainability).
        """
        x = np.asarray(features, dtype=np.float32)
        z = (x - self.scaler_mean) / self.scaler_scale
        logits = z @ self.W + self.b
        probs = _softmax(logits)

        pred_idx = int(np.argmax(probs))
        raw_label = self.class_names[pred_idx]
        max_prob = float(probs[pred_idx])

        # Standardized RMS z-distance to predicted class centroid
        diff = z - self.centroids_z[pred_idx]
        z_dist = float(np.sqrt(np.mean(diff * diff)))

        thr = self.conf_threshold if conf_threshold is None else float(conf_threshold)
        is_neutral = raw_label.lower() in NEUTRAL_CLASS_NAMES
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

        display_label = "Unknown" if is_unknown else raw_label

        # Explainability: Top-3 facial Action Units / blendshapes driving this prediction
        top_aus: List[Tuple[str, float]] = []
        if self.feature_mode in ("blendshapes", "hybrid") and len(self.feature_names) >= 52:
            n_bs = min(52, len(self.feature_names), len(z))
            contrib = z[:n_bs] * self.W[:n_bs, pred_idx]
            order = np.argsort(contrib)[::-1]
            for idx_bs in order:
                name = self.feature_names[idx_bs]
                if name.startswith("_"):  # skip MediaPipe's '_neutral' meta-score
                    continue
                score_val = float(blendshapes[idx_bs]) if blendshapes is not None and idx_bs < len(blendshapes) else float(x[idx_bs])
                if contrib[idx_bs] > 0.0 and score_val >= 0.05:
                    top_aus.append((name, score_val))
                if len(top_aus) >= 3:
                    break

        return {
            "probs": probs,
            "pred_idx": pred_idx,
            "raw_label": raw_label,
            "display_label": display_label,
            "confidence": max_prob * 100.0,
            "z_dist": z_dist,
            "is_neutral": is_neutral,
            "is_unknown": is_unknown,
            "reject_reason": reject_reason,
            "top_aus": top_aus,
        }

    def save(
        self,
        output_dir: str = DEFAULT_MODELS_DIR,
        model_key: str = "FER_MediaPipe_Live",
    ) -> Dict[str, str]:
        """Saves `<classes>-<model_key>.fer_head.npz` and companion `.classes.json`."""
        os.makedirs(output_dir, exist_ok=True)
        root_classes = "_".join(c.replace(" ", "") for c in self.class_names)
        if len(root_classes) > 72:
            root_classes = f"{len(self.class_names)}expr_" + root_classes[:56]
        base_name = f"{root_classes}-{model_key}"

        head_path = os.path.join(output_dir, f"{base_name}.fer_head.npz")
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
            feature_mode=np.array([self.feature_mode], dtype=object),
            feature_names=np.array(self.feature_names, dtype=object),
            conf_threshold=np.array([self.conf_threshold], dtype=np.float32),
            ood_dist_threshold=np.array([self.ood_dist_threshold], dtype=np.float32),
            val_acc=np.array([-1.0 if self.val_acc is None else float(self.val_acc)], dtype=np.float32),
            train_time_sec=np.array([self.train_time_sec], dtype=np.float32),
            method=np.array([self.method], dtype=object),
        )

        meta = {
            "class_names": list(self.class_names),
            "num_classes": len(self.class_names),
            "feature_mode": self.feature_mode,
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
    def load(cls, head_path: str) -> "FERLinearHead":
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
            feature_mode=str(data["feature_mode"][0]) if "feature_mode" in data else "blendshapes",
            feature_names=[str(x) for x in data["feature_names"].tolist()] if "feature_names" in data else [],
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
    """
    Fits StandardScaler + L2 Multinomial Logistic Regression (or Nearest-Centroid
    cosine fallback for <3 frames/class). Returns `(mean, scale, W, b, method)`.
    """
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

    # Ultra-few-shot fallback: Nearest-Centroid linear classifier in standardized space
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


def train_fer_head(
    class_features: Dict[str, List[np.ndarray]],
    feature_mode: str = "blendshapes",
    feature_names: Optional[List[str]] = None,
    reg_c: float = 1.0,
    conf_threshold: float = 0.55,
    ood_dist_threshold: float = 2.60,
) -> FERLinearHead:
    """
    Trains a FERLinearHead from per-class lists of extracted 1D feature vectors.
      1. Runs anti-leakage block hold-out validation (last 20% of frames/class) to report Val Acc.
      2. Re-fits the final scaler + linear classifier on 100% of frames.
      3. Computes per-class standardized centroids & adaptive RMS z-distance OOD ceilings.
    """
    t0 = time.perf_counter()

    valid_classes = sorted([c for c, feats in class_features.items() if len(feats) > 0])
    if len(valid_classes) < 2:
        raise ValueError(f"Need at least 2 expression classes with captured faces (got {len(valid_classes)}).")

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

    # --- Step 2: Fit final model on 100% of captured frames ---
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
            # Generous margin above training 95th percentile to reject true OOD without hurting normal expression intensity
            dist_ceilings[idx] = float(np.clip(p95 * 1.65 + 0.55, 1.80, 4.20))

    train_time_sec = time.perf_counter() - t0

    return FERLinearHead(
        scaler_mean=mean,
        scaler_scale=scale,
        W=W,
        b=b,
        class_names=valid_classes,
        centroids_z=centroids_z,
        dist_ceilings=dist_ceilings,
        feature_mode=feature_mode,
        feature_names=list(feature_names) if feature_names else [],
        conf_threshold=conf_threshold,
        ood_dist_threshold=ood_dist_threshold,
        val_acc=val_acc,
        train_time_sec=train_time_sec,
        method=method,
        num_frames_per_class=num_frames_per_class,
    )
