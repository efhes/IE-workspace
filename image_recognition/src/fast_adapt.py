#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fast_adapt.py — Ultra-Light On-Device Transfer Learning Engine for Raspberry Pi 5 & Laptop

Implements the "Split Frozen TFLite Backbone + Linear Probe Head" paradigm:
  1. Exports (once, cached offline) a frozen ImageNet MobileNetV2 feature extractor
     as an FP16 TFLite model (`mobilenetv2_backbone_fp16.tflite`, ~4.5 MB) that takes
     raw RGB [0, 255] images (224x224x3) and outputs the final `(7, 7, 1280)` spatial
     feature map.
  2. Extracts Global Average Pooled (1280-D) embeddings in a single forward pass per
     frame (~8-15 ms/frame on Raspberry Pi 5 with XNNPACK), optionally with fast
     deterministic views (original + horizontal flip + center zoom).
  3. Fits an L2-regularized Multinomial Logistic Regression classifier (or Cosine
     Prototype fallback for ultra-few-shot <3 frames/class) in <0.5 seconds on CPU.
  4. Saves a tiny `*.head.npz` (~25 KB) + `*.classes.json` with exact `Dense(W, b)`
     weights, per-class L2 centroids, and open-set rejection thresholds (`Unknown`).
  5. At live inference time, computes class probabilities, Unknown/Background rejection,
     AND analytical Class Activation Maps (CAM) directly from `(7, 7, 1280) @ W[:, c]`
     in <0.2 ms overhead on top of TFLite XNNPACK speed.
"""

from __future__ import annotations

import contextlib
import glob
import io
import json
import os
import threading
import time
import warnings
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DEFAULT_MODELS_DIR = os.path.join(PROJECT_DIR, "models")
DEFAULT_BACKBONE_DIR = os.path.join(DEFAULT_MODELS_DIR, "backbones")
DEFAULT_BACKBONE_PATH = os.path.join(DEFAULT_BACKBONE_DIR, "mobilenetv2_backbone_fp16.tflite")
DEFAULT_IMG_SIZE = (224, 224)


def _create_tflite_interpreter(model_path: str, num_threads: int = 4):
    """Creates a LiteRT / TFLite XNNPACK interpreter without deprecation noise."""
    try:
        from ai_edge_litert.interpreter import Interpreter as LiteRTInterpreter
        return LiteRTInterpreter(model_path=model_path, num_threads=num_threads)
    except ImportError:
        import tensorflow as tf

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                category=UserWarning,
                message=".*tf.lite.Interpreter is deprecated.*",
            )
            return tf.lite.Interpreter(model_path=model_path, num_threads=num_threads)


def _convert_tflite_quiet(converter) -> bytes:
    """Runs TFLite conversion while suppressing verbose SavedModel / absl output."""
    import tensorflow as tf

    tf_logger = tf.get_logger()
    prev_tf_level = tf_logger.level
    tf_logger.setLevel("ERROR")
    absl_mod = None
    prev_absl_level = None
    try:
        from absl import logging as absl_logging

        absl_mod = absl_logging
        prev_absl_level = absl_logging.get_verbosity()
        absl_logging.set_verbosity(absl_logging.ERROR)
    except Exception:
        pass

    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return converter.convert()
    finally:
        tf_logger.setLevel(prev_tf_level)
        if absl_mod is not None and prev_absl_level is not None:
            absl_mod.set_verbosity(prev_absl_level)


def _extract_backbone_from_local_keras(models_dir: str, img_size: Tuple[int, int] = DEFAULT_IMG_SIZE):
    """
    Offline fallback: if ImageNet weights cannot be downloaded on first run,
    reuses the frozen MobileNetV2 sub-model weights from any local `*-MobileNetV2*.keras`
    checkpoint (extracting `layers/functional` directly from `model.weights.h5` so it is
    immune to Keras minor-version serialization differences in augmentation layers).
    """
    import tempfile
    import zipfile
    import h5py
    import keras

    candidates = sorted(glob.glob(os.path.join(models_dir, "*MobileNetV2*.keras")))
    for cand in candidates:
        # Path A: version-independent HDF5 extraction of the nested MobileNetV2 sub-model
        tmp_h5 = None
        sub_h5 = None
        try:
            with zipfile.ZipFile(cand, "r") as zf:
                if "model.weights.h5" in zf.namelist():
                    raw_h5 = zf.read("model.weights.h5")
                else:
                    raw_h5 = None
            if raw_h5:
                with tempfile.NamedTemporaryFile(suffix=".weights.h5", delete=False) as fp1:
                    fp1.write(raw_h5)
                    tmp_h5 = fp1.name
                with tempfile.NamedTemporaryFile(suffix=".weights.h5", delete=False) as fp2:
                    sub_h5 = fp2.name
                with h5py.File(tmp_h5, "r") as src, h5py.File(sub_h5, "w") as dst:
                    layers_grp = src.get("layers")
                    if layers_grp is not None and "functional" in layers_grp:
                        func_grp = layers_grp["functional"]
                        for k in func_grp.keys():
                            src.copy(func_grp[k], dst, name=k)
                    else:
                        continue
                base = keras.applications.MobileNetV2(
                    input_shape=(img_size[0], img_size[1], 3),
                    include_top=False,
                    weights=None,
                )
                base.load_weights(sub_h5)
                print(f"ℹ️ Reusing frozen MobileNetV2 weights from local checkpoint: {os.path.basename(cand)}")
                return base
        except Exception:
            pass
        finally:
            for p in (tmp_h5, sub_h5):
                if p and os.path.exists(p):
                    try:
                        os.unlink(p)
                    except OSError:
                        pass

        # Path B: standard Keras model load fallback
        try:
            full_model = keras.models.load_model(cand, compile=False)
            for layer in full_model.layers:
                if isinstance(layer, keras.Model) and "mobilenetv2" in layer.name.lower():
                    out_shape = layer.output.shape
                    if len(out_shape) == 4 and int(out_shape[-1]) == 1280:
                        print(f"ℹ️ Reusing frozen MobileNetV2 backbone from local checkpoint: {os.path.basename(cand)}")
                        return layer
        except Exception:
            continue
    return None


def ensure_backbone_tflite(
    backbone_path: str = DEFAULT_BACKBONE_PATH,
    img_size: Tuple[int, int] = DEFAULT_IMG_SIZE,
    status_cb: Optional[Callable[[str], None]] = None,
) -> str:
    """
    Ensures the cached FP16 TFLite MobileNetV2 feature extractor exists on disk.
    Downloads ImageNet weights on first run (with automatic local `.keras` fallback
    if offline) and saves the reusable `.tflite` backbone for instant offline startup.
    """
    if os.path.isfile(backbone_path) and os.path.getsize(backbone_path) > 100_000:
        return backbone_path

    os.makedirs(os.path.dirname(os.path.abspath(backbone_path)), exist_ok=True)
    if status_cb:
        status_cb("Building MobileNetV2 TFLite backbone (one-time setup)...")
    print("🔧 First-time setup: preparing frozen MobileNetV2 FP16 TFLite backbone...")

    import tensorflow as tf
    import keras

    base_model = None
    try:
        if status_cb:
            status_cb("Downloading ImageNet MobileNetV2 weights (one-time)...")
        base_model = keras.applications.MobileNetV2(
            input_shape=(img_size[0], img_size[1], 3),
            include_top=False,
            weights="imagenet",
        )
    except Exception as download_err:
        print(f"⚠️ Could not download ImageNet weights ({download_err}). Trying local .keras fallback...")
        base_model = _extract_backbone_from_local_keras(DEFAULT_MODELS_DIR)
        if base_model is None:
            raise RuntimeError(
                "Could not download ImageNet MobileNetV2 weights and no local MobileNetV2 .keras fallback was found."
            ) from download_err

    base_model.trainable = False

    inputs = keras.Input(shape=(img_size[0], img_size[1], 3), name="rgb_input")
    x = keras.layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="rescale_minus1_to_1")(inputs)
    conv_features = base_model(x, training=False)
    backbone_model = keras.Model(inputs=inputs, outputs=conv_features, name="mobilenetv2_conv_backbone")

    if status_cb:
        status_cb("Exporting MobileNetV2 backbone to FP16 TFLite...")

    converter = tf.lite.TFLiteConverter.from_keras_model(backbone_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    tflite_bytes = _convert_tflite_quiet(converter)

    tmp_path = backbone_path + ".tmp"
    with open(tmp_path, "wb") as f:
        f.write(tflite_bytes)
    os.replace(tmp_path, backbone_path)

    size_mb = len(tflite_bytes) / (1024.0 * 1024.0)
    print(f"✅ Cached MobileNetV2 FP16 TFLite backbone ({size_mb:.2f} MB): {backbone_path}")
    return backbone_path


class MobileNetV2Backbone:
    """
    Thread-safe TFLite XNNPACK MobileNetV2 feature extractor returning both:
      - spatial feature map `(7, 7, 1280)` for zero-cost analytical CAM localization
      - global average pooled vector `(1280,)` for fast linear classification
    """

    def __init__(
        self,
        backbone_path: str = DEFAULT_BACKBONE_PATH,
        num_threads: int = 4,
        status_cb: Optional[Callable[[str], None]] = None,
    ):
        self.backbone_path = ensure_backbone_tflite(backbone_path, status_cb=status_cb)
        self.num_threads = num_threads
        self._lock = threading.Lock()

        self.interpreter = _create_tflite_interpreter(self.backbone_path, num_threads=num_threads)
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

        in_shape = self.input_details[0]["shape"]
        self.img_size = (int(in_shape[1]), int(in_shape[2]))
        self.in_dtype = self.input_details[0]["dtype"]
        out_shape = self.output_details[0]["shape"]
        self.feature_dim = int(out_shape[-1])

        # Warm-up pass so XNNPACK caches delegates before live timing
        dummy = np.zeros((1, self.img_size[0], self.img_size[1], 3), dtype=self.in_dtype)
        with self._lock:
            self.interpreter.set_tensor(self.input_details[0]["index"], dummy)
            self.interpreter.invoke()

    def extract_conv_and_gap(self, rgb_frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Runs one forward pass on an RGB image (H, W, 3) uint8/float32 in [0, 255].
        Returns `(conv_map (7, 7, 1280), gap (1280,), latency_ms)`.
        """
        t0 = time.perf_counter()
        if rgb_frame.shape[0] != self.img_size[0] or rgb_frame.shape[1] != self.img_size[1]:
            resized = cv2.resize(rgb_frame, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_AREA)
        else:
            resized = rgb_frame
        batch = np.expand_dims(resized.astype(self.in_dtype, copy=False), axis=0)

        with self._lock:
            self.interpreter.set_tensor(self.input_details[0]["index"], batch)
            self.interpreter.invoke()
            conv_map = np.array(
                self.interpreter.get_tensor(self.output_details[0]["index"])[0],
                dtype=np.float32,
                copy=True,
            )

        gap = conv_map.mean(axis=(0, 1), dtype=np.float32)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return conv_map, gap, latency_ms

    def extract_views(self, rgb_frame: np.ndarray, num_views: int = 3) -> np.ndarray:
        """
        Extracts 1 to 3 deterministic augmented embeddings for a captured training frame:
          - View 1: Original frame
          - View 2: Horizontal flip
          - View 3: 84% central zoom crop (improves distance/framing invariance)
        Returns float32 array of shape `(num_views, 1280)`.
        """
        views = [rgb_frame]
        if num_views >= 2:
            views.append(cv2.flip(rgb_frame, 1))
        if num_views >= 3:
            h, w = rgb_frame.shape[:2]
            margin_y = int(round(h * 0.08))
            margin_x = int(round(w * 0.08))
            if (h - 2 * margin_y) >= 32 and (w - 2 * margin_x) >= 32:
                views.append(rgb_frame[margin_y : h - margin_y, margin_x : w - margin_x])
            else:
                views.append(rgb_frame)

        embs = []
        for view in views[:num_views]:
            _, gap, _ = self.extract_conv_and_gap(view)
            embs.append(gap)
        return np.stack(embs, axis=0).astype(np.float32)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    denom = float(np.sum(exps))
    if denom <= 1e-12:
        return np.full_like(logits, 1.0 / len(logits), dtype=np.float32)
    return (exps / denom).astype(np.float32)


def _l2_normalize_rows(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, 1e-8)


@dataclass
class LinearProbeHead:
    """
    Lightweight trained linear classification head + open-set rejection statistics.
    Can be serialized to a ~25 KB `.head.npz` file and evaluated with zero Keras overhead.
    """

    W: np.ndarray                          # (1280, C) float32
    b: np.ndarray                          # (C,) float32
    class_names: List[str]
    centroids: np.ndarray                  # (C, 1280) L2-normalized class prototypes
    sim_floors: np.ndarray                 # (C,) per-class cosine similarity floor
    img_size: Tuple[int, int] = DEFAULT_IMG_SIZE
    conf_threshold: float = 0.55
    sim_threshold: float = 0.38
    val_acc: Optional[float] = None
    train_time_sec: float = 0.0
    method: str = "logreg_l2"
    num_frames_per_class: Dict[str, int] = field(default_factory=dict)
    backbone_name: str = "mobilenetv2_backbone_fp16.tflite"

    def predict_from_conv_and_gap(
        self,
        conv_map: np.ndarray,
        gap: np.ndarray,
        conf_threshold: Optional[float] = None,
        use_sim_rejection: bool = True,
    ) -> dict:
        """
        Computes class probabilities, open-set Unknown/Background status,
        and analytical spatial Class Activation Map (CAM) in <0.2 ms.
        """
        logits = gap @ self.W + self.b
        probs = _softmax(logits)
        pred_idx = int(np.argmax(probs))
        pred_label = self.class_names[pred_idx]
        max_prob = float(probs[pred_idx])

        # Cosine similarity to predicted class centroid for open-set OOD check
        gap_norm = gap / max(float(np.linalg.norm(gap)), 1e-8)
        cos_sim = float(np.dot(gap_norm, self.centroids[pred_idx]))

        thr = self.conf_threshold if conf_threshold is None else float(conf_threshold)
        is_background = pred_label.lower() in ("background", "fondo", "none", "empty")
        is_unknown = False
        reject_reason = ""

        if not is_background and thr > 0.0:
            if max_prob < thr:
                is_unknown = True
                reject_reason = f"low_conf ({max_prob * 100:.0f}% < {thr * 100:.0f}%)"
            elif use_sim_rejection:
                floor = min(self.sim_threshold, float(self.sim_floors[pred_idx]))
                if cos_sim < floor:
                    is_unknown = True
                    reject_reason = f"ood_sim ({cos_sim:.2f} < {floor:.2f})"

        # Analytical Class Activation Map: (7, 7, 1280) @ (1280,) -> (7, 7)
        w_c = self.W[:, pred_idx]
        cam = np.dot(conv_map, w_c)
        cam = np.maximum(cam, 0.0)
        max_v = float(np.max(cam))
        if max_v > 1e-6:
            cam = (cam / max_v).astype(np.float32)
        else:
            cam = np.zeros(conv_map.shape[:2], dtype=np.float32)

        display_label = "Unknown" if is_unknown else pred_label

        return {
            "probs": probs,
            "pred_idx": pred_idx,
            "raw_label": pred_label,
            "display_label": display_label,
            "confidence": max_prob * 100.0,
            "cos_sim": cos_sim,
            "is_background": is_background,
            "is_unknown": is_unknown,
            "reject_reason": reject_reason,
            "cam_map": cam,
        }

    def save(
        self,
        output_dir: str = DEFAULT_MODELS_DIR,
        model_key: str = "MobileNetV2_Live",
    ) -> Dict[str, str]:
        """Saves `<classes>-<model_key>.head.npz` and companion `.classes.json`."""
        os.makedirs(output_dir, exist_ok=True)
        root_classes = "_".join(c.replace(" ", "") for c in self.class_names)
        if len(root_classes) > 72:
            root_classes = f"{len(self.class_names)}classes_" + root_classes[:56]
        base_name = f"{root_classes}-{model_key}"

        head_path = os.path.join(output_dir, f"{base_name}.head.npz")
        classes_path = os.path.join(output_dir, f"{base_name}.classes.json")

        np.savez_compressed(
            head_path,
            W=self.W.astype(np.float32),
            b=self.b.astype(np.float32),
            centroids=self.centroids.astype(np.float32),
            sim_floors=self.sim_floors.astype(np.float32),
            class_names=np.array(self.class_names, dtype=object),
            img_size=np.array(self.img_size, dtype=np.int32),
            conf_threshold=np.array([self.conf_threshold], dtype=np.float32),
            sim_threshold=np.array([self.sim_threshold], dtype=np.float32),
            val_acc=np.array([-1.0 if self.val_acc is None else float(self.val_acc)], dtype=np.float32),
            train_time_sec=np.array([self.train_time_sec], dtype=np.float32),
            method=np.array([self.method], dtype=object),
            backbone_name=np.array([self.backbone_name], dtype=object),
        )

        meta = {
            "class_names": list(self.class_names),
            "num_classes": len(self.class_names),
            "img_size": [int(self.img_size[0]), int(self.img_size[1])],
            "model_name": model_key,
            "model_key": model_key,
            "head_file": os.path.basename(head_path),
            "backbone_file": self.backbone_name,
            "method": self.method,
            "conf_threshold": float(self.conf_threshold),
            "sim_threshold": float(self.sim_threshold),
            "val_acc": None if self.val_acc is None else round(float(self.val_acc), 2),
            "train_time_sec": round(float(self.train_time_sec), 3),
            "num_frames_per_class": dict(self.num_frames_per_class),
        }
        with open(classes_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

        return {"head_path": head_path, "classes_path": classes_path}

    @classmethod
    def load(cls, head_path: str) -> "LinearProbeHead":
        """Loads a saved `.head.npz` linear probe head."""
        data = np.load(head_path, allow_pickle=True)
        class_names = [str(x) for x in data["class_names"].tolist()]
        img_sz = data["img_size"].tolist()
        val_acc_raw = float(data["val_acc"][0]) if "val_acc" in data else -1.0
        return cls(
            W=np.asarray(data["W"], dtype=np.float32),
            b=np.asarray(data["b"], dtype=np.float32),
            class_names=class_names,
            centroids=np.asarray(data["centroids"], dtype=np.float32),
            sim_floors=np.asarray(data["sim_floors"], dtype=np.float32),
            img_size=(int(img_sz[0]), int(img_sz[1])),
            conf_threshold=float(data["conf_threshold"][0]) if "conf_threshold" in data else 0.55,
            sim_threshold=float(data["sim_threshold"][0]) if "sim_threshold" in data else 0.38,
            val_acc=None if val_acc_raw < 0 else val_acc_raw,
            train_time_sec=float(data["train_time_sec"][0]) if "train_time_sec" in data else 0.0,
            method=str(data["method"][0]) if "method" in data else "logreg_l2",
            backbone_name=str(data["backbone_name"][0]) if "backbone_name" in data else "mobilenetv2_backbone_fp16.tflite",
        )

    def export_keras(self, keras_path: str) -> str:
        """
        Optional: assembles a standalone Keras 3 MobileNetV2 model with the trained
        `(W, b)` weights injected directly into the `Dense` classifier head.
        """
        import keras

        try:
            base_model = keras.applications.MobileNetV2(
                input_shape=(self.img_size[0], self.img_size[1], 3),
                include_top=False,
                weights="imagenet",
            )
        except Exception:
            base_model = _extract_backbone_from_local_keras(DEFAULT_MODELS_DIR)
            if base_model is None:
                raise
        base_model.trainable = False

        inputs = keras.Input(shape=(self.img_size[0], self.img_size[1], 3), name="input_image")
        x = keras.layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="rescale_minus1_to_1")(inputs)
        x = base_model(x, training=False)
        x = keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
        head = keras.layers.Dense(len(self.class_names), activation="softmax", name="classifier_head")
        outputs = head(x)
        model = keras.Model(inputs=inputs, outputs=outputs, name="MobileNetV2_Live")
        head.set_weights([self.W.astype(np.float32), self.b.astype(np.float32)])

        os.makedirs(os.path.dirname(os.path.abspath(keras_path)), exist_ok=True)
        model.save(keras_path)
        return keras_path


def _fit_weights_from_xy(
    X: np.ndarray,
    y: np.ndarray,
    num_classes: int,
    reg_c: float = 1.0,
    use_logreg: bool = True,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """
    Fits linear classifier weights `(W (D, C), b (C,))` on precomputed embeddings.
    Uses L2-regularized Multinomial Logistic Regression by default, with automatic
    Cosine Prototype fallback for ultra-few-shot regimes (<3 frames in any class).
    """
    counts = np.bincount(y, minlength=num_classes)
    if use_logreg and np.min(counts) >= 3:
        clf = LogisticRegression(
            C=reg_c,
            max_iter=300,
            solver="lbfgs",
            class_weight="balanced",
        )
        clf.fit(X, y)

        if num_classes == 2 and clf.coef_.shape[0] == 1:
            # Binary sklearn LogisticRegression models log(p1/p0) = x @ w + b0.
            # Convert symmetrically to 2-column softmax logits so softmax(x @ W + b) == predict_proba(x).
            w_bin = clf.coef_[0].astype(np.float32)
            b_bin = float(clf.intercept_[0])
            W = np.stack([-0.5 * w_bin, 0.5 * w_bin], axis=1).astype(np.float32)
            b = np.array([-0.5 * b_bin, 0.5 * b_bin], dtype=np.float32)
        else:
            W = clf.coef_.T.astype(np.float32)
            b = clf.intercept_.astype(np.float32)
        return W, b, "logreg_l2"

    # Ultra-few-shot fallback: L2-normalized class prototypes scaled by temperature tau
    D = X.shape[1]
    W = np.zeros((D, num_classes), dtype=np.float32)
    b = np.zeros((num_classes,), dtype=np.float32)
    X_norm = _l2_normalize_rows(X)
    tau = 10.0
    for c in range(num_classes):
        mask = y == c
        if np.any(mask):
            proto = X_norm[mask].mean(axis=0)
            proto /= max(float(np.linalg.norm(proto)), 1e-8)
            W[:, c] = proto * tau
    return W, b, "cosine_prototype"


def train_linear_head(
    class_embeddings: Dict[str, List[np.ndarray]],
    reg_c: float = 1.0,
    conf_threshold: float = 0.55,
    sim_threshold: float = 0.38,
    img_size: Tuple[int, int] = DEFAULT_IMG_SIZE,
    backbone_name: str = "mobilenetv2_backbone_fp16.tflite",
) -> LinearProbeHead:
    """
    Trains a LinearProbeHead from per-class lists of frame embeddings.
    Each entry in `class_embeddings[cls]` is an array of shape `(num_views, 1280)`
    (or `(1280,)`), representing one captured camera frame (with its augmented views).

    1. Performs an anti-leakage block hold-out validation split (last 20% of frames
       per class, evaluated on view 0 = original frame only) to report honest Val Acc.
    2. Re-fits the final classifier on 100% of frames so no training data is wasted.
    3. Computes L2 centroids and per-class cosine similarity floors for Unknown rejection.
    """
    t0 = time.perf_counter()

    # Keep only classes with at least 1 recorded frame, in deterministic sorted order
    # (putting 'background' at the end is nice visually, or alphabetical like Keras;
    #  keeping alphabetical ensures 100% parity with Keras image_dataset_from_directory!)
    valid_classes = sorted([c for c, frames in class_embeddings.items() if len(frames) > 0])
    if len(valid_classes) < 2:
        raise ValueError(f"Need at least 2 classes with captured frames to train (got {len(valid_classes)}).")

    num_classes = len(valid_classes)
    num_frames_per_class = {c: len(class_embeddings[c]) for c in valid_classes}

    def _as_2d(arr: np.ndarray) -> np.ndarray:
        a = np.asarray(arr, dtype=np.float32)
        return a[np.newaxis, :] if a.ndim == 1 else a

    # --- Step 1: Anti-leakage block hold-out validation estimate ---
    val_acc: Optional[float] = None
    can_validate = all(len(class_embeddings[c]) >= 5 for c in valid_classes)
    if can_validate:
        X_tr_list, y_tr_list = [], []
        X_va_list, y_va_list = [], []
        for idx, cls_name in enumerate(valid_classes):
            frames = class_embeddings[cls_name]
            n_val = max(1, int(round(len(frames) * 0.20)))
            n_tr = len(frames) - n_val
            for f_emb in frames[:n_tr]:
                arr = _as_2d(f_emb)
                X_tr_list.append(arr)
                y_tr_list.append(np.full(len(arr), idx, dtype=np.int32))
            for f_emb in frames[n_tr:]:
                arr = _as_2d(f_emb)
                # Evaluate validation on original unaugmented view (index 0) only
                X_va_list.append(arr[0:1])
                y_va_list.append(np.array([idx], dtype=np.int32))

        X_tr = np.concatenate(X_tr_list, axis=0)
        y_tr = np.concatenate(y_tr_list, axis=0)
        X_va = np.concatenate(X_va_list, axis=0)
        y_va = np.concatenate(y_va_list, axis=0)

        W_val, b_val, _ = _fit_weights_from_xy(X_tr, y_tr, num_classes=num_classes, reg_c=reg_c)
        val_logits = X_va @ W_val + b_val
        val_preds = np.argmax(val_logits, axis=-1)
        val_acc = float(np.mean(val_preds == y_va) * 100.0)

    # --- Step 2: Fit final head on 100% of captured frames ---
    X_all_list, y_all_list = [], []
    orig_by_class: List[np.ndarray] = []
    for idx, cls_name in enumerate(valid_classes):
        frames = class_embeddings[cls_name]
        orig_list = []
        for f_emb in frames:
            arr = _as_2d(f_emb)
            X_all_list.append(arr)
            y_all_list.append(np.full(len(arr), idx, dtype=np.int32))
            orig_list.append(arr[0])
        orig_by_class.append(np.stack(orig_list, axis=0))

    X_all = np.concatenate(X_all_list, axis=0)
    y_all = np.concatenate(y_all_list, axis=0)

    min_frames = min(num_frames_per_class.values())
    W_final, b_final, method = _fit_weights_from_xy(
        X_all, y_all, num_classes=num_classes, reg_c=reg_c, use_logreg=(min_frames >= 3)
    )

    # --- Step 3: Per-class L2 centroids & adaptive OOD cosine similarity floors ---
    D = X_all.shape[1]
    centroids = np.zeros((num_classes, D), dtype=np.float32)
    sim_floors = np.full((num_classes,), sim_threshold, dtype=np.float32)

    for idx in range(num_classes):
        orig_norm = _l2_normalize_rows(orig_by_class[idx])
        c_vec = orig_norm.mean(axis=0)
        c_vec /= max(float(np.linalg.norm(c_vec)), 1e-8)
        centroids[idx] = c_vec

        sims = orig_norm @ c_vec
        if len(sims) >= 4:
            p5 = float(np.percentile(sims, 5))
            # Mild margin below 5th percentile so valid test angles are not falsely rejected
            sim_floors[idx] = float(np.clip(p5 - 0.14, 0.30, 0.62))
        else:
            sim_floors[idx] = float(sim_threshold)

    train_time_sec = time.perf_counter() - t0

    return LinearProbeHead(
        W=W_final,
        b=b_final,
        class_names=valid_classes,
        centroids=centroids,
        sim_floors=sim_floors,
        img_size=img_size,
        conf_threshold=conf_threshold,
        sim_threshold=sim_threshold,
        val_acc=val_acc,
        train_time_sec=train_time_sec,
        method=method,
        num_frames_per_class=num_frames_per_class,
        backbone_name=backbone_name,
    )
