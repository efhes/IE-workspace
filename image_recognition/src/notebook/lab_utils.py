"""
lab_utils.py — Pedagogical Helper Module for Transfer Learning in Computer Vision (Keras)
Author: Fernando Fernández-Martínez

Encapsulates data extraction, dataset loading, training curve overlays,
multi-model quantitative benchmarking, misclassified sample analysis,
and Grad-CAM visual explanations so students can focus on experimental
methodology and architectural reasoning.
"""

import os
import time
import shutil
import zipfile
import urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
import keras
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score


def setup_dataset(
    zip_url_or_drive_path: str,
    extract_to: str = "/content/data",
    img_size: tuple = (224, 224),
    batch_size: int = 32,
    seed: int = 42,
):
    """
    Handles fast local dataset extraction/copying to avoid FUSE/Google Drive I/O
    bottlenecks, and returns prefetched tf.data.Dataset pipelines for training
    and validation alongside inferred class names.

    Args:
        zip_url_or_drive_path: HTTP(S) URL to a .zip archive, path to a .zip file
            on Google Drive/local disk, or path to an existing dataset folder
            containing 'train/' and 'val/' subdirectories.
        extract_to: Fast local runtime directory (default: '/content/data').
        img_size: Target (height, width) tuple for resizing images.
        batch_size: Mini-batch size for training and validation datasets.
        seed: Random seed for deterministic shuffling.

    Returns:
        (train_ds, val_ds, class_names, dataset_root)
    """
    os.makedirs(extract_to, exist_ok=True)

    # Case 1: Remote URL
    if zip_url_or_drive_path.startswith(("http://", "https://")):
        zip_name = os.path.basename(zip_url_or_drive_path)
        local_zip = os.path.join(extract_to, zip_name)
        folder_guess = os.path.splitext(zip_name)[0]
        target_dir = os.path.join(extract_to, folder_guess)

        if not os.path.exists(target_dir):
            if not os.path.exists(local_zip):
                print(f"⬇️ Downloading dataset from {zip_url_or_drive_path} ...")
                urllib.request.urlretrieve(zip_url_or_drive_path, local_zip)
            print(f"📦 Extracting {local_zip} to local runtime storage ({extract_to}) ...")
            with zipfile.ZipFile(local_zip, "r") as zf:
                zf.extractall(extract_to)
        else:
            print(f"✅ Dataset already available locally at {target_dir}")

    # Case 2: Local or Google Drive .zip archive
    elif zip_url_or_drive_path.endswith(".zip") and os.path.isfile(zip_url_or_drive_path):
        zip_name = os.path.basename(zip_url_or_drive_path)
        folder_guess = os.path.splitext(zip_name)[0]
        target_dir = os.path.join(extract_to, folder_guess)

        if not os.path.exists(target_dir):
            print(f"📦 Extracting {zip_url_or_drive_path} to fast local storage ({extract_to}) ...")
            with zipfile.ZipFile(zip_url_or_drive_path, "r") as zf:
                zf.extractall(extract_to)
        else:
            print(f"✅ Dataset already extracted at {target_dir}")

    # Case 3: Directory on Google Drive or local disk
    elif os.path.isdir(zip_url_or_drive_path):
        src_abs = os.path.abspath(zip_url_or_drive_path.rstrip("/"))
        ext_abs = os.path.abspath(extract_to.rstrip("/"))

        # Copy to local runtime if source is outside extract_to (e.g., on /content/gdrive)
        if not src_abs.startswith(ext_abs):
            folder_name = os.path.basename(src_abs)
            target_dir = os.path.join(extract_to, folder_name)
            if not os.path.exists(target_dir):
                print(f"⚡ Copying dataset from {src_abs} to local runtime ({target_dir}) for fast I/O ...")
                shutil.copytree(src_abs, target_dir)
            else:
                print(f"✅ Local copy already exists at {target_dir}")
        else:
            target_dir = src_abs
    else:
        raise FileNotFoundError(
            f"❌ Could not find dataset at '{zip_url_or_drive_path}'. "
            "Verify your Google Drive mount or dataset path in CONFIG."
        )

    # Locate 'train' and 'val' subdirectories
    train_dir = os.path.join(target_dir, "train")
    val_dir = os.path.join(target_dir, "val")

    if not (os.path.isdir(train_dir) and os.path.isdir(val_dir)):
        # Search one level deeper in case zip had a wrapper folder
        subdirs = [
            os.path.join(target_dir, d)
            for d in os.listdir(target_dir)
            if os.path.isdir(os.path.join(target_dir, d))
        ]
        found = False
        for sd in subdirs:
            if os.path.isdir(os.path.join(sd, "train")) and os.path.isdir(os.path.join(sd, "val")):
                target_dir = sd
                train_dir = os.path.join(sd, "train")
                val_dir = os.path.join(sd, "val")
                found = True
                break
        if not found:
            raise FileNotFoundError(
                f"❌ Expected 'train/' and 'val/' subdirectories inside {target_dir}."
            )

    print(f"\n📂 Loading training split from: {train_dir}")
    train_ds_raw = keras.utils.image_dataset_from_directory(
        train_dir,
        image_size=img_size,
        batch_size=batch_size,
        label_mode="int",
        shuffle=True,
        seed=seed,
    )

    print(f"📂 Loading validation split from: {val_dir}")
    val_ds_raw = keras.utils.image_dataset_from_directory(
        val_dir,
        image_size=img_size,
        batch_size=batch_size,
        label_mode="int",
        shuffle=False,
    )

    class_names = train_ds_raw.class_names
    print(f"🏷️  Inferred Classes ({len(class_names)}): {class_names}")

    # Cache in RAM and prefetch on GPU/CPU to eliminate I/O stalls during epochs
    autotune = tf.data.AUTOTUNE
    train_ds = train_ds_raw.cache().prefetch(buffer_size=autotune)
    val_ds = val_ds_raw.cache().prefetch(buffer_size=autotune)

    # Attach class_names attribute for convenience
    train_ds.class_names = class_names
    val_ds.class_names = class_names

    return train_ds, val_ds, class_names, target_dir


def show_sample_images(dataset, class_names, augmentation_model=None, n: int = 8):
    """
    Displays a row of sample images from the dataset, or a 2-row comparison
    (Original vs. Augmented) if an augmentation_model is provided.
    """
    for images, labels in dataset.take(1):
        n = min(n, images.shape[0])
        if augmentation_model is None:
            fig, axes = plt.subplots(1, n, figsize=(2.2 * n, 2.8))
            if n == 1:
                axes = [axes]
            for i in range(n):
                axes[i].imshow(images[i].numpy().astype("uint8"))
                axes[i].set_title(class_names[int(labels[i])], fontsize=10, fontweight="bold")
                axes[i].axis("off")
            plt.suptitle("Sample Training Images (Raw [0, 255])", fontsize=12, fontweight="bold")
        else:
            aug_images = augmentation_model(images[:n], training=True)
            fig, axes = plt.subplots(2, n, figsize=(2.2 * n, 4.8))
            for i in range(n):
                axes[0, i].imshow(images[i].numpy().astype("uint8"))
                axes[0, i].set_title(f"Orig: {class_names[int(labels[i])]}", fontsize=9)
                axes[0, i].axis("off")

                axes[1, i].imshow(np.clip(aug_images[i].numpy(), 0, 255).astype("uint8"))
                axes[1, i].set_title("Augmented", fontsize=9, color="#1f77b4")
                axes[1, i].axis("off")
            plt.suptitle("GPU Data Augmentation Preview (Top: Original | Bottom: Augmented)", fontsize=12, fontweight="bold")
        plt.tight_layout()
        plt.show()
        break


def merge_histories(hist1, hist2):
    """
    Concatenates two Keras History objects (or dicts) from Stage 1 (Feature Extraction)
    and Stage 2 (Fine-Tuning) into a single continuous history dictionary.
    """
    h1 = hist1.history if hasattr(hist1, "history") else hist1
    h2 = hist2.history if hasattr(hist2, "history") else hist2
    merged = {}
    for k in h1.keys():
        if k in h2:
            merged[k] = list(h1[k]) + list(h2[k])
    merged["stage1_epochs"] = len(next(iter(h1.values())))
    return merged


def plot_training_history(histories_dict: dict, suptitle: str = "Training & Validation Learning Curves"):
    """
    Overlays training and validation accuracy/loss curves across one or more
    experiments on a single side-by-side figure, and prints a generalization gap
    summary table (Acc_train - Acc_val).

    Args:
        histories_dict: Dict mapping experiment name -> Keras History object or history dict.
        suptitle: Overall figure title.
    """
    fig, (ax_acc, ax_loss) = plt.subplots(1, 2, figsize=(14, 5))
    colors = plt.cm.tab10.colors
    summary_rows = []

    for idx, (exp_name, hist_obj) in enumerate(histories_dict.items()):
        h = hist_obj.history if hasattr(hist_obj, "history") else hist_obj
        color = colors[idx % len(colors)]

        acc_key = "accuracy" if "accuracy" in h else "acc"
        val_acc_key = "val_accuracy" if "val_accuracy" in h else "val_acc"

        train_acc = h[acc_key]
        val_acc = h[val_acc_key]
        train_loss = h["loss"]
        val_loss = h["val_loss"]
        epochs = range(1, len(train_acc) + 1)

        # Accuracy subplot
        ax_acc.plot(epochs, train_acc, linestyle="--", color=color, alpha=0.65, label=f"{exp_name} (Train)")
        ax_acc.plot(epochs, val_acc, linestyle="-", linewidth=2.2, color=color, marker="o", markersize=4, label=f"{exp_name} (Val)")

        # Loss subplot
        ax_loss.plot(epochs, train_loss, linestyle="--", color=color, alpha=0.65, label=f"{exp_name} (Train)")
        ax_loss.plot(epochs, val_loss, linestyle="-", linewidth=2.2, color=color, marker="o", markersize=4, label=f"{exp_name} (Val)")

        # Draw vertical boundary line if this is a 2-stage fine-tuning history
        if "stage1_epochs" in h:
            s1 = h["stage1_epochs"]
            ax_acc.axvline(x=s1 + 0.5, color=color, linestyle=":", alpha=0.8, label=f"{exp_name} Unfreeze")
            ax_loss.axvline(x=s1 + 0.5, color=color, linestyle=":", alpha=0.8)

        best_epoch = int(np.argmax(val_acc))
        best_val_acc = val_acc[best_epoch] * 100
        corresponding_train_acc = train_acc[best_epoch] * 100
        final_gap = (train_acc[-1] - val_acc[-1]) * 100
        best_gap = corresponding_train_acc - best_val_acc

        summary_rows.append({
            "Experiment": exp_name,
            "Epochs Run": len(train_acc),
            "Best Epoch": best_epoch + 1,
            "Train Acc @ Best (%)": round(corresponding_train_acc, 2),
            "Best Val Acc (%)": round(best_val_acc, 2),
            "Gen. Gap @ Best (%)": round(best_gap, 2),
            "Final Gen. Gap (%)": round(final_gap, 2),
            "Min Val Loss": round(float(np.min(val_loss)), 4),
        })

    ax_acc.set_title("Accuracy (Solid = Val, Dashed = Train)", fontsize=12, fontweight="bold")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.grid(True, linestyle="--", alpha=0.4)
    ax_acc.legend(loc="lower right", fontsize=9)

    ax_loss.set_title("Cross-Entropy Loss (Solid = Val, Dashed = Train)", fontsize=12, fontweight="bold")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(True, linestyle="--", alpha=0.4)
    ax_loss.legend(loc="upper right", fontsize=9)

    plt.suptitle(suptitle, fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.show()

    df_summary = pd.DataFrame(summary_rows)
    print("\n📊 Generalization & Convergence Summary:")
    display_df(df_summary)
    return df_summary


def evaluate_and_compare(
    models_dict: dict,
    val_ds,
    class_names: list,
    training_times: dict = None,
):
    """
    Computes Validation Accuracy, Macro F1-Score, Inference Latency (ms/image and ms/batch),
    Total & Trainable Parameters, and plots side-by-side Confusion Matrices for all models.

    Args:
        models_dict: Dict mapping experiment/model name -> trained keras.Model.
        val_ds: Validation tf.data.Dataset.
        class_names: List of class name strings.
        training_times: Optional dict mapping experiment name -> wall-clock training time (s).

    Returns:
        pandas.DataFrame containing the benchmark metrics.
    """
    # Collect all validation images and ground-truth labels once
    y_true_list = []
    val_batches = []
    for x_batch, y_batch in val_ds:
        val_batches.append(x_batch)
        y_true_list.append(y_batch.numpy())
    y_true = np.concatenate(y_true_list, axis=0)
    num_samples = len(y_true)
    num_batches = len(val_batches)

    num_models = len(models_dict)
    fig, axes = plt.subplots(1, num_models, figsize=(4.8 * num_models, 4.4))
    if num_models == 1:
        axes = [axes]

    benchmark_rows = []

    for idx, (name, model) in enumerate(models_dict.items()):
        # Warm-up pass for accurate GPU/CPU timing
        _ = model.predict(val_batches[0], verbose=0)

        t0 = time.perf_counter()
        probs = model.predict(val_ds, verbose=0)
        elapsed = time.perf_counter() - t0

        if probs.shape[-1] == 1:
            y_pred = (probs.flatten() > 0.5).astype(int)
        else:
            y_pred = np.argmax(probs, axis=-1)

        acc = accuracy_score(y_true, y_pred) * 100
        macro_f1 = f1_score(y_true, y_pred, average="macro") * 100
        ms_per_img = (elapsed / num_samples) * 1000.0
        ms_per_batch = (elapsed / num_batches) * 1000.0

        total_params = model.count_params()
        trainable_params = sum(int( keras.ops.size(w) ) for w in model.trainable_weights)

        row = {
            "Model / Experiment": name,
            "Val Accuracy (%)": round(acc, 2),
            "Macro F1 (%)": round(macro_f1, 2),
            "Total Params (M)": round(total_params / 1e6, 3),
            "Trainable Params (M)": round(trainable_params / 1e6, 3),
            "Latency (ms/img)": round(ms_per_img, 2),
            "Latency (ms/batch)": round(ms_per_batch, 1),
        }
        if training_times and name in training_times:
            row["Train Time (s)"] = round(training_times[name], 1)
        benchmark_rows.append(row)

        # Plot Confusion Matrix
        cm = confusion_matrix(y_true, y_pred)
        ax = axes[idx]
        im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        ax.set_title(f"{name}\nAcc: {acc:.1f}% | F1: {macro_f1:.1f}%", fontsize=11, fontweight="bold")
        tick_marks = np.arange(len(class_names))
        ax.set_xticks(tick_marks)
        ax.set_xticklabels(class_names, rotation=35, ha="right")
        ax.set_yticks(tick_marks)
        ax.set_yticklabels(class_names)

        thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j,
                    i,
                    format(cm[i, j], "d"),
                    ha="center",
                    va="center",
                    fontsize=11,
                    fontweight="bold",
                    color="white" if cm[i, j] > thresh else "black",
                )
        ax.set_ylabel("True Class" if idx == 0 else "")
        ax.set_xlabel("Predicted Class")

    plt.suptitle("Side-by-Side Confusion Matrices on Validation Set", fontsize=14, fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.show()

    df_bench = pd.DataFrame(benchmark_rows)
    print("\n🏆 Quantitative Model Benchmark Summary:")
    display_df(df_bench)
    return df_bench


def show_misclassified_examples(model, val_ds, class_names: list, n: int = 6):
    """
    Surfaces the top misclassified validation images sorted by highest model
    confidence in the wrong prediction, helping students diagnose spurious
    correlations, background clutter, or class ambiguity.
    """
    misclassified = []

    for x_batch, y_batch in val_ds:
        probs = model.predict(x_batch, verbose=0)
        for i in range(len(y_batch)):
            true_idx = int(y_batch[i].numpy())
            if probs.shape[-1] == 1:
                p1 = float(probs[i][0])
                pred_idx = 1 if p1 > 0.5 else 0
                conf = p1 if pred_idx == 1 else (1.0 - p1)
            else:
                pred_idx = int(np.argmax(probs[i]))
                conf = float(probs[i][pred_idx])

            if pred_idx != true_idx:
                misclassified.append({
                    "image": x_batch[i].numpy().astype("uint8"),
                    "true_label": class_names[true_idx],
                    "pred_label": class_names[pred_idx],
                    "confidence": conf * 100.0,
                })

    total_errors = len(misclassified)
    if total_errors == 0:
        print("🎉 Zero misclassified examples on the validation set!")
        return

    # Sort by highest confidence mistakes first (most instructive failure modes)
    misclassified.sort(key=lambda item: item["confidence"], reverse=True)
    to_show = misclassified[: min(n, total_errors)]

    cols = min(3, len(to_show))
    rows = int(np.ceil(len(to_show) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.0 * rows))
    axes = np.array(axes).reshape(-1) if len(to_show) > 1 else [axes]

    for idx, item in enumerate(to_show):
        ax = axes[idx]
        ax.imshow(item["image"])
        ax.set_title(
            f"Pred: {item['pred_label']} ({item['confidence']:.1f}%)\nTrue: {item['true_label']}",
            color="#d62728",
            fontsize=10,
            fontweight="bold",
        )
        ax.axis("off")

    for idx in range(len(to_show), len(axes)):
        axes[idx].axis("off")

    plt.suptitle(
        f"Most Confident Misclassifications (Showing {len(to_show)} of {total_errors} total errors)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.show()


def _find_backbone_and_last_conv(model):
    """
    Locates either an embedded keras.applications sub-model or the last 4D
    convolutional layer in a sequential/functional Keras model.
    """
    # Check if any top-level layer is a nested Functional backbone (e.g. mobilenetv2, resnet50v2)
    for layer in reversed(model.layers):
        if isinstance(layer, keras.Model) and len(layer.output_shape) == 4:
            return layer, None

    # Otherwise find the last layer with a 4D feature map output (H, W, C)
    for layer in reversed(model.layers):
        try:
            out_shape = layer.output.shape
            if len(out_shape) == 4 and not isinstance(layer, keras.layers.InputLayer):
                return None, layer.name
        except Exception:
            continue
    raise ValueError("Could not automatically detect a 4D convolutional feature map layer for Grad-CAM.")


def compute_gradcam_heatmap(model, img_array):
    """
    Computes a Grad-CAM heatmap for a single image tensor of shape (1, H, W, 3)
    in [0, 255] scale using tf.GradientTape. Works seamlessly with both
    nested pretrained backbones (MobileNetV2, ResNet50V2) and scratch CNNs.
    """
    img_tensor = tf.cast(img_array, tf.float32)
    nested_backbone, last_conv_name = _find_backbone_and_last_conv(model)

    if nested_backbone is not None:
        # Split forward pass into: pre-backbone -> backbone (4D conv features) -> classifier head
        backbone_idx = model.layers.index(nested_backbone)
        x = img_tensor
        for layer in model.layers[:backbone_idx]:
            x = layer(x, training=False)

        with tf.GradientTape() as tape:
            conv_outputs = nested_backbone(x, training=False)
            tape.watch(conv_outputs)
            y = conv_outputs
            for layer in model.layers[backbone_idx + 1 :]:
                y = layer(y, training=False)
            preds = y
            pred_index = tf.argmax(preds[0])
            class_channel = preds[:, pred_index]
    else:
        # Flat Functional/Sequential model (e.g., Scratch Mini-CNN)
        target_idx = next(i for i, l in enumerate(model.layers) if l.name == last_conv_name)
        x = img_tensor
        for layer in model.layers[:target_idx]:
            x = layer(x, training=False)

        with tf.GradientTape() as tape:
            conv_outputs = model.layers[target_idx](x, training=False)
            tape.watch(conv_outputs)
            y = conv_outputs
            for layer in model.layers[target_idx + 1 :]:
                y = layer(y, training=False)
            preds = y
            pred_index = tf.argmax(preds[0])
            class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy(), preds.numpy()[0]


def plot_gradcam(model, dataset_or_img, class_names: list, n: int = 4, alpha: float = 0.45):
    """
    Visualizes Grad-CAM (Gradient-weighted Class Activation Maps) overlaid on
    validation images so students can inspect whether the CNN attends to the
    target object or relies on spurious background features (e.g. flowers/grass).

    Args:
        model: Trained keras.Model.
        dataset_or_img: Either a tf.data.Dataset (draws `n` images) or a single
            image tensor/array of shape (H, W, 3) or (1, H, W, 3).
        class_names: List of class names.
        n: Number of images to display if a Dataset is passed.
        alpha: Heatmap overlay opacity.
    """
    images_to_plot = []
    true_labels = []

    if isinstance(dataset_or_img, tf.data.Dataset):
        for x_batch, y_batch in dataset_or_img.unbatch().shuffle(100, seed=42).batch(n).take(1):
            for i in range(len(x_batch)):
                images_to_plot.append(x_batch[i].numpy())
                true_labels.append(class_names[int(y_batch[i].numpy())])
    else:
        arr = np.array(dataset_or_img)
        if arr.ndim == 3:
            images_to_plot.append(arr)
        else:
            for i in range(min(n, len(arr))):
                images_to_plot.append(arr[i])
        true_labels = ["Unknown"] * len(images_to_plot)

    count = len(images_to_plot)
    fig, axes = plt.subplots(count, 3, figsize=(10.5, 3.2 * count))
    if count == 1:
        axes = np.expand_dims(axes, axis=0)

    cmap = plt.cm.jet

    for i, img in enumerate(images_to_plot):
        img_uint8 = np.clip(img, 0, 255).astype("uint8")
        heatmap, probs = compute_gradcam_heatmap(model, np.expand_dims(img, axis=0))

        pred_idx = int(np.argmax(probs))
        conf = float(probs[pred_idx]) * 100.0
        pred_label = class_names[pred_idx]
        true_label = true_labels[i]

        # Resize heatmap to match image dimensions
        heatmap_resized = tf.image.resize(
            heatmap[..., np.newaxis], (img_uint8.shape[0], img_uint8.shape[1])
        ).numpy().squeeze()

        heatmap_colored = cmap(heatmap_resized)[..., :3] * 255.0
        superimposed = np.clip((1.0 - alpha) * img_uint8 + alpha * heatmap_colored, 0, 255).astype("uint8")

        # Column 1: Original Image
        axes[i, 0].imshow(img_uint8)
        axes[i, 0].set_title(f"Original (True: {true_label})", fontsize=10, fontweight="bold")
        axes[i, 0].axis("off")

        # Column 2: Grad-CAM Heatmap
        axes[i, 1].imshow(heatmap_resized, cmap="jet")
        axes[i, 1].set_title("Grad-CAM Activation Map", fontsize=10)
        axes[i, 1].axis("off")

        # Column 3: Overlay
        title_color = "#2ca02c" if (true_label == "Unknown" or pred_label == true_label) else "#d62728"
        axes[i, 2].imshow(superimposed)
        axes[i, 2].set_title(
            f"Pred: {pred_label} ({conf:.1f}%)",
            fontsize=10,
            fontweight="bold",
            color=title_color,
        )
        axes[i, 2].axis("off")

    plt.suptitle("Grad-CAM Visual Explanation: Where is the ConvNet Looking?", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.show()


def display_df(df: pd.DataFrame):
    """Renders a clean HTML table in Jupyter/Colab or falls back to console print."""
    try:
        from IPython.display import display
        display(df)
    except ImportError:
        print(df.to_string(index=False))
