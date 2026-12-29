from functools import lru_cache
from pathlib import Path

from PIL import Image

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Conv2D, Dense


if __package__:
    from .preprocessing import IMG_SIZE, read_rgb
else:
    from preprocessing import IMG_SIZE, read_rgb


def find_last_conv_layer(model):
    """
    Mencari layer Conv2D terakhir pada model.
    """

    for layer in reversed(model.layers):
        if isinstance(layer, Conv2D):
            return layer.name

    raise ValueError(
        "Model tidak memiliki layer Conv2D "
        "yang dapat digunakan untuk Grad-CAM."
    )


@lru_cache(maxsize=4)
def _feature_model(model, layer_name, input_shape):
    """Keluarkan aktivasi spasial dan fitur sebelum Dense dari layer checkpoint yang sama."""
    if not isinstance(model.layers[-1], Dense):
        raise ValueError("Grad-CAM membutuhkan layer keluaran Dense.")
    inputs = tf.keras.Input(shape=input_shape)
    features = inputs
    activation = None
    for layer in model.layers[:-1]:
        features = layer(features)
        if layer.name == layer_name and isinstance(layer, Conv2D):
            activation = features
    if activation is None:
        raise ValueError(f"Layer konvolusi '{layer_name}' tidak ditemukan.")
    return tf.keras.Model(inputs, [activation, features])


def make_gradcam_heatmap(img_array, model, last_conv_layer_name=None, pred_index=None):
    """Gradien logit kelas target terhadap feature map konvolusi terakhir."""
    layer_name = last_conv_layer_name or find_last_conv_layer(model)
    feature_model = _feature_model(model, layer_name, tuple(img_array.shape[1:]))
    head = model.layers[-1]
    with tf.GradientTape() as tape:
        activation, features = feature_model(img_array, training=False)
        logits = tf.linalg.matmul(features, head.kernel)
        if head.use_bias:
            logits = tf.nn.bias_add(logits, head.bias)
        target = tf.argmax(logits[0]) if pred_index is None else pred_index
        score = logits[:, target]

    gradients = tape.gradient(score, activation)
    if gradients is None:
        raise ValueError("Grad-CAM gagal menghitung gradien pada layer konvolusi.")
    weights = tf.reduce_mean(gradients, axis=(0, 1, 2))
    heat = tf.nn.relu(tf.reduce_sum(activation[0] * weights, axis=-1))
    tf.debugging.assert_all_finite(heat, "Aktivasi Grad-CAM tidak valid.")
    return tf.math.divide_no_nan(heat, tf.reduce_max(heat)).numpy()


def save_and_overlay_gradcam(image_path, heatmap, output_path, alpha=0.45, *,
                             box=None, heatmap_path=None, preview_size=None):
    """Proyeksikan aktivasi ke wilayah yang benar-benar masuk CNN pada foto berorientasi EXIF."""
    if not 0 <= alpha <= 1:
        raise ValueError("Alpha Grad-CAM harus dalam rentang 0 sampai 1.")
    source = image_path if isinstance(image_path, Image.Image) else read_rgb(image_path)
    original_size = source.size
    if preview_size:
        source = source.copy()
        source.thumbnail((preview_size, preview_size), Image.Resampling.BILINEAR)
    overlay = cv2.cvtColor(np.asarray(source), cv2.COLOR_RGB2BGR)
    x0, y0, x1, y1 = 0, 0, source.width, source.height
    if box is not None:
        sx, sy = source.width / original_size[0], source.height / original_size[1]
        x0, y0, x1, y1 = (round(box[0] * sx), round(box[1] * sy), round(box[2] * sx), round(box[3] * sy))
    heat = np.uint8(255 * np.clip(heatmap, 0, 1))
    if heatmap_path:
        colored = cv2.applyColorMap(cv2.resize(heat, IMG_SIZE), cv2.COLORMAP_JET)
        Image.fromarray(cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)).save(heatmap_path)
    if heat.any():
        roi = overlay[y0:y1, x0:x1]
        color = cv2.applyColorMap(cv2.resize(heat, (x1 - x0, y1 - y0)), cv2.COLORMAP_JET)
        roi[:] = cv2.addWeighted(roi, 1 - alpha, color, alpha, 0)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)).save(output_path, quality=93)
    return output_path
