"""Preprocessing bersama untuk training, CLI, dan Flask."""
import cv2
import h5py
import numpy as np
from PIL import Image, ImageOps

IMG_SIZE = (224, 224)
FULL = "full"
LEAF_CROP = "leaf_crop"
MODES = (FULL, LEAF_CROP)


def model_mode(model_path):
    # Checkpoint lama mendahului metadata mode dan menggunakan foto utuh.
    with h5py.File(model_path, "r") as checkpoint:
        mode = checkpoint.attrs.get("talas_preprocessing", FULL)
    if mode not in MODES:
        raise ValueError("Mode preprocessing checkpoint tidak dikenal.")
    return mode


def read_rgb(source):
    """Baca frame pertama dengan orientasi EXIF dan warna RGB."""
    with Image.open(source) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def leaf_box(image):
    """Usulkan bounding box pada RGB asli. Jika ambigu, pertahankan seluruh foto."""
    small = image.copy()
    small.thumbnail((320, 320), Image.Resampling.BILINEAR)
    rgb = np.asarray(small)
    height, width = rgb.shape[:2]
    a = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[:, :, 1]
    # Nilai a* di bawah netral mengidentifikasi bagian kehijauan.
    cutoff, _ = cv2.threshold(a, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    seeds = (a <= min(cutoff, 122)).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(seeds, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = sorted((c for c in contours if cv2.contourArea(c) >= .04 * width * height),
                        key=cv2.contourArea, reverse=True)
    if not candidates:
        return None, "Area daun kurang jelas. Gunakan cahaya merata dan bingkai satu daun."
    if len(candidates) > 1 and cv2.contourArea(candidates[1]) >= .30 * cv2.contourArea(candidates[0]):
        return None, "Beberapa area daun terlihat. Ambil foto lebih dekat dengan satu daun utama."

    x, y, w, h = cv2.boundingRect(candidates[0])
    if w * h >= .90 * width * height:
        return None, "Area kandidat memenuhi bingkai sehingga batas daun sulit dipisahkan."
    # Margin melindungi tepi dan bercak. Tidak ada piksel di dalam crop yang dimasker.
    pad = .10 * max(w, h)
    sx, sy = image.width / width, image.height / height
    box = (max(0, int((x - pad) * sx)), max(0, int((y - pad) * sy)),
           min(image.width, int(np.ceil((x + w + pad) * sx))),
           min(image.height, int(np.ceil((y + h + pad) * sy))))
    return box, ""


def prepare_input(image, mode=FULL):
    """Kembalikan RGB yang masuk CNN, koordinat crop, dan alasan fallback bila ada."""
    box, note = None, ""
    if mode == LEAF_CROP:
        box, note = leaf_box(image)
    elif mode != FULL:
        raise ValueError("Mode preprocessing tidak dikenal.")
    region = image.crop(box) if box is not None else image
    return region.resize(IMG_SIZE, Image.Resampling.BILINEAR), box, note


def image_batch(prepared):
    return (np.asarray(prepared, dtype=np.float32) / 255.0)[None, ...]


def preprocess_image(image_path, mode=FULL):
    with read_rgb(image_path) as image:
        prepared, _, _ = prepare_input(image, mode)
    return image_batch(prepared)
