import json
import os
import secrets
from threading import Lock
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np
import tensorflow as tf
from flask import Flask, abort, redirect, render_template, request, send_from_directory, session, url_for
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge

if __package__:
    from .evaluation import digest, load_evaluation
    from .gradcam import make_gradcam_heatmap, save_and_overlay_gradcam
    from .preprocessing import FULL, LEAF_CROP, MODES, image_batch, model_mode, prepare_input
else:  # python app/app.py
    from evaluation import digest, load_evaluation
    from gradcam import make_gradcam_heatmap, save_and_overlay_gradcam
    from preprocessing import FULL, LEAF_CROP, MODES, image_batch, model_mode, prepare_input

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ACTIVE_MODE = os.getenv("TALAS_PIPELINE", FULL)
if ACTIVE_MODE not in MODES:
    raise ValueError("TALAS_PIPELINE harus full atau leaf_crop.")
SUBDIR = LEAF_CROP if ACTIVE_MODE == LEAF_CROP else "internal_sidang_20261202"
MODEL_PATH = PROJECT_ROOT / "model" / SUBDIR / "talas_cnn.h5"
EVALUATION_PATH = PROJECT_ROOT / "outputs" / SUBDIR / "evaluation.json"
MANIFEST = (PROJECT_ROOT / "group_split_manifest.csv" if ACTIVE_MODE == LEAF_CROP else
            PROJECT_ROOT / "usulan_split_internal_20261202" / "manifest_internal_usulan.csv")
CLASS_NAMES = ["Healthy", "Mosaic", "Leaf Blight"]
FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".bmp": "BMP", ".webp": "WEBP"}
MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 24_000_000

app = Flask(__name__)
app.config.update(
    SECRET_KEY=os.environ.get("TALAS_SECRET_KEY") or secrets.token_hex(32),
    RESULT_DIR=Path(app.instance_path) / "results",
    SESSION_COOKIE_SAMESITE="Lax",
)
RESULT_FILES = {"image_url": "foto.jpg", "input_url": "masukan.png",
                "heat_url": "heatmap.png", "gradcam_url": "overlay.jpg"}
# Batas file terpisah dari overhead multipart.
app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES + 64 * 1024


class UploadError(ValueError):
    pass


@lru_cache(maxsize=1)
def load_model(checkpoint_digest, labels_digest):
    if model_mode(MODEL_PATH) != ACTIVE_MODE:
        raise ValueError("Mode preprocessing model berbeda dari konfigurasi.")
    labels = json.loads(MODEL_PATH.with_name("class_names.json").read_text(encoding="utf-8"))
    if labels != CLASS_NAMES:
        raise ValueError("Metadata urutan kelas berbeda dari konfigurasi.")
    return tf.keras.models.load_model(MODEL_PATH, compile=False)


def decode_upload(upload):
    if upload is None or not upload.filename:
        raise UploadError("Pilih gambar satu daun talas terlebih dahulu.")
    expected = FORMATS.get(Path(upload.filename).suffix.lower())
    if not expected:
        raise UploadError("Gunakan file JPG, JPEG, PNG, BMP, atau WEBP.")
    if upload.stream.seek(0, 2) > MAX_BYTES:
        raise RequestEntityTooLarge()
    upload.stream.seek(0)
    try:
        with Image.open(upload.stream) as image:
            if image.format != expected:
                raise UploadError("Isi file berbeda dari ekstensi. Ekspor ulang gambar dalam format yang sesuai.")
            if image.width * image.height > MAX_PIXELS:
                raise RequestEntityTooLarge()
            if min(image.size) < 32:
                raise UploadError("Resolusi terlalu rendah. Gunakan foto setidaknya 32 piksel pada tiap sisi.")
            original = ImageOps.exif_transpose(image).convert("RGB")
    except Image.DecompressionBombError as error:
        raise RequestEntityTooLarge() from error
    except (UnidentifiedImageError, OSError, SyntaxError) as error:
        raise UploadError("File rusak atau bukan gambar yang bisa dibaca. Ekspor ulang sebagai JPG atau PNG.") from error
    thumb = np.asarray(original.resize((64, 64), Image.Resampling.BILINEAR))
    if thumb.std(axis=(0, 1)).max() < 2:
        raise UploadError("Detail daun tidak terlihat. Periksa pencahayaan dan unggah foto satu daun yang jelas.")
    # Pemeriksaan kelayakan foto. Sertakan kuning dan cokelat untuk jaringan bergejala.
    hue, saturation, _ = cv2.split(cv2.cvtColor(thumb, cv2.COLOR_RGB2HSV))
    plausible = (hue >= 5) & (hue <= 95) & (saturation >= 16)
    if plausible.mean() < 0.01:
        raise UploadError("Warna daun kurang terlihat. Unggah foto berwarna satu daun talas dengan cahaya alami.")
    return original


def classify(original, mode, progress=lambda stage: None):
    experimental = mode != ACTIVE_MODE
    progress(2)
    prepared, box, note = prepare_input(original, mode)
    if experimental and note:
        raise UploadError(note + " Percobaan crop dihentikan. Unggah ulang atau pilih mode foto utuh.")
    batch = image_batch(prepared)
    progress(3)
    model = load_model(digest(MODEL_PATH), digest(MODEL_PATH.with_name("class_names.json")))
    scores = model(batch, training=False).numpy()[0]
    if (scores.shape != (len(CLASS_NAMES),) or not np.isfinite(scores).all()
            or np.any((scores < 0) | (scores > 1)) or not np.isclose(scores.sum(), 1.0)):
        raise ValueError("Probabilitas keluaran CNN tidak valid.")
    winner = int(np.argmax(scores))
    progress(4)
    heat = make_gradcam_heatmap(batch, model, last_conv_layer_name="last_conv", pred_index=winner)

    key = uuid4().hex
    folder = Path(app.config["RESULT_DIR"]) / key
    paths = {name: folder / filename for name, filename in RESULT_FILES.items()}
    folder.mkdir(parents=True)
    try:
        save_and_overlay_gradcam(original, heat, paths["gradcam_url"], box=box,
                                 heatmap_path=paths["heat_url"], preview_size=1280)
        progress(5)
        preview = original.copy()
        preview.thumbnail((1280, 1280), Image.Resampling.BILINEAR)
        preview.save(paths["image_url"], quality=93)
        prepared.save(paths["input_url"])
    except Exception:
        for path in paths.values():
            path.unlink(missing_ok=True)
        folder.rmdir()
        raise
    return dict(prediction=CLASS_NAMES[winner], confidence=float(scores[winner]) * 100,
                probabilities=[dict(label=label, value=float(p) * 100) for label, p in zip(CLASS_NAMES, scores)],
                experimental=experimental, cropped=box is not None, note=note, has_heat=bool(heat.any()),
                result_id=key)


def last_result():
    saved = session.get("last_result")
    if not saved:
        return None, None
    key = saved["result_id"]
    folder = Path(app.config["RESULT_DIR"]) / key
    if not all((folder / name).is_file() for name in RESULT_FILES.values()):
        session.pop("last_result")
        return None, "Foto dan hasil sebelumnya sudah tidak tersedia."
    urls = {field: url_for("result_image", key=key, filename=name)
            for field, name in RESULT_FILES.items()}
    return dict(saved, **urls), None


@app.get("/hasil/<key>/<filename>")
def result_image(key, filename):
    if key != session.get("last_result", {}).get("result_id") or filename not in RESULT_FILES.values():
        abort(404)
    response = send_from_directory(Path(app.config["RESULT_DIR"]) / key, filename)
    response.cache_control.no_store = True
    return response


def index_page(result=None, error=None, status=200):
    return render_template("index.html", result=result, error=error, active_mode=ACTIVE_MODE), status


@app.after_request
def fresh_pages(response):
    if response.mimetype == "text/html":
        response.cache_control.no_store = True
    return response


@app.errorhandler(413)
def file_too_large(_error):
    return index_page(error="Gambar terlalu besar. Batas file 8 MiB dan resolusi 24 megapiksel.", status=413)


active_requests = {}
progress_lock = Lock()


@app.get("/proses/<token>")
def processing_status(token):
    with progress_lock:
        stage = active_requests.get(token)
    return {"stage": stage}, 200, {"Cache-Control": "no-store"}


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        result, error = last_result()
        return index_page(None if "unggah" in request.args else result, error)
    token = request.headers.get("X-Process-ID", "")
    if token and (len(token) != 32 or any(c not in "0123456789abcdef" for c in token)):
        return index_page(error="ID proses tidak valid. Muat ulang halaman.", status=422)

    def progress(stage):
        if token:
            with progress_lock:
                active_requests[token] = stage

    if token:
        with progress_lock:
            if token in active_requests:
                return index_page(error="Permintaan ini masih diproses.", status=409)
            active_requests[token] = 1
    try:
        original = decode_upload(request.files.get("image"))
        mode = request.form.get("mode", ACTIVE_MODE)
        if mode not in MODES or (ACTIVE_MODE == LEAF_CROP and mode != ACTIVE_MODE):
            raise UploadError("Mode klasifikasi tidak tersedia untuk model aktif.")
        result = classify(original, mode, progress)
    except UploadError as error:
        return index_page(error=str(error), status=422)
    except RequestEntityTooLarge:
        raise
    except Exception:
        app.logger.exception("Klasifikasi gagal")
        return index_page(error="Model atau visualisasi belum dapat diproses. Periksa checkpoint dan log aplikasi.",
                          status=503)
    finally:
        if token:
            with progress_lock:
                active_requests.pop(token, None)
    session["last_result"] = result
    if token:
        return {"url": url_for("index")}
    return redirect(url_for("index"), code=303)


@app.get("/evaluasi")
def evaluation():
    result, result_error = last_result()
    try:
        labels = json.loads(MODEL_PATH.with_name("class_names.json").read_text(encoding="utf-8"))
        if labels != CLASS_NAMES or model_mode(MODEL_PATH) != ACTIVE_MODE:
            raise ValueError("Metadata model berbeda.")
        data = load_evaluation(EVALUATION_PATH, MODEL_PATH, MANIFEST, ACTIVE_MODE, labels)
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        app.logger.warning("Evaluasi tidak tersedia atau tidak cocok.", exc_info=True)
        data = None
    return render_template("evaluation.html", data=data, mode=ACTIVE_MODE, manifest_name=MANIFEST.name,
                           result=result, result_error=result_error), 200 if data else 503


if __name__ == "__main__":
    app.run(host=os.getenv("FLASK_HOST", "0.0.0.0"), port=int(os.getenv("FLASK_PORT", "5000")),
            debug=os.getenv("FLASK_DEBUG", "0") == "1")
