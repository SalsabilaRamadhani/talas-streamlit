"""Streamlit adapter: use original Flask research functions, not Flask routes."""
import hashlib
import io
import json
import os
import tempfile
from pathlib import Path
from threading import Lock

# Bound CPU thread pools before importing TensorFlow (same settings as production test).
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ["TALAS_PIPELINE"] = "full"

from PIL import Image
from werkzeug.datastructures import FileStorage
from werkzeug.exceptions import RequestEntityTooLarge
from app import app as research

LOCK = Lock()
CHECKPOINT_SHA = "cb1f8dfa1cbd9fcc008198ee9a7bbd52aa0470eca9873b1a36a8a35d6efe0225"
MANIFEST_SHA = "8a85a1ac86a6ff15f9831b85daa1583db6f847a9ede1564e60784b28fadb8c69"
PART_COUNT = 7
MAX_SIZE = research.MAX_BYTES
LABELS = research.CLASS_NAMES
UploadError = research.UploadError

class BusyError(RuntimeError):
    pass


def _checkpoint():
    """Join GitHub-friendly pieces without changing a single checkpoint byte."""
    target = research.MODEL_PATH
    if target.is_file():
        if research.digest(target) == CHECKPOINT_SHA:
            return target
        raise ValueError("Checkpoint lokal berbeda dari penelitian; tidak akan ditimpa.")
    parts = [target.with_name(f"talas_cnn.part{i:02d}") for i in range(PART_COUNT)]
    if not all(p.is_file() for p in parts):
        raise FileNotFoundError("Bagian checkpoint belum lengkap.")
    sha = hashlib.sha256()
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=target.name+".tmp-", delete=False) as f:
            tmp = Path(f.name)
            for part in parts:
                with part.open("rb") as inp:
                    for chunk in iter(lambda: inp.read(1024*1024), b""):
                        f.write(chunk)
                        sha.update(chunk)
        if sha.hexdigest() != CHECKPOINT_SHA:
            raise ValueError("Hash hasil penggabungan checkpoint tidak sesuai.")
        os.replace(tmp, target)
        return target
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def _decode(filename, content):
    if len(content) > MAX_SIZE:
        raise RequestEntityTooLarge()
    return research.decode_upload(FileStorage(stream=io.BytesIO(content), filename=filename))


def _acquire():
    if not LOCK.acquire(timeout=30):
        raise BusyError("Server sedang sibuk. Silakan coba beberapa saat lagi.")


def evaluation():
    _acquire()
    try:
        checkpoint = _checkpoint()
        labels = json.loads(checkpoint.with_name("class_names.json").read_text(encoding="utf-8"))
        if labels != LABELS or research.model_mode(checkpoint) != "full":
            raise ValueError("Metadata checkpoint berbeda.")
        if research.digest(research.MANIFEST) != MANIFEST_SHA:
            raise ValueError("Manifest berbeda dari penelitian.")
        return research.load_evaluation(research.EVALUATION_PATH, checkpoint, research.MANIFEST, "full", labels)
    finally:
        LOCK.release()


def preview(filename, content):
    _acquire()
    try:
        with _decode(filename, content) as original:
            original.thumbnail((720, 720), Image.Resampling.BILINEAR)
            out = io.BytesIO()
            original.save(out, format="JPEG", quality=90)
            return out.getvalue()
    finally:
        LOCK.release()


def predict(filename, content, progress=lambda stage: None):
    _acquire()
    try:
        with _decode(filename, content) as original:
            _checkpoint()
            # Exactly the original classify function. All files are isolated in a
            # per-request temporary directory and read into bytes before deletion.
            with tempfile.TemporaryDirectory(prefix="talas-streamlit-") as directory:
                previous = research.app.config["RESULT_DIR"]
                try:
                    research.app.config["RESULT_DIR"] = Path(directory)
                    result = research.classify(original, "full", progress)
                    folder = Path(directory) / result.pop("result_id")
                    result["images"] = {
                        name: (folder / filename).read_bytes()
                        for name, filename in research.RESULT_FILES.items()
                    }
                    return result
                finally:
                    research.app.config["RESULT_DIR"] = previous
    finally:
        LOCK.release()
