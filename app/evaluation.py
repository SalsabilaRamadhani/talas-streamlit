"""Identitas hasil evaluasi offline yang dibaca Flask."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=8)
def _digest(path, size, modified):
    with path.open("rb") as stream:
        result = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
        return result.hexdigest()


def digest(path):
    path = Path(path)
    stat = path.stat()
    return _digest(path, stat.st_size, stat.st_mtime_ns)


def load_evaluation(path, checkpoint, manifest, mode, labels):
    with path.open(encoding="utf-8") as stream:
        data = json.load(stream)
    if (data["model_sha256"] != digest(checkpoint) or data["manifest_sha256"] != digest(manifest)
            or data["preprocessing"] != mode or data["labels"] != labels or data["split"] != "test"):
        raise ValueError("Model, label, preprocessing, atau manifest berbeda dari saat evaluasi.")
    matrix = np.asarray(data["matrix"])
    report = data["report"]
    if (matrix.shape != (len(labels), len(labels)) or matrix.dtype.kind not in "iu"
            or np.any(matrix < 0) or matrix.sum() != data["count"] or data["count"] <= 0):
        raise ValueError("Ukuran atau jumlah entri confusion matrix tidak valid.")
    support = matrix.sum(axis=1)
    tp = matrix.diagonal()
    precision = np.divide(tp, matrix.sum(axis=0), out=np.zeros(len(labels)), where=matrix.sum(axis=0) > 0)
    recall = np.divide(tp, support, out=np.zeros(len(labels)), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(len(labels)), where=precision + recall > 0)
    metrics = np.column_stack((precision, recall, f1))
    rows = list(zip(labels, metrics, support))
    rows.extend([("macro avg", metrics.mean(axis=0), support.sum()),
                 ("weighted avg", np.average(metrics, axis=0, weights=support), support.sum())])
    for label, values, count in rows:
        row = report[label]
        if (row["support"] != count or not np.allclose(values, [row[k] for k in ("precision", "recall", "f1-score")])):
            raise ValueError("Classification report berbeda dari confusion matrix.")
    if not np.isclose(report["accuracy"], tp.sum() / support.sum()):
        raise ValueError("Accuracy berbeda dari confusion matrix.")
    return data
