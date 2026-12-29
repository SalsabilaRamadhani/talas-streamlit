import base64
import hashlib
import logging

import pandas as pd
import streamlit as st
from werkzeug.exceptions import RequestEntityTooLarge

from streamlit_backend import (BusyError, UploadError, LABELS, MAX_SIZE,
                               evaluation, predict, preview)

st.set_page_config(page_title="Klasifikasi Penyakit Daun Talas", page_icon="🌿", layout="wide")
log = logging.getLogger(__name__)
NAMES = {"Healthy": "Sehat", "Mosaic": "Mosaik", "Leaf Blight": "Hawar daun"}


def inline_image(data, caption, mime="image/jpeg", max_width=560):
    # Only trusted labels and encoded bytes are inserted; no filename or user HTML.
    # Inline media avoids a public, shared /media URL for uploaded photographs.
    encoded = base64.b64encode(data).decode("ascii")
    st.html(f'<figure style="max-width:{max_width}px;margin:0 auto 1rem;text-align:center">'
            f'<img src="data:{mime};base64,{encoded}" alt="{caption}" '
            f'style="width:100%;max-height:380px;object-fit:contain;border-radius:8px">'
            f'<figcaption style="font-size:0.88rem;margin-top:0.45rem">{caption}</figcaption></figure>')


def message(error):
    if isinstance(error, RequestEntityTooLarge):
        return "Gambar terlalu besar. Batas file 8 MiB dan resolusi 24 megapiksel."
    if isinstance(error, (UploadError, BusyError)):
        return str(error)
    log.exception("Proses aplikasi gagal")
    return "Model atau gambar belum dapat diproses. Silakan coba lagi."


def result_view(result):
    prediction = result["prediction"]
    left, right = st.columns([1, 1], gap="large")
    with left:
        inline_image(result["images"]["image_url"], "Foto yang diunggah")
    with right:
        st.subheader(NAMES[prediction])
        st.metric("Skor model", f"{result['confidence']:.2f}%")
        if prediction == "Healthy":
            st.write("Pada foto ini, model tidak mengenali pola hawar daun atau mosaik.")
            st.write("Lanjutkan perawatan rutin dan periksa daun secara berkala.")
        elif prediction == "Mosaic":
            st.write("Model mengenali pola mosaik. Daun dengan gejala mosaik dapat memiliki belang hijau muda dan hijau tua atau berubah bentuk.")
            st.write("Periksa secara langsung dan bila perlu mintalah penilaian petugas perlindungan tanaman.")
        else:
            st.write("Model mengenali pola hawar daun. Gejala dapat berupa bercak cokelat hingga keunguan yang membesar dan merusak jaringan daun.")
            st.write("Periksa secara langsung dan bila perlu mintalah penilaian petugas perlindungan tanaman.")
        st.caption("Prediksi menggambarkan pola visual foto, bukan diagnosis yang pasti.")

    st.subheader("Probabilitas seluruh kelas")
    for item in result["probabilities"]:
        st.progress(min(1.0, max(0.0, item["value"]/100)), text=f"{item['label']} — {item['value']:.2f}%")
    st.subheader("Visualisasi Grad-CAM")
    c1, c2, c3 = st.columns(3)
    with c1:
        inline_image(result["images"]["input_url"], "Masukan CNN (224 × 224)", "image/png")
    with c2:
        inline_image(result["images"]["heat_url"], "Heatmap Grad-CAM", "image/png")
    with c3:
        inline_image(result["images"]["gradcam_url"], "Overlay pada foto unggahan")
    st.caption("Warna hangat menunjukkan kontribusi positif relatif lebih tinggi terhadap skor kelas, termasuk kemungkinan area latar." if result["has_heat"] else "Tidak ada aktivasi positif pada peta untuk kelas ini.")


def reset_upload():
    for key in ("photo_key", "preview_data", "preview_error", "result"):
        st.session_state.pop(key, None)
def clear_photo():
    reset_upload()
    st.session_state["upload_index"] = st.session_state.get("upload_index", 0) + 1


st.title("Klasifikasi Penyakit Daun Talas")
page = st.sidebar.radio("Navigasi", ["Klasifikasi", "Evaluasi model"])
st.sidebar.caption("CNN dan visualisasi Grad-CAM")
st.sidebar.button("Hapus foto dan hasil sesi", on_click=clear_photo)
if page == "Klasifikasi":
    st.write("Unggah foto satu daun talas secara utuh dengan pencahayaan merata.")
    photo = st.file_uploader("Foto daun talas", type=["jpg", "jpeg", "png", "bmp", "webp"],
                             key=f"photo_{st.session_state.get('upload_index', 0)}",
                             on_change=reset_upload,
                             help="Maksimum 8 MiB, 24 megapiksel, minimal 32 piksel pada setiap sisi.")
    if photo is not None:
        content = photo.getvalue()
        photo_key = (photo.name, hashlib.sha256(content).hexdigest())
        if st.session_state.get("photo_key") != photo_key:
            st.session_state["photo_key"] = photo_key
            st.session_state.pop("result", None)
            st.session_state.pop("preview_data", None)
            st.session_state.pop("preview_error", None)
            try:
                st.session_state["preview_data"] = preview(photo.name, content)
            except Exception as error:
                st.session_state["preview_error"] = message(error)
        if "preview_error" in st.session_state:
            st.error(st.session_state["preview_error"])
        else:
            inline_image(st.session_state["preview_data"], "Pratinjau foto", max_width=400)
    if st.button("Klasifikasikan", type="primary"):
        st.session_state.pop("result", None)
        if photo is None:
            st.error("Pilih gambar satu daun talas terlebih dahulu.")
        elif "preview_error" not in st.session_state:
            progressbar = st.progress(0, text="Menyiapkan model")
            stages = {2: "Melakukan preprocessing", 3: "Mengklasifikasikan dengan CNN",
                      4: "Membuat Grad-CAM", 5: "Menyiapkan hasil"}
            try:
                st.session_state["result"] = predict(photo.name, content,
                    lambda stage: progressbar.progress(stage/5, text=stages[stage]))
                progressbar.empty()
            except Exception as error:
                progressbar.empty()
                st.error(message(error))
    if "result" in st.session_state:
        st.divider()
        st.header("Hasil identifikasi")
        result_view(st.session_state["result"])
else:
    st.header("Evaluasi model CNN")
    try:
        data = evaluation()
        st.caption(f"Hasil pengujian internal pada {data['count']} citra test, mode foto utuh.")
        report = data["report"]
        cols = st.columns(4)
        for col, title, value in zip(cols, ("Accuracy", "Macro precision", "Macro recall", "Macro F1-score"),
            (report["accuracy"], report["macro avg"]["precision"], report["macro avg"]["recall"], report["macro avg"]["f1-score"])):
            col.metric(title, f"{value*100:.2f}%")
        st.subheader("Confusion matrix")
        st.caption("Baris = kelas aktual; kolom = kelas prediksi.")
        st.dataframe(pd.DataFrame(data["matrix"], index=LABELS, columns=LABELS))
        st.subheader("Classification report")
        rows = []
        for label in LABELS + ["macro avg", "weighted avg"]:
            row = report[label]
            rows.append({"Kelas": label, "Precision (%)": round(100*row["precision"],2),
                         "Recall (%)": round(100*row["recall"],2), "F1-score (%)": round(100*row["f1-score"],2),
                         "Support": int(row["support"])})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption(f"Sumber evaluasi offline · checkpoint {data['model_sha256'][:12]} · {data['evaluated_at'][:10]} (UTC).")
        st.subheader("Alur dan arsitektur CNN")
        st.write("RGB 224 × 224, normalisasi /255, tiga blok konvolusi (32, 64, 128 filter) dan max pooling, Flatten, Dense 128, Dropout 0,5, dan Softmax tiga kelas.")
    except Exception as error:
        st.error(message(error))
    if "result" in st.session_state:
        st.divider()
        st.header("Prediksi unggahan terakhir")
        result_view(st.session_state["result"])
    else:
        st.info("Belum ada hasil klasifikasi dalam sesi ini.")
