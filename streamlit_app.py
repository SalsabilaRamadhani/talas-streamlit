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


# Informasi edukasi berbasis literatur; tidak dihasilkan oleh model CNN.
# Label internal dipertahankan agar konsisten dengan checkpoint penelitian.
DISEASE_INFO = {
    "Healthy": {
        "subtitle": "Tidak terdeteksi pola penyakit target",
        "description": "Foto lebih menyerupai kelas daun sehat dibandingkan kelas hawar daun dan mosaik. Hasil ini tidak menjamin tanaman bebas dari semua penyakit.",
        "symptoms": [
            "Daun umumnya memiliki warna yang sesuai dengan varietasnya.",
            "Tidak tampak pola bercak hawar atau belang mosaik yang khas."
        ],
        "cause": "Bukan kelas penyakit. Gejala dini, penyakit lain, atau gangguan hara masih mungkin tidak dikenali oleh sistem.",
        "impact": "Tidak ada dampak penyakit target yang dapat disimpulkan dari hasil ini.",
        "actions": [
            "Lanjutkan pemeliharaan sesuai kebutuhan tanaman dan kondisi lahan.",
            "Periksa daun, tangkai, dan pertumbuhan tanaman secara berkala.",
            "Jika muncul bercak, perubahan warna, atau bentuk daun yang tidak wajar, ambil foto baru dan mintalah pemeriksaan lapangan."
        ],
        "prevention": [
            "Gunakan bahan tanam sehat dari sumber tepercaya.",
            "Jaga kebersihan alat serta lingkungan budidaya.",
            "Hindari menggunakan tanaman yang diduga terinfeksi sebagai sumber bibit."
        ],
        "sources": [
            ("ICAR–Central Tuber Crops Research Institute — Panduan budidaya talas", "https://www.ctcri.org/public/publications/2025-01/3.taro_.pdf")
        ]
    },
    "Leaf Blight": {
        "subtitle": "Indikasi pola hawar daun",
        "description": "Hawar daun talas (taro leaf blight) menyerang jaringan daun. Bercak dapat meluas, menyatu, dan menyebabkan bagian daun mengering atau rusak.",
        "symptoms": [
            "Bercak kecil kecokelatan dengan kesan basah dapat muncul pada daun.",
            "Bercak dapat membesar, menyatu, dan menyebabkan jaringan mati.",
            "Pada kondisi tertentu dapat terlihat eksudat berwarna jingga atau kemerahan."
        ],
        "cause": "Hawar daun talas umumnya disebabkan oleh *Phytophthora colocasiae*, organisme golongan oomycete (kapang air). Percikan hujan, air yang mengalir, dan bahan tanam terinfeksi dapat membantu penyebarannya.",
        "impact": "Kerusakan luas mengurangi permukaan daun untuk fotosintesis dan dapat menurunkan hasil umbi.",
        "actions": [
            "Periksa bagian daun yang bergejala dan tanaman di sekitarnya, terutama selama cuaca basah.",
            "Bila serangan ringan telah dikonfirmasi, buang bagian daun terinfeksi secara hati-hati dengan panduan petugas; jangan memangkas berlebihan.",
            "Kurangi percikan air yang tidak diperlukan dan bersihkan alat setelah menangani tanaman bergejala.",
            "Jika bercak meluas dengan cepat, hubungi petugas POPT untuk memastikan penyakit dan menentukan pengendalian yang sesuai. Pestisida hanya digunakan jika direkomendasikan dan sesuai label terdaftar."
        ],
        "prevention": [
            "Gunakan bahan tanam bebas penyakit dan varietas toleran jika tersedia.",
            "Pantau kebun lebih sering pada musim hujan.",
            "Jangan memindahkan bahan tanam dari tanaman yang terinfeksi ke kebun sehat."
        ],
        "sources": [
            ("American Phytopathological Society — Taro leaf blight", "https://www.apsnet.org/edcenter/pdlessons/Pages/TaroLeafBlight.aspx"),
            ("Pacific Pests, Pathogens & Weeds — Taro leaf blight (014)", "https://apps.lucidcentral.org/ppp_v9/text/web_mini/entities/taro_leaf_blight_014.htm")
        ]
    },
    "Mosaic": {
        "subtitle": "Indikasi pola mosaik",
        "description": "Mosaik pada daun talas ditandai perubahan warna membentuk pola belang atau guratan. Bentuk daun juga dapat berubah pada kasus tertentu.",
        "symptoms": [
            "Pola belang hijau muda, hijau tua, atau kekuningan.",
            "Guratan menyerupai bulu dapat mengikuti tulang daun.",
            "Daun dapat menggulung atau mengalami perubahan bentuk pada serangan berat."
        ],
        "cause": "Penyakit mosaik talas dapat disebabkan oleh *Dasheen mosaic virus* (DsMV), yang menular melalui bahan tanam terinfeksi dan kutu daun (aphid). Penyebab tidak dapat dipastikan hanya dari foto.",
        "impact": "Dampaknya bervariasi. Infeksi berat dapat mengganggu pertumbuhan serta ukuran atau kualitas umbi.",
        "actions": [
            "Tandai tanaman bergejala untuk diperiksa dan jangan gunakan sebagai sumber bibit.",
            "Pantau tanaman di sekitarnya dan keberadaan kutu daun.",
            "Konsultasikan dengan POPT apabila gejala meluas atau mengganggu pertumbuhan. Setelah dikonfirmasi, petugas dapat menilai perlunya pemisahan atau pencabutan tanaman terinfeksi.",
            "Jangan memakai fungisida untuk menyembuhkan infeksi virus. Penggunaan insektisida juga tidak menjamin penularan virus oleh kutu daun dapat dicegah."
        ],
        "prevention": [
            "Utamakan bibit bebas virus dari sumber yang tepercaya.",
            "Jaga kebersihan alat dan pantau gejala pada tanaman baru.",
            "Hindari perbanyakan dari tanaman yang diduga terinfeksi; daun yang tampak sehat belum tentu bebas virus."
        ],
        "sources": [
            ("ICAR–Central Tuber Crops Research Institute — Taro mosaic disease", "https://www.ctcri.org/public/publications/2025-01/3.taro_.pdf#page=37"),
            ("Pacific Pests, Pathogens & Weeds — Taro dasheen mosaic (088)", "https://apps.lucidcentral.org/pppw_v13/pdf/web_full/taro_dasheen_mosaic_088.pdf")
        ]
    }
}


def bullet_list(items):
    st.markdown("\n".join(f"- {item}" for item in items))


def disease_details(prediction):
    info = DISEASE_INFO[prediction]
    st.subheader("Informasi kondisi daun")
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True):
            st.markdown("**Ciri-ciri yang dapat diamati**")
            bullet_list(info["symptoms"])
    with c2:
        with st.container(border=True):
            st.markdown("**Penyebab dan penyebaran**" if prediction != "Healthy" else "**Arti hasil klasifikasi**")
            st.markdown(info["cause"])
            st.markdown("**Potensi dampak**")
            st.write(info["impact"])

    st.subheader("Saran penanganan" if prediction != "Healthy" else "Saran perawatan")
    with st.container(border=True):
        st.markdown("\n".join(f"{index}. {item}" for index, item in enumerate(info["actions"], 1)))
    with st.expander("Pencegahan dan pemeliharaan", expanded=True):
        bullet_list(info["prevention"])
    with st.expander("Sumber informasi"):
        for name, url in info["sources"]:
            st.markdown(f"- [{name}]({url})")
        st.caption("Rujukan ini bersifat edukatif dan bukan validasi penyebab penyakit pada foto pengguna.")
    st.caption("POPT: Pengendali Organisme Pengganggu Tumbuhan. Penanganan bukan resep otomatis dari CNN; sesuaikan dengan pemeriksaan lapangan.")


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
        info = DISEASE_INFO[prediction]
        st.subheader(NAMES[prediction])
        if prediction == "Healthy":
            st.success(info["subtitle"])
        else:
            st.warning(info["subtitle"])
        st.metric("Skor model", f"{result['confidence']:.2f}%")
        st.write(info["description"])
        st.caption("Skor adalah probabilitas keluaran model, bukan tingkat keparahan penyakit atau jaminan diagnosis.")

    disease_details(prediction)
    st.divider()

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
    st.caption("Warna hangat menunjukkan kontribusi positif relatif lebih tinggi terhadap skor kelas, termasuk kemungkinan area latar. Grad-CAM bukan peta pasti lokasi penyakit." if result["has_heat"] else "Tidak ada aktivasi positif pada peta untuk kelas ini.")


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
