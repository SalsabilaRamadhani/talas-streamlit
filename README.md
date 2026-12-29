# Klasifikasi Penyakit Daun Talas — Streamlit
Versi alternatif untuk deployment demonstrasi skripsi. Aplikasi Flask asli dipertahankan terpisah.

## Konfigurasi
- Python 3.11, Streamlit 1.60.0, TensorFlow CPU 2.15.0.
- Streamlit 1.69.0 tidak bisa digunakan bersama TensorFlow 2.15.0 karena protobuf. Versi 1.60.0 + protobuf 4.25.9 lulus pemeriksaan kompatibilitas dan pengujian lokal.
- File app/app.py, preprocessing.py, gradcam.py, evaluation.py, class_names.json, evaluation.json, dan manifest asli disertakan tanpa perubahan.
- streamlit_backend.py menggunakan decode_upload dan classify asli, bukan pelatihan ulang. Hasil file sementara dipindahkan ke memori sesi dan direktori pemrosesan dihapus setelah request. Gambar ditampilkan dengan data URI internal, tidak diberikan URL hasil bersama.
- Satu proses inference/preview pada suatu saat, model di-cache oleh kode asli. Foto dan hasil tidak dimasukkan cache global; hasil disimpan per sesi Streamlit. Klik Hapus foto dan hasil sesi untuk menghapus hasil sesi aktif. Tidak ada riwayat pengguna atau dataset gambar yang dikemas.
- Batas 8 MiB, 24.000.000 piksel, 32 piksel per sisi, JPG/JPEG/PNG/BMP/WEBP dan validasi isi serta warna dipertahankan.

## Checkpoint dan GitHub
Model asli berukuran 134.091.096 byte. GitHub membatasi upload browser per-file hingga 25 MiB; 7 bagian talas_cnn.part00 s.d. talas_cnn.part06 masing-masing <=20 MiB. Pada evaluasi atau klasifikasi pertama, bagian disatukan otomatis dan diverifikasi SHA-256:
cb1f8dfa1cbd9fcc008198ee9a7bbd52aa0470eca9873b1a36a8a35d6efe0225
Model hasil penggabungan tidak perlu diupload dan diabaikan Git. Ini bukan kompresi bobot, konversi, atau modifikasi arsitektur. Tidak menggunakan Git LFS atau model eksternal.

## Pengujian lokal 29 Desember 2026
- Python 3.11.18 dan dependensi yang dicantumkan kompatibel (uv pip check).
- Checkpoint hasil penggabungan cocok dengan SHA-256 original; manifest/evaluasi asli tervalidasi (accuracy 90,69%, macro F1 84,86%, 376 citra test).
- Tiga foto uji menghasilkan Healthy 97,8071%, Mosaic 100%, Leaf Blight 61,4181%; seluruh probabilitas dan 4 file hasil (foto, input, heatmap, overlay) SHA-256 identik dengan hasil lokal Flask. Foto terakhir sebenarnya berlabel Healthy; kesalahan prediksi model asli tidak diubah.
- Uji adapter menolak ekstensi tidak didukung, gambar rusak, >8 MiB, >24 megapiksel, sisi <32 piksel. Dua pemrosesan bersamaan menghasilkan keluaran sesuai referensi.
- Streamlit AppTest: halaman klasifikasi, tombol tanpa foto, widget upload dan payload pratinjau, 3 kelas, 4 gambar data URI, probabilitas, evaluasi, navigasi dua halaman, sesi terpisah, tombol hapus hasil, semuanya lulus.
- Peak RSS 758,42 MiB dalam smoke test tiga foto dan beberapa sesi. Bukan batas maksimum untuk semua upload dan tidak menunjukkan kapasitas sebenarnya di Community Cloud.
- Server Streamlit diuji dua kali start/restart, HTTP home dan health 200.
- Belum dilakukan uji visual pada browser aktual dan server publik. AppTest menguji widget dan output skrip, bukan render visual atau keamanan URL publik secara penuh. Kapasitas Community Cloud bersifat shared; hosting dapat overload, sleep atau restart.
- Versi ini bukan pengganti hasil Black Box Flask resmi di naskah; deployment alternatif perlu dilaporkan sebagai versi tambahan jika disertakan dalam skripsi.

## Menjalankan lokal (opsional)
Dari folder Talas_Streamlit, dengan Python 3.11:
Windows PowerShell:
    py -3.11 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
Linux/macOS:
    python3.11 -m venv .venv
    . .venv/bin/activate
    pip install -r requirements.txt
    streamlit run streamlit_app.py
Buka alamat localhost yang ditampilkan. Test otomatis dari root:
    python tests/smoke.py /path/healthy.jpg /path/mosaic.jpg /path/other.jpg
Untuk pembandingan lengkap, gunakan foto uji yang sama seperti audit sebelumnya dan berikan baseline_comparison.json sebagai argumen ke-4. Foto uji tidak disertakan dalam paket publik.

## Deployment Streamlit Community Cloud (gratis)
1. Ekstrak ZIP. Pastikan di root folder Talas_Streamlit ada streamlit_app.py, streamlit_backend.py, requirements.txt, .streamlit/, app/, model/, outputs/, usulan_split_internal_20261202/, tests/.
2. Login GitHub. Buat repository Private bernama talas-streamlit (atau nama lain). Pertahankan private supaya kode dan checkpoint penelitian tidak terbuka ke publik. Jangan upload ZIP tunggal; upload isi folder, pertahankan struktur subfolder dan file dot.
3. Upload semua file via Add file > Upload files dengan drag folder/file, atau GitHub Desktop / Git CLI. Periksa folder .streamlit/config.toml, model/.../talas_cnn.part00–06, evaluation.json, manifest. Tidak perlu Git LFS. File terbesar 20 MiB.
4. Buka https://share.streamlit.io/ dan masuk menggunakan GitHub; pilih akses repo yang diperlukan saja. Klik Create app, pilih deployment dari GitHub (label dashboard dapat berubah). Pilih repo talas-streamlit, branch main, main file path streamlit_app.py. Pilih Advanced settings > Python 3.11. Jangan pilih Python 3.12+ untuk TensorFlow 2.15.
5. Klik Deploy. Pantau log aplikasi. Jika repo private, atur visibilitas aplikasi menjadi Public melalui Share/Settings setelah deploy; repo tetap private.
6. Tunggu URL .streamlit.app yang diberikan dashboard. Jangan mengarang URL. Uji klasifikasi 3 contoh, preview, Grad-CAM, evaluasi, penolakan file invalid, 2 sesi browser terpisah, log dan bangun dari sleep. Jika terdapat limit RAM/CPU, pilih restart atau alternatif hosting, bukan ganti arsitektur/bobot.
7. Update dengan commit ke repository. Streamlit akan memperbarui app dari perubahan GitHub. Jangan unggah model .h5 gabungan, data user, .venv, token atau secret.
Sumber resmi: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy ; https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app ; https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app ; https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository

Status: aplikasi telah diuji lokal; URL publik belum dibuat.
