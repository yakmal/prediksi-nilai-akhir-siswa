# Aplikasi Prediksi Nilai Akhir Siswa

Aplikasi Streamlit berbahasa Indonesia untuk memperkirakan nilai akhir siswa (G3) menggunakan Random Forest Regressor.

## Berkas
- `app.py`: aplikasi Streamlit.
- `model_regresi_student.pkl`: pipeline preprocessing dan model hasil serialisasi.
- `metrics.json`: hasil evaluasi dan versi library.
- `requirements.txt`: dependensi aplikasi.

## Menjalankan di komputer lokal
1. Pastikan Python sudah terpasang.
2. Buka terminal pada folder proyek.
3. Jalankan `pip install -r requirements.txt`.
4. Jalankan `streamlit run app.py`.

## Catatan kompatibilitas
Model dibuat menggunakan scikit-learn 1.6.1. Gunakan versi yang sama saat memuat model. Jika muncul peringatan atau kesalahan pemuatan model, periksa versi scikit-learn, NumPy, dan Joblib pada lingkungan yang digunakan.

## Fitur aplikasi
- Enam input data siswa.
- Validasi rentang input.
- Prediksi nilai akhir G3.
- Pemuatan model menggunakan cache.
- Penanganan kesalahan.
- Tampilan informasi algoritma dan metrik evaluasi.
