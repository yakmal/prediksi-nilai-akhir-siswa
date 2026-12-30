import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# ==========================================================
# KONFIGURASI HALAMAN
# ==========================================================
st.set_page_config(
    page_title="Prediksi Nilai Akhir Siswa",
    page_icon="📚",
    layout="wide"
)

FOLDER_PROYEK = Path(__file__).parent
LOKASI_MODEL = FOLDER_PROYEK / "model_regresi_student.pkl"
LOKASI_METRIK = FOLDER_PROYEK / "metrics.json"

FITUR = ["age", "studytime", "failures", "absences", "G1", "G2"]


# ==========================================================
# MEMUAT MODEL DENGAN CACHE
# ==========================================================
@st.cache_resource
def muat_model():
    """Memuat pipeline preprocessing dan model yang sudah diserialisasi."""
    if not LOKASI_MODEL.exists():
        raise FileNotFoundError(
            "File model_regresi_student.pkl tidak ditemukan di folder aplikasi."
        )
    return joblib.load(LOKASI_MODEL)


@st.cache_data
def muat_metrik():
    """Membaca hasil evaluasi model dari metrics.json."""
    if not LOKASI_METRIK.exists():
        return None
    with open(LOKASI_METRIK, "r", encoding="utf-8") as berkas:
        return json.load(berkas)


# ==========================================================
# JUDUL DAN PENJELASAN APLIKASI
# ==========================================================
st.title("📚 Aplikasi Prediksi Nilai Akhir Siswa")
st.write(
    "Aplikasi ini memperkirakan nilai akhir siswa (G3) berdasarkan "
    "usia, waktu belajar, jumlah kegagalan kelas sebelumnya, "
    "ketidakhadiran, serta nilai periode pertama dan kedua."
)

st.info(
    "Masukkan data siswa pada formulir di bawah ini. "
    "Seluruh nilai yang dimasukkan harus sesuai dengan rentang yang tersedia."
)

# ==========================================================
# FORM INPUT
# ==========================================================
st.header("1. Masukkan Data Siswa")

with st.form("form_prediksi"):
    kolom_kiri, kolom_tengah, kolom_kanan = st.columns(3)

    with kolom_kiri:
        usia = st.number_input(
            "Usia siswa (tahun)",
            min_value=15,
            max_value=30,
            value=17,
            step=1,
            help="Masukkan usia siswa dalam tahun."
        )
        waktu_belajar = st.selectbox(
            "Waktu belajar mingguan",
            options=[1, 2, 3, 4],
            index=1,
            format_func=lambda x: {
                1: "1 - Kurang dari 2 jam",
                2: "2 - 2 sampai 5 jam",
                3: "3 - 5 sampai 10 jam",
                4: "4 - Lebih dari 10 jam"
            }[x]
        )

    with kolom_tengah:
        kegagalan = st.number_input(
            "Jumlah kegagalan kelas sebelumnya",
            min_value=0,
            max_value=4,
            value=0,
            step=1,
            help="Jumlah kelas yang pernah tidak berhasil diselesaikan."
        )
        ketidakhadiran = st.number_input(
            "Jumlah ketidakhadiran",
            min_value=0,
            max_value=100,
            value=0,
            step=1,
            help="Jumlah hari siswa tidak hadir."
        )

    with kolom_kanan:
        nilai_g1 = st.number_input(
            "Nilai periode pertama (G1)",
            min_value=0.0,
            max_value=20.0,
            value=10.0,
            step=0.5
        )
        nilai_g2 = st.number_input(
            "Nilai periode kedua (G2)",
            min_value=0.0,
            max_value=20.0,
            value=10.0,
            step=0.5
        )

    tombol_prediksi = st.form_submit_button(
        "🔍 Prediksi Nilai Akhir",
        type="primary",
        use_container_width=True
    )

# ==========================================================
# PROSES PREDIKSI DAN VALIDASI
# ==========================================================
if tombol_prediksi:
    data_input = {
        "age": usia,
        "studytime": waktu_belajar,
        "failures": kegagalan,
        "absences": ketidakhadiran,
        "G1": nilai_g1,
        "G2": nilai_g2
    }

    # Validasi tambahan sebelum model dijalankan.
    if not (0 <= nilai_g1 <= 20 and 0 <= nilai_g2 <= 20):
        st.error("Nilai G1 dan G2 harus berada pada rentang 0 sampai 20.")
    else:
        try:
            model = muat_model()
            data_baru = pd.DataFrame([data_input], columns=FITUR)
            hasil_prediksi = float(model.predict(data_baru)[0])

            st.header("2. Hasil Prediksi")
            st.success("Prediksi berhasil dilakukan.")

            st.metric(
                label="Perkiraan Nilai Akhir Siswa (G3)",
                value=f"{hasil_prediksi:.2f} / 20"
            )

            st.write(
                "Hasil tersebut merupakan perkiraan berdasarkan pola "
                "yang dipelajari model dari data pelatihan, bukan nilai "
                "resmi atau jaminan nilai akhir siswa."
            )

            with st.expander("Lihat data yang digunakan untuk prediksi"):
                st.dataframe(
                    pd.DataFrame([data_input]),
                    use_container_width=True,
                    hide_index=True
                )

        except FileNotFoundError as kesalahan:
            st.error(str(kesalahan))
            st.warning(
                "Pastikan file model_regresi_student.pkl berada satu folder "
                "dengan app.py."
            )
        except Exception as kesalahan:
            st.error("Prediksi belum dapat dilakukan karena terjadi kesalahan.")
            st.code(str(kesalahan))
            st.warning(
                "Periksa kembali file model dan versi library pada "
                "requirements.txt. Versi scikit-learn harus sama dengan "
                "versi saat model dibuat, yaitu 1.6.1."
            )

# ==========================================================
# INFORMASI MODEL DAN EVALUASI
# ==========================================================
st.divider()
st.header("3. Informasi Model")

kiri, kanan = st.columns(2)
with kiri:
    st.write("**Algoritma:** Random Forest Regressor")
    st.write("**Dataset:** Student Performance (Portuguese)")
    st.write("**Target prediksi:** G3 (nilai akhir siswa)")
    st.write("**Jumlah atribut input:** 6")

with kanan:
    st.write("**Preprocessing:** StandardScaler")
    st.write("**Penyimpanan model:** Joblib")
    st.write("**Bentuk model:** Pipeline preprocessing dan regresi")

metrik = muat_metrik()
if metrik:
    st.subheader("Hasil Evaluasi Model")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("MAE", f"{metrik.get('MAE', 0):.4f}")
    c2.metric("MSE", f"{metrik.get('MSE', 0):.4f}")
    c3.metric("RMSE", f"{metrik.get('RMSE', 0):.4f}")
    c4.metric("R²", f"{metrik.get('R2', 0):.4f}")

    st.caption(
        "Evaluasi dilakukan pada data pengujian. "
        "MAE, MSE, dan RMSE mengukur kesalahan prediksi; "
        "R² mengukur kemampuan model menjelaskan variasi target."
    )
else:
    st.warning("File metrics.json tidak ditemukan sehingga metrik tidak ditampilkan.")

with st.expander("Lihat versi library yang digunakan"):
    if metrik and "versi_library" in metrik:
        st.json(metrik["versi_library"])
    else:
        st.write("Informasi versi library belum tersedia.")

st.caption("Aplikasi praktikum regresi — Prediksi Nilai Akhir Siswa")
