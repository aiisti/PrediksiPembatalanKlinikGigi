import streamlit as st
import pandas as pd
import numpy as np
import torch
import sklearn.compose._column_transformer as ct
from sklearn.impute import SimpleImputer

# 1. Penambal kompatibilitas versi scikit-learn Colab -> Lokal
if not hasattr(ct, '_RemainderColsList'):
    class _RemainderColsList(list):
        pass
    ct._RemainderColsList = _RemainderColsList

def patch_sklearn_model(obj):
    if isinstance(obj, SimpleImputer) and not hasattr(obj, '_fill_dtype'):
        obj._fill_dtype = obj.statistics_.dtype if hasattr(obj, 'statistics_') else np.dtype('O')
    if hasattr(obj, 'steps'):
        for _, step in obj.steps:
            patch_sklearn_model(step)
    if hasattr(obj, 'transformers_'):
        for _, trans, _ in obj.transformers_:
            patch_sklearn_model(trans)

st.set_page_config(page_title="Prediksi Pembatalan Klinik Gigi", page_icon="🦷", layout="centered")

# 2. Load Model .pth dari Google Colab & terapkan penambal versi
model = torch.load('model_klinik.pth', weights_only=False)
patch_sklearn_model(model)

st.title("🦷 Sistem Prediksi Risiko Pembatalan Pasien")
st.write("Dashboard Admin Klinik Gigi — Implementasi Model Random Forest")
st.divider()

st.subheader("Input Data Reservasi Pasien")
col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Jenis Kelamin", ["F", "M"], format_func=lambda x: "Perempuan (F)" if x == "F" else "Laki-laki (M)")
    age = st.number_input("Usia Pasien (Tahun)", min_value=0, max_value=100, value=25)
    waiting_days = st.number_input("Jarak Hari Daftar ke Kunjungan (Waiting Days)", min_value=0, max_value=180, value=3)
    scheduled_hour = st.slider("Jam Pendaftaran (Scheduled Hour)", min_value=6, max_value=21, value=10)
    weekday = st.selectbox(
        "Hari Janji Temu",
        options=["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"],
        format_func=lambda x: {
            "Monday": "Senin", "Tuesday": "Selasa", "Wednesday": "Rabu",
            "Thursday": "Kamis", "Friday": "Jumat", "Saturday": "Sabtu"
        }[x]
    )

with col2:
    sms = st.selectbox("Sudah Dikirim Pesan Pengingat (SMS/WA)?", [0, 1], format_func=lambda x: "Belum (0)" if x == 0 else "Sudah (1)")
    hipertensi = st.selectbox("Riwayat Hipertensi", [0, 1], format_func=lambda x: "Tidak (0)" if x == 0 else "Ya (1)")
    diabetes = st.selectbox("Riwayat Diabetes", [0, 1], format_func=lambda x: "Tidak (0)" if x == 0 else "Ya (1)")
    scholarship = st.selectbox("Peserta BPJS / Bantuan Kesehatan", [0, 1], format_func=lambda x: "Tidak (0)" if x == 0 else "Ya (1)")

st.divider()

if st.button("🔍 Cek Risiko Pembatalan", use_container_width=True):
    same_day = 1 if waiting_days == 0 else 0
    num_conditions = hipertensi + diabetes

    raw_data = {
        'Gender': gender,
        'Age': age,
        'WaitingDays': waiting_days,
        'LeadTime': waiting_days,
        'ScheduledHour': scheduled_hour,
        'AppointmentWeekday': weekday,
        'DayOfWeek': weekday,
        'SameDay': same_day,
        'SMS_received': sms,
        'Hipertension': hipertensi,
        'Diabetes': diabetes,
        'Alcoholism': 0,
        'Scholarship': scholarship,
        'Handcap_Binary': 0,
        'NumConditions': num_conditions,
        'Neighbourhood_Grouped': 'Other'
    }

    if hasattr(model, 'feature_names_in_'):
        expected_cols = list(model.feature_names_in_)
        data_input = pd.DataFrame([{col: raw_data.get(col, 0) for col in expected_cols}])
    else:
        data_input = pd.DataFrame([raw_data])

    prediksi = model.predict(data_input)[0]
    probabilitas = model.predict_proba(data_input)[0][1] * 100

    if prediksi == 1:
        st.error(f"⚠️ **RISIKO TINGGI BATAL** (Probabilitas Batal: {probabilitas:.1f}%)")
        st.info("**Saran Tindakan Admin:** Lakukan konfirmasi ulang secara ketat pada pagi hari-H dan siapkan slot pasien cadangan.")
    else:
        st.success(f"✅ **RISIKO RENDAH / KEMUNGKINAN HADIR** (Probabilitas Batal: {probabilitas:.1f}%)")
        st.info("**Saran Tindakan Admin:** Jadwal aman. Cukup kirimkan pengingat standar H-1.")