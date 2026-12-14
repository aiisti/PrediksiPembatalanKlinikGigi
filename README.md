Sistem Prediksi Risiko Pembatalan Janji Temu Pasien Klinik Gigi

Aplikasi web berbasis **Python Streamlit** yang mengimplementasikan model **Machine Learning (Random Forest Classifier)** untuk memprediksi risiko pembatalan janji temu pasien (*no-show*) di klinik gigi sejak pasien melakukan reservasi.

🔗 Live Demo Aplikasi: [https://prediksipembatalanklinikgigi.streamlit.app/].

---

Nama: Siti A'isyah
NPM: 202343501565
Kelas: R7T
Mata Pelajaran: Machine Learning tugas besar part 3

---

Ringkasan Proyek (CRISP-DM)
1. **Business Understanding:** Membantu admin klinik gigi mendeteksi pasien berisiko batal sejak masa pendaftaran agar dapat dilakukan konfirmasi ketat di pagi hari dan penyiapan daftar pasien cadangan (*waiting list*).
2. **Data Understanding & Preparation:** Menggunakan dataset publik Kaggle *Medical Appointment No Shows* (110.527 catatan awal $\rightarrow$ 110.516 data bersih) dengan *feature engineering* seperti `WaitingDays`, `SameDay`, `ScheduledHour`, `AppointmentWeekday`, `Handcap_Binary`, `NumConditions`, dan `Neighbourhood_Grouped`.
3. **Modeling & Evaluation:** Membandingkan *Logistic Regression*, *Decision Tree*, dan *Random Forest Classifier* menggunakan *3-Fold Cross Validation* dan `class_weight='balanced'`. **Random Forest hasil tuning** terpilih sebagai model *Goodfit* terbaik dengan **Recall 81,82%**, **F1-Score 44,46%**, dan **ROC-AUC 0,7316**.
4. **Deployment:** Model diekspor dari Google Colab (`model_klinik.pth` & `model_klinik.pkl`) dan diintegrasikan ke dalam antarmuka web interaktif menggunakan Streamlit.

---

Struktur Repository
* `app.py` — Kode utama aplikasi web antarmuka pengguna (UI) menggunakan Streamlit.
* `model_klinik.pth` — File model hasil pelatihan dari Google Colab.
* `model_klinik.pkl` — File pipeline preprocessing dan model Random Forest terlatih.
* `requirements.txt` — Daftar dependensi library Python untuk deployment server.

---

Cara Menjalankan Secara Lokal
```bash
git clone [https://github.com/aiisti/prediksipembatalanklinikgigi.git](https://github.com/aiisti/prediksipembatalanklinikgigi.git)
cd prediksipembatalanklinikgigi
pip install -r requirements.txt
streamlit run app.py
