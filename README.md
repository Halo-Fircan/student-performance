# Proyek Akhir: Menyelesaikan Permasalahan Institusi Pendidikan (Jaya Jaya Institut)

## Business Understanding
**Jaya Jaya Institut** adalah institusi pendidikan tinggi yang telah berdiri sejak tahun 2000 dan telah mencetak banyak lulusan dengan reputasi yang sangat baik. Namun, institusi ini menghadapi tantangan serius berupa tingginya angka siswa yang tidak menyelesaikan pendidikannya (*dropout*). Berdasarkan dataset historis terhadap **4.424 siswa**, sebanyak **1.421 siswa (32,12%)** berstatus *Dropout*, **2.209 siswa (49,93%)** berstatus *Graduate*, dan **794 siswa (17,95%)** masih berstatus *Enrolled*.

### Permasalahan Bisnis
1. Tingginya tingkat *dropout* siswa (32,12%) yang berdampak pada reputasi institusi serta efisiensi akademik dan operasional.
2. Belum adanya sistem deteksi dini untuk mengidentifikasi siswa yang berpotensi *dropout* agar dapat segera diberikan bimbingan khusus.
3. Belum tersedianya *business dashboard* yang memvisualisasikan faktor-faktor kunci performa dan risiko siswa secara komprehensif bagi manajemen.

### Cakupan Proyek
1. **Exploratory Data Analysis (EDA):** Menganalisis 36 fitur demografis, sosial-ekonomi, dan performa akademik semester 1 & 2 untuk menemukan akar penyebab *dropout*.
2. **Pemodelan Machine Learning:** Membangun model klasifikasi biner (**Dropout** vs **Non-Dropout**) menggunakan perbandingan 4 algoritma (*Logistic Regression*, *Random Forest*, *Gradient Boosting*, *HistGradientBoosting*) dan *hyperparameter tuning* dengan `GridSearchCV`.
3. **Prototipe Aplikasi Web (Streamlit):** Membuat aplikasi interaktif `app.py` untuk prediksi risiko *dropout* secara individu maupun *batch* (CSV), lengkap dengan rekomendasi tindak lanjut.
4. **Persiapan Business Dashboard:** Menyediakan dataset terstruktur (`data/students_performance.db` dan `data/data.csv`) untuk visualisasi *dashboard* di Metabase / Looker Studio / Tableau Public.

### Persiapan
Sumber data: [Dicoding Students' Performance Dataset](https://github.com/dicodingacademy/dicoding_dataset/blob/main/students_performance/README.md) (`data/data.csv`, 4.424 baris, 37 kolom).

Setup environment:
```bash
pip install -r requirements.txt
```

## Business Dashboard
*Business dashboard* dirancang untuk membantu pihak manajemen Jaya Jaya Institut memonitor performa siswa dan mendeteksi faktor risiko *dropout* secara visual. Dataset siap pakai telah disediakan dalam format SQLite (`data/students_performance.db`) dan CSV (`data/data.csv`).

Metrik dan visualisasi utama yang direkomendasikan pada *dashboard*:
1. **KPI Ringkasan:** Total Siswa (`4.424`), Tingkat Dropout (`32,12%`), Tingkat Kelulusan (`49,93%`), dan Rata-rata Nilai Semester 1 & 2.
2. **Proporsi Status Berdasarkan Kelancaran Pembayaran SPP (`Tuition_fees_label`):** Menunjukkan lonjakan risiko *dropout* pada siswa yang menunggak pembayaran SPP.
3. **Tingkat Dropout Berdasarkan Program Studi (`Course_name`):** Mengidentifikasi jurusan dengan angka *dropout* tertinggi untuk prioritas intervensi.
4. **Performa Akademik (Semester 1 & 2):** Perbandingan rata-rata mata kuliah lulus (`Curricular_units_1st_sem_approved`, `Curricular_units_2nd_sem_approved`) dan nilai rata-rata antar status siswa.
5. **Dampak Beasiswa & Status Debitur (`Scholarship_label`, `Debtor_label`):** Mengukur efektivitas beasiswa dalam menekan angka *dropout*.

> **Catatan Akses Dashboard (Metabase / Looker Studio / Tableau Public):**
> - **Link Dashboard:** *[Isi dengan link Looker Studio / Tableau Public Anda, atau hapus baris ini jika menggunakan Metabase]*
> - **Kredensial Metabase (jika menggunakan Metabase):**
>   - Email: `root@mail.com`
>   - Password: `root123`
>   - Ekspor database Metabase: `docker cp metabase:/metabase.db/metabase.db.mv.db ./`

## Menjalankan Sistem Machine Learning
Prototipe sistem *Machine Learning* dibangun menggunakan **Streamlit** (`app.py`) dengan model terbaik **Gradient Boosting Classifier** (`model/dropout_model.joblib`).

Cara menjalankan secara lokal:
```bash
streamlit run app.py
```

> **Link Prototype (Streamlit Community Cloud):**
> *[Isi dengan URL aplikasi Streamlit Community Cloud setelah Anda melakukan deploy dari repositori GitHub Anda]*

## Conclusion
Berdasarkan hasil analisis data dan pemodelan *Machine Learning* pada dataset Jaya Jaya Institut:
1. **Tingkat Dropout Tinggi:** Sebesar **32,12%** (1.421 dari 4.424 siswa) mengalami *dropout*.
2. **Faktor Utama Penyebab Dropout:**
   - **Performa Akademik Awal:** Jumlah mata kuliah yang lulus dan nilai rata-rata di Semester 2 dan Semester 1 (`Curricular_units_2nd_sem_approved`, `Curricular_units_2nd_sem_grade`, `Curricular_units_1st_sem_approved`, `Curricular_units_1st_sem_grade`) merupakan prediktor terkuat *dropout*.
   - **Faktor Keuangan:** Siswa dengan status pembayaran SPP menunggak (`Tuition_fees_up_to_date = 0`) dan berstatus debitur (`Debtor = 1`) memiliki risiko *dropout* yang jauh lebih tinggi. Sebaliknya, penerima beasiswa (`Scholarship_holder = 1`) memiliki tingkat kelulusan yang jauh lebih baik.
   - **Profil Pendaftaran:** Usia saat mendaftar (`Age_at_enrollment`) dan nilai ujian masuk (`Admission_grade`) turut memengaruhi keberhasilan studi.
3. **Performa Model Prediksi:** Model *Gradient Boosting Classifier* yang telah di-*tuning* mencapai performa pada data uji sebesar:
   - **Accuracy:** `88.25%`
   - **ROC-AUC:** `0.9346`
   - **Precision (Dropout):** `85.71%`
   - **Recall (Dropout):** `76.06%`
   - **F1-Score (Dropout):** `80.60%`

### Rekomendasi Action Items
1. **Sistem Peringatan Dini (*Early Warning System*) Berbasis Model ML:** Jalankan prediksi risiko *dropout* di akhir Semester 1 dan Semester 2 menggunakan prototipe Streamlit (`app.py`) untuk mengidentifikasi siswa dengan probabilitas *dropout* ≥ 60% (*Risiko Tinggi*) agar segera dihubungi oleh dosen wali.
2. **Program Bimbingan Akademik & Tutor Sebaya:** Wajibkan program remedial atau pendampingan belajar intensif bagi siswa yang meluluskan ≤ 2 mata kuliah atau memiliki nilai rata-rata di bawah standar pada Semester 1.
3. **Intervensi Keuangan & Perluasan Skema Beasiswa:** Berikan opsi cicilan fleksibel, penundaan jatuh tempo, atau prioritas beasiswa bagi siswa yang terdeteksi menunggak SPP (`Tuition_fees_up_to_date = 0`) namun memiliki potensi akademik yang baik.
4. **Monitoring Berkala Melalui Business Dashboard:** Gunakan *dashboard* manajemen setiap akhir semester untuk memantau tren *dropout* per program studi (`Course_name`) dan mengevaluasi efektivitas program bimbingan yang telah dijalankan.
