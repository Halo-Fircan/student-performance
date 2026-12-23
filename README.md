# Proyek Akhir: Menyelesaikan Permasalahan Institusi Pendidikan (Jaya Jaya Institut)

## Business Understanding
**Jaya Jaya Institut** adalah institusi pendidikan tinggi yang telah berdiri sejak tahun 2000 dan memiliki reputasi baik dalam mencetak lulusan berkualitas di berbagai bidang keilmuan. Meskipun demikian, institusi ini menghadapi tantangan retensi mahasiswa yang serius berupa tingginya angka mahasiswa yang berhenti sebelum menyelesaikan pendidikannya (*dropout*).

Tingginya angka *dropout* berdampak langsung terhadap reputasi akademik institusi, keberlanjutan pendapatan operasional dari biaya pendidikan, efektivitas kapasitas kelas dan program studi, serta penilaian akreditasi. Untuk mengatasi tantangan tersebut, manajemen memerlukan sistem pemantauan performa mahasiswa yang terstruktur serta mekanisme deteksi dini agar mahasiswa yang berisiko *dropout* dapat segera diidentifikasi dan diberikan pendampingan khusus.

### Permasalahan Bisnis
1. Seberapa besar tingkat *dropout* siswa di Jaya Jaya Institut?
2. Faktor apa saja yang paling berkaitan dengan kejadian *dropout* siswa?
3. Bagaimana institusi dapat memonitor performa dan faktor risiko siswa secara berkala?
4. Bagaimana institusi dapat mengidentifikasi siswa berisiko *dropout* sedini mungkin agar dapat segera diberikan bimbingan khusus?

### Cakupan Proyek
- **Tahapan:** *Business Understanding*, *Data Understanding & EDA* (beserta uji statistik *Chi-Square* dan *Mann-Whitney U*), *Data Preparation* (pemisahan data berlabel final vs data `Enrolled`, pembuatan dataset *dashboard* berlabel deskriptif, dan *stratified split*), *Modeling* (`Pipeline` dengan `ColumnTransformer` + perbandingan 4 algoritma + *tuning* `GridSearchCV`), *Evaluation* (pemilihan *threshold* via *cross-validation* data latih, evaluasi data uji, *Permutation Importance*, dan *scoring* siswa `Enrolled`), serta *Deployment* prototipe web.
- **Tools:** Python 3.13, Scikit-Learn, Pandas, SciPy, Matplotlib/Seaborn, SQLite, Docker, Metabase `v0.66.2.1`, dan Streamlit.
- **Deliverables:** `notebook.ipynb`, *Business Dashboard* Metabase (`metabase.db.mv.db` & `fkaslana-dashboard.jpeg`), *Pipeline* model (`model/dropout_pipeline.joblib`), aplikasi prototipe Streamlit (`app.py`), dan rekomendasi *action items*.
- **Batasan Data & Waktu Prediksi:** Siswa berstatus `Enrolled` tidak disertakan dalam pelatihan maupun pengujian model karena status akhirnya belum diketahui; mereka disisihkan untuk diprediksi sebagai daftar prioritas intervensi. Karena model memanfaatkan performa Semester 1 dan Semester 2, model digunakan pada **akhir tahun pertama** (setelah nilai Semester 2 tersedia).

### Persiapan
Sumber data: [Jaya Jaya Institut Students' Performance](https://github.com/dicodingacademy/dicoding_dataset/tree/main/students_performance) (`data/data.csv`).

Setup environment (menggunakan **Python 3.13**):
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Menjalankan Metabase (`v0.66.2.1`) beserta *dashboard* (`metabase.db.mv.db`) dan database SQLite (`data/students_performance.db`):
```bash
docker pull metabase/metabase:v0.66.2.1
docker run -d -p 3000:3000 --name metabase \
  -v "$(pwd)/data:/metabase-data" \
  -v "$(pwd)/metabase.db.mv.db:/metabase.db/metabase.db.mv.db" \
  metabase/metabase:v0.66.2.1
```
*(Di Windows PowerShell, ganti `$(pwd)` dengan path absolut folder proyek ini.)*

Akses `http://localhost:3000` dengan kredensial berikut:
- **Email:** `root@mail.com`
- **Password:** `root123`

## Business Dashboard
Dashboard **Student Retention Monitoring — Jaya Jaya Institut** pada Metabase membantu pihak manajemen memantau performa siswa dan faktor-faktor yang berkaitan dengan *dropout* secara visual. Dashboard terhubung ke `/metabase-data/students_performance.db` (tabel `students_performance`, total `4.424` siswa) dan terdiri dari:
- **KPI Ringkasan:** Total Siswa (`4.424`), Tingkat Dropout Keseluruhan (`32,12%`), Total Siswa Lulus / *Graduate* (`2.209`), dan Total Siswa Aktif / *Enrolled* (`794`).
- **Distribusi Status Siswa (*Pie Chart*):** Menampilkan komposisi status `Graduate` (`49,93%`), `Dropout` (`32,12%`), dan `Enrolled` (`17,95%`).
- **Tingkat Dropout (%) Berdasarkan Kelancaran SPP:** Siswa yang menunggak (*Overdue*) memiliki tingkat *dropout* **`86,55%`**, jauh di atas siswa yang pembayarannya lancar (*Up-to-date*) sebesar **`24,74%`**.
- **Tingkat Dropout (%) Berdasarkan Status Beasiswa:** Penerima beasiswa memiliki tingkat *dropout* **`12,19%`**, jauh lebih rendah dibandingkan bukan penerima beasiswa sebesar **`38,71%`**.
- **Tingkat Dropout (%) Berdasarkan Status Debitur:** Siswa yang memiliki tunggakan (*Debitur*) mencatat tingkat *dropout* **`62,03%`** dibandingkan non-debitur sebesar **`28,28%`**.
- **Tingkat Dropout (%) per Program Studi:** Diurutkan dari persentase tertinggi ke terendah, dengan angka tertinggi pada *Biofuel Production Tech* (`66,67%`), *Equinculture* (`55,32%`), *Informatics Engineering* (`54,12%`), dan *Management (Evening)* (`50,75%`).
- **Rata-rata Mata Kuliah Lulus (Sem 1 & 2) per Status:** Siswa *Graduate* rata-rata meluluskan `6,23` MK (Sem 1) dan `6,18` MK (Sem 2), sedangkan siswa *Dropout* hanya `2,55` MK (Sem 1) dan `1,94` MK (Sem 2).
- **Tingkat Dropout (%) Berdasarkan Kelompok Usia:** Memperlihatkan kecenderungan peningkatan proporsi *dropout* seiring bertambahnya usia saat mendaftar.
- **Filter Interaktif:** Tersedia filter **Program Studi** (`Course_name`) dan **Waktu Kuliah** (`Attendance_label`) di bagian atas *dashboard*.

![Dashboard](fkaslana-dashboard.jpeg)

## Model Machine Learning
**Model terpilih:** **Gradient Boosting Classifier (Tuned)** di dalam satu `Pipeline` (`OneHotEncoder` + `StandardScaler` + `GradientBoostingClassifier`) yang disimpan di `model/dropout_pipeline.joblib`. Model dilatih hanya pada **2.904 siswa** berstatus final (`Dropout` vs `Graduate`; *stratified 80/20 split*), dengan *hyperparameter tuning* `GridSearchCV` pada **Gradient Boosting Classifier** berbasis **PR-AUC (`average_precision`)**.

Perbandingan 5-fold *Stratified Cross-Validation* pada data latih (`n = 2.904`):
- **Logistic Regression (Baseline):** CV PR-AUC `0,9451` | CV ROC-AUC `0,9468`
- **Gradient Boosting (Default):** CV PR-AUC `0,9448` | CV ROC-AUC `0,9465`
- **Gradient Boosting (Tuned):** CV PR-AUC **`0,9461`** (tertinggi)
- **HistGradientBoosting:** CV PR-AUC `0,9410` | CV ROC-AUC `0,9417`
- **Random Forest:** CV PR-AUC `0,9400` | CV ROC-AUC `0,9442`

**Hasil evaluasi pada data uji (`726` siswa, proporsi asli), ambang keputusan `0,40` (dipilih dari *out-of-fold* CV data latih untuk target *Recall* ≥ 0,85):**

| Metrik (kelas Dropout) | Nilai |
|---|---|
| Recall | `0,9190` |
| Precision | `0,8878` |
| F1-Score | `0,9031` |
| ROC-AUC | `0,9727` |
| PR-AUC | `0,9723` |
| Accuracy | `0,9229` |

*Confusion Matrix* data uji: `TP = 261`, `FN = 23`, `FP = 33`, `TN = 409`. Artinya, model berhasil mendeteksi sekitar **9 dari 10 siswa** yang benar-benar *dropout* (`91,90%`), dan sekitar **9 dari 10 siswa** yang ditandai berisiko memang *dropout* (`88,78%`). Skor probabilitas digunakan sebagai **daftar prioritas bimbingan**, bukan keputusan sanksi otomatis.

**Titik Waktu & Prediksi Siswa `Enrolled`:** Model membutuhkan data pendaftaran, kondisi finansial, serta nilai/kelulusan Semester 1 dan Semester 2 (digunakan pada akhir tahun pertama). Dari **794 siswa `Enrolled`** yang tidak ikut dilatih, model memprediksi **323 siswa (`40,68%`) berisiko tinggi** (probabilitas ≥ 0,65), **103 siswa (`12,97%`) berisiko sedang** (`0,40–0,65`), dan **368 siswa (`46,35%`) berisiko rendah** (`< 0,40`).

**Batasan:** Evaluasi diukur pada 726 siswa data uji dengan asumsi distribusi pola historis tetap stabil; siswa `Enrolled` belum memiliki label final sehingga metrik akurasi tidak dapat dihitung pada kelompok tersebut; model perlu dievaluasi dan dilatih ulang secara berkala setiap tahun akademik.

## Menjalankan Sistem Machine Learning
1. Aktifkan *virtual environment* dan pasang dependensi (lihat bagian **Persiapan**).
2. Jalankan prototipe dari folder proyek:
   ```bash
   streamlit run app.py
   ```
3. Isi ke-19 fitur pada formulir *Prediksi Siswa Individu* (atau unggah file CSV berkolom lengkap pada tab *Prediksi Batch*), lalu klik **Prediksi Risiko Dropout** untuk melihat probabilitas, kategori risiko, dan rekomendasi tindak lanjut.

Prototype juga dapat diakses melalui Streamlit Community Cloud: [Student Dropout Early Warning](https://student-performance-fin.streamlit.app/)

## Conclusion

### 1. Kesimpulan Analisis Data (EDA & Dashboard)
Berdasarkan hasil eksplorasi data (EDA), uji statistik pada data berstatus final (`Dropout` vs `Graduate`, `n = 3.630`), dan *dashboard* Metabase (`n = 4.424`):
1. **Tingkat Dropout:** Dari 4.424 siswa Jaya Jaya Institut, tercatat **1.421 siswa (`32,12%`) mengalami *dropout***, **2.209 siswa (`49,93%`) lulus (*graduate*)**, dan **794 siswa (`17,95%`) masih aktif (*enrolled*)**.
2. **Faktor dan Karakteristik yang Berkaitan dengan Dropout:**
   - **Performa Akademik Semester 1 & 2:** Siswa *dropout* rata-rata hanya meluluskan `2,55` MK (nilai `7,26`) di Semester 1 dan `1,94` MK (nilai `5,90`) di Semester 2, jauh tertinggal dibandingkan siswa *graduate* (`6,23` MK dengan nilai `12,64` di Semester 1, dan `6,18` MK dengan nilai `12,70` di Semester 2). Korelasi negatif terkuat terhadap *dropout* berada pada jumlah MK lulus Semester 2 (`r = -0,65`) dan nilai Semester 2 (`r = -0,61`).
   - **Kondisi Finansial:** Pada data berstatus final (`n = 3.630`), siswa menunggak SPP (`Tuition_fees_up_to_date = 0`) mencatat proporsi *dropout* **`94,03%`** vs **`30,66%`** pada siswa lancar (`p < 0,001`; atau `86,55%` vs `24,74%` pada seluruh data), siswa debitur **`75,54%`** vs **`34,47%`** (`p < 0,001`; `62,03%` vs `28,28%` pada seluruh data), dan penerima beasiswa hanya **`13,83%`** vs **`48,37%`** pada non-penerima (`p < 0,001`; `12,19%` vs `38,71%` pada seluruh data).
   - **Program Studi & Demografi:** Tingkat *dropout* berbeda signifikan antar program studi (`p < 0,001`). Pada data berstatus final, 5 program studi dengan proporsi *dropout* di atas 55% adalah *Biofuel Production Tech* (`88,89%`), *Informatics Engineering* (`86,79%`), *Equinculture* (`65,00%`), *Management (Evening)* (`63,55%`), dan *Basic Education* (`59,86%`). Selain itu, siswa *dropout* cenderung berusia lebih tua (median `23` tahun vs `19` tahun, `p < 0,001`), lebih tinggi pada kelas malam (`50,74%` vs `37,68%`, `p < 0,001`), serta lebih tinggi pada laki-laki (`56,12%` vs `30,24%`, `p < 0,001`).
3. **Monitoring Berkelanjutan:** *Dashboard* Metabase **Student Retention Monitoring** memvisualisasikan KPI status siswa, tingkat *dropout* per faktor finansial, program studi, kelompok usia, serta rata-rata MK lulus Semester 1 & 2 secara interaktif dengan filter Program Studi dan Waktu Kuliah.

### 2. Kesimpulan Pemodelan Machine Learning (Performa Model & Kontribusi Fitur)
1. **Performa Model Prediksi:** Model **Gradient Boosting Classifier (Tuned)** dalam `Pipeline` (`model/dropout_pipeline.joblib`) mampu mendeteksi **91,90% siswa *dropout*** (*Recall* = `0,9190`) pada data uji (`n = 726`, *threshold* `0,40`) dengan **Precision `0,8878`**, **F1-Score `0,9031`**, **ROC-AUC `0,9727`**, dan **PR-AUC `0,9723`**.
2. **Fitur Paling Berkontribusi pada Kinerja Model:** Berdasarkan *Permutation Importance* pada `Pipeline`, fitur yang paling berkontribusi terhadap prediksi model adalah `Curricular_units_2nd_sem_approved` (`0,2523`), diikuti `Tuition_fees_up_to_date` (`0,0197`), `Curricular_units_1st_sem_approved` (`0,0184`), `Curricular_units_1st_sem_enrolled` (`0,0120`), `Curricular_units_2nd_sem_enrolled` (`0,0111`), dan `Course` (`0,0088`). *(Nilai ini menjelaskan kontribusi fitur terhadap kinerja model prediksi, bukan hubungan sebab-akibat langsung.)*
3. **Pemanfaatan pada Siswa Aktif (`Enrolled`):** Melalui prototipe Streamlit (`app.py`), model telah memetakan **794 siswa `Enrolled`** dan mengidentifikasi **323 siswa (`40,68%`) berisiko tinggi** serta **103 siswa (`12,97%`) berisiko sedang** sebagai daftar prioritas bimbingan khusus.

### Rekomendasi Action Items
- **Penjaringan Prioritas Akhir Tahun Pertama:** Gunakan prototipe Streamlit (`app.py`) setiap akhir Semester 2 untuk memeringkat seluruh mahasiswa aktif berdasarkan probabilitas *dropout*, dan prioritaskan **323 siswa berisiko tinggi** untuk konseling wajib bersama dosen wali.
- **Sinyal Dini Finansial & Skema Bantuan SPP:** Jadikan keterlambatan pembayaran SPP (`Tuition_fees_up_to_date = 0`) dan status debitur sebagai pemicu otomatis bagi bagian kemahasiswaan untuk menawarkan opsi cicilan atau prioritas beasiswa sebelum mahasiswa berhenti kuliah.
- **Program Remedial & Tutor Sebaya:** Wajibkan pendampingan belajar bagi mahasiswa yang meluluskan ≤ 2 mata kuliah di Semester 1/2, khususnya pada program studi dengan tingkat *dropout* tinggi (*Informatics Engineering*, *Equinculture*, *Management (Evening)*, *Basic Education*).
- **Evaluasi Kurikulum & Dukungan Kelas Malam/Mahasiswa Dewasa:** Sediakan jadwal bimbingan fleksibel atau materi *asynchronous* bagi mahasiswa kelas malam dan mahasiswa berusia lebih matang yang memiliki beban kerja di luar kampus.
