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
- **Tools:** Python 3.13, Scikit-Learn, Pandas, SciPy, Matplotlib/Seaborn, SQLite, Docker, Metabase, dan Streamlit.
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

Menjalankan Metabase dengan Docker (`metabase/metabase:latest`) dan menghubungkan database SQLite (`data/students_performance.db`):
```bash
docker pull metabase/metabase:latest
docker run -d -p 3000:3000 --name metabase -v "$(pwd)/data:/metabase-data" metabase/metabase:latest
```
*(Di Windows PowerShell, ganti `$(pwd)` dengan path absolut folder proyek, misalnya `C:\Users\Fircan\.gemini\antigravity\scratch\jaya-jaya-institut\BFDS2_Fircan\data:/metabase-data`.)*

Akses `http://localhost:3000` dengan kredensial berikut:
- **Email:** `root@mail.com`
- **Password:** `root123`

## Business Dashboard
Dashboard **Student Retention Monitoring** pada Metabase membantu Jaya Jaya Institut memantau performa siswa dan faktor-faktor yang berkaitan dengan *dropout* secara visual. Dashboard terhubung ke `/metabase-data/students_performance.db` (tabel `students_performance`) dan terdiri dari:
- **KPI Ringkasan:** Total siswa (`4.424`), jumlah dan proporsi siswa per status (`Graduate`: 2.209 / `49,93%`, `Dropout`: 1.421 / `32,12%`, `Enrolled`: 794 / `17,95%`).
- **Proporsi Dropout Berdasarkan Kondisi Finansial:**
  - Kelancaran SPP (`Tuition_fees_label`): siswa menunggak mencatat tingkat *dropout* jauh lebih tinggi dibandingkan siswa yang pembayarannya lancar (pada data berstatus final: `86,55%` vs `31,87%`; pada seluruh data: `76,55%` vs `24,74%`).
  - Status Beasiswa (`Scholarship_label`): penerima beasiswa mencatat tingkat *dropout* lebih rendah (`12,19%` dari seluruh data / `13,87%` dari data final) dibandingkan bukan penerima (`38,71%` / `48,31%`).
  - Status Debitur (`Debtor_label`): siswa berstatus debitur mencatat tingkat *dropout* lebih tinggi (`62,03%` dari seluruh data / `67,83%` dari data final).
- **Tingkat Dropout per Program Studi (`Course_name`):** Diurutkan dari persentase *dropout* tertinggi (*Biofuel Production Tech*, *Equinculture*, *Informatics Engineering*, dan *Management (Evening)* di atas 55%) hingga terendah (*Nursing* 17,9%).
- **Performa Akademik Semester 1 & 2 per Status:** Perbandingan rata-rata mata kuliah lulus (`Curricular_units_1st_sem_approved` dan `Curricular_units_2nd_sem_approved`), di mana siswa *Dropout* rata-rata hanya meluluskan `2,55` MK (Sem 1) dan `1,94` MK (Sem 2) dibandingkan *Graduate* (`6,23` dan `6,18` MK).
- **Filter Interaktif:** Filter berdasarkan Program Studi (`Course_name`) dan Waktu Kuliah (`Attendance_label`).

![Dashboard](fkaslana-dashboard.jpeg)

## Model Machine Learning
**Model terpilih:** **Gradient Boosting Classifier (Tuned)** di dalam satu `Pipeline` (`OneHotEncoder` + `StandardScaler` + `GradientBoostingClassifier`) yang disimpan di `model/dropout_pipeline.joblib`. Model dilatih hanya pada **2.904 siswa** berstatus final (`Dropout` vs `Graduate`; *stratified 80/20 split*), dengan *hyperparameter tuning* `GridSearchCV` berbasis **PR-AUC (`average_precision`)**.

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
Berdasarkan hasil eksplorasi data (EDA), uji statistik, dan *dashboard* Metabase **Student Retention Monitoring**:
1. **Tingkat Dropout:** Dari 4.424 data siswa Jaya Jaya Institut, tercatat **1.421 siswa (`32,12%`) mengalami *dropout***, **2.209 siswa (`49,93%`) lulus (*graduate*)**, dan **794 siswa (`17,95%`) masih aktif (*enrolled*)**.
2. **Faktor dan Karakteristik yang Berkaitan dengan Dropout:**
   - **Performa Akademik Semester 1 & 2:** Siswa *dropout* rata-rata hanya meluluskan `2,55` MK (nilai `7,26`) di Semester 1 dan `1,94` MK (nilai `5,90`) di Semester 2, jauh tertinggal dibandingkan siswa *graduate* yang meluluskan `6,23` MK (nilai `12,64`) di Semester 1 dan `6,18` MK (nilai `12,70`) di Semester 2. Korelasi negatif terkuat terhadap *dropout* ditemukan pada jumlah MK lulus Semester 2 (`r = -0,65`) dan nilai Semester 2 (`r = -0,61`).
   - **Kondisi Finansial:** Pada data berstatus final (`Dropout` vs `Graduate`), siswa yang menunggak SPP (`Tuition_fees_up_to_date = 0`) memiliki proporsi *dropout* **`86,55%`** dibandingkan **`31,87%`** pada siswa yang pembayarannya lancar (atau `76,55%` vs `24,74%` pada seluruh data; *Chi-Square* `p < 0,001`). Siswa berstatus debitur mencatat proporsi *dropout* **`67,83%`** vs **`35,44%`** pada non-debitur (`p < 0,001`), sedangkan penerima beasiswa hanya **`13,87%`** vs **`48,31%`** pada bukan penerima beasiswa (`p < 0,001`).
   - **Program Studi & Demografi:** Tingkat *dropout* berbeda signifikan antar program studi (`p < 0,001`), tertinggi di *Biofuel Production Tech* (`88,9%`), *Equinculture* (`65,0%`), *Informatics Engineering* (`58,2%`), dan *Management (Evening)* (`56,4%`), serta terendah di *Nursing* (`17,9%`). Selain itu, siswa *dropout* cenderung berusia lebih tua saat mendaftar (median `23` tahun vs `19` tahun pada *graduate*, *Mann-Whitney* `p < 0,001`) dan lebih tinggi pada kelas malam (`51,25%` vs `37,54%`, `p < 0,001`).
3. **Monitoring Berkelanjutan:** *Dashboard* Metabase memfasilitasi pemantauan KPI status siswa, tingkat *dropout* per kategori finansial dan program studi, serta perbandingan performa semester 1 & 2 secara interaktif dengan filter program studi dan waktu kuliah.

### 2. Kesimpulan Pemodelan Machine Learning (Performa Model & Kontribusi Fitur)
1. **Performa Model Prediksi:** Model terpilih **Gradient Boosting Classifier (Tuned)** dalam `Pipeline` (`model/dropout_pipeline.joblib`) mampu mendeteksi **91,90% siswa *dropout*** (*Recall* = `0,9190`) pada data uji (`n = 726`, *threshold* `0,40`) dengan **Precision `0,8878`**, **F1-Score `0,9031`**, **ROC-AUC `0,9727`**, dan **PR-AUC `0,9723`**.
2. **Fitur Paling Berkontribusi pada Kinerja Model:** Berdasarkan analisis *Permutation Importance* pada `Pipeline`, fitur yang paling berkontribusi terhadap keputusan prediksi model adalah `Curricular_units_2nd_sem_approved` (`0,2523`), diikuti `Tuition_fees_up_to_date` (`0,0197`), `Curricular_units_1st_sem_approved` (`0,0184`), `Curricular_units_1st_sem_enrolled` (`0,0120`), `Curricular_units_2nd_sem_enrolled` (`0,0111`), dan `Course` (`0,0088`). *(Catatan: nilai ini menjelaskan kontribusi fitur terhadap kinerja model prediksi, bukan hubungan sebab-akibat langsung, dan konsisten dengan pola yang ditemukan pada tahap EDA.)*
3. **Pemanfaatan pada Siswa Aktif (`Enrolled`):** Melalui prototipe Streamlit (`app.py`), model telah digunakan untuk memprediksi **794 siswa `Enrolled`** dan mengidentifikasi **323 siswa (`40,68%`) berisiko tinggi** serta **103 siswa (`12,97%`) berisiko sedang** sebagai daftar prioritas bimbingan khusus.

### Rekomendasi Action Items
- **Penjaringan Prioritas Akhir Tahun Pertama:** Gunakan prototipe Streamlit (`app.py`) setiap akhir Semester 2 untuk memeringkat seluruh mahasiswa aktif berdasarkan probabilitas *dropout*, dan prioritaskan **323 siswa berisiko tinggi** untuk konseling wajib bersama dosen wali.
- **Sinyal Dini Finansial & Skema Bantuan SPP:** Jadikan keterlambatan pembayaran SPP (`Tuition_fees_up_to_date = 0`) dan status debitur sebagai pemicu otomatis bagi bagian kemahasiswaan untuk menawarkan opsi cicilan atau prioritas beasiswa sebelum mahasiswa berhenti kuliah.
- **Program Remedial & Tutor Sebaya:** Wajibkan pendampingan belajar bagi mahasiswa yang meluluskan ≤ 2 mata kuliah di Semester 1/2, khususnya pada program studi dengan tingkat *dropout* tinggi (*Informatics Engineering*, *Equinculture*, *Management (Evening)*).
- **Evaluasi Kurikulum & Dukungan Kelas Malam/Mahasiswa Dewasa:** Sediakan jadwal bimbingan fleksibel atau materi *asynchronous* bagi mahasiswa kelas malam dan mahasiswa berusia lebih matang yang memiliki beban kerja di luar kampus.
