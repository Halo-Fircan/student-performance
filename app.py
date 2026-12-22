import io
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Jaya Jaya Institut — Early Dropout Detection",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = Path(__file__).parent / "model" / "dropout_pipeline.joblib"

COURSE_MAP = {
    33: "33 - Biofuel Production Technologies",
    171: "171 - Animation and Multimedia Design",
    8014: "8014 - Social Service (Evening)",
    9003: "9003 - Agronomy",
    9070: "9070 - Communication Design",
    9085: "9085 - Veterinary Nursing",
    9119: "9119 - Informatics Engineering",
    9130: "9130 - Equinculture",
    9147: "9147 - Management",
    9238: "9238 - Social Service",
    9254: "9254 - Tourism",
    9500: "9500 - Nursing",
    9556: "9556 - Oral Hygiene",
    9670: "9670 - Advertising and Marketing Management",
    9773: "9773 - Journalism and Communication",
    9853: "9853 - Basic Education",
    9991: "9991 - Management (Evening)",
}

MARITAL_MAP = {
    1: "1 - Single",
    2: "2 - Married",
    3: "3 - Widower",
    4: "4 - Divorced",
    5: "5 - Facto union",
    6: "6 - Legally separated",
}


@st.cache_resource
def load_artifact():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


def classify_risk(prob: float, threshold: float) -> tuple[str, str]:
    if prob >= 0.65:
        return "Tinggi", "🔴"
    if prob >= threshold:
        return "Sedang", "🟠"
    return "Rendah", "🟢"


def get_recommendation(prob: float, threshold: float, tuition_ok: int, debtor: int, approved_2nd: int) -> list[str]:
    recs = []
    if prob >= 0.65:
        recs.append("Prioritas Utama: Segera jadwalkan konseling akademik & bimbingan khusus dengan dosen wali.")
    elif prob >= threshold:
        recs.append("Prioritas Sedang: Lakukan pemantauan berkala terhadap progres studi dan kehadiran mahasiswa.")
    else:
        recs.append("Risiko Rendah: Pertahankan performa akademik dan dorong keterlibatan kegiatan kampus.")

    if tuition_ok == 0 or debtor == 1:
        recs.append("Finansial: Tawarkan skema cicilan, penundaan jatuh tempo, atau konsultasi beasiswa/keringanan SPP.")
    if approved_2nd <= 2:
        recs.append("Akademik: Arahkan mahasiswa mengikuti program remedial atau tutor sebaya untuk mata kuliah inti.")
    return recs


artifact = load_artifact()

st.title("🎓 Sistem Deteksi Dini Risiko Dropout — Jaya Jaya Institut")
st.markdown(
    "Prototipe *Machine Learning* untuk mendeteksi risiko **dropout** mahasiswa di akhir tahun pertama "
    "(berbasis data pendaftaran, kondisi finansial, serta performa akademik Semester 1 dan Semester 2)."
)

if artifact is None:
    st.error(
        f"File pipeline tidak ditemukan di `{MODEL_PATH}`. "
        "Pastikan Anda telah menjalankan `notebook.ipynb` hingga tahap penyimpanan model."
    )
    st.stop()

pipeline = artifact["pipeline"]
model_features: list[str] = artifact["model_features"]
threshold: float = float(artifact.get("threshold", 0.40))
metrics: dict = artifact.get("metrics", {})
feat_imp: dict = artifact.get("feature_importance", {})

if hasattr(pipeline, "feature_names_in_") and list(pipeline.feature_names_in_) != model_features:
    st.error("Ketidaksesuaian daftar fitur antara artifact dan pipeline (`feature_names_in_`).")
    st.stop()

with st.sidebar:
    st.header("ℹ️ Tentang Model")
    st.write(
        "Model menggunakan **Gradient Boosting Classifier** dalam satu `Pipeline` "
        "(`OneHotEncoder` + `StandardScaler`), dilatih pada **2.904 siswa** berstatus final "
        "(`Dropout` vs `Graduate`; siswa `Enrolled` tidak ikut dilatih)."
    )
    if metrics:
        st.subheader(f"📊 Evaluasi Data Uji (n={metrics.get('n_test', 726)})")
        c1, c2 = st.columns(2)
        c1.metric("Recall (Dropout)", f"{metrics.get('recall', 0)*100:.1f}%")
        c2.metric("Precision", f"{metrics.get('precision', 0)*100:.1f}%")
        c3, c4 = st.columns(2)
        c3.metric("PR-AUC", f"{metrics.get('pr_auc', 0):.3f}")
        c4.metric("ROC-AUC", f"{metrics.get('roc_auc', 0):.3f}")
        st.caption(f"Ambang keputusan (threshold): **{threshold:.2f}** (dipilih via CV data latih).")
    st.markdown("---")
    st.caption(
        f"Kategori Risiko: 🟢 Rendah (<{threshold*100:.0f}%) | "
        f"🟠 Sedang ({threshold*100:.0f}–65%) | 🔴 Tinggi (≥65%)"
    )

tab1, tab2, tab3 = st.tabs(
    ["🧑‍🎓 Prediksi Siswa Individu", "📂 Prediksi Batch (CSV)", "📈 Permutation Importance"]
)

with tab1:
    st.subheader(f"Formulir Input Siswa ({len(model_features)} Fitur Utama)")
    with st.form("single_student_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**📚 Performa Akademik (Sem 1 & 2)**")
            cu1_enrolled = st.number_input("MK Diambil (Sem 1)", min_value=0, max_value=26, value=6)
            cu1_eval = st.number_input("Jumlah Evaluasi (Sem 1)", min_value=0, max_value=45, value=8)
            cu1_approved = st.number_input("MK Lulus (Sem 1)", min_value=0, max_value=26, value=5)
            cu1_grade = st.number_input("Nilai Rata-rata Sem 1 (0–20)", min_value=0.0, max_value=20.0, value=12.0, step=0.1)
            cu2_enrolled = st.number_input("MK Diambil (Sem 2)", min_value=0, max_value=26, value=6)
            cu2_eval = st.number_input("Jumlah Evaluasi (Sem 2)", min_value=0, max_value=45, value=8)
            cu2_approved = st.number_input("MK Lulus (Sem 2)", min_value=0, max_value=26, value=5)
            cu2_grade = st.number_input("Nilai Rata-rata Sem 2 (0–20)", min_value=0.0, max_value=20.0, value=12.0, step=0.1)

        with col2:
            st.markdown("**💰 Kondisi Finansial & Perkuliahan**")
            tuition_ok = st.selectbox(
                "Kelancaran Pembayaran SPP (Tuition_fees_up_to_date)",
                options=[1, 0],
                format_func=lambda x: "Lancar / Up-to-date (1)" if x == 1 else "Menunggak (0)",
            )
            debtor = st.selectbox(
                "Status Debitur / Tunggakan (Debtor)",
                options=[0, 1],
                format_func=lambda x: "Tidak (0)" if x == 0 else "Ya / Debitur (1)",
            )
            scholarship = st.selectbox(
                "Penerima Beasiswa (Scholarship_holder)",
                options=[0, 1],
                format_func=lambda x: "Tidak (0)" if x == 0 else "Ya (1)",
            )
            daytime = st.selectbox(
                "Waktu Kuliah (Daytime_evening_attendance)",
                options=[1, 0],
                format_func=lambda x: "Pagi/Siang - Daytime (1)" if x == 1 else "Malam - Evening (0)",
            )
            displaced = st.selectbox(
                "Mahasiswa Perantau (Displaced)",
                options=[1, 0],
                format_func=lambda x: "Ya (1)" if x == 1 else "Tidak (0)",
            )

        with col3:
            st.markdown("**🪪 Profil & Latar Belakang Pendaftaran**")
            course_keys = list(COURSE_MAP.keys())
            course = st.selectbox(
                "Program Studi (Course)",
                options=course_keys,
                index=course_keys.index(9147),
                format_func=lambda k: COURSE_MAP[k],
            )
            age = st.number_input("Usia Saat Mendaftar (Age_at_enrollment)", min_value=17, max_value=70, value=20)
            gender = st.selectbox(
                "Jenis Kelamin (Gender)",
                options=[0, 1],
                format_func=lambda x: "Perempuan (0)" if x == 0 else "Laki-laki (1)",
            )
            marital = st.selectbox(
                "Status Pernikahan (Marital_status)",
                options=list(MARITAL_MAP.keys()),
                format_func=lambda k: MARITAL_MAP[k],
            )
            prev_grade = st.number_input("Nilai Kualifikasi Sebelumnya (0–200)", min_value=0.0, max_value=200.0, value=133.0, step=0.5)
            admission_grade = st.number_input("Nilai Ujian Masuk (0–200)", min_value=0.0, max_value=200.0, value=126.0, step=0.5)

        submitted = st.form_submit_button("🔍 Prediksi Risiko Dropout", use_container_width=True, type="primary")

    if submitted:
        row = {
            "Course": course,
            "Daytime_evening_attendance": daytime,
            "Tuition_fees_up_to_date": tuition_ok,
            "Debtor": debtor,
            "Scholarship_holder": scholarship,
            "Gender": gender,
            "Marital_status": marital,
            "Displaced": displaced,
            "Age_at_enrollment": age,
            "Previous_qualification_grade": prev_grade,
            "Admission_grade": admission_grade,
            "Curricular_units_1st_sem_enrolled": cu1_enrolled,
            "Curricular_units_1st_sem_evaluations": cu1_eval,
            "Curricular_units_1st_sem_approved": cu1_approved,
            "Curricular_units_1st_sem_grade": cu1_grade,
            "Curricular_units_2nd_sem_enrolled": cu2_enrolled,
            "Curricular_units_2nd_sem_evaluations": cu2_eval,
            "Curricular_units_2nd_sem_approved": cu2_approved,
            "Curricular_units_2nd_sem_grade": cu2_grade,
        }
        ordered_cols = list(pipeline.feature_names_in_) if hasattr(pipeline, "feature_names_in_") else model_features
        input_df = pd.DataFrame([row])[ordered_cols]
        prob_dropout = float(pipeline.predict_proba(input_df)[0, 1])
        pred_label = int(prob_dropout >= threshold)
        tier, badge = classify_risk(prob_dropout, threshold)

        st.markdown("---")
        res_col1, res_col2 = st.columns([1, 2])
        with res_col1:
            st.metric("Probabilitas Dropout", f"{prob_dropout*100:.1f}%")
            st.progress(min(max(prob_dropout, 0.0), 1.0))
            if pred_label == 1:
                st.error(f"{badge} **Status: BERISIKO DROPOUT (Risiko {tier})**")
            else:
                st.success(f"{badge} **Status: TIDAK BERISIKO (Risiko {tier})**")
        with res_col2:
            st.markdown("**💡 Rekomendasi Tindak Lanjut:**")
            for rec in get_recommendation(prob_dropout, threshold, tuition_ok, debtor, cu2_approved):
                st.markdown(f"- {rec}")

with tab2:
    st.subheader("Prediksi Massal (Batch CSV)")
    st.write(
        "Unggah file CSV (pemisah `;` atau `,`) yang memuat ke-19 kolom fitur utama model "
        "(contoh: `data/data.csv`). Kolom `Status` bersifat opsional."
    )
    uploaded = st.file_uploader("Pilih file CSV", type=["csv"])
    if uploaded is not None:
        try:
            df_batch = pd.read_csv(io.BytesIO(uploaded.read()), sep=None, engine="python")
        except Exception as exc:
            st.error(f"Gagal membaca CSV: {exc}")
            st.stop()

        missing_cols = [c for c in model_features if c not in df_batch.columns]
        if missing_cols:
            st.error(f"Kolom berikut tidak ditemukan di CSV: {missing_cols}")
        else:
            ordered_cols = list(pipeline.feature_names_in_) if hasattr(pipeline, "feature_names_in_") else model_features
            X_batch = df_batch[ordered_cols]
            probs = pipeline.predict_proba(X_batch)[:, 1]
            preds = (probs >= threshold).astype(int)

            out_df = df_batch.copy()
            out_df["Probabilitas_Dropout (%)"] = (probs * 100).round(2)
            out_df["Prediksi_Dropout"] = np.where(preds == 1, "Berisiko Dropout", "Tidak Berisiko")
            out_df["Tingkat_Risiko"] = [classify_risk(p, threshold)[0] for p in probs]

            m1, m2, m3 = st.columns(3)
            m1.metric("Total Siswa", f"{len(out_df):,}")
            m2.metric(f"Terdeteksi Berisiko (≥{threshold*100:.0f}%)", f"{int((preds == 1).sum()):,}")
            m3.metric("Risiko Tinggi (≥65%)", f"{int((probs >= 0.65).sum()):,}")

            risk_filter = st.multiselect(
                "Filter Tingkat Risiko:",
                options=["Tinggi", "Sedang", "Rendah"],
                default=["Tinggi", "Sedang", "Rendah"],
            )
            filtered = out_df[out_df["Tingkat_Risiko"].isin(risk_filter)].sort_values(
                by="Probabilitas_Dropout (%)", ascending=False
            )
            st.dataframe(filtered.head(100), use_container_width=True)

            st.download_button(
                "⬇️ Unduh Hasil Prediksi (CSV)",
                data=filtered.to_csv(index=False).encode("utf-8"),
                file_name="hasil_prediksi_dropout.csv",
                mime="text/csv",
            )

with tab3:
    st.subheader("Kontribusi Fitur (Permutation Importance pada Pipeline)")
    if feat_imp:
        imp_series = pd.Series(feat_imp).sort_values(ascending=False).head(12)
        st.bar_chart(imp_series.sort_values(ascending=True))
        st.info(
            "Skor di atas menunjukkan penurunan rata-rata **PR-AUC** pada data uji ketika nilai suatu fitur "
            "diacak. Fitur paling dominan adalah `Curricular_units_2nd_sem_approved`, diikuti `Tuition_fees_up_to_date` "
            "dan `Curricular_units_1st_sem_approved`."
        )
    else:
        st.write("Informasi *permutation importance* tidak tersedia.")
