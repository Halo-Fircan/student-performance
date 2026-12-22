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

MODEL_PATH = Path(__file__).parent / "model" / "dropout_model.joblib"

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


def classify_risk(prob: float) -> tuple[str, str]:
    if prob >= 0.60:
        return "Tinggi", "🔴"
    if prob >= 0.30:
        return "Sedang", "🟠"
    return "Rendah", "🟢"


def get_recommendation(prob: float, tuition_ok: int, debtor: int, approved_2nd: int) -> list[str]:
    recs = []
    if prob >= 0.60:
        recs.append("Segera jadwalkan sesi konseling akademik dan bimbingan khusus dengan dosen wali.")
    elif prob >= 0.30:
        recs.append("Lakukan pemantauan berkala pada progres tugas dan kehadiran kuliah siswa.")
    else:
        recs.append("Pertahankan performa akademik dan dorong partisipasi dalam kegiatan pengembangan diri.")

    if tuition_ok == 0 or debtor == 1:
        recs.append("Hubungkan siswa dengan bagian keuangan/beasiswa untuk opsi cicilan atau bantuan keringanan biaya.")
    if approved_2nd <= 2:
        recs.append("Berikan program remedial atau tutor sebaya untuk mata kuliah inti semester berjalan.")
    return recs


artifact = load_artifact()

st.title("🎓 Sistem Deteksi Dini Risiko Dropout — Jaya Jaya Institut")
st.markdown(
    "Prototipe sistem *Machine Learning* untuk membantu tim akademik mendeteksi siswa yang berisiko "
    "melakukan **dropout** sedini mungkin agar dapat segera diberikan bimbingan khusus."
)

if artifact is None:
    st.error(
        f"File model tidak ditemukan di `{MODEL_PATH}`. "
        "Pastikan Anda telah menjalankan `notebook.ipynb` hingga tahap penyimpanan model."
    )
    st.stop()

model = artifact["model"]
feature_names: list[str] = artifact["feature_names"]
metrics: dict = artifact.get("metrics", {})
medians: dict = artifact.get("feature_medians", {})

with st.sidebar:
    st.header("ℹ️ Tentang Sistem")
    st.write(
        "Model ini dilatih menggunakan **Gradient Boosting Classifier** pada dataset performa siswa "
        "Jaya Jaya Institut (4.424 data siswa)."
    )
    if metrics:
        st.subheader("📊 Performa Model (Test Set)")
        col_a, col_b = st.columns(2)
        col_a.metric("Accuracy", f"{metrics.get('Accuracy', 0)*100:.1f}%")
        col_b.metric("ROC-AUC", f"{metrics.get('ROC-AUC', 0):.3f}")
        col_c, col_d = st.columns(2)
        col_c.metric("F1-Score", f"{metrics.get('F1-Score (Dropout)', 0):.3f}")
        col_d.metric("Recall", f"{metrics.get('Recall (Dropout)', 0):.3f}")
    st.markdown("---")
    st.caption("Klasifikasi Risiko: 🟢 Rendah (<30%) | 🟠 Sedang (30–60%) | 🔴 Tinggi (≥60%)")

tab1, tab2, tab3 = st.tabs(
    ["🧑‍🎓 Prediksi Siswa Individu", "📂 Prediksi Batch (CSV)", "📈 Faktor Risiko Utama"]
)

with tab1:
    st.subheader("Input Data Siswa")
    with st.form("single_student_form"):
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("**📚 Akademik Semester 1 & 2**")
            cu1_enrolled = st.number_input("MK Diambil (Sem 1)", 0, 26, int(medians.get("Curricular_units_1st_sem_enrolled", 6)))
            cu1_approved = st.number_input("MK Lulus (Sem 1)", 0, 26, int(medians.get("Curricular_units_1st_sem_approved", 5)))
            cu1_grade = st.slider("Nilai Rata-rata Sem 1 (0–20)", 0.0, 20.0, float(round(medians.get("Curricular_units_1st_sem_grade", 12.0), 1)), 0.1)
            cu2_enrolled = st.number_input("MK Diambil (Sem 2)", 0, 26, int(medians.get("Curricular_units_2nd_sem_enrolled", 6)))
            cu2_approved = st.number_input("MK Lulus (Sem 2)", 0, 26, int(medians.get("Curricular_units_2nd_sem_approved", 5)))
            cu2_grade = st.slider("Nilai Rata-rata Sem 2 (0–20)", 0.0, 20.0, float(round(medians.get("Curricular_units_2nd_sem_grade", 12.0), 1)), 0.1)

        with c2:
            st.markdown("**💰 Keuangan & Status Administrasi**")
            tuition_ok = st.selectbox(
                "Pembayaran SPP Lancar (Tuition Fees Up-to-Date)",
                options=[1, 0],
                format_func=lambda x: "Ya (Lancar)" if x == 1 else "Tidak (Menunggak)",
            )
            debtor = st.selectbox(
                "Memiliki Tunggakan (Debtor)",
                options=[0, 1],
                format_func=lambda x: "Tidak" if x == 0 else "Ya",
            )
            scholarship = st.selectbox(
                "Penerima Beasiswa (Scholarship Holder)",
                options=[0, 1],
                format_func=lambda x: "Tidak" if x == 0 else "Ya",
            )
            daytime = st.selectbox(
                "Waktu Kuliah",
                options=[1, 0],
                format_func=lambda x: "Pagi/Siang (Daytime)" if x == 1 else "Malam (Evening)",
            )
            displaced = st.selectbox(
                "Mahasiswa Perantau (Displaced)",
                options=[1, 0],
                format_func=lambda x: "Ya" if x == 1 else "Tidak",
            )

        with c3:
            st.markdown("**🪪 Profil & Pendaftaran**")
            course_keys = list(COURSE_MAP.keys())
            default_course = int(medians.get("Course", 9147))
            course_idx = course_keys.index(default_course) if default_course in course_keys else 0
            course = st.selectbox("Program Studi (Course)", options=course_keys, index=course_idx, format_func=lambda k: COURSE_MAP[k])
            age = st.number_input("Usia Saat Mendaftar", 17, 70, int(medians.get("Age_at_enrollment", 20)))
            gender = st.selectbox("Jenis Kelamin", options=[0, 1], format_func=lambda x: "Perempuan (0)" if x == 0 else "Laki-laki (1)")
            marital = st.selectbox("Status Pernikahan", options=list(MARITAL_MAP.keys()), format_func=lambda k: MARITAL_MAP[k])
            admission_grade = st.slider("Nilai Ujian Masuk (0–200)", 0.0, 200.0, float(round(medians.get("Admission_grade", 126.0), 1)), 0.5)
            prev_grade = st.slider("Nilai Kualifikasi Sebelumnya (0–200)", 0.0, 200.0, float(round(medians.get("Previous_qualification_grade", 133.0), 1)), 0.5)

        with st.expander("⚙️ Pengaturan Fitur Tambahan (Opsional — Default Nilai Median)"):
            ec1, ec2, ec3 = st.columns(3)
            cu1_eval = ec1.number_input("Jumlah Evaluasi Sem 1", 0, 50, int(medians.get("Curricular_units_1st_sem_evaluations", 8)))
            cu2_eval = ec2.number_input("Jumlah Evaluasi Sem 2", 0, 50, int(medians.get("Curricular_units_2nd_sem_evaluations", 8)))
            app_order = ec3.number_input("Urutan Pilihan Pendaftaran (0–9)", 0, 9, int(medians.get("Application_order", 1)))

        submitted = st.form_submit_button("🔍 Prediksi Risiko Dropout", use_container_width=True, type="primary")

    if submitted:
        row = {col: medians.get(col, 0) for col in feature_names}
        row.update({
            "Marital_status": marital,
            "Application_order": app_order,
            "Course": course,
            "Daytime_evening_attendance": daytime,
            "Previous_qualification_grade": prev_grade,
            "Admission_grade": admission_grade,
            "Displaced": displaced,
            "Debtor": debtor,
            "Tuition_fees_up_to_date": tuition_ok,
            "Gender": gender,
            "Scholarship_holder": scholarship,
            "Age_at_enrollment": age,
            "Curricular_units_1st_sem_enrolled": cu1_enrolled,
            "Curricular_units_1st_sem_evaluations": cu1_eval,
            "Curricular_units_1st_sem_approved": cu1_approved,
            "Curricular_units_1st_sem_grade": cu1_grade,
            "Curricular_units_2nd_sem_enrolled": cu2_enrolled,
            "Curricular_units_2nd_sem_evaluations": cu2_eval,
            "Curricular_units_2nd_sem_approved": cu2_approved,
            "Curricular_units_2nd_sem_grade": cu2_grade,
        })
        input_df = pd.DataFrame([row])[feature_names]
        prob_dropout = float(model.predict_proba(input_df)[0, 1])
        pred_label = int(model.predict(input_df)[0])
        tier, badge = classify_risk(prob_dropout)

        st.markdown("---")
        res_col1, res_col2 = st.columns([1, 2])
        with res_col1:
            st.metric("Probabilitas Dropout", f"{prob_dropout*100:.1f}%")
            st.progress(min(max(prob_dropout, 0.0), 1.0))
            if pred_label == 1:
                st.error(f"{badge} **Status Prediksi: BERISIKO DROPOUT (Risiko {tier})**")
            else:
                st.success(f"{badge} **Status Prediksi: TIDAK DROPOUT (Risiko {tier})**")
        with res_col2:
            st.markdown("**💡 Rekomendasi Bimbingan & Tindak Lanjut:**")
            for rec in get_recommendation(prob_dropout, tuition_ok, debtor, cu2_approved):
                st.markdown(f"- {rec}")

with tab2:
    st.subheader("Prediksi Massal dari File CSV")
    st.write(
        "Unggah file CSV dengan kolom yang sesuai format dataset `students_performance` "
        "(pemisah `;` atau `,`). Kolom `Status` bersifat opsional."
    )
    uploaded = st.file_uploader("Pilih file CSV", type=["csv"])
    if uploaded is not None:
        raw_bytes = uploaded.read()
        try:
            df_batch = pd.read_csv(io.BytesIO(raw_bytes), sep=None, engine="python")
        except Exception as exc:
            st.error(f"Gagal membaca CSV: {exc}")
            st.stop()

        missing_cols = [c for c in feature_names if c not in df_batch.columns]
        if missing_cols:
            st.error(f"Kolom berikut tidak ditemukan di CSV: {missing_cols}")
        else:
            X_batch = df_batch[feature_names]
            probs = model.predict_proba(X_batch)[:, 1]
            preds = model.predict(X_batch)

            out_df = df_batch.copy()
            out_df["Probabilitas_Dropout (%)"] = (probs * 100).round(2)
            out_df["Prediksi_Status"] = np.where(preds == 1, "Dropout", "Non-Dropout")
            out_df["Tingkat_Risiko"] = [classify_risk(p)[0] for p in probs]

            m1, m2, m3 = st.columns(3)
            m1.metric("Total Siswa", f"{len(out_df):,}")
            m2.metric("Prediksi Dropout", f"{int((preds == 1).sum()):,}")
            m3.metric("Risiko Tinggi (≥60%)", f"{int((probs >= 0.6).sum()):,}")

            risk_filter = st.multiselect(
                "Filter Tingkat Risiko:",
                options=["Tinggi", "Sedang", "Rendah"],
                default=["Tinggi", "Sedang", "Rendah"],
            )
            filtered = out_df[out_df["Tingkat_Risiko"].isin(risk_filter)].sort_values(
                by="Probabilitas_Dropout (%)", ascending=False
            )
            st.dataframe(filtered.head(100), use_container_width=True)

            csv_out = filtered.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Unduh Hasil Prediksi (CSV)",
                data=csv_out,
                file_name="hasil_prediksi_dropout.csv",
                mime="text/csv",
            )

with tab3:
    st.subheader("Faktor Paling Berpengaruh terhadap Risiko Dropout")
    if hasattr(model, "feature_importances_"):
        imp = (
            pd.Series(model.feature_importances_, index=feature_names)
            .sort_values(ascending=False)
            .head(12)
        )
        st.bar_chart(imp.sort_values(ascending=True))
        st.info(
            "**Insight Utama:** Performa akademik semester 1 & 2 (jumlah mata kuliah lulus dan nilai rata-rata) "
            "serta kelancaran pembayaran SPP (`Tuition_fees_up_to_date`) merupakan indikator terkuat dalam "
            "mendeteksi potensi *dropout* siswa."
        )
    else:
        st.write("Informasi *feature importance* tidak tersedia untuk model ini.")
