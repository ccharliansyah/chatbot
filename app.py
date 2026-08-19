"""Jaya Jaya Institut student monitoring and dropout early-warning app."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "processed" / "student_dashboard.csv"
MODEL_PATH = ROOT / "model" / "dropout_model.joblib"
METADATA_PATH = ROOT / "model" / "model_metadata.json"
STATUS_COLORS = {"Graduate": "#0F766E", "Enrolled": "#E8A838", "Dropout": "#D95D5D"}


st.set_page_config(
    page_title="Student Success Monitor",
    page_icon="ðŸŽ“",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background: #f7faf9; }
    [data-testid="stSidebar"] { background: #123c36; }
    [data-testid="stSidebar"] * { color: #f4fbf9; }
    [data-testid="stMetric"] {
        background: white;
        border: 1px solid #dce9e6;
        border-radius: 14px;
        padding: 16px 18px;
        box-shadow: 0 4px 14px rgba(20, 68, 61, .05);
    }
    div[data-testid="stPlotlyChart"] {
        background: white;
        border: 1px solid #e2ecea;
        border-radius: 14px;
        padding: 8px;
    }
    .hero {
        background: linear-gradient(120deg, #123c36 0%, #0f766e 70%, #3da79d 100%);
        border-radius: 18px;
        color: white;
        padding: 24px 28px;
        margin-bottom: 20px;
    }
    .hero h1 { margin: 0 0 4px 0; color: white; font-size: 2rem; }
    .hero p { margin: 0; color: #d9f2ee; }
    .risk-high, .risk-medium, .risk-low {
        border-radius: 14px;
        padding: 18px 20px;
        margin: 12px 0;
    }
    .risk-high { background: #fff0f0; border-left: 6px solid #d95d5d; }
    .risk-medium { background: #fff8e8; border-left: 6px solid #e8a838; }
    .risk-low { background: #eaf7f4; border-left: 6px solid #0f766e; }
    .small-note { color: #55726d; font-size: .88rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_dashboard_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError("Data dashboard belum tersedia. Jalankan `python -m src.train`.")
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model_bundle() -> dict:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model belum tersedia. Jalankan `python -m src.train`.")
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata() -> dict:
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


def percentage(value: float) -> str:
    return f"{value * 100:.1f}%"


def style_figure(figure: go.Figure, height: int = 360) -> go.Figure:
    figure.update_layout(
        height=height,
        margin=dict(l=22, r=22, t=60, b=25),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#294a45"),
        legend_title_text="",
        hoverlabel=dict(bgcolor="white"),
    )
    figure.update_xaxes(gridcolor="#edf3f2", linecolor="#dce9e6")
    figure.update_yaxes(gridcolor="#edf3f2", linecolor="#dce9e6")
    return figure


def render_header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def render_dashboard(frame: pd.DataFrame, metadata: dict) -> None:
    render_header(
        "Student Success Monitor",
        "Pantau outcome akademik, temukan kelompok berisiko, dan prioritaskan intervensi.",
    )

    st.sidebar.markdown("### Filter dashboard")
    status_options = sorted(frame["Target"].unique())
    selected_status = st.sidebar.multiselect(
        "Status mahasiswa", status_options, default=status_options
    )
    course_options = sorted(frame["Course name"].unique())
    selected_courses = st.sidebar.multiselect(
        "Program studi", course_options, default=course_options
    )
    min_age, max_age = int(frame["Age at enrollment"].min()), int(
        frame["Age at enrollment"].max()
    )
    selected_age = st.sidebar.slider(
        "Usia saat masuk", min_age, max_age, (min_age, max_age)
    )

    filtered = frame[
        frame["Target"].isin(selected_status)
        & frame["Course name"].isin(selected_courses)
        & frame["Age at enrollment"].between(*selected_age)
    ]

    if filtered.empty:
        st.warning("Tidak ada mahasiswa yang cocok dengan kombinasi filter ini.")
        return

    total = len(filtered)
    dropout_rate = (filtered["Target"] == "Dropout").mean()
    graduate_rate = (filtered["Target"] == "Graduate").mean()
    mean_approval = filtered["1st sem approval rate"].mean()
    cols = st.columns(4)
    cols[0].metric("Mahasiswa", f"{total:,}")
    cols[1].metric("Dropout", percentage(dropout_rate))
    cols[2].metric("Lulus", percentage(graduate_rate))
    cols[3].metric("Kelulusan MK semester 1", percentage(mean_approval))

    left, right = st.columns([0.85, 1.15])
    with left:
        status_counts = (
            filtered["Target"].value_counts().rename_axis("Status").reset_index(name="Jumlah")
        )
        fig_status = px.pie(
            status_counts,
            names="Status",
            values="Jumlah",
            hole=0.62,
            title="Komposisi status mahasiswa",
            color="Status",
            color_discrete_map=STATUS_COLORS,
        )
        fig_status.update_traces(textposition="outside", textinfo="percent+label")
        style_figure(fig_status, 365)
        st.plotly_chart(fig_status, width="stretch")

    with right:
        by_course = (
            filtered.groupby("Course name", as_index=False)
            .agg(Mahasiswa=("Student ID", "count"), Dropout=("Dropout flag", "sum"))
            .query("Mahasiswa >= 20")
        )
        by_course["Dropout rate"] = by_course["Dropout"] / by_course["Mahasiswa"]
        by_course = by_course.nlargest(10, "Dropout rate").sort_values("Dropout rate")
        fig_course = px.bar(
            by_course,
            x="Dropout rate",
            y="Course name",
            orientation="h",
            title="10 program dengan dropout tertinggi (min. 20 mahasiswa)",
            color="Dropout rate",
            color_continuous_scale=["#f5d7d7", "#d95d5d"],
            hover_data={"Mahasiswa": True, "Dropout": True, "Dropout rate": ":.1%"},
        )
        fig_course.update_xaxes(tickformat=".0%", title="Dropout rate")
        fig_course.update_yaxes(title="")
        fig_course.update_coloraxes(showscale=False)
        style_figure(fig_course, 365)
        st.plotly_chart(fig_course, width="stretch")

    left, right = st.columns(2)
    with left:
        finance = (
            filtered.groupby("Financial risk", as_index=False)
            .agg(Mahasiswa=("Student ID", "count"), Dropout=("Dropout flag", "sum"))
        )
        finance["Dropout rate"] = finance["Dropout"] / finance["Mahasiswa"]
        fig_finance = px.bar(
            finance,
            x="Financial risk",
            y="Dropout rate",
            color="Financial risk",
            color_discrete_map={"At risk": "#D95D5D", "Stable": "#0F766E"},
            text_auto=".1%",
            title="Dropout menurut risiko finansial",
            hover_data={"Mahasiswa": True, "Dropout": True},
        )
        fig_finance.update_yaxes(tickformat=".0%", title="Dropout rate")
        fig_finance.update_xaxes(title="")
        style_figure(fig_finance, 340)
        st.plotly_chart(fig_finance, width="stretch")

    with right:
        approval = (
            filtered.groupby("Target", as_index=False)["1st sem approval rate"]
            .mean()
            .sort_values("1st sem approval rate")
        )
        fig_approval = px.bar(
            approval,
            x="Target",
            y="1st sem approval rate",
            color="Target",
            color_discrete_map=STATUS_COLORS,
            text_auto=".1%",
            title="Rata-rata kelulusan mata kuliah semester 1",
        )
        fig_approval.update_yaxes(tickformat=".0%", title="Approval rate")
        fig_approval.update_xaxes(title="")
        style_figure(fig_approval, 340)
        st.plotly_chart(fig_approval, width="stretch")

    st.markdown("#### Ringkasan prioritas")
    overall_dropout = (frame["Target"] == "Dropout").mean()
    financial_dropout = frame.loc[
        frame["Financial risk"] == "At risk", "Dropout flag"
    ].mean()
    low_approval_dropout = frame.loc[
        frame["1st sem approval rate"] < 0.50, "Dropout flag"
    ].mean()
    a, b, c = st.columns(3)
    a.info(f"Baseline dropout: **{percentage(overall_dropout)}** dari seluruh mahasiswa.")
    b.warning(
        f"Risiko finansial: dropout **{percentage(financial_dropout)}** pada mahasiswa penunggak/biaya belum lunas."
    )
    c.error(
        f"Approval <50%: dropout **{percentage(low_approval_dropout)}** pada kelompok dengan progres semester 1 rendah."
    )

    with st.expander("Kualitas model yang mendukung early warning"):
        metrics = metadata["test_metrics"]
        st.write(
            f"Model terpilih: **{metadata['selected_model']}** Â· "
            f"ROC-AUC **{metrics['roc_auc']:.3f}** Â· "
            f"Recall dropout **{metrics['recall_dropout']:.3f}** Â· "
            f"F1 dropout **{metrics['f1_dropout']:.3f}**"
        )
        st.caption(
            "Metrik dihitung pada test set terpisah. Dashboard outcome bersifat deskriptif; "
            "prediksi individual tersedia pada menu Early Warning."
        )


def binary_select(label: str, default: int, help_text: str | None = None) -> int:
    options = {"Ya": 1, "Tidak": 0}
    default_label = "Ya" if int(default) == 1 else "Tidak"
    choice = st.selectbox(
        label,
        list(options),
        index=list(options).index(default_label),
        help=help_text,
    )
    return options[choice]


def risk_explanation(values: dict[str, float]) -> list[str]:
    reasons: list[str] = []
    enrolled = max(values["Curricular units 1st sem (enrolled)"], 1)
    approval_rate = values["Curricular units 1st sem (approved)"] / enrolled
    if approval_rate < 0.50:
        reasons.append("kurang dari 50% mata kuliah semester pertama disetujui/lulus")
    if values["Curricular units 1st sem (grade)"] < 10:
        reasons.append("nilai rata-rata semester pertama di bawah 10")
    if values["Tuition fees up to date"] == 0:
        reasons.append("biaya pendidikan belum tercatat lunas")
    if values["Debtor"] == 1:
        reasons.append("mahasiswa berstatus memiliki tunggakan")
    if values["Curricular units 1st sem (without evaluations)"] >= 2:
        reasons.append("terdapat beberapa mata kuliah tanpa evaluasi")
    return reasons


def render_prediction(bundle: dict, metadata: dict) -> None:
    render_header(
        "Dropout Early Warning",
        "Estimasi risiko untuk membantu konselor menentukan prioritas pendampinganâ€”bukan keputusan otomatis.",
    )
    defaults = bundle["defaults"]
    ranges = bundle["ranges"]

    with st.form("prediction_form"):
        st.markdown("#### Profil saat pendaftaran")
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input(
                "Usia saat masuk",
                min_value=int(ranges["Age at enrollment"]["min"]),
                max_value=int(ranges["Age at enrollment"]["max"]),
                value=int(defaults["Age at enrollment"]),
            )
            admission_grade = st.number_input(
                "Nilai penerimaan",
                min_value=float(ranges["Admission grade"]["min"]),
                max_value=float(ranges["Admission grade"]["max"]),
                value=float(defaults["Admission grade"]),
                step=0.1,
            )
            previous_grade = st.number_input(
                "Nilai kualifikasi sebelumnya",
                min_value=float(ranges["Previous qualification (grade)"]["min"]),
                max_value=float(ranges["Previous qualification (grade)"]["max"]),
                value=float(defaults["Previous qualification (grade)"]),
                step=0.1,
            )
        with c2:
            application_order = st.number_input(
                "Urutan pilihan program",
                min_value=0,
                max_value=9,
                value=int(defaults["Application order"]),
                help="1 berarti program ini merupakan pilihan pertama.",
            )
            attendance_label = st.selectbox(
                "Waktu kuliah", ["Siang", "Malam"], index=0 if defaults["Daytime/evening attendance"] else 1
            )
            attendance = 1 if attendance_label == "Siang" else 0
            gender_label = st.selectbox(
                "Gender (kode dataset)", ["Perempuan", "Laki-laki"], index=int(defaults["Gender"])
            )
            gender = 0 if gender_label == "Perempuan" else 1
        with c3:
            displaced = binary_select("Tinggal jauh dari domisili asal", int(defaults["Displaced"]))
            special_needs = binary_select(
                "Kebutuhan pendidikan khusus", int(defaults["Educational special needs"])
            )
            scholarship = binary_select("Penerima beasiswa", int(defaults["Scholarship holder"]))

        st.markdown("#### Kondisi finansial dan progres semester pertama")
        c1, c2, c3 = st.columns(3)
        with c1:
            debtor = binary_select("Memiliki tunggakan", int(defaults["Debtor"]))
            tuition = binary_select(
                "Biaya pendidikan sudah lunas", int(defaults["Tuition fees up to date"])
            )
        with c2:
            enrolled = st.number_input(
                "Mata kuliah diambil",
                min_value=0,
                max_value=int(ranges["Curricular units 1st sem (enrolled)"]["max"]),
                value=int(defaults["Curricular units 1st sem (enrolled)"]),
            )
            evaluations = st.number_input(
                "Jumlah evaluasi",
                min_value=0,
                max_value=int(ranges["Curricular units 1st sem (evaluations)"]["max"]),
                value=int(defaults["Curricular units 1st sem (evaluations)"]),
            )
            approved = st.number_input(
                "Mata kuliah disetujui/lulus",
                min_value=0,
                max_value=int(ranges["Curricular units 1st sem (approved)"]["max"]),
                value=int(defaults["Curricular units 1st sem (approved)"]),
            )
        with c3:
            semester_grade = st.number_input(
                "Rata-rata nilai semester 1",
                min_value=float(ranges["Curricular units 1st sem (grade)"]["min"]),
                max_value=float(ranges["Curricular units 1st sem (grade)"]["max"]),
                value=float(defaults["Curricular units 1st sem (grade)"]),
                step=0.1,
            )
            without_evaluation = st.number_input(
                "Mata kuliah tanpa evaluasi",
                min_value=0,
                max_value=int(
                    ranges["Curricular units 1st sem (without evaluations)"]["max"]
                ),
                value=int(defaults["Curricular units 1st sem (without evaluations)"]),
            )

        submitted = st.form_submit_button("Hitung risiko dropout", type="primary", width="stretch")

    if not submitted:
        st.caption("Isi data yang diketahui, lalu tekan tombol untuk menampilkan estimasi risiko.")
        return

    values = {
        "Age at enrollment": age,
        "Admission grade": admission_grade,
        "Previous qualification (grade)": previous_grade,
        "Application order": application_order,
        "Daytime/evening attendance": attendance,
        "Displaced": displaced,
        "Educational special needs": special_needs,
        "Debtor": debtor,
        "Tuition fees up to date": tuition,
        "Gender": gender,
        "Scholarship holder": scholarship,
        "Curricular units 1st sem (enrolled)": enrolled,
        "Curricular units 1st sem (evaluations)": evaluations,
        "Curricular units 1st sem (approved)": approved,
        "Curricular units 1st sem (grade)": semester_grade,
        "Curricular units 1st sem (without evaluations)": without_evaluation,
    }
    model_input = pd.DataFrame([values], columns=bundle["features"])
    probability = float(bundle["pipeline"].predict_proba(model_input)[0, 1])
    threshold = float(bundle["threshold"])

    if probability >= max(threshold, 0.65):
        level, css_class, action = (
            "Tinggi",
            "risk-high",
            "Hubungi mahasiswa dalam 2 hari kerja dan lakukan asesmen akademik-finansial.",
        )
    elif probability >= max(threshold * 0.75, 0.40):
        level, css_class, action = (
            "Sedang",
            "risk-medium",
            "Jadwalkan check-in konselor dan pantau progres selama 2â€“4 minggu.",
        )
    else:
        level, css_class, action = (
            "Rendah",
            "risk-low",
            "Lanjutkan monitoring rutin dan pastikan dukungan mudah diakses.",
        )

    st.markdown(
        f'<div class="{css_class}"><h3>Risiko {level}: {probability:.1%}</h3>'
        f'<p><strong>Saran:</strong> {action}</p></div>',
        unsafe_allow_html=True,
    )
    reasons = risk_explanation(values)
    if reasons:
        st.write("Sinyal yang perlu dikonfirmasi oleh konselor:")
        for reason in reasons:
            st.write(f"- {reason.capitalize()}.")
    else:
        st.success("Tidak ada sinyal aturan sederhana yang menonjol pada input ini.")

    st.caption(
        f"Ambang klasifikasi model: {threshold:.0%}. Prediksi dapat salah dan tidak boleh "
        "digunakan untuk menghukum, menolak layanan, atau mengambil keputusan tanpa tinjauan manusia."
    )


def main() -> None:
    try:
        bundle = load_model_bundle()
        metadata = load_metadata()
    except (FileNotFoundError, ValueError) as error:
        st.error(str(error))
        st.stop()

    st.sidebar.markdown("## Jaya Jaya Institut")
    st.sidebar.markdown("### Prototype Machine Learning")
    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Data: Dicoding Students' Performance | 4.424 mahasiswa"
    )
    st.sidebar.info("Business dashboard tersedia terpisah di Metabase.")
    render_prediction(bundle, metadata)


if __name__ == "__main__":
    main()

