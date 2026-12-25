from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go

from src.inference import AnatoScanEngine

st.set_page_config(
    page_title="AnatScan-AI | Ariba Naeem",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = Path(".")
RESULTS = ROOT / "results"

st.markdown("""
<style>
.stApp {
    background: radial-gradient(
        ellipse at top right,
        #14213d 0%, #080d19 55%
    );
}
[data-testid="stSidebar"] {
    background: #0d1526;
    border-right: 1px solid #263550;
}
[data-testid="stMetric"] {
    background: linear-gradient(
        145deg, #142238, #101827
    );
    border: 1px solid #263b56;
    border-radius: 14px;
    padding: 18px;
}
[data-testid="stMetricValue"] {
    color: #38bdf8;
}
.stButton button, .stDownloadButton button {
    border: 1px solid #38bdf8;
    border-radius: 9px;
    font-weight: 600;
}
.hero {
    padding: 28px;
    border-radius: 18px;
    border: 1px solid #304c70;
    background: linear-gradient(
        120deg, #102c46, #16152f
    );
    margin-bottom: 24px;
}
.hero h1 {
    font-size: 48px;
    margin: 0;
    color: #f8fafc;
    letter-spacing: -2px;
}
.hero p {
    color: #94b6d6;
    margin-top: 10px;
}
.tag {
    display: inline-block;
    border: 1px solid #31577b;
    border-radius: 20px;
    padding: 5px 12px;
    margin: 3px;
    color: #7dd3fc;
    font-size: 12px;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_engine():
    return AnatoScanEngine()


@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


@st.cache_data
def load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


@st.cache_data(show_spinner=False)
def run_analysis(images, spacing, positions,
                 modality, model_name):

    return get_engine().analyze(
        images=images,
        spacing=spacing,
        positions=positions,
        modality=modality,
        model_name=model_name
    )


def plot_style(fig, height=400):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=30, r=30, t=50, b=30),
        font=dict(color="#dbeafe"),
        legend=dict(orientation="h")
    )

    return fig


def image_panel(image, title, cmap="gray",
                overlay=None, alpha=0.4,
                vmin=None, vmax=None):

    fig, ax = plt.subplots(figsize=(4, 4))

    fig.patch.set_facecolor("#080d19")
    ax.set_facecolor("#080d19")

    ax.imshow(
        image, cmap=cmap,
        vmin=vmin, vmax=vmax
    )

    if overlay is not None and overlay.any():

        ax.imshow(
            np.ma.masked_where(
                overlay == 0, overlay
            ),
            cmap="autumn",
            alpha=alpha,
            vmin=0, vmax=1
        )

        ax.contour(
            overlay,
            levels=[0.5],
            colors=["#22d3ee"],
            linewidths=0.8
        )

    ax.set_title(
        title, color="white", fontsize=11
    )

    ax.axis("off")

    fig.tight_layout(pad=0.4)

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def metrics_row(values):

    cols = st.columns(len(values))

    for col, (label, value) in zip(cols, values):
        col.metric(label, value)


def select_patient():

    patient = st.sidebar.selectbox(
        "Patient series",
        ["CT_8", "MR_8"]
    )

    modality = "CT" if patient.startswith("CT") else "MR"

    return patient, modality


def patient_data(patient):

    return load_npz(
        f"data/processed/test/{patient}.npz"
    )


def get_result(patient, modality, model_name=None):

    data = patient_data(patient)

    result = run_analysis(
        data["images"],
        data["spacing"],
        data["positions"],
        modality,
        model_name
    )

    return data, result


def volume_text(volume):

    return (
        f"{volume:,.1f} mL"
        if volume is not None else "Unavailable"
    )


def volume_warning(result):

    if result["predicted_boundary_foreground"]:

        st.warning(
            "Predicted liver foreground reaches a scan "
            "boundary. Estimated scan volume may be "
            "unreliable or anatomically incomplete."
        )


def section(title, subtitle):

    st.header(title)
    st.caption(subtitle)


# ---------------- SIDEBAR ----------------

st.sidebar.markdown("# AnatScan-AI")
st.sidebar.caption("MULTIMODAL RESEARCH WORKSTATION")

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Command Center",
        "Scan Explorer",
        "Live AI Inference",
        "Slice Intelligence",
        "Biometry Lab",
        "Model Analytics",
        "Uncertainty Lab",
        "Research Reports"
    ]
)

st.sidebar.divider()

patient, modality = select_patient()

st.sidebar.markdown("### System status")

st.sidebar.success("CPU inference engine available")

st.sidebar.caption(
    "PyTorch • Mini U-Net • CHAOS Dataset"
)

st.sidebar.caption(
    "Research prototype — not for clinical use."
)

# ---------------- HERO ----------------

st.markdown("""
<div class="hero">
    <h1>AnatScan-AI</h1>
    <p style="color:#22d3ee;font-weight:600;">
    Designed & Developed by Ariba Naeem
    </p>
    <p>Intelligent Multimodal Medical Imaging
    & Anatomical Analysis Workstation</p>
    <span class="tag">DEEP LEARNING</span>
    <span class="tag">CT + MRI</span>
    <span class="tag">COMPUTER VISION</span>
    <span class="tag">ANATOMICAL BIOMETRY</span>
    <span class="tag">RESEARCH PROTOTYPE</span>
</div>
""", unsafe_allow_html=True)


# ---------------- COMMAND CENTER ----------------

if page == "Command Center":

    section(
        "Research Command Center",
        "Experimental results and system overview"
    )

    metrics_row([
        ("Medical images", "637"),
        ("Patients", "10"),
        ("AI models", "3"),
        ("Parameters / model", "117,073"),
        ("Checkpoint storage", "1.5 MB")
    ])

    st.divider()

    metrics_row([
        ("CT test Dice", "87.79%"),
        ("MRI test Dice", "76.35%"),
        ("CT volume error", "7.62%"),
        ("MRI volume error", "17.95%")
    ])

    left, right = st.columns(2)

    with left:

        df = load_csv(
            "results/comparison/"
            "cross_modality_results.csv"
        )

        fig = px.bar(
            df,
            x="model",
            y="dice",
            color="test_modality",
            barmode="group",
            title="Cross-Modality Segmentation",
            color_discrete_sequence=[
                "#22d3ee", "#a78bfa"
            ]
        )

        st.plotly_chart(
            plot_style(fig),
            use_container_width=True
        )

    with right:

        fig = go.Figure(data=[go.Pie(
            labels=["CT", "MRI"],
            values=[483, 154],
            hole=0.72,
            marker_colors=["#22d3ee", "#a78bfa"]
        )])

        fig.update_layout(
            title="Dataset Composition"
        )

        st.plotly_chart(
            plot_style(fig),
            use_container_width=True
        )

    st.subheader("Research findings")

    st.info(
        "The combined model achieved the highest CT "
        "test Dice, while the MRI-specific model "
        "performed best on the held-out MRI patient."
    )

    st.warning(
        "Naive multimodal training under-segmented "
        "MRI liver regions. The combined MRI model "
        "achieved 91.74% precision but only "
        "24.48% recall."
    )

    st.subheader("System architecture")

    st.code(
        "CT / MRI series\n"
        "    ↓\n"
        "Preprocessing + Physical Geometry\n"
        "    ↓\n"
        "Modality-Aware Mini U-Net\n"
        "    ↓\n"
        "Segmentation + Probability Maps\n"
        "    ↓\n"
        "Slice Ranking + Entropy + Biometry\n"
        "    ↓\n"
        "Interactive Research Workstation",
        language=None
    )


# ---------------- SCAN EXPLORER ----------------

elif page == "Scan Explorer":

    section(
        "Interactive Medical Scan Explorer",
        "Navigate real CT and MRI slices"
    )

    data, result = get_result(patient, modality)

    i = st.slider(
        "Axial slice",
        0, len(data["images"]) - 1,
        len(data["images"]) // 2
    )

    alpha = st.slider(
        "Segmentation overlay opacity",
        0.0, 1.0, 0.45, 0.05
    )

    row = result["measurements"].iloc[i]

    metrics_row([
        ("Patient", patient),
        ("Model", result["model"]),
        ("Slice position", f"{row.position_mm:.1f} mm"),
        ("Liver area", f"{row.area_cm2:.2f} cm²")
    ])

    cols = st.columns(3)

    with cols[0]:
        image_panel(
            data["images"][i], "Original Scan"
        )

    with cols[1]:
        image_panel(
            data["images"][i],
            "Ground Truth",
            overlay=data["masks"][i],
            alpha=alpha
        )

    with cols[2]:
        image_panel(
            data["images"][i],
            "AI Segmentation",
            overlay=result["masks"][i],
            alpha=alpha
        )

    cols = st.columns(3)

    with cols[0]:
        image_panel(
            result["masks"][i],
            "Predicted Binary Mask"
        )

    with cols[1]:
        image_panel(
            result["probabilities"][i],
            "Probability Field",
            cmap="viridis", vmin=0, vmax=1
        )

    with cols[2]:
        image_panel(
            result["entropy"][i],
            "Uncertainty Field",
            cmap="inferno", vmin=0, vmax=1
        )

    st.dataframe(
        row.to_frame("Measurement"),
        use_container_width=True
    )


# ---------------- LIVE INFERENCE ----------------

elif page == "Live AI Inference":

    section(
        "Live AI Inference Engine",
        "Execute actual PyTorch model inference"
    )

    model_name = st.selectbox(
        "Select trained model",
        ["Auto routing", "CT", "MR", "combined"]
    )

    source = st.radio(
        "Input source",
        ["CHAOS demonstration patient",
         "Upload preprocessed NPZ"],
        horizontal=True
    )

    if source == "CHAOS demonstration patient":

        data = patient_data(patient)
        input_modality = modality

    else:

        uploaded = st.file_uploader(
            "Upload normalized medical image series",
            type=["npz"]
        )

        input_modality = st.selectbox(
            "Imaging modality", ["CT", "MR"]
        )

        st.caption(
            "Required arrays: images (N,128,128), "
            "spacing (N,2 or N,3) in mm, "
            "positions (N,) in mm. "
            "Images must be normalized to [0,1]. "
            "Use the same preprocessing as training."
        )

        if uploaded is None:
            st.stop()

        try:

            with np.load(
                uploaded, allow_pickle=False
            ) as f:

                data = {
                    k: f[k] for k in
                    ["images", "spacing", "positions"]
                }

            if len(data["images"]) > 512:
                raise ValueError(
                    "Maximum 512 slices per upload"
                )

        except Exception as e:
            st.error(str(e))
            st.stop()

    if st.button(
        "Execute AI Inference",
        type="primary",
        use_container_width=True
    ):

        try:

            with st.spinner(
                "Running neural network inference..."
            ):

                start = time.perf_counter()

                result = get_engine().analyze(
                    data["images"],
                    data["spacing"],
                    data["positions"],
                    input_modality,
                    None if model_name == "Auto routing"
                    else model_name
                )

                result["runtime"] = (
                    time.perf_counter() - start
                )

                st.session_state["live_result"] = result

        except Exception as e:

            st.session_state.pop("live_result", None)
            st.error(str(e))

    result = st.session_state.get("live_result")

    if result is not None:

        st.success(
            "Inference completed. Results below "
            "correspond to the last executed input."
        )

        metrics_row([
            ("Model", result["model"]),
            ("Modality", result["modality"]),
            ("Slices", len(result["images"])),
            ("Runtime", f"{result['runtime']:.3f} s")
        ])

        i = st.slider(
            "Inspect inference slice",
            0, len(result["images"]) - 1,
            len(result["images"]) // 2
        )

        cols = st.columns(3)

        with cols[0]:
            image_panel(
                result["images"][i],
                "Input Image"
            )

        with cols[1]:
            image_panel(
                result["images"][i],
                "AI Prediction",
                overlay=result["masks"][i]
            )

        with cols[2]:
            image_panel(
                result["entropy"][i],
                "Predictive Entropy",
                cmap="inferno", vmin=0, vmax=1
            )

        st.metric(
            "Estimated scan volume",
            volume_text(
                result["estimated_scan_volume_ml"]
            )
        )

        volume_warning(result)

        st.dataframe(
            result["measurements"],
            use_container_width=True
        )

        st.download_button(
            "Download inference measurements",
            result["measurements"].to_csv(index=False),
            "anatscan_inference.csv",
            "text/csv"
        )


# ---------------- SLICE INTELLIGENCE ----------------

elif page == "Slice Intelligence":

    section(
        "Intelligent Anatomical Slice Selection",
        "Interactive multi-objective ranking"
    )

    data, result = get_result(patient, modality)

    df = result["measurements"].copy()

    c1, c2, c3 = st.columns(3)

    coverage = c1.slider(
        "Anatomical coverage", 0.0, 1.0, 0.5
    )

    confidence = c2.slider(
        "Model confidence", 0.0, 1.0, 0.3
    )

    sharpness = c3.slider(
        "Image sharpness", 0.0, 1.0, 0.2
    )

    top_k = st.slider(
        "Number of informative slices", 1, 8, 3
    )

    distance = st.slider(
        "Minimum separation (mm)", 0, 30, 10
    )

    total = coverage + confidence + sharpness

    if total == 0:
        st.warning("Select at least one nonzero weight.")
        st.stop()

    normalize = AnatoScanEngine.normalize

    df["interactive_score"] = (
        coverage * normalize(df["coverage"])
        + confidence * df["confidence"]
        + sharpness * normalize(df["sharpness"])
    ) / total

    selected = []

    candidates = df[df.coverage > 0].sort_values(
        "interactive_score", ascending=False
    )

    for _, row in candidates.iterrows():

        i = int(row["slice"])

        if all(
            abs(
                data["positions"][i]
                - data["positions"][j]
            ) >= distance
            for j in selected
        ):
            selected.append(i)

        if len(selected) >= top_k:
            break

    df["selected"] = df["slice"].isin(selected)

    fig = px.line(
        df.sort_values("position_mm"),
        x="position_mm",
        y="interactive_score",
        title="Interactive Anatomical Ranking"
    )

    top = df[df.selected].sort_values(
        "interactive_score", ascending=False
    )

    fig.add_scatter(
        x=top.position_mm,
        y=top.interactive_score,
        mode="markers",
        name="Selected slices",
        marker=dict(
            size=13, color="#f472b6",
            symbol="diamond"
        )
    )

    st.plotly_chart(
        plot_style(fig),
        use_container_width=True
    )

    if selected:

        cols = st.columns(min(3, len(selected)))

        for rank, i in enumerate(selected):

            with cols[rank % len(cols)]:

                image_panel(
                    data["images"][i],
                    f"Rank {rank+1} | Slice {i}",
                    overlay=result["masks"][i]
                )

                st.metric(
                    "Ranking score",
                    f"{df.iloc[i].interactive_score:.3f}"
                )

    else:
        st.warning("No foreground slices selected.")

    st.dataframe(top, use_container_width=True)

    st.download_button(
        "Download selected slices",
        top.to_csv(index=False),
        "selected_slices.csv",
        "text/csv"
    )


# ---------------- BIOMETRY LAB ----------------

elif page == "Biometry Lab":

    section(
        "Automated Anatomical Biometry",
        "Physical measurements derived from segmentation"
    )

    data, result = get_result(patient, modality)

    df = result["measurements"]

    gt_area = (
        data["masks"].sum(axis=(1, 2))
        * data["spacing"][:, 0]
        * data["spacing"][:, 1]
        / 100
    )

    metrics_row([
        ("Estimated scan volume",
         volume_text(result["estimated_scan_volume_ml"])),
        ("Maximum liver area",
         f"{result['max_area_cm2']:.2f} cm²"),
        ("Area MAE",
         f"{np.abs(df.area_cm2-gt_area).mean():.2f} cm²")
    ])

    volume_warning(result)

    chart = df[["position_mm", "area_cm2"]].copy()
    chart["ground_truth_cm2"] = gt_area

    fig = px.line(
        chart.sort_values("position_mm"),
        x="position_mm",
        y=["area_cm2", "ground_truth_cm2"],
        title="Predicted vs Ground-Truth Area Profile"
    )

    st.plotly_chart(
        plot_style(fig),
        use_container_width=True
    )

    i = st.slider(
        "Measurement slice",
        0, len(data["images"])-1,
        int(df.area_cm2.idxmax())
    )

    left, right = st.columns([1, 1])

    with left:

        image_panel(
            data["images"][i],
            f"Anatomical measurement | Slice {i}",
            overlay=result["masks"][i]
        )

    with right:

        row = df.iloc[i]

        st.metric(
            "Cross-sectional area",
            f"{row.area_cm2:.2f} cm²"
        )

        st.metric(
            "Horizontal extent",
            f"{row.width_cm:.2f} cm"
        )

        st.metric(
            "Vertical extent",
            f"{row.height_cm:.2f} cm"
        )

        st.metric(
            "Equivalent diameter",
            f"{row.equivalent_diameter_cm:.2f} cm"
        )

    st.caption(
        "Image-axis dimensions are not standardized "
        "clinical liver measurements."
    )

    st.subheader("Patient-level evaluation")

    st.dataframe(
        load_csv(
            "results/biometry/patient_biometry.csv"
        ),
        use_container_width=True
    )


# ---------------- MODEL ANALYTICS ----------------

elif page == "Model Analytics":

    section(
        "Cross-Modality Research Analytics",
        "Six independent checkpoint evaluations"
    )

    df = load_csv(
        "results/comparison/"
        "cross_modality_results.csv"
    )

    metric = st.selectbox(
        "Evaluation metric",
        ["dice", "iou", "precision", "recall",
         "specificity", "accuracy"]
    )

    matrix = df.pivot(
        index="model",
        columns="test_modality",
        values=metric
    ).reindex(
        index=["CT", "MR", "combined"],
        columns=["CT", "MR"]
    )

    fig = px.imshow(
        matrix,
        text_auto=".3f",
        zmin=0, zmax=1,
        color_continuous_scale="Viridis",
        aspect="auto",
        title=f"Cross-Modality {metric.upper()}"
    )

    st.plotly_chart(
        plot_style(fig, 450),
        use_container_width=True
    )

    st.subheader("Interactive training curves")

    selected_models = st.multiselect(
        "Compare models",
        ["CT", "MR", "combined"],
        default=["CT", "MR", "combined"]
    )

    training_metric = st.selectbox(
        "Training metric",
        ["dice", "loss", "iou",
         "precision", "recall"]
    )

    fig = go.Figure()

    colors = {
        "CT": "#22d3ee",
        "MR": "#a78bfa",
        "combined": "#34d399"
    }

    for name in selected_models:

        history = load_csv(
            f"results/training/{name}_history.csv"
        )

        for split in ["train", "val"]:

            fig.add_scatter(
                x=history.epoch,
                y=history[f"{split}_{training_metric}"],
                mode="lines+markers",
                name=f"{name} | {split}",
                line=dict(
                    color=colors[name],
                    dash="solid" if split == "val"
                    else "dot"
                )
            )

    fig.update_layout(
        xaxis_title="Epoch",
        yaxis_title=training_metric.upper()
    )

    st.plotly_chart(
        plot_style(fig),
        use_container_width=True
    )

    st.dataframe(df, use_container_width=True)

    st.caption(
        "One held-out patient per modality. "
        "Training sample counts differ across models."
    )


# ---------------- UNCERTAINTY LAB ----------------

elif page == "Uncertainty Lab":

    section(
        "Predictive Uncertainty Laboratory",
        "Inspect pixel-level binary entropy"
    )

    data, result = get_result(patient, modality)

    i = st.slider(
        "Inspect slice",
        0, len(data["images"])-1,
        len(data["images"]) // 2
    )

    threshold = st.slider(
        "High-entropy threshold",
        0.0, 1.0, 0.7, 0.05
    )

    entropy = result["entropy"][i]

    high = entropy >= threshold

    cols = st.columns(3)

    with cols[0]:
        image_panel(
            result["probabilities"][i],
            "Probability Map",
            cmap="viridis", vmin=0, vmax=1
        )

    with cols[1]:
        image_panel(
            entropy,
            "Entropy Map",
            cmap="inferno", vmin=0, vmax=1
        )

    with cols[2]:
        image_panel(
            data["images"][i],
            "High-Entropy Regions",
            overlay=high
        )

    metrics_row([
        ("Mean pixel entropy",
         f"{entropy.mean():.4f}"),
        ("High-entropy pixels",
         f"{high.mean()*100:.2f}%"),
        ("Maximum entropy",
         f"{entropy.max():.4f}")
    ])

    fig = px.histogram(
        x=entropy.flatten(),
        nbins=50,
        title="Pixel Entropy Distribution"
    )

    st.plotly_chart(
        plot_style(fig),
        use_container_width=True
    )

    st.warning(
        "Predictive entropy is an uncertainty proxy, "
        "not calibrated confidence or a clinical "
        "failure-detection guarantee."
    )


# ---------------- REPORTS ----------------

elif page == "Research Reports":

    section(
        "Research Reports & Data Export",
        "Download reproducible experimental results"
    )

    files = {
        "Cross-modality evaluation":
            "results/comparison/cross_modality_results.csv",
        "Training comparison":
            "results/comparison/training_comparison.csv",
        "Selected anatomical slices":
            "results/slice_selection/selected_slices.csv",
        "Patient biometry":
            "results/biometry/patient_biometry.csv",
        "Slice-level biometry":
            "results/biometry/slice_biometry.csv",
        "Inference summary":
            "results/inference/inference_summary.json"
    }

    for label, filename in files.items():

        path = Path(filename)

        if path.exists():

            left, right = st.columns([3, 1])

            left.write(label)

            right.download_button(
                "Download",
                path.read_bytes(),
                path.name,
                "application/json"
                if path.suffix == ".json"
                else "text/csv",
                key=filename
            )

    st.subheader("Research limitations")

    st.markdown("""
    - Pilot study with ten patients.
    - Only two held-out test patients.
    - Modality routing chosen after test evaluation.
    - No external clinical validation.
    - Entropy estimates are not calibrated.
    - Scan volume depends on acquisition geometry
      and complete anatomical coverage.
    - Not intended for diagnosis or clinical decisions.
    """)

    st.markdown(
        "[GitHub Repository]"
        "(https://github.com/Areeba79/AnatScan-AI)"
    )


st.divider()

st.caption(
    "AnatScan-AI | Developed by Ariba Naeem | "
    "Multimodal Medical Imaging Research | "
    "Research Use Only"
)
