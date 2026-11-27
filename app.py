from pipeline.interpretability import (
    get_top_connections,
    create_connectome_figure,
)

import streamlit as st


st.markdown("""
<style>
/* Main headings and section headings */
h1, h2, h3,
[data-testid="stHeading"] {
    color: #172033 !important;
    font-weight: 700 !important;
}

/* Slider label, including 'Number of important connections' */
[data-testid="stSlider"] label,
[data-testid="stSlider"] p {
    color: #243247 !important;
    font-weight: 600 !important;
}

/* Other form labels */
[data-testid="stWidgetLabel"] p {
    color: #243247 !important;
    font-weight: 600 !important;
}

/* Supporting text */
.stMarkdown, .stCaption {
    color: #374151;
}

/* Dataframe/table text */
[data-testid="stDataFrame"] {
    color: #172033;
}
</style>
""", unsafe_allow_html=True)

import nibabel as nib
import tempfile
from pathlib import Path
import matplotlib.pyplot as plt

from pipeline.roi_extraction import extract_roi_timeseries
from pipeline.connectivity import extract_fc_features
from pipeline.inference import predict_asd

# ---------- Page Configuration ----------
st.set_page_config(
    page_title="NeuroScan AI | ASD Research",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------- Custom CSS ----------






st.markdown("""
<style>
.stApp {
    background-color: #f5f7fb;
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}
.hero {
    background: linear-gradient(120deg, #102a43, #176b87);
    padding: 30px;
    border-radius: 16px;
    color: white;
    margin-bottom: 25px;
}
.hero h1 {
    color: white;
    margin-bottom: 8px;
}
.hero p {
    color: #e0f2fe;
    font-size: 17px;
}
.metric-card {
    background: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #e2e8f0;
    text-align: center;
    min-height: 125px;
}
.metric-label {
    color: #64748b;
    font-size: 14px;
}
.metric-value {
    color: #102a43;
    font-size: 26px;
    font-weight: 700;
    margin-top: 8px;
}
.section-title {
    color: #102a43;
    font-size: 22px;
    font-weight: 650;
    margin-top: 15px;
}

/* Improve prediction and probability visibility */
.stAlert p {
    color: #102a43 !important;
    font-weight: 700 !important;
    font-size: 18px !important;
}

.stProgress > div > div > div > div {
    background-color: #087f8c !important;
}

.stMarkdown p strong {
    color: #102a43 !important;
}

/* Make section headings clearly visible */
h2, h3 {
    color: #102a43 !important;
}

</style>
""", unsafe_allow_html=True)

# ---------- Sidebar ----------
with st.sidebar:
    st.title("🧠 NeuroScan AI")
    st.caption("fMRI Research Platform")
    st.divider()

    st.markdown("### Navigation")
    st.markdown("📊 **ASD Prediction**")
    st.markdown("🧬 Functional Connectivity")
    st.markdown("📄 Reports *(coming soon)*")

    st.divider()
    st.caption("Model: Logistic Regression")
    st.caption("Features: 6,670 FC connections")
    st.caption("Atlas: AAL · 116 ROIs")

# ---------- Header ----------
st.markdown("""
<div class="hero">
    <h1>NeuroScan AI</h1>
    <p>Brain connectivity analysis for autism research</p>
    <p>Upload a 4D fMRI scan to run your trained machine-learning pipeline.</p>
</div>
""", unsafe_allow_html=True)

# ---------- Upload Section ----------
st.markdown('<div class="section-title">Upload fMRI Scan</div>',
            unsafe_allow_html=True)

st.write("Supported formats: NIfTI (`.nii`, `.nii.gz`)")

uploaded_file = st.file_uploader(
    "Choose an fMRI file",
    type=["nii", "gz"],
    help="Upload a 4D fMRI NIfTI file."
)

if uploaded_file is not None:
    st.success(f"File uploaded: {uploaded_file.name}")

    if st.button("🔍 Analyze Scan", type="primary", use_container_width=True):
        try:
            with st.spinner("Extracting brain regions and analyzing connectivity..."):
                suffix = ".nii.gz" if uploaded_file.name.endswith(".nii.gz") else ".nii"

                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
                    temp.write(uploaded_file.getvalue())
                    temp_path = Path(temp.name)

                try:
                    fmri_img = nib.load(str(temp_path))
                    roi_timeseries = extract_roi_timeseries(fmri_img)
                    fc_matrix, fc_features = extract_fc_features(roi_timeseries)
                    prediction, probabilities = predict_asd(fc_features)
                finally:
                    temp_path.unlink(missing_ok=True)
            

            st.divider()
            st.subheader("Interactive 3D Brain Connectome")

            top_k = st.slider(
                "Number of important connections",
                min_value=5,
                max_value=20,
                value=10,
            )

            connections = get_top_connections(
                fc_matrix=fc_matrix,
                fc_features=fc_features,
                top_k=top_k,
            )

            fig = create_connectome_figure(connections)

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

            st.caption(
                "Red: connections contributing toward ASD. "
                "Blue: connections contributing toward Control. "
                "Line thickness represents the magnitude of the model contribution."
            )

            st.subheader("Most Influential Connections")

            display_connections = connections[
                ["source", "target", "fc_fisher_z", "contribution", "direction"]
            ].rename(columns={
                "source": "Brain region 1",
                "target": "Brain region 2",
                "fc_fisher_z": "Connectivity (Fisher Z)",
                "contribution": "Model contribution",
                "direction": "Prediction direction",
            })

            st.dataframe(
                display_connections,
                use_container_width=True,
                hide_index=True,
            )

            # ---------- Results ----------
            st.divider()
            st.markdown('<div class="section-title">Analysis Results</div>',
                        unsafe_allow_html=True)

            col1, col2, col3 = st.columns(3)

            with col1:
                st.markdown("""
                <div class="metric-card">
                    <div class="metric-label">Brain Regions</div>
                    <div class="metric-value">116 ROIs</div>
                </div>
                """, unsafe_allow_html=True)

            with col2:
                st.markdown("""
                <div class="metric-card">
                    <div class="metric-label">FC Features</div>
                    <div class="metric-value">6,670</div>
                </div>
                """, unsafe_allow_html=True)

            with col3:
                st.markdown("""
                <div class="metric-card">
                    <div class="metric-label">Model</div>
                    <div class="metric-value">Logistic Regression</div>
                </div>
                """, unsafe_allow_html=True)

            st.subheader("Model Prediction")
            
            # ---------- Functional Connectivity Heatmap ----------
            st.subheader("🧬 Brain Functional Connectivity")
            st.write(
                "This heatmap shows the Fisher Z-transformed functional "
                "connectivity between the 116 brain regions."
            )

            fig, ax = plt.subplots(figsize=(10, 7))

            max_abs = max(abs(fc_matrix).max(), 1e-6)

            heatmap = ax.imshow(
                fc_matrix,
                cmap="RdBu_r",
                vmin=-max_abs,
                vmax=max_abs,
                interpolation="nearest",
                aspect="auto"
            )

            ax.set_xlabel("Brain Region (ROI)")
            ax.set_ylabel("Brain Region (ROI)")
            ax.set_title("116 × 116 Functional Connectivity Matrix")

            # Keep axis labels readable
            ticks = [0, 19, 39, 59, 79, 99, 115]
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            ax.set_xticklabels([t + 1 for t in ticks])
            ax.set_yticklabels([t + 1 for t in ticks])

            colorbar = fig.colorbar(heatmap, ax=ax)
            colorbar.set_label("Fisher Z Connectivity")

            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)


            if prediction == 1:
                st.warning("Prediction: ASD")
            else:
                st.success("Prediction: Control")

            if prediction == 1:
                st.markdown("""<div style="background:#fff1f0; border:2px solid #dc2626;
                padding:20px; border-radius:12px; color:#991b1b;
                font-size:24px; font-weight:bold;">Prediction: ASD
    </div>
    """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div style="background:#ecfdf5; border:2px solid #059669;
                padding:20px; border-radius:12px; color:#065f46;
                font-size:24px; font-weight:bold;">
                Prediction: Control
                </div>
    """, unsafe_allow_html=True)

            if probabilities is not None:
                classes = predict_asd.__globals__["model"].classes_

                st.subheader("Model Output Probabilities")
                probability_data = {
                    str(label): float(prob)
                    for label, prob in zip(classes, probabilities)
                }

                for label, probability in probability_data.items():
                    display_label = "ASD" if int(label) == 1 else "Control"
                    st.write(f"**{display_label}: {probability:.1%}**")
                    st.progress(float(probability))

            st.info(
                "Research prototype only. Model predictions are not clinical "
                "diagnoses. Reliability depends on matching the training "
                "preprocessing and atlas."
            )

        except Exception as e:
            st.error(f"Analysis failed: {e}")

