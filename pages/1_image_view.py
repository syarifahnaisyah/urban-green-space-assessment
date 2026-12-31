import os
import base64
from io import BytesIO

import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np

from PIL import Image
from huggingface_hub import HfApi, hf_hub_download

from unet_model import load_model, predict
import coverage as cv


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Land Cover Assessment",
    page_icon="🛰️",
    layout="wide"
)


# =====================================================
# GLOBAL STYLING
# =====================================================

st.html("""
<style>

/* MAIN BACKGROUND */

.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background: #DCE8D9 !important;
}

.main .block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}


/* TOP TOOLBAR */

header[data-testid="stHeader"] {
    background: #DCE8D9 !important;
    border-bottom: 1px solid #DCE8D9 !important;
}

[data-testid="stToolbar"],
[data-testid="stDecoration"] {
    background: #DCE8D9 !important;
}


/* SIDEBAR */

[data-testid="stSidebar"] {
    background: #C8D9C7 !important;
    border-right: 1px solid #B6CCB5;
}


/* PAGE HERO */

.assessment-hero {
    background: linear-gradient(
        120deg,
        #163D2B 0%,
        #236B45 65%,
        #3D8758 100%
    );

    padding: 35px 38px;
    border-radius: 20px;
    color: white;
    margin-bottom: 28px;

    box-shadow: 0 8px 22px rgba(24,66,42,0.16);
}

.hero-tag {
    display: inline-block;
    background: rgba(255,255,255,0.15);
    border: 1px solid rgba(255,255,255,0.25);
    padding: 7px 13px;
    border-radius: 20px;
    font-size: 11px;
    letter-spacing: 1.2px;
    font-weight: 700;
    margin-bottom: 13px;
}

.assessment-hero h1 {
    color: white !important;
    font-size: 32px;
    line-height: 1.3;
    margin: 0 0 12px 0;
}

.assessment-hero p {
    color: #E1EEE3 !important;
    font-size: 14px;
    line-height: 1.8;
    margin: 0;
}


/* SECTION CARDS */

.section-card {
    background: white;
    border: 1px solid #DCE6D9;
    border-left: 5px solid #43865A;
    border-radius: 15px;
    padding: 23px 26px;
    margin-bottom: 20px;

    box-shadow: 0 4px 14px rgba(40,75,47,0.055);
    scroll-margin-top: 90px;
}

.section-number {
    color: #54845B;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1.5px;
    margin-bottom: 8px;
}

.section-card h3 {
    color: #1E4930 !important;
    font-size: 22px;
    margin: 0 0 10px 0;
}

.section-card p {
    color: #58695B;
    font-size: 13px;
    line-height: 1.7;
    margin: 0;
}


/* IMAGE SELECTION CARD */

.selection-card {
    background: white;
    border: 1px solid #DCE6D9;
    border-radius: 16px;
    padding: 25px;

    box-shadow: 0 4px 14px rgba(40,75,47,0.055);
}

.selection-heading {
    color: #245536;
    font-size: 19px;
    font-weight: 750;
    margin-bottom: 8px;
}

.selection-description {
    color: #718174;
    font-size: 13px;
    line-height: 1.6;
    margin-bottom: 15px;
}

.dataset-count {
    background: #EDF5EC;
    border: 1px solid #D0E1CE;
    border-radius: 9px;
    padding: 11px 14px;
    color: #315C3B;
    font-size: 13px;
    margin-top: 12px;
}


/* BUTTONS */

.stButton > button,
.stDownloadButton > button {
    background: #286B43 !important;
    color: white !important;
    border: none !important;
    border-radius: 9px !important;
    font-weight: 650 !important;
    padding: 10px 18px !important;
    transition: 0.2s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #174D30 !important;
    color: white !important;
    border: none !important;
}


/* IMAGE DISPLAY CARDS */

.image-panel {
    background: white;
    border: 1px solid #DCE6D9;
    border-top: 5px solid #43865A;
    border-radius: 14px;
    padding: 20px;
    margin-bottom: 10px;

    box-shadow: 0 4px 14px rgba(40,75,47,0.055);
}

.image-panel h3 {
    color: #245536 !important;
    font-size: 18px;
    margin: 0 0 8px 0;
}

.image-panel p {
    color: #78877A;
    font-size: 12px;
    margin: 0;
}


/* IMAGE INFORMATION */

.info-card {
    background: white;
    border: 1px solid #DCE6D9;
    border-radius: 13px;
    padding: 18px;
    min-height: 105px;

    box-shadow: 0 3px 10px rgba(40,75,47,0.04);
}

.info-label {
    color: #748477;
    font-size: 12px;
    margin-bottom: 9px;
}

.info-value {
    color: #245536;
    font-size: 19px;
    font-weight: 750;
    overflow-wrap: anywhere;
}


/* COVERAGE METRIC CARDS */

.coverage-card {
    box-sizing: border-box;
    background: white;
    border: 1px solid #DCE6D9;
    border-top: 5px solid #43865A;
    border-radius: 14px;
    padding: 18px;
    height: 190px;
    min-height: 190px;

    display: flex;
    flex-direction: column;

    box-shadow: 0 4px 14px rgba(40,75,47,0.055);
}

.coverage-icon {
    flex: 0 0 auto;
    font-size: 25px;
    line-height: 1.2;
    margin-bottom: 9px;
}

.coverage-title {
    box-sizing: border-box;
    color: #315A3C;
    font-size: 14px;
    font-weight: 750;
    line-height: 1.35;
    min-height: 38px;
    margin-bottom: 5px;
}

.coverage-value {
    color: #1E4930;
    font-size: 29px;
    font-weight: 800;
    line-height: 1.2;
    margin-top: auto;
}

.coverage-description {
    color: #7A887B;
    font-size: 11px;
    line-height: 1.35;
    min-height: 15px;
    margin-top: 7px;
}

/* Keep all four cards visually consistent on narrower screens. */
@media (max-width: 900px) {
    .coverage-card {
        padding: 15px;
        height: 185px;
        min-height: 185px;
    }

    .coverage-title {
        font-size: 13px;
        min-height: 36px;
    }

    .coverage-value {
        font-size: 25px;
    }
}

@media (max-width: 600px) {
    .coverage-card {
        padding: 14px;
        height: 180px;
        min-height: 180px;
    }

    .coverage-icon {
        font-size: 22px;
    }

    .coverage-title {
        font-size: 13px;
        min-height: 35px;
    }

    .coverage-value {
        font-size: 24px;
    }
}


/* CHART CONTAINER */

.chart-card {
    background: white;
    border: 1px solid #DCE6D9;
    border-radius: 14px;
    padding: 15px;
    box-shadow: 0 4px 14px rgba(40,75,47,0.045);
}


/* ASSESSMENT TABLE */

.table-card {
    background: white;
    border: 1px solid #DCE6D9;
    border-radius: 14px;
    padding: 20px;
    box-shadow: 0 4px 14px rgba(40,75,47,0.045);
}


/* FOOTER */

.footer-box {
    text-align: center;
    padding: 22px;
    margin-top: 35px;
    border-top: 1px solid #B6CCB5;
    color: #526B56;
    font-size: 12px;
}


/* RESPONSIVE */

@media (max-width: 768px) {

    .assessment-hero {
        padding: 27px 22px;
    }

    .assessment-hero h1 {
        font-size: 26px;
    }

    .section-card {
        padding: 20px;
    }

}


/* ON THIS PAGE NAVIGATION */

.on-page-nav {
    display: flex;
    flex-direction: column;
    gap: 7px;
}

.on-page-nav a {
    display: block;
    color: #315A3C !important;
    text-decoration: none !important;
    font-size: 13px;
    font-weight: 650;
    padding: 9px 11px;
    border-radius: 8px;
    transition: background 0.18s ease, color 0.18s ease;
}

.on-page-nav a:hover {
    background: rgba(255,255,255,0.58);
    color: #174D30 !important;
}


/* ANALYTICAL SUMMARY */

.analysis-summary {
    background: #FFFFFF;
    border: 1px solid #DCE6D9;
    border-left: 5px solid #43865A;
    border-radius: 15px;
    padding: 22px 24px;
    margin: 18px 0 22px 0;
    box-shadow: 0 4px 14px rgba(40,75,47,0.055);
}

.analysis-summary h3 {
    color: #1E4930 !important;
    font-size: 19px;
    margin: 0 0 8px 0;
}

.analysis-summary-intro {
    color: #718174;
    font-size: 12px;
    line-height: 1.6;
    margin-bottom: 17px;
}

.analysis-summary-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 12px;
}

.analysis-summary-item {
    background: #EDF5EC;
    border: 1px solid #D0E1CE;
    border-radius: 11px;
    padding: 15px;
    min-width: 0;
}

.analysis-summary-label {
    color: #638068;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 0.8px;
    margin-bottom: 7px;
}

.analysis-summary-value {
    color: #245536;
    font-size: 20px;
    font-weight: 800;
    line-height: 1.3;
    overflow-wrap: anywhere;
}

.analysis-summary-detail {
    color: #627466;
    font-size: 11px;
    line-height: 1.5;
    margin-top: 6px;
}

.analysis-summary-conclusion {
    color: #425A47;
    background: #F5F8F3;
    border-radius: 9px;
    padding: 13px 15px;
    margin-top: 13px;
    font-size: 12px;
    line-height: 1.7;
}

@media (max-width: 700px) {
    .analysis-summary-grid {
        grid-template-columns: 1fr;
    }
}


.image-panel img {
    display: block;
    width: 100%;
    height: auto;
    margin-top: 15px;
    border-radius: 9px;
}

</style>
""")


# =====================================================
# HUGGING FACE DATASET
# =====================================================

REPO_ID = "yubamm/group7-loveda-test-images"
REPO_TYPE = "dataset"


@st.cache_data(show_spinner="Loading LoveDA dataset...")
def get_image_files():

    api = HfApi()

    files = api.list_repo_files(
        repo_id=REPO_ID,
        repo_type=REPO_TYPE
    )

    image_files = sorted(
        file for file in files
        if file.startswith("images/")
        and file.lower().endswith(
            (".png", ".jpg", ".jpeg")
        )
    )

    return image_files


# =====================================================
# LOAD MODEL
# =====================================================

@st.cache_resource
def get_model():

    return load_model(
        "best_model.pth",
        device="cpu"
    )


# =====================================================
# IMAGE ANALYSIS
# =====================================================

@st.cache_data(show_spinner=False)
def analyse_sample(repo_filename):

    image_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=repo_filename,
        repo_type=REPO_TYPE
    )

    image = Image.open(image_path).convert("RGB")

    prediction = predict(
        get_model(),
        np.array(image)
    )

    return image, prediction


def calculate_results(prediction):

    counts, percentages, _, valid_pixels = cv.class_stats(
        prediction
    )

    grouped = cv.grouped(percentages)

    return counts, percentages, grouped, valid_pixels


# =====================================================
# HERO SECTION
# =====================================================

st.html("""
<div class="assessment-hero">

    <div class="hero-tag">
        AI-POWERED LAND COVER ANALYSIS
    </div>

    <h1>
        🛰️ Land Cover Assessment
    </h1>

    <p>
        Analyse satellite imagery using the trained U-Net model
        to identify five land-cover categories and quantify
        green-space and impervious-surface coverage.
    </p>

</div>
""")


# =====================================================
# ON THIS PAGE — SIDEBAR NAVIGATION
# =====================================================

with st.sidebar:
    st.html("""
    <div style="padding: 8px 4px 18px 4px;">
        <div style="
            color: #1E4930;
            font-size: 18px;
            font-weight: 800;
            letter-spacing: 0.5px;
            margin-bottom: 24px;
        ">
            🌳 ECO ANALYTICS
        </div>

        <div style="
            color: #638068;
            font-size: 10px;
            font-weight: 800;
            letter-spacing: 1.5px;
            margin-bottom: 13px;
        ">
            ON THIS PAGE
        </div>

        <nav class="on-page-nav">
            <a href="#image-selection">01&nbsp; Image Selection</a>
            <a href="#segmentation-results">02&nbsp; Segmentation Results</a>
            <a href="#image-information">03&nbsp; Image Information</a>
            <a href="#coverage-assessment">04&nbsp; Coverage Assessment</a>
            <a href="#land-cover-distribution">05&nbsp; Land Cover Distribution</a>
            <a href="#assessment-details">06&nbsp; Assessment Details</a>
            <a href="#csv-export">07&nbsp; CSV Export</a>
        </nav>
    </div>
    """)


# =====================================================
# SELECT SATELLITE IMAGE
# =====================================================

st.html("""
<div class="section-card" id="image-selection">

    <div class="section-number">
        STEP 01 — IMAGE SELECTION
    </div>

    <h3>Select Satellite Image</h3>

    <p>
        Choose an image from the LoveDA test dataset
        to begin the land-cover assessment process.
    </p>

</div>
""")

try:

    image_files = get_image_files()

except Exception as e:

    st.error(
        f"Unable to retrieve LoveDA dataset: {e}"
    )

    st.stop()


if not image_files:

    st.warning("No satellite images were found.")
    st.stop()


image_options = {
    os.path.basename(path): path
    for path in image_files
}


selected_name = st.selectbox(
    "Choose a satellite image from the LoveDA test dataset",
    list(image_options.keys())
)

selected_path = image_options[selected_name]


st.html(f"""
<div class="dataset-count">
    🗂️ &nbsp; <strong>{len(image_files):,}</strong>
    satellite images available in the LoveDA test dataset.
</div>
""")


st.write("")

if st.button(
    "🔍 Analyse Selected Image",
    type="primary",
    use_container_width=False
):

    try:

        with st.spinner("Running U-Net segmentation..."):

            image, prediction = analyse_sample(
                selected_path
            )

        st.session_state["image_result"] = (
            image,
            prediction,
            selected_name,
            selected_path
        )

        st.success(
            "Image analysis completed successfully."
        )

    except Exception as e:

        st.error(f"Analysis failed: {e}")


# =====================================================
# DISPLAY RESULTS
# =====================================================

if (
    "image_result" in st.session_state
    and st.session_state["image_result"][3] == selected_path
):

    image, prediction, image_name, _ = (
        st.session_state["image_result"]
    )


    # =================================================
    # 02 SEGMENTATION RESULTS
    # =================================================

    st.write("")

    st.html("""
    <div class="section-card" id="segmentation-results">

        <div class="section-number">
            STEP 02 — IMAGE SEGMENTATION
        </div>

        <h3>Segmentation Results</h3>

        <p>
            Comparison between the original satellite image
            and the land-cover map generated by the U-Net model.
        </p>

    </div>
    """)

    st.caption(
        f"Analysed image: {image_name}"
    )

    # Convert both images to embedded PNG data so each image can
    # be displayed inside its own styled image card.
    original_buffer = BytesIO()
    image.save(original_buffer, format="PNG")
    original_base64 = base64.b64encode(
        original_buffer.getvalue()
    ).decode("utf-8")

    segmentation_image = Image.fromarray(
        cv.colorize(prediction).astype(np.uint8)
    )
    segmentation_buffer = BytesIO()
    segmentation_image.save(segmentation_buffer, format="PNG")
    segmentation_base64 = base64.b64encode(
        segmentation_buffer.getvalue()
    ).decode("utf-8")

    left, right = st.columns(2)

    with left:

        st.html(f"""
        <div class="image-panel">
            <h3>🛰️ Original Satellite Image</h3>
            <p>Input image from the LoveDA test dataset</p>
            <img
                src="data:image/png;base64,{original_base64}"
                alt="Original satellite image"
            >
        </div>
        """)

    with right:

        st.html(f"""
        <div class="image-panel">
            <h3>🗺️ U-Net Segmentation Map</h3>
            <p>Predicted land-cover classification</p>
            <img
                src="data:image/png;base64,{segmentation_base64}"
                alt="U-Net predicted land-cover segmentation map"
            >
        </div>
        """)


    # =================================================
    # COVERAGE CALCULATION
    # =================================================

    counts, percentages, grouped, valid_pixels = (
        calculate_results(prediction)
    )


    # =================================================
    # 03 IMAGE INFORMATION
    # =================================================

    st.write("")

    st.html("""
    <div class="section-card" id="image-information">

        <div class="section-number">
            IMAGE DETAILS
        </div>

        <h3>Image Information</h3>

        <p>
            Basic information about the selected satellite image
            and the pixels included in the assessment.
        </p>

    </div>
    """)

    info1, info2, info3 = st.columns(3)

    with info1:

        st.html(f"""
        <div class="info-card">

            <div class="info-label">
                IMAGE NAME
            </div>

            <div class="info-value" style="font-size:15px;">
                {image_name}
            </div>

        </div>
        """)

    with info2:

        st.html(f"""
        <div class="info-card">

            <div class="info-label">
                IMAGE RESOLUTION
            </div>

            <div class="info-value">
                {image.width} × {image.height} px
            </div>

        </div>
        """)

    with info3:

        st.html(f"""
        <div class="info-card">

            <div class="info-label">
                TOTAL VALID PIXELS
            </div>

            <div class="info-value">
                {valid_pixels:,}
            </div>

        </div>
        """)


    # =================================================
    # 04 LAND COVER ASSESSMENT
    # =================================================

    st.write("")

    st.html("""
    <div class="section-card" id="coverage-assessment">

        <div class="section-number">
            STEP 03 — COVERAGE ASSESSMENT
        </div>

        <h3>Land Cover Assessment</h3>

        <p>
            The predicted land-cover classes are used to
            calculate the percentage of green space,
            impervious surface, water and bare soil.
        </p>

    </div>
    """)


    # =================================================
    # COVERAGE METRIC CARDS
    # =================================================

    metric_data = [

        (
            "🌿",
            "Green Space",
            grouped["Green space %"],
            "Vegetation coverage",
            "#398A45"
        ),

        (
            "🏙️",
            "Impervious Surface",
            grouped["Impervious %"],
            "Building + Road",
            "#697EAB"
        ),

        (
            "💧",
            "Water",
            grouped["Water %"],
            "Water coverage",
            "#2999C7"
        ),

        (
            "🟤",
            "Bare Soil",
            grouped["Bare soil %"],
            "Bare soil coverage",
            "#C49A62"
        )

    ]


    cols = st.columns(4)

    for col, (
        icon,
        label,
        value,
        description,
        border_color
    ) in zip(cols, metric_data):

        with col:

            st.html(f"""
            <div class="coverage-card"
                 style="border-top-color: {border_color};">

                <div class="coverage-icon">
                    {icon}
                </div>

                <div class="coverage-title">
                    {label}
                </div>

                <div class="coverage-value">
                    {value:.2f}%
                </div>

                <div class="coverage-description">
                    {description}
                </div>

            </div>
            """)


    st.caption(
        "Coverage percentages are calculated using the total "
        "valid classified pixels as the denominator."
    )


    # =================================================
    # ANALYTICAL SUMMARY
    # =================================================

    class_percentages = [
        (str(class_name).replace("_", " ").title(), float(value))
        for class_name, value in zip(cv.CLASSES, percentages)
    ]

    ranked_classes = sorted(
        class_percentages,
        key=lambda item: item[1],
        reverse=True
    )

    dominant_class, dominant_percentage = ranked_classes[0]

    if len(ranked_classes) > 1:
        second_class, second_percentage = ranked_classes[1]
        distribution_insight = (
            f"{dominant_class} is the most prevalent class, accounting "
            f"for {dominant_percentage:.2f}% of classified pixels, "
            f"followed by {second_class} at {second_percentage:.2f}%."
        )
    else:
        distribution_insight = (
            f"{dominant_class} is the only land-cover class detected "
            f"in this image, accounting for {dominant_percentage:.2f}% "
            f"of classified pixels."
        )

    green_space = float(grouped["Green space %"])
    impervious_surface = float(grouped["Impervious %"])
    coverage_difference = abs(green_space - impervious_surface)

    if green_space > impervious_surface:
        comparison_text = (
            f"Green space coverage is higher than impervious surface "
            f"coverage by {coverage_difference:.2f} percentage points."
        )
    elif impervious_surface > green_space:
        comparison_text = (
            f"Impervious surface coverage is higher than green space "
            f"coverage by {coverage_difference:.2f} percentage points."
        )
    else:
        comparison_text = (
            "Green space and impervious surface have equal coverage "
            "in this image."
        )

    st.html(f"""
    <div class="analysis-summary">
        <h3>📌 Analytical Summary</h3>
        <div class="analysis-summary-intro">
            Key observations generated from the U-Net prediction
            for the selected satellite image.
        </div>

        <div class="analysis-summary-grid">
            <div class="analysis-summary-item">
                <div class="analysis-summary-label">
                    DOMINANT LAND-COVER CLASS
                </div>
                <div class="analysis-summary-value">
                    {dominant_class}
                </div>
                <div class="analysis-summary-detail">
                    {dominant_percentage:.2f}% of valid classified pixels
                </div>
            </div>

            <div class="analysis-summary-item">
                <div class="analysis-summary-label">
                    GREEN SPACE COVERAGE
                </div>
                <div class="analysis-summary-value">
                    {green_space:.2f}%
                </div>
                <div class="analysis-summary-detail">
                    Percentage of pixels classified as vegetation
                </div>
            </div>

            <div class="analysis-summary-item">
                <div class="analysis-summary-label">
                    IMPERVIOUS SURFACE COVERAGE
                </div>
                <div class="analysis-summary-value">
                    {impervious_surface:.2f}%
                </div>
                <div class="analysis-summary-detail">
                    Combined building and road coverage
                </div>
            </div>
        </div>

        <div class="analysis-summary-conclusion">
            <strong>Coverage comparison:</strong> {comparison_text}
            <br>
            <strong>Land cover distribution insight:</strong>
            {distribution_insight}
            <br>
            <strong>Assessment basis:</strong> {valid_pixels:,} valid
            classified pixels. Ignored pixels are excluded.
        </div>
    </div>
    """)


    # =================================================
    # 05 LAND COVER DISTRIBUTION
    # =================================================

    st.write("")

    st.html("""
    <div class="section-card" id="land-cover-distribution">

        <div class="section-number">
            STEP 04 — DATA VISUALISATION
        </div>

        <h3>Land Cover Distribution</h3>

        <p>
            Visual representation of the predicted pixel
            distribution and percentage coverage for each
            land-cover category.
        </p>

    </div>
    """)


    chart_data = pd.DataFrame({

        "Land Cover": cv.CLASSES,
        "Pixels": counts,
        "Coverage (%)": percentages

    })


    left, right = st.columns(2)


    # =================================================
    # PIE CHART
    # =================================================

    with left:

        fig = px.pie(
            chart_data,
            names="Land Cover",
            values="Pixels",
            color="Land Cover",
            color_discrete_map=cv.COLORS,
            hole=0.45,
            title="Land Cover Percentage Distribution"
        )

        fig.update_traces(
            textposition="inside",
            texttemplate="%{percent:.1%}",
            hovertemplate=(
                "<b>%{label}</b><br>"
                "Pixels: %{value:,}<br>"
                "Coverage: %{percent:.2%}"
                "<extra></extra>"
            )
        )

        fig.update_layout(
            height=400,
            margin=dict(
                l=20,
                r=20,
                t=65,
                b=20
            ),
            legend_title_text="Land Cover",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(
                color="#31543A"
            )
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


    # =================================================
    # BAR CHART
    # =================================================

    with right:

        fig = px.bar(
            chart_data,
            x="Land Cover",
            y="Coverage (%)",
            color="Land Cover",
            color_discrete_map=cv.COLORS,
            text="Coverage (%)",
            title="Coverage by Land Cover Class"
        )

        fig.update_traces(
            texttemplate="%{y:.2f}%",
            textposition="outside",
            cliponaxis=False,
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Coverage: %{y:.2f}%"
                "<extra></extra>"
            )
        )

        fig.update_layout(
            height=400,
            margin=dict(
                l=20,
                r=30,
                t=65,
                b=20
            ),
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(
                color="#31543A"
            ),
            yaxis=dict(
                title="Coverage (%)",
                range=[
                    0,
                    max(
                        100,
                        float(max(percentages)) * 1.15
                    )
                ],
                gridcolor="#E4ECE1"
            )
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


    # =================================================
    # 06 ASSESSMENT DETAILS
    # =================================================

    st.write("")

    st.html("""
    <div class="section-card" id="assessment-details">

        <div class="section-number">
            STEP 05 — ASSESSMENT SUMMARY
        </div>

        <h3>Assessment Details</h3>

        <p>
            Detailed pixel counts and coverage percentages
            for all five predicted land-cover classes.
        </p>

    </div>
    """)


    table_data = chart_data.copy()

    table_data = table_data.sort_values(
        by="Coverage (%)",
        ascending=False
    ).reset_index(drop=True)

    table_data["Coverage (%)"] = (
        table_data["Coverage (%)"].round(2)
    )


    st.dataframe(
        table_data,
        use_container_width=True,
        hide_index=True,
        column_config={

            "Land Cover": st.column_config.TextColumn(
                "Land Cover Class"
            ),

            "Pixels": st.column_config.NumberColumn(
                "Number of Pixels",
                format="%d"
            ),

            "Coverage (%)": st.column_config.NumberColumn(
                "Coverage (%)",
                format="%.2f%%"
            )

        }
    )


    st.caption(
        f"Total valid pixels analysed: {valid_pixels:,}"
    )


    # =================================================
    # CSV EXPORT
    # =================================================

    export_data = table_data.copy()

    export_data.insert(
        0,
        "Image",
        image_name
    )

    csv_data = export_data.to_csv(
        index=False
    ).encode("utf-8")


    st.html('<div id="csv-export" style="scroll-margin-top: 90px;"></div>')

    st.download_button(
        label="📥 Download Assessment Results (CSV)",
        data=csv_data,
        file_name=(
            f"{os.path.splitext(image_name)[0]}"
            f"_land_cover_assessment.csv"
        ),
        mime="text/csv"
    )

    # Prepare the predicted segmentation map as a downloadable PNG.
    segmentation_export_buffer = BytesIO()
    segmentation_image.save(
        segmentation_export_buffer,
        format="PNG"
    )
    segmentation_png = segmentation_export_buffer.getvalue()

    st.download_button(
        label="🗺️ Download Segmentation Map (PNG)",
        data=segmentation_png,
        file_name=(
            f"{os.path.splitext(image_name)[0]}"
            f"_segmentation_map.png"
        ),
        mime="image/png"
    )


else:

    st.html("""
    <div class="section-card">

        <div class="section-number">
            READY FOR ANALYSIS
        </div>

        <h3>Start Your Land Cover Assessment</h3>

        <p>
            Select a satellite image from the LoveDA dataset
            and click the Analyse Selected Image button.
            The U-Net model will generate a segmentation map
            and calculate the land-cover coverage.
        </p>

    </div>
    """)


# =====================================================
# FOOTER
# =====================================================

st.html("""
<div class="footer-box">

    🌳 <strong>GROUP 7</strong>

    <br><br>

    AI-Based Urban Green Space and Land Cover Assessment

</div>
""")
