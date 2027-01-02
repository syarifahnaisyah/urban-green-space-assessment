
import os
import base64
import hashlib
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

header[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stDecoration"] {
    background: #DCE8D9 !important;
}

[data-testid="stSidebar"] {
    background: #C8D9C7 !important;
    border-right: 1px solid #B6CCB5;
}

.assessment-hero {
    background: linear-gradient(
        120deg, #163D2B 0%, #236B45 65%, #3D8758 100%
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
}

.assessment-hero p {
    color: #E1EEE3 !important;
    font-size: 14px;
    line-height: 1.8;
}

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
}

.section-card p {
    color: #58695B;
    font-size: 13px;
    line-height: 1.7;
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

.stButton > button,
.stDownloadButton > button {
    background: #286B43 !important;
    color: white !important;
    border: none !important;
    border-radius: 9px !important;
    font-weight: 650 !important;
    padding: 10px 18px !important;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #174D30 !important;
}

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
}

.image-panel p {
    color: #78877A;
    font-size: 12px;
}

.image-panel img {
    display: block;
    width: 100%;
    height: auto;
    margin-top: 15px;
    border-radius: 9px;
}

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
    font-size: 25px;
    margin-bottom: 9px;
}

.coverage-title {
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
    margin-top: auto;
}

.coverage-description {
    color: #7A887B;
    font-size: 11px;
    margin-top: 7px;
}

.analysis-summary {
    background: white;
    border: 1px solid #DCE6D9;
    border-left: 5px solid #43865A;
    border-radius: 15px;
    padding: 22px 24px;
    margin: 18px 0 22px;
    box-shadow: 0 4px 14px rgba(40,75,47,0.055);
}

.analysis-summary h3 {
    color: #1E4930 !important;
}

.analysis-summary-intro {
    color: #718174;
    font-size: 12px;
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
}

.analysis-summary-label {
    color: #638068;
    font-size: 10px;
    font-weight: 800;
    margin-bottom: 7px;
}

.analysis-summary-value {
    color: #245536;
    font-size: 20px;
    font-weight: 800;
}

.analysis-summary-detail {
    color: #627466;
    font-size: 11px;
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
}

.on-page-nav a:hover {
    background: rgba(255,255,255,0.58);
}

.footer-box {
    text-align: center;
    padding: 22px;
    margin-top: 35px;
    border-top: 1px solid #B6CCB5;
    color: #526B56;
    font-size: 12px;
}

@media (max-width: 700px) {
    .analysis-summary-grid {
        grid-template-columns: 1fr;
    }

    .assessment-hero {
        padding: 25px 20px;
    }

    .assessment-hero h1 {
        font-size: 25px;
    }

    .section-card {
        padding: 20px;
    }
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

    return sorted(
        file for file in files
        if file.startswith("images/")
        and file.lower().endswith(
            (".png", ".jpg", ".jpeg")
        )
    )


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
# IMAGE TILING CONFIGURATION
# =====================================================

TILE_SIZE = 256
TILE_OVERLAP = 64
TILE_STRIDE = TILE_SIZE - TILE_OVERLAP


def generate_tile_positions(length):
    """
    Generate tile starting positions.
    The last tile is aligned with the image boundary.
    """

    if length <= TILE_SIZE:
        return [0]

    positions = list(
        range(0, length - TILE_SIZE + 1, TILE_STRIDE)
    )

    last_position = length - TILE_SIZE

    if positions[-1] != last_position:
        positions.append(last_position)

    return positions


def pad_tile(tile):
    """
    Pad a tile to 256x256 without stretching the image.
    """

    height, width = tile.shape[:2]

    pad_bottom = TILE_SIZE - height
    pad_right = TILE_SIZE - width

    if pad_bottom == 0 and pad_right == 0:
        return tile

    # Use edge padding for very small image dimensions.
    mode = "reflect" if min(height, width) > 1 else "edge"

    return np.pad(
        tile,
        (
            (0, pad_bottom),
            (0, pad_right),
            (0, 0)
        ),
        mode=mode
    )


def predict_tiled(image_array):
    """
    Perform U-Net inference using overlapping 256x256 tiles.

    The original image dimensions are preserved.
    Predictions from overlapping regions are combined
    using pixel-wise majority voting.
    """

    height, width = image_array.shape[:2]

    model = get_model()

    y_positions = generate_tile_positions(height)
    x_positions = generate_tile_positions(width)

    # Each pixel stores votes for five land-cover classes.
    votes = np.zeros(
        (height, width, 5),
        dtype=np.uint16
    )

    total_tiles = len(y_positions) * len(x_positions)

    tile_counter = 0

    progress = st.progress(0)

    for y in y_positions:

        for x in x_positions:

            tile_counter += 1

            tile = image_array[
                y:min(y + TILE_SIZE, height),
                x:min(x + TILE_SIZE, width)
            ]

            actual_height, actual_width = tile.shape[:2]

            tile = pad_tile(tile)

            # Run U-Net prediction on the 256x256 tile.
            tile_prediction = predict(
                model,
                tile
            )

            # Remove padded pixels.
            tile_prediction = tile_prediction[
                :actual_height,
                :actual_width
            ]

            # Accumulate class votes.
            for class_id in range(5):

                votes[
                    y:y + actual_height,
                    x:x + actual_width,
                    class_id
                ] += (
                    tile_prediction == class_id
                ).astype(np.uint16)

            progress.progress(
                tile_counter / total_tiles
            )

    progress.empty()

    # Select the class with the highest number of votes.
    final_prediction = np.argmax(
        votes,
        axis=2
    ).astype(np.uint8)

    return final_prediction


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


def analyse_uploaded(image_bytes):
    """
    Analyse uploaded satellite imagery.

    Original image dimensions are preserved.
    Large images are processed using overlapping tiles.
    """

    image = Image.open(
        BytesIO(image_bytes)
    ).convert("RGB")

    image_array = np.array(image)

    prediction = predict_tiled(image_array)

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

    <h1>🛰️ Land Cover Assessment</h1>

    <p>
        Analyse satellite imagery using the trained U-Net model
        to identify five land-cover categories and quantify
        green-space and impervious-surface coverage.
    </p>

</div>
""")


# =====================================================
# SIDEBAR NAVIGATION
# =====================================================

with st.sidebar:

    st.html("""
    <div style="padding: 8px 4px 18px 4px;">

        <div style="
            color: #1E4930;
            font-size: 18px;
            font-weight: 800;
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
# IMAGE SELECTION
# =====================================================

st.html("""
<div class="section-card" id="image-selection">

    <div class="section-number">
        STEP 01 — IMAGE SELECTION
    </div>

    <h3>Select Satellite Image</h3>

    <p>
        Choose an image from the LoveDA test dataset or upload
        your own satellite image for land-cover analysis.
    </p>

</div>
""")

source = st.radio(
    "Choose image source",
    ["LoveDA Sample Dataset", "Upload Your Own Image"],
    horizontal=True,
    key="image_source"
)

current_source_key = None


# =====================================================
# SAMPLE DATASET
# =====================================================

if source == "LoveDA Sample Dataset":

    try:
        image_files = get_image_files()

    except Exception as e:
        st.error(f"Unable to retrieve LoveDA dataset: {e}")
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

    current_source_key = f"loveda::{selected_path}"

    st.html(f"""
    <div class="dataset-count">
        🗂️ &nbsp; <strong>{len(image_files):,}</strong>
        satellite images available in the LoveDA test dataset.
    </div>
    """)

    if st.button(
        "🔍 Analyse Selected Image",
        type="primary"
    ):

        try:

            with st.spinner("Running U-Net segmentation..."):

                image, prediction = analyse_sample(selected_path)

            st.session_state["image_result"] = (
                image,
                prediction,
                selected_name
            )

            st.session_state["image_result_source"] = (
                current_source_key
            )

            st.success("Image analysis completed successfully.")

        except Exception as e:
            st.error(f"Analysis failed: {e}")


# =====================================================
# UPLOAD YOUR OWN IMAGE
# =====================================================

else:

    uploaded_file = st.file_uploader(
        "Upload your satellite image",
        type=["png", "jpg", "jpeg"],
        help="Upload one RGB satellite image in PNG, JPG or JPEG format."
    )

    if uploaded_file is not None:

        image_bytes = uploaded_file.getvalue()

        upload_hash = hashlib.sha256(
            image_bytes
        ).hexdigest()

        current_source_key = (
            f"upload::{uploaded_file.name}::{upload_hash}"
        )

        try:

            preview_image = Image.open(
                BytesIO(image_bytes)
            ).convert("RGB")

            st.image(
                preview_image,
                caption=f"Image preview: {uploaded_file.name}",
                use_container_width=True
            )

            image_width, image_height = preview_image.size

            st.caption(
                f"Original image resolution: "
                f"{image_width} × {image_height} pixels"
            )

            st.info(
                f"""
                **Image preprocessing**

                - Original image dimensions will be preserved.
                - The image will be divided into {TILE_SIZE} × {TILE_SIZE}
                  pixel patches.
                - Adjacent patches overlap by {TILE_OVERLAP} pixels.
                - Predictions will be combined into one segmentation map.

                Images from other sensors, locations or resolutions may
                produce less reliable predictions because the model was
                trained using the LoveDA dataset.
                """
            )

            if st.button(
                "🔍 Analyse Uploaded Image",
                type="primary"
            ):

                try:

                    with st.spinner(
                        "Processing satellite image using U-Net..."
                    ):

                        image, prediction = analyse_uploaded(
                            image_bytes
                        )

                    st.session_state["image_result"] = (
                        image,
                        prediction,
                        uploaded_file.name
                    )

                    st.session_state["image_result_source"] = (
                        current_source_key
                    )

                    st.success(
                        "Uploaded image analysis completed successfully."
                    )

                except Exception as e:

                    st.error(
                        f"Analysis failed: {e}"
                    )

        except Exception as e:

            st.error(
                "The uploaded file could not be opened as a valid image. "
                f"Please upload another PNG, JPG or JPEG file. Details: {e}"
            )

    else:

        st.info(
            "Upload a satellite image to preview and analyse it."
        )


# =====================================================
# DISPLAY RESULTS
# =====================================================

if (
    "image_result" in st.session_state
    and current_source_key is not None
    and st.session_state.get("image_result_source")
    == current_source_key
):

    image, prediction, image_name = (
        st.session_state["image_result"]
    )


    # =================================================
    # SEGMENTATION RESULTS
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

    original_buffer = BytesIO()

    image.save(
        original_buffer,
        format="PNG"
    )

    original_base64 = base64.b64encode(
        original_buffer.getvalue()
    ).decode("utf-8")

    segmentation_image = Image.fromarray(
        cv.colorize(prediction).astype(np.uint8)
    )

    # Blend the original image with the segmentation map.
    # The original image remains visible beneath the class colours.
    overlay_image = Image.blend(
        image.convert("RGB"),
        segmentation_image.convert("RGB"),
        alpha=0.45
    )

    segmentation_buffer = BytesIO()

    segmentation_image.save(
        segmentation_buffer,
        format="PNG"
    )

    segmentation_base64 = base64.b64encode(
        segmentation_buffer.getvalue()
    ).decode("utf-8")

    overlay_buffer = BytesIO()

    overlay_image.save(
        overlay_buffer,
        format="PNG"
    )

    overlay_base64 = base64.b64encode(
        overlay_buffer.getvalue()
    ).decode("utf-8")

    original_col, segmentation_col, overlay_col = st.columns(3)

    with original_col:

        st.html(f"""
        <div class="image-panel">

            <h3>🛰️ Original Satellite Image</h3>

            <p>Original satellite image used as the U-Net input</p>

            <img
                src="data:image/png;base64,{original_base64}"
                alt="Original satellite image"
            >

        </div>
        """)

    with segmentation_col:

        st.html(f"""
        <div class="image-panel">

            <h3>🗺️ U-Net Segmentation Map</h3>

            <p>Predicted land-cover classification</p>

            <img
                src="data:image/png;base64,{segmentation_base64}"
                alt="U-Net segmentation map"
            >

        </div>
        """)

    with overlay_col:

        st.html(f"""
        <div class="image-panel">

            <h3>🎨 Segmentation Overlay</h3>

            <p>45% segmentation colour blended with the original image</p>

            <img
                src="data:image/png;base64,{overlay_base64}"
                alt="Segmentation overlay on the original satellite image"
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
    # IMAGE INFORMATION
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

            <div class="info-label">IMAGE NAME</div>

            <div class="info-value" style="font-size:15px;">
                {image_name}
            </div>

        </div>
        """)

    with info2:

        st.html(f"""
        <div class="info-card">

            <div class="info-label">IMAGE RESOLUTION</div>

            <div class="info-value">
                {image.width} × {image.height} px
            </div>

        </div>
        """)

    with info3:

        st.html(f"""
        <div class="info-card">

            <div class="info-label">TOTAL VALID PIXELS</div>

            <div class="info-value">
                {valid_pixels:,}
            </div>

        </div>
        """)


    # =================================================
    # LAND COVER ASSESSMENT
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

                <div class="coverage-icon">{icon}</div>

                <div class="coverage-title">{label}</div>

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
        (
            str(class_name).replace("_", " ").title(),
            float(value)
        )
        for class_name, value in zip(cv.CLASSES, percentages)
    ]

    ranked_classes = sorted(
        class_percentages,
        key=lambda item: item[1],
        reverse=True
    )

    dominant_class, dominant_percentage = ranked_classes[0]

    second_class, second_percentage = ranked_classes[1]

    distribution_insight = (
        f"{dominant_class} is the most prevalent class, "
        f"accounting for {dominant_percentage:.2f}% of classified "
        f"pixels, followed by {second_class} at "
        f"{second_percentage:.2f}%."
    )

    green_space = float(grouped["Green space %"])
    impervious_surface = float(grouped["Impervious %"])

    coverage_difference = abs(
        green_space - impervious_surface
    )

    if green_space > impervious_surface:

        comparison_text = (
            f"Green space coverage is higher than impervious "
            f"surface coverage by {coverage_difference:.2f} "
            f"percentage points."
        )

    elif impervious_surface > green_space:

        comparison_text = (
            f"Impervious surface coverage is higher than green "
            f"space coverage by {coverage_difference:.2f} "
            f"percentage points."
        )

    else:

        comparison_text = (
            "Green space and impervious surface have equal coverage."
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

            <strong>Coverage comparison:</strong>
            {comparison_text}

            <br>

            <strong>Land cover distribution insight:</strong>
            {distribution_insight}

            <br>

            <strong>Assessment basis:</strong>
            {valid_pixels:,} valid classified pixels.
            Ignored pixels are excluded.

        </div>

    </div>
    """)


    # =================================================
    # LAND COVER DISTRIBUTION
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
            margin=dict(l=20, r=20, t=65, b=20),
            legend_title_text="Land Cover",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#31543A")
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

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
            margin=dict(l=20, r=30, t=65, b=20),
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#31543A"),
            yaxis=dict(
                title="Coverage (%)",
                range=[
                    0,
                    max(100, float(max(percentages)) * 1.15)
                ],
                gridcolor="#E4ECE1"
            )
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


    # =================================================
    # ASSESSMENT DETAILS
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
    # CSV AND PNG EXPORT
    # =================================================

    st.html("""
    <div class="section-card" id="csv-export">

        <div class="section-number">
            STEP 06 — EXPORT RESULTS
        </div>

        <h3>Download Assessment Results</h3>

        <p>
            Export the calculated land-cover statistics and
            the generated segmentation map.
        </p>

    </div>
    """)

    export_data = table_data.copy()

    export_data.insert(
        0,
        "Image",
        image_name
    )

    csv_data = export_data.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="📥 Download Assessment Results (CSV)",
        data=csv_data,
        file_name=(
            f"{os.path.splitext(image_name)[0]}"
            f"_land_cover_assessment.csv"
        ),
        mime="text/csv"
    )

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
            Choose an image from the LoveDA dataset or upload
            your own satellite image. Click the corresponding
            analyse button to generate a segmentation map and
            calculate land-cover coverage.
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
