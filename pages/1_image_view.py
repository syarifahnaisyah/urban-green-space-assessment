
import os
import glob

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

st.title("🛰️ Land Cover Assessment")

st.markdown(
    """
    Analyse satellite images from the LoveDA dataset using
    the trained U-Net model to identify land-cover classes
    and calculate their coverage percentages.
    """
)

st.divider()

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
    return load_model("best_model.pth", device="cpu")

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
# SELECT SATELLITE IMAGE
# =====================================================

st.header("Select Satellite Image")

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


st.caption(
    f"Available sample images: {len(image_files):,}"
)


if st.button(
    "Analyse Selected Image",
    type="primary"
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

    st.divider()

    st.header("Segmentation Results")

    st.caption(
        f"Analysed image: {image_name}"
    )

    left, right = st.columns(2)

    with left:

        st.subheader("Original Satellite Image")

        st.image(
            image,
            width=400
        )

    with right:

        st.subheader("U-Net Segmentation Map")

        st.image(
            cv.colorize(prediction),
            width=400
        )

    # =================================================
    # COVERAGE CALCULATION
    # =================================================

    counts, percentages, grouped, valid_pixels = (
        calculate_results(prediction)
    )


    # =================================================
    # IMAGE INFORMATION
    # =================================================

    st.divider()

    st.header("Image Information")

    info1, info2, info3 = st.columns(3)

    with info1:
        st.markdown("**Image Name**")
        st.write(f"{image_name}")

    with info2:
        st.metric(
            "Image Resolution",
            f"{image.width} × {image.height} px"
        )

    with info3:
        st.metric(
            "Total Valid Pixels",
            f"{valid_pixels:,}"
        )

    st.divider()

    st.header("Land Cover Assessment")

    st.caption(
        "Coverage is calculated from the valid pixels "
        "classified by the U-Net model."
    )

    # =================================================
    # COVERAGE METRIC CARDS
    # =================================================

    metric_data = [
        (
            "🌳",
            "Green Space",
            grouped["Green space %"],
            "Vegetation coverage"
        ),
        (
            "🏢",
            "Impervious Surface",
            grouped["Impervious %"],
            "Building + Road"
        ),
        (
            "💧",
            "Water",
            grouped["Water %"],
            "Water coverage"
        ),
        (
            "🟤",
            "Bare Soil",
            grouped["Bare soil %"],
            "Bare soil coverage"
        )
    ]

    cols = st.columns(4)

    for col, (icon, label, value, description) in zip(
        cols, metric_data
    ):

        with col:

            with st.container(border=True):

                st.markdown(
                    f"<div style='height:35px; "
                    f"display:flex; align-items:center; "
                    f"font-size:17px; font-weight:600;'>"
                    f"{icon}&nbsp; {label}</div>",
                    unsafe_allow_html=True
                )

                st.metric(
                    label="Coverage",
                    value=f"{value:.2f}%"
                )

                st.caption(description)

    # =================================================
    # LAND COVER DISTRIBUTION
    # =================================================

    st.divider()

    st.header("Land Cover Distribution")

    chart_data = pd.DataFrame({
        "Land Cover": cv.CLASSES,
        "Pixels": counts,
        "Coverage (%)": percentages
    })

    left, right = st.columns(2)

    # PIE CHART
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
            height=380,
            margin=dict(l=20, r=20, t=60, b=20),
            legend_title_text="Land Cover"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # BAR CHART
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
            height=380,
            margin=dict(l=20, r=30, t=60, b=20),
            showlegend=False,
            yaxis=dict(
                title="Coverage (%)",
                range=[
                    0,
                    max(100, float(max(percentages)) * 1.15)
                ]
            )
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # =================================================
    # ASSESSMENT DETAILS AND CSV EXPORT
    # =================================================

    st.divider()

    st.header("Assessment Details")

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

    # CSV EXPORT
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

else:

    st.info(
        "Select a satellite image from the LoveDA dataset "
        "and click 'Analyse Selected Image' to begin."
    )
