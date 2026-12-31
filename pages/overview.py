
import streamlit as st
import coverage as cv

# =====================================================
# PAGE TITLE
# =====================================================

st.title("🌳 Urban Green Space and Land Cover Assessment")

st.markdown(
    """
    An AI-based system for identifying urban land-cover
    categories, measuring green-space coverage and
    supporting sustainable urban planning.
    """
)

st.divider()

# =====================================================
# PROJECT OVERVIEW
# =====================================================

st.header("Project Overview")

st.write(
    """
    This project develops an AI-based image segmentation
    system using a trained U-Net deep learning model to
    identify and classify land-cover types from satellite
    images.

    The segmentation results are used to quantify urban
    green-space and impervious-surface coverage. The
    information is presented through an interactive
    dashboard to support urban planning and Sponge City
    development.
    """
)

# =====================================================
# SYSTEM OVERVIEW
# =====================================================

st.header("How the System Works")

st.write(
    """
    The system processes satellite images using a trained
    U-Net model. The model assigns a land-cover class to
    each pixel, producing a segmentation map. The classified
    pixels are then used to calculate the coverage percentage
    of each land-cover category.
    """
)

st.subheader("Land Cover Categories")

cols = st.columns(5)

for i, name in enumerate(cv.CLASSES):

    with cols[i]:

        st.markdown(
            f"""
            <div style="
                background-color: {cv.COLORS[name]};
                padding: 14px 8px;
                border-radius: 8px;
                text-align: center;
                color: white;
                font-weight: bold;
                min-height: 65px;
                display: flex;
                align-items: center;
                justify-content: center;
            ">
                {name}
            </div>
            """,
            unsafe_allow_html=True
        )

st.markdown("")

st.info(
    """
    **Coverage Calculation**

    - **Green Space:** Vegetation
    - **Impervious Surface:** Building + Road
    """
)

st.divider()

# =====================================================
# DASHBOARD FEATURES
# =====================================================

st.header("Explore Dashboard Features")

col1, col2 = st.columns(2)

with col1:

    st.subheader("🛰️ Land Cover Assessment")

    st.write(
        """
        Analyse satellite images through U-Net segmentation.
        View the original image, segmentation map, land-cover
        distribution and calculated coverage percentages.
        """
    )

with col2:

    st.subheader("📈 Model Performance")

    st.write(
        """
        Examine the performance of the trained U-Net model
        through evaluation metrics and visual evaluation
        results.
        """
    )

st.divider()

# =====================================================
# FOOTER
# =====================================================

st.caption(
    "Group 7 | AI-Based Urban Green Space and Land Cover Assessment"
)
