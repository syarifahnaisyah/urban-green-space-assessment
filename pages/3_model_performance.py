
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px

# =====================================================
# FILE PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "G7_Task4_Results"

OVERALL_FILE = RESULTS_DIR / "overall_test_metrics.csv"
CLASS_FILE = RESULTS_DIR / "per_class_metrics.csv"
CONFUSION_FILE = RESULTS_DIR / "confusion_matrix.csv"

CONFUSION_IMAGE = RESULTS_DIR / "confusion_matrix.png"
SEGMENTATION_IMAGE = RESULTS_DIR / "segmentation_comparison.png"

# =====================================================
# PAGE TITLE
# =====================================================

st.title("📈 Model Performance")

st.markdown(
    """
    Evaluation results of the trained U-Net model for
    urban land-cover segmentation using the LoveDA dataset.
    """
)

st.divider()

# =====================================================
# CHECK FILES
# =====================================================

required_files = [
    OVERALL_FILE,
    CLASS_FILE,
    CONFUSION_FILE,
    CONFUSION_IMAGE,
    SEGMENTATION_IMAGE
]

missing_files = [
    file.name for file in required_files if not file.exists()
]

if missing_files:

    st.error(
        "The following evaluation files could not be found:"
    )

    for filename in missing_files:
        st.write(f"- {filename}")

    st.info(
        "Please check the files inside the G7_Task4_Results folder."
    )

    st.stop()

# =====================================================
# LOAD EVALUATION DATA
# =====================================================

overall = pd.read_csv(OVERALL_FILE)
class_metrics = pd.read_csv(CLASS_FILE)
confusion_matrix = pd.read_csv(CONFUSION_FILE, index_col=0)

# Overall metrics
overall_data = overall.iloc[0]

pixel_accuracy = overall_data["Pixel accuracy"] * 100
mean_iou = overall_data["Mean IoU"] * 100
mean_dice = overall_data["Mean Dice"] * 100

test_images = int(overall_data["Test images"])

# Class metrics
class_metrics["Class"] = (
    class_metrics["Class"]
    .str.replace("_", " ")
    .str.title()
)

class_metrics["IoU (%)"] = class_metrics["IoU"] * 100
class_metrics["Dice Score (%)"] = (
    class_metrics["Dice Score"] * 100
)

# =====================================================
# OVERALL PERFORMANCE
# =====================================================

st.header("Overall Model Performance")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Pixel Accuracy",
    f"{pixel_accuracy:.2f}%"
)

col2.metric(
    "Mean IoU",
    f"{mean_iou:.2f}%"
)

col3.metric(
    "Mean Dice Score",
    f"{mean_dice:.2f}%"
)

st.caption(
    f"Evaluation was performed on {test_images:,} test images."
)

st.divider()


# =====================================================
# CLASS-WISE PERFORMANCE
# =====================================================

st.header("Class-wise Segmentation Performance")

st.write(
    """
    This section compares the IoU and Dice Score achieved
    by the U-Net model for each land-cover category.
    Higher scores indicate better segmentation performance.
    """
)

# Prepare data for grouped bar chart
chart_data = class_metrics.melt(
    id_vars="Class",
    value_vars=["IoU (%)", "Dice Score (%)"],
    var_name="Metric",
    value_name="Score"
)

chart_data["Metric"] = chart_data["Metric"].replace({
    "IoU (%)": "IoU",
    "Dice Score (%)": "Dice Score"
})

# Interactive grouped bar chart
fig = px.bar(
    chart_data,
    x="Class",
    y="Score",
    color="Metric",
    barmode="group",
    text="Score",
    color_discrete_map={
        "IoU": "#218C74",
        "Dice Score": "#F2A93B"
    },
    category_orders={
        "Class": [
            "Building",
            "Road",
            "Water",
            "Bare Soil",
            "Vegetation"
        ],
        "Metric": ["IoU", "Dice Score"]
    }
)

fig.update_traces(
    texttemplate="%{text:.2f}%",
    textposition="outside",
    cliponaxis=False,
    hovertemplate=(
        "<b>%{x}</b><br>"
        "%{fullData.name}: %{y:.2f}%"
        "<extra></extra>"
    )
)

fig.update_layout(
    yaxis_title="Score (%)",
    xaxis_title="Land Cover Class",
    yaxis=dict(
        range=[0, 110],
        ticksuffix="%"
    ),
    legend_title="Evaluation Metric",
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="center",
        x=0.5
    ),
    height=450,
    margin=dict(t=65, b=40),
    bargap=0.2
)

st.plotly_chart(
    fig,
    use_container_width=True
)

st.subheader("Class-wise Evaluation Results")

display_metrics = class_metrics[
    ["Class", "IoU (%)", "Dice Score (%)"]
].copy()

st.dataframe(
    display_metrics.style.format({
        "IoU (%)": "{:.2f}%",
        "Dice Score (%)": "{:.2f}%"
    }),
    hide_index=True,
    use_container_width=True
)

# =====================================================
# CONFUSION MATRIX
# =====================================================

st.header("Confusion Matrix")

st.write(
    """
    The confusion matrix shows how the predicted land-cover
    classes compare with the ground-truth classes.

    The matrix is row-normalised, where each row represents
    the distribution of predictions for one ground-truth class.
    """
)

st.image(
    str(CONFUSION_IMAGE),
    caption="Test Confusion Matrix (Row-Normalised)",
    use_container_width=True
)

st.divider()


# =====================================================
# SEGMENTATION COMPARISON
# =====================================================

st.header("Segmentation Results")

st.write(
    """
    This section presents five test examples comparing
    the original satellite images, ground-truth masks
    and predicted masks generated by the trained U-Net model.
    """
)

st.caption(
    "Each row represents one test image, showing the original "
    "image, its ground truth and the model prediction."
)

st.image(
    str(SEGMENTATION_IMAGE),
    use_container_width=True
)

st.caption(
    "Colour legend: Red – Building | Grey – Road | "
    "Blue – Water | Beige – Bare Soil | Green – Vegetation | "
    "Black – Ignored pixels"
)

st.divider()


# =====================================================
# PERFORMANCE INTERPRETATION
# =====================================================

st.header("Performance Interpretation")

best_iou = class_metrics.loc[
    class_metrics["IoU (%)"].idxmax()
]

lowest_iou = class_metrics.loc[
    class_metrics["IoU (%)"].idxmin()
]

st.markdown(
    f"""
    - **Overall performance:** The model achieved a Mean IoU
      of {mean_iou:.2f}% and a Mean Dice Score of
      {mean_dice:.2f}%.

    - **Pixel accuracy:** The model achieved
      {pixel_accuracy:.2f}% pixel accuracy on the test dataset.

    - **Best-performing class:** {best_iou['Class']} recorded
      the highest IoU at {best_iou['IoU (%)']:.2f}%.

    - **Lowest-performing class:** {lowest_iou['Class']} recorded
      the lowest IoU at {lowest_iou['IoU (%)']:.2f}%.
    """
)

st.divider()

st.caption(
    "Evaluation results provided by the project team | "
    "U-Net Land Cover Segmentation Model"
)
