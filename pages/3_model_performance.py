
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

/* HERO SECTION */

.performance-hero {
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

.performance-hero h1 {
    color: white !important;
    font-size: 32px;
    line-height: 1.3;
    margin: 0 0 12px 0;
}

.performance-hero p {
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

/* METRIC CARDS */

.metric-card {
    background: white;
    border: 1px solid #DCE6D9;
    border-top: 5px solid #43865A;
    border-radius: 14px;
    padding: 21px;
    min-height: 190px;
    height: 100%;
    box-sizing: border-box;

    box-shadow: 0 4px 14px rgba(40,75,47,0.055);
}

.metric-icon {
    font-size: 25px;
    margin-bottom: 12px;
}

.metric-title {
    color: #315A3C;
    font-size: 14px;
    font-weight: 750;
    margin-bottom: 12px;
    min-height: 21px;
}

.metric-value {
    color: #1E4930;
    font-size: 29px;
    font-weight: 800;
    line-height: 1.2;
}

.metric-description {
    color: #7A887B;
    font-size: 11px;
    line-height: 1.5;
    margin-top: 10px;
}

/* RESULT INFORMATION */

.result-info {
    background: #EDF5EC;
    border: 1px solid #D0E1CE;
    border-radius: 10px;
    padding: 13px 17px;
    color: #315C3B;
    font-size: 13px;
    margin-top: 18px;
}

/* CHART AND IMAGE CARDS */

.content-card {
    background: white;
    border: 1px solid #DCE6D9;
    border-radius: 14px;
    padding: 20px;
    margin-bottom: 20px;

    box-shadow: 0 4px 14px rgba(40,75,47,0.045);
}

.content-card h4 {
    color: #245536 !important;
    font-size: 17px;
    margin: 0 0 8px 0;
}

.content-card p {
    color: #718174;
    font-size: 12px;
    line-height: 1.6;
}

/* INTERPRETATION CARDS */

.interpretation-card {
    background: #EDF5EC;
    border: 1px solid #D0E1CE;
    border-radius: 12px;
    padding: 17px 19px;
    min-height: 115px;
    height: 100%;
    box-sizing: border-box;
}

.interpretation-label {
    color: #638068;
    font-size: 11px;
    font-weight: 750;
    letter-spacing: 0.8px;
    margin-bottom: 8px;
}

.interpretation-value {
    color: #245536;
    font-size: 17px;
    font-weight: 750;
    margin-bottom: 5px;
}

.interpretation-description {
    color: #627466;
    font-size: 12px;
    line-height: 1.5;
}

/* DATAFRAME */

[data-testid="stDataFrame"] {
    border: 1px solid #DCE6D9;
    border-radius: 10px;
    overflow: hidden;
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

/* SIDEBAR PAGE NAVIGATION */

.page-nav {
    display: flex;
    flex-direction: column;
    gap: 7px;
}

.page-nav-link {
    display: block;
    color: #315A3C !important;
    text-decoration: none !important;
    font-size: 13px;
    font-weight: 650;
    padding: 10px 11px;
    border-radius: 8px;
    background: transparent;
    transition: background 0.18s ease, padding-left 0.18s ease;
}

.page-nav-link:hover {
    background: rgba(255,255,255,0.55);
    padding-left: 16px;
}

/* Keep the navigation links visually consistent after clicking. */
.page-nav-link:focus,
.page-nav-link:active {
    outline: none;
    background: rgba(255,255,255,0.55);
}


/* RESPONSIVE */

@media (max-width: 768px) {

    .performance-hero {
        padding: 27px 22px;
    }

    .performance-hero h1 {
        font-size: 26px;
    }

    .section-card {
        padding: 20px;
    }

    .metric-card {
        min-height: 175px;
        padding: 16px;
    }

    .metric-value {
        font-size: 25px;
    }

}

</style>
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

        <nav class="page-nav">
            <a href="#overall-performance" class="page-nav-link">
                01&nbsp; Overall Performance
            </a>
            <a href="#class-wise-performance" class="page-nav-link">
                02&nbsp; Class-wise Performance
            </a>
            <a href="#confusion-matrix" class="page-nav-link">
                03&nbsp; Confusion Matrix
            </a>
            <a href="#segmentation-comparison" class="page-nav-link">
                04&nbsp; Segmentation Comparison
            </a>
            <a href="#performance-interpretation" class="page-nav-link">
                05&nbsp; Performance Interpretation
            </a>
            <a href="#model-limitations" class="page-nav-link">
                06&nbsp; Model Limitations
            </a>
        </nav>
    </div>
    """)


# =====================================================
# HERO SECTION
# =====================================================

st.html("""
<div class="performance-hero">

    <div class="hero-tag">
        AI MODEL EVALUATION
    </div>

    <h1>
        📈 Model Performance
    </h1>

    <p>
        Evaluate the trained U-Net model through quantitative
        performance metrics, class-wise segmentation results
        and visual comparisons using the LoveDA test dataset.
    </p>

</div>
""")

# =====================================================
# CHECK REQUIRED FILES
# =====================================================

required_files = [
    OVERALL_FILE,
    CLASS_FILE,
    CONFUSION_FILE,
    CONFUSION_IMAGE,
    SEGMENTATION_IMAGE
]

missing_files = [
    file.name
    for file in required_files
    if not file.exists()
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

try:

    overall = pd.read_csv(OVERALL_FILE)
    class_metrics = pd.read_csv(CLASS_FILE)
    confusion_matrix = pd.read_csv(
        CONFUSION_FILE,
        index_col=0
    )

except Exception as e:

    st.error(f"Unable to load evaluation data: {e}")
    st.stop()

if overall.empty or class_metrics.empty:

    st.error("The evaluation CSV files contain no data.")
    st.stop()

# =====================================================
# PREPARE OVERALL METRICS
# =====================================================

overall_data = overall.iloc[0]

pixel_accuracy = float(
    overall_data["Pixel accuracy"]
) * 100

mean_iou = float(
    overall_data["Mean IoU"]
) * 100

mean_dice = float(
    overall_data["Mean Dice"]
) * 100

test_images = int(
    overall_data["Test images"]
)

# =====================================================
# PREPARE CLASS METRICS
# =====================================================

class_metrics["Class"] = (
    class_metrics["Class"]
    .astype(str)
    .str.replace("_", " ", regex=False)
    .str.title()
)

class_metrics["IoU (%)"] = (
    class_metrics["IoU"].astype(float) * 100
)

class_metrics["Dice Score (%)"] = (
    class_metrics["Dice Score"].astype(float) * 100
)

# =====================================================
# 01 — OVERALL MODEL PERFORMANCE
# =====================================================

st.html("""
<div class="section-card" id="overall-performance">

    <div class="section-number">
        01 — OVERALL EVALUATION
    </div>

    <h3>Overall Model Performance</h3>

    <p>
        Summary of the U-Net model's segmentation performance
        across the LoveDA test dataset.
    </p>

</div>
""")

metric_data = [

    (
        "🎯",
        "Pixel Accuracy",
        pixel_accuracy,
        "Percentage of correctly classified pixels.",
        "#43865A"
    ),

    (
        "📊",
        "Mean IoU",
        mean_iou,
        "Average Intersection over Union across all classes.",
        "#6684B5"
    ),

    (
        "🔍",
        "Mean Dice Score",
        mean_dice,
        "Average Dice coefficient across all classes.",
        "#C49A62"
    )

]

metric_columns = st.columns(3)

for column, (
    icon,
    title,
    value,
    description,
    border_color
) in zip(metric_columns, metric_data):

    with column:

        st.html(f"""
        <div class="metric-card"
             style="border-top-color: {border_color};">

            <div class="metric-icon">
                {icon}
            </div>

            <div class="metric-title">
                {title}
            </div>

            <div class="metric-value">
                {value:.2f}%
            </div>

            <div class="metric-description">
                {description}
            </div>

        </div>
        """)

st.html(f"""
<div class="result-info">
    🗂️ &nbsp; Evaluation dataset:
    <strong>{test_images:,} test images</strong>
    were used to evaluate the trained U-Net model.
</div>
""")

# =====================================================
# 02 — CLASS-WISE PERFORMANCE
# =====================================================

st.write("")

st.html("""
<div class="section-card" id="class-wise-performance">

    <div class="section-number">
        02 — CLASS-WISE EVALUATION
    </div>

    <h3>Class-wise Segmentation Performance</h3>

    <p>
        Comparison of Intersection over Union (IoU) and Dice Score
        for each land-cover category. Higher scores indicate
        better agreement between predicted and ground-truth masks.
    </p>

</div>
""")

# =====================================================
# PREPARE CHART DATA
# =====================================================

chart_data = class_metrics.melt(
    id_vars="Class",
    value_vars=[
        "IoU (%)",
        "Dice Score (%)"
    ],
    var_name="Metric",
    value_name="Score"
)

chart_data["Metric"] = chart_data["Metric"].replace({

    "IoU (%)": "IoU",
    "Dice Score (%)": "Dice Score"

})

# =====================================================
# CLASS-WISE BAR CHART
# =====================================================

fig = px.bar(
    chart_data,
    x="Class",
    y="Score",
    color="Metric",
    barmode="group",
    text="Score",

    color_discrete_map={
        "IoU": "#398A55",
        "Dice Score": "#D3A14E"
    },

    category_orders={
        "Class": [
            "Building",
            "Road",
            "Water",
            "Bare Soil",
            "Vegetation"
        ],
        "Metric": [
            "IoU",
            "Dice Score"
        ]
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

    height=440,

    margin=dict(
        l=20,
        r=20,
        t=65,
        b=45
    ),

    xaxis_title="Land Cover Class",
    yaxis_title="Score (%)",

    yaxis=dict(
        range=[0, 110],
        ticksuffix="%",
        gridcolor="#E4ECE1"
    ),

    legend_title="Evaluation Metric",

    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="center",
        x=0.5
    ),

    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",

    font=dict(
        color="#31543A"
    ),

    bargap=0.2

)

st.plotly_chart(
    fig,
    use_container_width=True
)

# =====================================================
# CLASS-WISE RESULTS TABLE
# =====================================================

st.html("""
<div class="content-card">

    <h4>📋 Class-wise Evaluation Results</h4>

    <p>
        Detailed performance scores for each land-cover category.
    </p>

</div>
""")

display_metrics = class_metrics[
    [
        "Class",
        "IoU (%)",
        "Dice Score (%)"
    ]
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
# 03 — CONFUSION MATRIX
# =====================================================

st.write("")

st.html("""
<div class="section-card" id="confusion-matrix">

    <div class="section-number">
        03 — CLASSIFICATION ANALYSIS
    </div>

    <h3>Confusion Matrix</h3>

    <p>
        The confusion matrix illustrates how the predicted
        land-cover classes compare with their corresponding
        ground-truth classes.
    </p>

</div>
""")

st.html("""
<div class="content-card">

    <h4>Understanding the Confusion Matrix</h4>

    <p>
        Each row represents a ground-truth class, while the
        columns represent predicted classes. The diagonal
        indicates correctly classified pixels. Since the matrix
        is row-normalised, each row shows the distribution
        of predictions for one ground-truth class.
    </p>

</div>
""")

st.image(
    str(CONFUSION_IMAGE),
    caption="Test Confusion Matrix (Row-Normalised)",
    use_container_width=True
)

st.caption(
    "Note: Diagonal values represent the proportion of pixels "
    "correctly classified within each ground-truth class. "
    "They should not be interpreted as IoU scores."
)

# =====================================================
# 04 — SEGMENTATION COMPARISON
# =====================================================

st.write("")

st.html("""
<div class="section-card" id="segmentation-comparison">

    <div class="section-number">
        04 — VISUAL SEGMENTATION RESULTS
    </div>

    <h3>Segmentation Comparison</h3>

    <p>
        Visual comparison of the original satellite images,
        ground-truth masks and predictions generated by
        the trained U-Net model.
    </p>

</div>
""")

st.html("""
<div class="content-card">

    <h4>🔎 Visual Evaluation</h4>

    <p>
        Each row represents one test image. Comparing the
        ground-truth mask with the predicted mask helps
        illustrate how accurately the model identifies
        different land-cover regions.
    </p>

</div>
""")

st.image(
    str(SEGMENTATION_IMAGE),
    use_container_width=True
)

st.html("""
<div class="result-info">

    <strong>Colour Legend</strong>

    <br><br>

    <span style="color:#D91B3E;">■</span> Building
    &nbsp;&nbsp;

    <span style="color:#666666;">■</span> Road
    &nbsp;&nbsp;

    <span style="color:#218CF0;">■</span> Water
    &nbsp;&nbsp;

    <span style="color:#CBAA7B;">■</span> Bare Soil
    &nbsp;&nbsp;

    <span style="color:#218C28;">■</span> Vegetation
    &nbsp;&nbsp;

    <span style="color:#333333;">■</span> Ignored Pixels

</div>
""")

# =====================================================
# 05 — PERFORMANCE INTERPRETATION
# =====================================================

st.write("")

st.html("""
<div class="section-card" id="performance-interpretation">

    <div class="section-number">
        05 — PERFORMANCE INSIGHTS
    </div>

    <h3>Performance Interpretation</h3>

    <p>
        Key observations based on the overall evaluation
        metrics and class-wise segmentation results.
    </p>

</div>
""")

best_iou = class_metrics.loc[
    class_metrics["IoU (%)"].idxmax()
]

lowest_iou = class_metrics.loc[
    class_metrics["IoU (%)"].idxmin()
]

# Overall performance interpretation

interpretation_data = [

    (
        "OVERALL PERFORMANCE",
        f"{mean_iou:.2f}% Mean IoU",
        f"Mean Dice Score: {mean_dice:.2f}%"
    ),

    (
        "PIXEL ACCURACY",
        f"{pixel_accuracy:.2f}%",
        "Overall proportion of correctly classified pixels."
    ),

    (
        "BEST-PERFORMING CLASS",
        str(best_iou["Class"]),
        f"IoU score: {best_iou['IoU (%)']:.2f}%"
    ),

    (
        "LOWEST-PERFORMING CLASS",
        str(lowest_iou["Class"]),
        f"IoU score: {lowest_iou['IoU (%)']:.2f}%"
    )

]

insight_columns = st.columns(2)

for index, (
    label,
    value,
    description
) in enumerate(interpretation_data):

    with insight_columns[index % 2]:

        st.html(f"""
        <div class="interpretation-card">

            <div class="interpretation-label">
                {label}
            </div>

            <div class="interpretation-value">
                {value}
            </div>

            <div class="interpretation-description">
                {description}
            </div>

        </div>
        """)

# =====================================================
# 06 — MODEL LIMITATIONS
# =====================================================

st.write("")

st.html("""
<div class="section-card" id="model-limitations">

    <div class="section-number">
        06 — MODEL CONSIDERATIONS
    </div>

    <h3>Model Limitations</h3>

    <p>
        Although the U-Net model achieved strong overall evaluation
        results, its performance is not identical across all
        land-cover categories. The following points describe
        considerations based on the available test metrics.
    </p>

</div>
""")

# Use the measured class-wise results to identify the weakest class.
lowest_iou_class = str(lowest_iou["Class"])
lowest_iou_value = float(lowest_iou["IoU (%)"])
lowest_dice_value = float(lowest_iou["Dice Score (%)"])

st.html(f"""
<div class="content-card">
    <h4>📉 Lower Performance on Bare Soil</h4>
    <p>
        <strong>{lowest_iou_class}</strong> recorded the lowest
        class-wise scores, with an IoU of
        <strong>{lowest_iou_value:.2f}%</strong> and a Dice Score of
        <strong>{lowest_dice_value:.2f}%</strong>. This indicates
        comparatively lower overlap between the predicted and
        ground-truth pixels for this category than for the other
        evaluated classes.
    </p>
</div>
""")

limitation_columns = st.columns(2)

with limitation_columns[0]:
    st.html("""
    <div class="interpretation-card">
        <div class="interpretation-label">
            CLASS-WISE PERFORMANCE VARIES
        </div>
        <div class="interpretation-value">
            Not all classes score equally
        </div>
        <div class="interpretation-description">
            Overall metrics summarise model performance, but they
            can hide differences between individual land-cover
            categories. Class-wise scores should also be considered.
        </div>
    </div>
    """)

with limitation_columns[1]:
    st.html("""
    <div class="interpretation-card">
        <div class="interpretation-label">
            RESULTS DEPEND ON THE TEST DATA
        </div>
        <div class="interpretation-value">
            Evaluation scope is limited
        </div>
        <div class="interpretation-description">
            The reported metrics describe performance on the
            evaluated LoveDA test dataset. They do not by themselves
            establish the same performance on every location,
            image source or imaging condition.
        </div>
    </div>
    """)

st.html("""
<div class="result-info">
    <strong>Interpretation note:</strong>
    These are evaluation considerations, not proof of a specific
    cause of error. Further testing on additional imagery and
    detailed error analysis would be needed to determine why
    particular classes are more difficult to segment.
</div>
""")

# =====================================================
# FOOTER
# =====================================================

st.html("""
<div class="footer-box">

    🌳 <strong>GROUP 7</strong>

    <br><br>

    U-Net Land Cover Segmentation Model

    <br>

    Model Evaluation using the LoveDA Test Dataset

</div>
""")