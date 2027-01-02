
import streamlit as st
import coverage as cv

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

[data-testid="stSidebar"] .block-container {
    padding-top: 2rem;
}

.sidebar-brand {
    font-size: 19px;
    font-weight: 800;
    color: #204D31;
    padding: 8px 0 18px 0;
}

.sidebar-heading {
    color: #315B3D;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1.5px;
    margin-top: 18px;
    margin-bottom: 10px;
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

/* HERO */

.hero {
    background: linear-gradient(
        120deg,
        #163D2B 0%,
        #236B45 65%,
        #3D8758 100%
    );
    padding: 42px 38px;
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
    margin-bottom: 16px;
}

.hero h1 {
    color: white !important;
    font-size: 35px;
    line-height: 1.3;
    margin: 0 0 14px 0;
}

.hero p {
    color: #E1EEE3 !important;
    font-size: 15px;
    line-height: 1.8;
    max-width: 850px;
    margin: 0;
}

/* SECTION CARDS */

.section-card {
    background: #FFFFFF;
    border: 1px solid #DCE6D9;
    border-left: 5px solid #43865A;
    border-radius: 15px;
    padding: 25px 28px;
    margin-bottom: 22px;
    box-shadow: 0 4px 14px rgba(40,75,47,0.055);
    scroll-margin-top: 90px;
}

.section-number {
    color: #54845B;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1.5px;
    margin-bottom: 9px;
}

.section-card h3 {
    color: #1E4930 !important;
    font-size: 23px;
    margin-top: 0;
    margin-bottom: 13px;
}

.section-card p {
    color: #536457;
    font-size: 14px;
    line-height: 1.8;
    margin-bottom: 0;
}

/* WORKFLOW */

.workflow-card {
    background: white;
    border: 1px solid #DCE6D9;
    border-radius: 12px;
    padding: 18px 10px;
    text-align: center;
    min-height: 135px;
    box-shadow: 0 3px 10px rgba(40,75,47,0.05);
}

.workflow-icon {
    font-size: 28px;
}

.workflow-title {
    color: #245536;
    font-weight: 700;
    font-size: 13px;
    margin: 9px 0;
}

.workflow-description {
    color: #78877A;
    font-size: 11px;
}

/* LAND COVER CATEGORIES */

.category-card {
    padding: 20px 8px;
    min-height: 85px;
    border-radius: 12px;
    display: flex;
    align-items: center;
    justify-content: center;
    text-align: center;
    font-weight: 700;
    font-size: 13px;
    box-shadow: 0 3px 9px rgba(0,0,0,0.07);
    border: 1px solid rgba(255,255,255,0.4);
}

/* METHODOLOGY CARDS */

.method-card {
    background: white;
    border: 1px solid #DCE6D9;
    border-top: 5px solid #43865A;
    border-radius: 14px;
    padding: 22px;
    min-height: 245px;
    box-shadow: 0 4px 14px rgba(40,75,47,0.055);
}

/* Keep the two main coverage-formula cards aligned */
.formula-method-card {
    box-sizing: border-box;
    height: 320px;
    min-height: 320px;
    display: flex;
    flex-direction: column;
}

.formula-method-card .formula-box {
    width: 100%;
    box-sizing: border-box;
    margin-top: auto;
}

.method-card h3 {
    color: #245536 !important;
    font-size: 19px;
    margin-top: 8px;
    margin-bottom: 12px;
}

.method-card p {
    color: #58695B;
    font-size: 13px;
    line-height: 1.7;
}

/* PROPER FRACTION FORMULA */

.formula-box {
    background: #EDF5EC;
    border: 1px solid #C9DEC8;
    border-radius: 10px;
    padding: 20px 14px;
    margin-top: 16px;
    text-align: center;
    color: #245536;
    font-size: 14px;
    font-weight: 700;
}

.fraction {
    display: inline-flex;
    flex-direction: column;
    align-items: stretch;
    justify-content: center;
    min-width: 190px;
    max-width: 100%;
    line-height: 1.5;
    vertical-align: middle;
}

.fraction-numerator {
    display: block;
    padding: 0 12px 9px 12px;
    border-bottom: 1.5px solid #245536;
    text-align: center;
    white-space: normal;
}

.fraction-denominator {
    display: block;
    padding: 9px 12px 0 12px;
    text-align: center;
    white-space: normal;
}

.formula-times {
    display: inline-block;
    margin-left: 5px;
    vertical-align: middle;
    white-space: nowrap;
}

.method-note {
    background: #EAF2E8;
    border: 1px solid #D0E1CE;
    border-radius: 12px;
    padding: 18px;
    margin-top: 18px;
    color: #425A47;
    font-size: 13px;
    line-height: 1.7;
}

/* FEATURE CARDS */

.feature-card {
    background: white;
    border: 1px solid #DCE6D9;
    border-radius: 15px;
    padding: 25px 23px;
    min-height: 215px;
    box-shadow: 0 4px 14px rgba(40,75,47,0.055);
    border-top: 4px solid #43865A;
}

.feature-icon {
    font-size: 30px;
    margin-bottom: 12px;
}

.feature-card h3 {
    color: #245536 !important;
    font-size: 19px;
    margin-bottom: 10px;
}

.feature-card p {
    color: #58695B;
    font-size: 13px;
    line-height: 1.7;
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

    .hero {
        padding: 28px 22px;
    }

    .hero h1 {
        font-size: 27px;
    }

    .section-card {
        padding: 20px;
    }

    .method-card {
        min-height: auto;
    }

    .formula-method-card {
        height: auto;
        min-height: 300px;
    }

    .fraction {
        min-width: 150px;
    }

}

</style>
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
            <a href="#project-overview">01&nbsp; Project Overview</a>
            <a href="#system-workflow">02&nbsp; System Workflow</a>
            <a href="#land-cover-categories">03&nbsp; Land Cover Categories</a>
            <a href="#coverage-calculation">04&nbsp; Coverage Methodology</a>
            <a href="#dashboard-features">05&nbsp; Dashboard Features</a>
        </nav>
    </div>
    """)


# =====================================================
# HERO SECTION
# =====================================================

st.html("""
<div class="hero">

    <div class="hero-tag">
        AI-POWERED ENVIRONMENTAL ANALYTICS
    </div>

    <h1>
        🌳 Urban Green Space<br>
        and Land Cover Assessment
    </h1>

    <p>
        An intelligent image segmentation platform for
        identifying urban land-cover categories, measuring
        green-space coverage and supporting sustainable
        urban planning.
    </p>

</div>
""")


# =====================================================
# 01 PROJECT OVERVIEW
# =====================================================

st.html("""
<div class="section-card" id="project-overview">

    <div class="section-number">
        01 — INTRODUCTION
    </div>

    <h3>Project Overview</h3>

    <p>
        This project develops an AI-based image segmentation
        system using a trained U-Net deep learning model to
        identify and classify land-cover types from satellite
        images.
    </p>

    <p style="margin-top: 12px;">
        The segmentation results are used to quantify urban
        green-space and impervious-surface coverage. The
        information is presented through an interactive
        dashboard to support urban planning and Sponge City
        development.
    </p>

</div>
""")


# =====================================================
# 02 SYSTEM WORKFLOW
# =====================================================

st.html("""
<div class="section-card" id="system-workflow">

    <div class="section-number">
        02 — SYSTEM PROCESS
    </div>

    <h3>How the System Works</h3>

    <p>
        The system processes satellite images using a trained
        U-Net model. The model assigns a land-cover class to
        each pixel, producing a segmentation map. The classified
        pixels are then used to calculate the coverage percentage
        of each land-cover category.
    </p>

</div>
""")

workflow_steps = [
    ("🛰️", "Satellite Image", "Input imagery"),
    ("🧠", "U-Net Model", "Pixel classification"),
    ("🗺️", "Segmentation Map", "Land-cover prediction"),
    ("📊", "Coverage Analysis", "Percentage calculation")
]

workflow_columns = st.columns(4)

for column, (icon, title, description) in zip(
    workflow_columns, workflow_steps
):

    with column:

        st.html(f"""
        <div class="workflow-card">

            <div class="workflow-icon">
                {icon}
            </div>

            <div class="workflow-title">
                {title}
            </div>

            <div class="workflow-description">
                {description}
            </div>

        </div>
        """)


# =====================================================
# 03 LAND COVER CATEGORIES
# =====================================================

st.html("""
<div class="section-card" id="land-cover-categories">

    <div class="section-number">
        03 — CLASSIFICATION
    </div>

    <h3>Land Cover Categories</h3>

    <p>
        The trained U-Net model classifies satellite image
        pixels into five land-cover categories.
    </p>

</div>
""")

category_columns = st.columns(5)

for column, name in zip(category_columns, cv.CLASSES):

    with column:

        st.html(f"""
        <div class="category-card"
             style="
                background-color: {cv.COLORS[name]};
                color: white;
             ">

            {name.replace("_", " ").title()}

        </div>
        """)


# =====================================================
# 04 COVERAGE ASSESSMENT METHODOLOGY
# =====================================================

st.html("""
<div class="section-card" id="coverage-calculation">

    <div class="section-number">
        04 — COVERAGE ANALYSIS
    </div>

    <h3>Land Cover Assessment Methodology</h3>

    <p>
        Land-cover coverage is calculated based on the number
        of pixels assigned to each category by the trained
        U-Net segmentation model.
    </p>

</div>
""")


# =====================================================
# TOTAL VALID PIXELS
# =====================================================

st.html("""
<div class="method-card">

    <div class="section-number">
        STEP 01 — PIXEL COUNTING
    </div>

    <h3>Total Valid Pixels</h3>

    <p>
        The total number of pixels classified into the five
        valid land-cover categories. Ignored pixels are excluded
        from the calculation.
    </p>

    <div class="formula-box">
        P<sub>valid</sub> =
        P<sub>building</sub> +
        P<sub>road</sub> +
        P<sub>water</sub> +
        P<sub>bare soil</sub> +
        P<sub>vegetation</sub>
    </div>

</div>
""")


# =====================================================
# GREEN SPACE AND IMPERVIOUS SURFACE
# =====================================================

formula_col1, formula_col2 = st.columns(2)

with formula_col1:

    st.html("""
    <div class="method-card formula-method-card"
         style="border-top-color: #398A45;">

        <div style="font-size: 27px;">
            🌿
        </div>

        <h3>Green Space Coverage</h3>

        <p>
            Represents the percentage of vegetation pixels
            within the total valid classified pixels.
        </p>

        <div class="formula-box">

            <span class="fraction">

                <span class="fraction-numerator">
                    Vegetation Pixels
                </span>

                <span class="fraction-denominator">
                    Total Valid Pixels
                </span>

            </span>

            <span class="formula-times">
                × 100
            </span>

        </div>

    </div>
    """)

with formula_col2:

    st.html("""
    <div class="method-card formula-method-card"
         style="border-top-color: #697EAB;">

        <div style="font-size: 27px;">
            🏙️
        </div>

        <h3>Impervious Surface Coverage</h3>

        <p>
            Represents the combined percentage of building
            and road pixels within the total valid classified
            pixels.
        </p>

        <div class="formula-box">

            <span class="fraction">

                <span class="fraction-numerator">
                    Building + Road Pixels
                </span>

                <span class="fraction-denominator">
                    Total Valid Pixels
                </span>

            </span>

            <span class="formula-times">
                × 100
            </span>

        </div>

    </div>
    """)


# =====================================================
# OTHER LAND COVER CATEGORIES
# =====================================================

st.html("""
<div class="section-card" style="margin-top: 22px;">

    <div class="section-number">
        ADDITIONAL COVERAGE INDICATORS
    </div>

    <h3>Other Land Cover Categories</h3>

    <p>
        Water and bare soil coverage are also calculated
        individually using the same total valid pixel denominator.
    </p>

</div>
""")

other_col1, other_col2 = st.columns(2)

with other_col1:

    st.html("""
    <div class="method-card"
         style="
            min-height: 150px;
            border-top-color: #2999C7;
            background: #F7FBFD;
         ">

        <div style="font-size: 25px;">
            💧
        </div>

        <h3>Water Coverage</h3>

        <p>
            Water Pixels / Total Valid Pixels × 100
        </p>

    </div>
    """)

with other_col2:

    st.html("""
    <div class="method-card"
         style="
            min-height: 150px;
            border-top-color: #C49A62;
            background: #FDFBF7;
         ">

        <div style="font-size: 25px;">
            🏜️
        </div>

        <h3>Bare Soil Coverage</h3>

        <p>
            Bare Soil Pixels / Total Valid Pixels × 100
        </p>

    </div>
    """)


# =====================================================
# EXAMPLE CALCULATION
# =====================================================

st.html("""
<div class="section-card" style="margin-top: 22px;">

    <div class="section-number">
        UNDERSTANDING THE CALCULATION
    </div>

    <h3>Example of Coverage Calculation</h3>

    <p>
        The following is an illustrative example showing
        how predicted pixel counts are converted into
        land-cover coverage percentages.
    </p>

    <div class="method-note">

        <strong>Example values (illustrative only)</strong>

        <br><br>

        Total Valid Pixels = 10,000

        <br><br>

        Vegetation Pixels = 3,000

        <br>

        Building Pixels = 4,000

        <br>

        Road Pixels = 2,000

        <br>

        Water Pixels = 500

        <br>

        Bare Soil Pixels = 500

        <br><br>

        <strong>Green Space:</strong>

        3,000 / 10,000 × 100 = 30%

        <br><br>

        <strong>Impervious Surface:</strong>

        (4,000 + 2,000) / 10,000 × 100 = 60%

    </div>

</div>
""")


st.info(
    "The example above is for explanation only. Actual coverage "
    "values are calculated from the U-Net predicted segmentation "
    "map. The five land-cover categories should total approximately "
    "100%, subject to rounding."
)


# =====================================================
# 05 DASHBOARD FEATURES
# =====================================================

st.html("""
<div class="section-card" id="dashboard-features">

    <div class="section-number">
        05 — EXPLORE THE PLATFORM
    </div>

    <h3>Explore Dashboard Features</h3>

    <p>
        Navigate through the available modules to explore
        land-cover assessment and model evaluation results.
    </p>

</div>
""")

feature_col1, feature_col2 = st.columns(2)

with feature_col1:

    st.html("""
    <div class="feature-card">

        <div class="feature-icon">
            🛰️
        </div>

        <h3>Land Cover Assessment</h3>

        <p>
            Analyse satellite images through U-Net segmentation.
            View the original image, segmentation map,
            land-cover distribution and calculated
            coverage percentages.
        </p>

        <div style="
            color: #43865A;
            font-size: 12px;
            font-weight: 700;
        ">
            IMAGE ANALYSIS MODULE
        </div>

    </div>
    """)

with feature_col2:

    st.html("""
    <div class="feature-card">

        <div class="feature-icon">
            📈
        </div>

        <h3>Model Performance</h3>

        <p>
            Examine the performance of the trained U-Net model
            through evaluation metrics, class-wise performance
            and visual evaluation results.
        </p>

        <div style="
            color: #43865A;
            font-size: 12px;
            font-weight: 700;
        ">
            MODEL EVALUATION MODULE
        </div>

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
