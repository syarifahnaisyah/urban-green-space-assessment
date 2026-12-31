
import streamlit as st

st.set_page_config(
    page_title="Urban Green Space Assessment",
    page_icon="🌳",
    layout="wide",
    initial_sidebar_state="expanded"
)

pages = {
    "Main": [
        st.Page(
            "pages/overview.py",
            title="Dashboard Overview",
            icon="🏠",
            default=True
        )
    ],

    "Assessment": [
        st.Page(
            "pages/1_image_view.py",
            title="Land Cover Assessment",
            icon="🛰️"
        )
    ],

    "Model Evaluation": [
        st.Page(
            "pages/3_model_performance.py",
            title="Model Performance",
            icon="📈"
        )
    ]
}

navigation = st.navigation(
    pages,
    position="sidebar"
)

navigation.run()