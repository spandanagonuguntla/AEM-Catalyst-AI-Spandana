
"""Typography and visual design for AEM-Catalyst AI."""

import streamlit as st


def apply_studio_theme():

    st.markdown("""
    <style>

    :root {
        --ink: #203531;
        --muted: #61736E;
        --accent: #389D87;
        --border: #DCE8E2;
        --font: "Inter", "Segoe UI", system-ui, sans-serif;
    }

    /* Main workspace */

    .stApp {
        font-family: var(--font);
        background: #F7FAF8;
        color: var(--ink);
    }

    .block-container {
        max-width: 1440px;
        padding: 2.5rem 3rem 3rem;
    }

    /* Typography hierarchy */

    .stApp h1 {
        font-family: var(--font);
        font-size: clamp(30px, 3vw, 40px);
        font-weight: 700;
        letter-spacing: -1.6px;
        line-height: 1.2;
        color: var(--ink);
    }

    .stApp h2 {
        font-family: var(--font);
        font-size: 24px;
        font-weight: 600;
        letter-spacing: -0.65px;
        line-height: 1.35;
        color: var(--ink);
    }

    .stApp h3 {
        font-family: var(--font);
        font-size: 18px;
        font-weight: 600;
        letter-spacing: -0.3px;
        line-height: 1.45;
        color: var(--ink);
    }

    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li {
        font-family: var(--font);
        font-size: 15px;
        line-height: 1.75;
        font-weight: 400;
        color: #435B55;
    }

    [data-testid="stMarkdownContainer"] strong {
        color: var(--ink);
        font-weight: 600;
    }

    [data-testid="stCaptionContainer"] {
        color: var(--muted);
        font-size: 13px;
        line-height: 1.6;
    }

    /* Sidebar navigation */

    [data-testid="stSidebar"] {
        background: linear-gradient(
            170deg,
            #E7F4ED,
            #F1F6FC
        );
        border-right: 1px solid var(--border);
    }

    [data-testid="stSidebar"] h1 {
        font-size: 23px;
        letter-spacing: -0.8px;
        font-weight: 700;
    }

    [data-testid="stSidebar"] label p {
        font-family: var(--font);
        font-size: 14px;
        font-weight: 500;
        line-height: 1.5;
    }

    /* Modern scientific metric cards */

    [data-testid="stMetric"] {
        padding: 21px;
        border: 1px solid var(--border);
        border-top: 5px solid #B5E5CE;
        border-radius: 18px;
        background: #FFFFFF;
        box-shadow: 0 4px 18px #20353109;
        transition:
            transform 0.2s ease,
            box-shadow 0.2s ease;
    }

    [data-testid="stMetric"]:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 26px #20353113;
    }

    [data-testid="stColumn"]:nth-child(2)
    [data-testid="stMetric"] {
        border-top-color: #BBDFF5;
    }

    [data-testid="stColumn"]:nth-child(3)
    [data-testid="stMetric"] {
        border-top-color: #D8CCF4;
    }

    [data-testid="stColumn"]:nth-child(4)
    [data-testid="stMetric"] {
        border-top-color: #F9D2BE;
    }

    [data-testid="stMetricValue"] {
        font-family: var(--font);
        font-size: clamp(22px, 2.2vw, 32px);
        font-weight: 600;
        letter-spacing: -1px;
        color: var(--ink);
        font-variant-numeric: tabular-nums;
    }

    [data-testid="stMetricLabel"] p {
        font-size: 13px;
        font-weight: 500;
        color: var(--muted);
        white-space: normal;
    }

    /* Interactive controls */

    .stButton > button,
    [data-testid="stDownloadButton"] button {
        font-family: var(--font);
        font-size: 14px;
        font-weight: 600;
        border-radius: 11px;
        padding: 10px 20px;
        transition: all 0.2s ease;
    }

    .stButton > button[kind="primary"] {
        background: #286A5E;
        color: #FFFFFF;
        border: none;
    }

    .stButton > button[kind="primary"]:hover {
        background: #20594F;
        color: #FFFFFF;
    }

    [data-baseweb="tab"] {
        font-family: var(--font);
        font-size: 14px;
        font-weight: 500;
    }

    /* Charts and scientific tables */

    [data-testid="stPlotlyChart"] {
        background: #FFFFFF;
        border: 1px solid var(--border);
        border-radius: 18px;
        padding: 10px;
    }

    [data-testid="stDataFrame"] {
        border-radius: 14px;
        overflow: hidden;
    }

    /* Research home page */

    .hero {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 30px;
        overflow: hidden;
        padding: 36px;
        margin-bottom: 24px;
        border-radius: 24px;
        background: linear-gradient(
            110deg,
            #E1F3E9,
            #E4F1F8,
            #EEE8FA
        );
        border: 1px solid #DCE8E2;
    }

    .hero-copy {
        max-width: 680px;
    }

    .hero h1 {
        font-family: var(--font);
        font-size: clamp(32px, 4vw, 44px);
        font-weight: 700;
        letter-spacing: -1.7px;
        line-height: 1.15;
        margin: 0 0 14px;
        color: var(--ink);
    }

    .hero-subtitle {
        font-size: 18px;
        font-weight: 500;
        color: #365B53;
        margin-bottom: 8px;
    }

    .hero-description {
        font-size: 15px;
        line-height: 1.7;
        color: #526963;
        max-width: 550px;
    }

    .hero-orb {
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
        width: 130px;
        height: 130px;
        border-radius: 50%;
        background: radial-gradient(
            circle at 28% 22%,
            #FFFFFF,
            #B9EBDD 40%,
            #90CED3 80%,
            #78B8BD
        );
        box-shadow:
            0 18px 30px #286A5E22,
            inset 0 -7px 12px #286A5E12;
        color: #286A5E;
        font-size: 38px;
        font-weight: 600;
        letter-spacing: -1px;
        animation: floating 4s ease-in-out infinite;
    }

    @keyframes floating {
        0%, 100% { transform: translateY(0); }
        50% { transform: translateY(-7px); }
    }

    @media (max-width: 700px) {
        .block-container {
            padding: 1.5rem 1rem 2rem;
        }

        .hero {
            padding: 24px;
        }

        .hero-orb {
            width: 72px;
            height: 72px;
            font-size: 25px;
        }
    }

    @media (prefers-reduced-motion: reduce) {
        .hero-orb {
            animation: none;
        }

        [data-testid="stMetric"] {
            transition: none;
        }
    }

    </style>
    """, unsafe_allow_html=True)


def research_hero():

    st.html("""
        <div class="hero">

            <div class="hero-copy">

                <h1>AEM-Catalyst AI</h1>

                <div class="hero-subtitle">
                    Autonomous Electrocatalyst Discovery
                </div>

                <div class="hero-description">
                    Scientific machine learning,
                    virtual catalyst experimentation
                    and AEM water electrolysis
                    performance estimation.
                </div>

            </div>

            <div class="hero-orb">
                H₂
            </div>

        </div>
    """)