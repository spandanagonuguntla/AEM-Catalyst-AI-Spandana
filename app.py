"""AEM-Catalyst AI — Hydrogen Discovery Studio."""

from pathlib import Path
from contextlib import closing
from uuid import uuid4

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from streamlit.components.v1 import html as embed_html

from src.studio_theme import (
    apply_studio_theme,
    research_hero,
)

from src.studio_visuals import (
    catalyst_html,
    PALETTE,
)

from src.electrolyzer_animation import (
    create_animated_cell,
)

from src.workflow_animation import (
    create_workflow_animation,
)

from src.simulator import (
    ElectrocatalystSimulator,
    FEATURE_NAMES,
)

from src.autonomous_lab import (
    run_campaign,
    STRATEGIES,
)

from src.doe import METHODS

from src.database import (
    connect_database,
    initialize_database,
    record_experiment,
    get_experiment_log,
    get_campaigns,
    get_artifacts,
    load_artifact,
    verify_database,
)


# ==================================================
# APPLICATION CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="AEM-Catalyst AI",
    page_icon="⚗️",
    layout="wide",
)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DATABASE = ROOT / "data" / "aem_catalyst.db"

OBJECTIVES = [
    "overpotential_mV",
    "tafel_slope_mV_dec",
    "degradation_mV_h",
]

LABELS = {
    "overpotential_mV": "Overpotential (mV)",
    "tafel_slope_mV_dec": "Tafel slope (mV/dec)",
    "degradation_mV_h": "Degradation (mV/h)",
}

px.defaults.template = "plotly_white"
px.defaults.color_discrete_sequence = PALETTE

apply_studio_theme()


# ==================================================
# REUSABLE UTILITIES
# ==================================================

def read_result(relative_path):

    path = RESULTS / relative_path

    if path.exists():
        return pd.read_csv(path)

    return pd.DataFrame()


def show_data(df, filename, key):

    if df.empty:

        st.info("No records available.")
        return

    st.dataframe(
        df,
        hide_index=True,
        width="stretch",
    )

    st.download_button(
        "Download CSV",
        df.to_csv(index=False),
        file_name=filename,
        mime="text/csv",
        key=key,
    )


def show_chart(fig, key, custom_3d=False):

    if not custom_3d:

        fig.update_layout(
            template="plotly_white",
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#F8FBFA",
            font=dict(
                color="#234E4A",
                size=13,
            ),
            colorway=PALETTE,
            margin=dict(
                l=30,
                r=30,
                t=55,
                b=35,
            ),
        )

    st.plotly_chart(
        fig,
        width="stretch",
        theme=None,
        key=key,
        config={
            "displaylogo": False,
        },
    )


def result_browser(folder, key):

    path = RESULTS / folder

    figures = sorted(path.rglob("*.png"))
    tables = sorted(path.rglob("*.csv"))

    figure_tab, data_tab = st.tabs([
        "Scientific figures",
        "Result data",
    ])

    with figure_tab:

        if figures:

            selected = st.selectbox(
                "Choose a scientific figure",
                figures,
                format_func=lambda p: p.name,
                key=f"figure_{key}",
            )

            st.image(
                str(selected),
                width="stretch",
            )

            st.download_button(
                "Download figure",
                selected.read_bytes(),
                file_name=selected.name,
                mime="image/png",
                key=f"download_figure_{key}",
            )

        else:

            st.info("No figures generated yet.")

    with data_tab:

        if tables:

            selected = st.selectbox(
                "Choose a result dataset",
                tables,
                format_func=lambda p: p.name,
                key=f"table_{key}",
            )

            show_data(
                pd.read_csv(selected),
                selected.name,
                f"download_table_{key}",
            )

        else:

            st.info("No result datasets available.")


# ==================================================
# SIDEBAR NAVIGATION
# ==================================================

with st.sidebar:

    st.title("AEM-Catalyst AI")

    st.caption(
        "Virtual Self-Driving Laboratory"
    )

    page = st.radio(
        "Research workspace",
        [
            "Research Overview",
            "Catalyst Design Studio",
            "Autonomous Laboratory",
            "Pareto Decision Studio",
            "Scientific Analytics",
            "Digital Lab Notebook",
        ],
    )

    st.divider()

    st.markdown("**Research system**")

    st.caption(
        "Ni–Mo HER · Ni–Fe–Co OER · AEMWE"
    )

    st.info("Synthetic research data only")


# ==================================================
# 1. RESEARCH OVERVIEW
# ==================================================

if page == "Research Overview":

    research_hero()

    budget_data = read_result(
        "budget_analysis/budget_summary.csv"
    )

    a, b, c, d = st.columns(4)

    if not budget_data.empty:

        a.metric(
            "Largest candidate pool",
            f"{int(budget_data['candidate_pool'].max()):,}",
        )

        b.metric(
            "Minimum pool utilization",
            f"{budget_data['utilization_percent'].min():.1f}%",
        )

        c.metric(
            "Benchmark campaigns",
            int(budget_data["runs"].sum()),
        )

        d.metric(
            "Scientific objectives",
            3,
        )

    else:

        a.metric("Catalyst system", "Ni–Fe–Co")
        b.metric("Data source", "Synthetic")
        c.metric("Model", "GP")
        d.metric("Scientific objectives", 3)

    # Interactive electrolyzer

    st.subheader(
        "AEM Water Electrolysis Studio"
    )

    st.caption(
        "Explore HER and OER catalyst selection, "
        "molecular transport and estimated "
        "full-cell performance."
    )

    embed_html(
        create_animated_cell(),
        height=1400,
        scrolling=True,
    )

    st.caption(
        "Simulation-based research prototype. "
        "All catalyst responses and full-cell "
        "performance estimates are synthetic."
    )

    # Animated autonomous research workflow

    st.subheader(
        "Autonomous research workflow"
    )

    embed_html(
        create_workflow_animation(),
        height=690,
        scrolling=True,
    )

    # Experimental resource efficiency

        # Interactive experimental resource efficiency

    if not budget_data.empty:

        import plotly.graph_objects as go

        st.subheader(
            "Experimental Resource Efficiency"
        )

        st.caption(
            "Compare AI experiment-selection strategies "
            "across candidate pools and experimental budgets. "
            "Lower mean regret indicates better optimization."
        )

        pools = sorted(
            budget_data["candidate_pool"]
            .dropna()
            .unique()
            .tolist()
        )

        default_pool = (
            1000 if 1000 in pools else pools[0]
        )

        strategy_names = {
            "ei": "Expected Improvement",
            "uncertainty": "Active Learning",
            "random": "Random Screening",
        }

        strategy_colors = {
            "ei": "#389D87",
            "uncertainty": "#6F9FC7",
            "random": "#A18BCF",
        }

        fig = go.Figure()

        trace_pools = []

        for pool in pools:

            pool_data = budget_data[
                budget_data["candidate_pool"] == pool
            ]

            for strategy, group in pool_data.groupby(
                "strategy"
            ):

                group = group.sort_values(
                    "total_experiments"
                )

                fig.add_trace(
                    go.Scatter(

                        x=group["total_experiments"],

                        y=group["mean_regret_mV"],

                        name=strategy_names.get(
                            strategy, strategy
                        ),

                        mode="lines+markers",

                        line=dict(
                            color=strategy_colors.get(
                                strategy, "#719F94"
                            ),
                            width=3,
                        ),

                        marker=dict(size=9),

                        visible=(pool == default_pool),

                        hovertemplate=(
                            "Experiments: %{x}"
                            "<br>Mean regret: %{y:.2f} mV"
                            "<extra>%{fullData.name}</extra>"
                        ),
                    )
                )

                trace_pools.append(pool)

        # Candidate pool dropdown

        buttons = []

        for pool in pools:

            buttons.append({

                "label": f"{int(pool):,} candidates",

                "method": "update",

                "args": [{
                    "visible": [
                        trace_pool == pool
                        for trace_pool in trace_pools
                    ]
                }],
            })

        fig.update_layout(

            height=440,

            xaxis_title="Experimental budget",

            yaxis_title="Mean regret (mV)",

            legend_title_text="Selection strategy",

            hovermode="x unified",

            updatemenus=[{

                "buttons": buttons,

                "direction": "down",

                "active": pools.index(default_pool),

                "x": 0,

                "y": 1.12,

                "showactive": True,

            }],
        )

        show_chart(
            fig,
            "overview_efficiency",
        )


# ==================================================
# 2. CATALYST DESIGN STUDIO
# ==================================================

elif page == "Catalyst Design Studio":

    st.html("""
        <div style="
            background:linear-gradient(
                110deg, #DDF3E8, #E2F0FA, #EBE4F8
            );
            padding:26px 30px;
            border-radius:22px;
            margin-bottom:18px;
        ">

            <h1 style="margin:0 0 8px;">
                Catalyst Studio
            </h1>

            <p style="margin:0; color:#526963;">
                Design and evaluate electrocatalysts
                for sustainable hydrogen production.
            </p>

        </div>
    """)

    controls, visual = st.columns([
        1.05, 1.15
    ])

    # ----------------------------------------------
    # Catalyst composition and synthesis
    # ----------------------------------------------

    with controls:

        with st.container(border=True):

            st.subheader(
                "Catalyst composition"
            )

            a, b = st.columns(2)

            with a:

                ni = st.slider(
                    "Nickel (%)",
                    0,
                    100,
                    55,
                )

            with b:

                if ni < 100:

                    fe = st.slider(
                        "Iron (%)",
                        0,
                        100 - ni,
                        min(30, 100 - ni),
                    )

                else:

                    fe = 0

                    st.caption("Iron: 0%")

            co = 100 - ni - fe

            st.caption(
                f"Cobalt: {co}% · "
                "Automatically balanced"
            )

            st.divider()

            st.subheader(
                "Synthesis conditions"
            )

            a, b = st.columns(2)

            temperature = a.number_input(
                "Temperature (°C)",
                min_value=100,
                max_value=200,
                value=160,
                step=5,
            )

            duration = b.number_input(
                "Duration (h)",
                min_value=2.0,
                max_value=12.0,
                value=6.0,
                step=0.5,
            )

            loading = st.number_input(
                "Catalyst loading (mg/cm²)",
                min_value=0.2,
                max_value=2.0,
                value=1.2,
                step=0.1,
            )

            features = {
                "ni_fraction": ni / 100,
                "fe_fraction": fe / 100,
                "co_fraction": co / 100,
                "temperature": float(temperature),
                "duration": float(duration),
                "loading": float(loading),
            }

            configuration = tuple(
                features[name]
                for name in FEATURE_NAMES
            )

            if st.button(
                "Run virtual experiment",
                type="primary",
                width="stretch",
            ):

                simulator = ElectrocatalystSimulator(
                    noise_std=0.0,
                    seed=42,
                )

                response = simulator.evaluate(
                    configuration,
                    noisy=False,
                )

                st.session_state["studio_result"] = {
                    "configuration": configuration,
                    "inputs": features,
                    "responses": response,
                    "id": uuid4().hex[:12],
                    "saved": False,
                }

    # ----------------------------------------------
    # Interactive catalyst visualization
    # ----------------------------------------------

    with visual:

        with st.container(border=True):

            subscript = str.maketrans(
                "0123456789",
                "₀₁₂₃₄₅₆₇₈₉",
            )

            formula = (
                f"Ni{str(ni).translate(subscript)}"
                f"Fe{str(fe).translate(subscript)}"
                f"Co{str(co).translate(subscript)}"
            )

            st.subheader(formula)

            embed_html(
                catalyst_html(
                    ni / 100,
                    fe / 100,
                    co / 100,
                ),
                height=320,
                scrolling=False,
            )

            st.html(f"""

                <div style="
                    display:flex;
                    height:12px;
                    border-radius:12px;
                    overflow:hidden;
                    margin-bottom:16px;
                ">

                    <div style="
                        width:{ni}%;
                        background:#9CD6BE;
                    "></div>

                    <div style="
                        width:{fe}%;
                        background:#A8D8ED;
                    "></div>

                    <div style="
                        width:{co}%;
                        background:#C5B5E8;
                    "></div>

                </div>

                <div style="
                    display:grid;
                    grid-template-columns:
                        repeat(3, 1fr);
                    gap:10px;
                ">

                    <div style="
                        background:#E0F3E9;
                        padding:12px;
                        border-radius:12px;
                        color:#234E4A;
                    ">

                        <small>Nickel</small>

                        <h2 style="margin:5px 0;">
                            {ni}%
                        </h2>

                    </div>

                    <div style="
                        background:#E1F0FA;
                        padding:12px;
                        border-radius:12px;
                        color:#234E4A;
                    ">

                        <small>Iron</small>

                        <h2 style="margin:5px 0;">
                            {fe}%
                        </h2>

                    </div>

                    <div style="
                        background:#EDE6F9;
                        padding:12px;
                        border-radius:12px;
                        color:#234E4A;
                    ">

                        <small>Cobalt</small>

                        <h2 style="margin:5px 0;">
                            {co}%
                        </h2>

                    </div>

                </div>

            """)

            st.caption(
                "Illustrative catalyst composition "
                "model. Not a crystallographic "
                "structure."
            )

    # ----------------------------------------------
    # Virtual experiment results
    # ----------------------------------------------

    result = st.session_state.get(
        "studio_result"
    )

    if (
        result
        and result["configuration"] == configuration
    ):

        st.subheader(
            "Performance results"
        )

        response = result["responses"]

        a, b, c = st.columns(3)

        a.metric(
            "OER overpotential",
            f"{response['overpotential_mV']:.2f} mV",
        )

        b.metric(
            "Tafel slope",
            f"{response['tafel_slope_mV_dec']:.2f} mV/dec",
        )

        c.metric(
            "Degradation rate",
            f"{response['degradation_mV_h']:.3f} mV/h",
        )

        if st.button(
            "Save to laboratory notebook",
            disabled=result["saved"],
        ):

            with closing(
                connect_database(DATABASE)
            ) as conn:

                initialize_database(conn)

                number = conn.execute(
                    """
                    SELECT COALESCE(
                        MAX(e.experiment_number), 0
                    ) + 1
                    FROM experiment_log e
                    JOIN campaigns c
                        ON e.campaign_id = c.campaign_id
                    WHERE c.campaign_name = ?
                    """,
                    ("studio_experiments",),
                ).fetchone()[0]

                record_experiment(
                    connection=conn,
                    campaign_name="studio_experiments",
                    candidate_id=result["id"],
                    experiment_number=number,
                    strategy="manual_design",
                    inputs=result["inputs"],
                    responses=response,
                    seed=42,
                )

            result["saved"] = True

            st.rerun()

        if result["saved"]:

            st.success(
                "Experiment saved to laboratory "
                "notebook."
            )

        show_data(
            pd.DataFrame([{
                **features,
                **response,
                "data_origin": "synthetic",
            }]),
            "virtual_experiment.csv",
            "virtual_export",
        )

    else:

        st.info(
            "Configure a catalyst and run a virtual "
            "experiment to view its performance."
        )

    st.caption(
        "All electrochemical responses are simulated."
    )


# ==================================================
# 3. AUTONOMOUS LABORATORY
# ==================================================

elif page == "Autonomous Laboratory":

    st.title(
        "Autonomous Laboratory"
    )

    st.markdown(
        "Configure and execute a computational "
        "optimization campaign using the "
        "existing AI engine."
    )

    # Campaign configuration

    with st.form("campaign_configuration"):

        a, b, c = st.columns(3)

        pool = a.selectbox(
            "Candidate pool",
            [
                50,
                100,
                500,
                1000,
                5000,
                10000,
            ],
            index=3,
        )

        initial = b.number_input(
            "Initial DoE experiments",
            min_value=2,
            max_value=200,
            value=25,
        )

        budget = c.number_input(
            "Total experimental budget",
            min_value=2,
            max_value=500,
            value=50,
        )

        a, b, c = st.columns(3)

        strategy = a.selectbox(
            "Selection strategy",
            STRATEGIES,
            format_func=lambda x: {
                "ei":
                    "Expected Improvement",
                "pi":
                    "Probability of Improvement",
                "lcb":
                    "Lower Confidence Bound",
                "ts":
                    "Thompson Sampling",
                "uncertainty":
                    "Uncertainty sampling",
                "diversity":
                    "Diversity sampling",
                "hybrid":
                    "Hybrid Active Learning",
                "random":
                    "Random baseline",
            }.get(x, x),
        )

        doe = b.selectbox(
            "Initial experimental design",
            METHODS,
            index=METHODS.index("lhs"),
        )

        noise = c.slider(
            "Measurement noise (mV)",
            0.0,
            10.0,
            3.0,
            0.5,
        )

        seed = st.number_input(
            "Random seed",
            min_value=0,
            max_value=100000,
            value=42,
        )

        submitted = st.form_submit_button(
            "Start autonomous campaign",
            type="primary",
            width="stretch",
        )

    # Run autonomous campaign

    if submitted:

        if not 2 <= initial <= budget <= pool:

            st.error(
                "Initial experiments must not exceed "
                "the budget or candidate pool."
            )

        elif (
            strategy == "ts"
            and budget > initial
            and pool - initial > 2000
        ):

            st.error(
                "Choose a smaller candidate pool "
                "for exact Thompson Sampling."
            )

        else:

            try:

                with st.spinner(
                    "AI is selecting experiments and "
                    "updating its surrogate model..."
                ):

                    history, summary = run_campaign(
                        n_samples=int(pool),
                        n_initial=int(initial),
                        budget=int(budget),
                        strategy=strategy,
                        doe_method=doe,
                        seed=int(seed),
                        noise_std=float(noise),
                        verbose=False,
                    )

                st.session_state["live_campaign"] = {
                    "history": history,
                    "summary": summary,
                }

                st.success(
                    "Autonomous campaign completed."
                )

            except Exception as error:

                st.error(
                    f"Campaign failed: {error}"
                )

    # Campaign results

    campaign = st.session_state.get(
        "live_campaign"
    )

    if campaign is not None:

        history = campaign["history"]
        summary = campaign["summary"]

        st.caption(
            "Latest completed campaign · "
            f"{summary['strategy'].upper()} · "
            f"Seed {summary['seed']}"
        )

        a, b, c, d = st.columns(4)

        a.metric(
            "Experiments",
            summary["total_experiments"],
        )

        b.metric(
            "Best overpotential",
            f"{summary['final_best_mV']:.2f} mV",
        )

        c.metric(
            "Improvement",
            f"{summary['improvement_percent']:.2f}%",
        )

        d.metric(
            "Pool evaluated",
            f"{summary['experimental_utilization_percent']:.1f}%",
        )

        convergence, composition, decisions = st.tabs([
            "Optimization convergence",
            "Composition discovery",
            "AI decision inspector",
        ])

        # Bayesian optimization convergence

        with convergence:

            fig = px.line(
                history,
                x="experiment",
                y="best_observed_mV",
                markers=True,
                labels={
                    "experiment":
                        "Experiment number",
                    "best_observed_mV":
                        "Best observed overpotential (mV)",
                },
            )

            fig.add_scatter(
                x=history["experiment"],
                y=history["overpotential_mV"],
                mode="markers",
                name="Synthetic observations",
                marker=dict(
                    color="#907AC1",
                    opacity=0.45,
                ),
            )

            fig.add_vline(
                x=summary["initial_experiments"],
                line_dash="dash",
                line_color="#D58D6C",
            )

            show_chart(
                fig,
                "live_convergence",
            )

        # Chemical composition exploration

        with composition:

            fig = px.scatter_ternary(
                history,
                a="ni_fraction",
                b="fe_fraction",
                c="co_fraction",
                color="overpotential_mV",
                hover_data=[
                    "candidate_id",
                    "experiment",
                    "stage",
                ],
                color_continuous_scale="Teal",
                labels={
                    "ni_fraction": "Ni",
                    "fe_fraction": "Fe",
                    "co_fraction": "Co",
                    **LABELS,
                },
            )

            show_chart(
                fig,
                "live_compositions",
            )

        # AI decision inspector

        with decisions:

            adaptive = history[
                history["stage"] == "autonomous"
            ]

            if not adaptive.empty:

                experiment = st.selectbox(
                    "Inspect an autonomous experiment",
                    adaptive["experiment"].tolist(),
                )

                row = adaptive.loc[
                    adaptive["experiment"] == experiment
                ].iloc[0]

                a, b, c = st.columns(3)

                a.metric(
                    "GP prediction before evaluation",
                    f"{row['predicted_mV']:.2f} mV",
                )

                b.metric(
                    "Predictive uncertainty",
                    f"{row['uncertainty_mV']:.2f} mV",
                )

                c.metric(
                    "Simulated measurement",
                    f"{row['overpotential_mV']:.2f} mV",
                )

                st.dataframe(
                    row[FEATURE_NAMES].to_frame(
                        "Value"
                    ),
                    width="stretch",
                )

            else:

                st.info(
                    "No adaptive experiments "
                    "in this run."
                )

        st.subheader(
            "Campaign history"
        )

        show_data(
            history,
            "autonomous_campaign.csv",
            "campaign_download",
        )

        st.download_button(
            "Download campaign summary",
            pd.DataFrame([summary]).to_csv(
                index=False
            ),
            file_name="campaign_summary.csv",
            mime="text/csv",
        )


# ==================================================
# 4. PARETO DECISION STUDIO
# ==================================================

elif page == "Pareto Decision Studio":

    st.title(
        "Pareto Decision Studio"
    )

    pareto = read_result(
        "multi_objective/pareto_candidates.csv"
    )

    if pareto.empty:

        st.info(
            "Run python -m src.multi_objective first."
        )

    else:

        st.markdown(
            "Select a compromise candidate from the "
            "evaluated Pareto set using research "
            "preferences."
        )

        a, b, c = st.columns(3)

        activity = a.slider(
            "Activity importance",
            0, 100, 30,
        )

        kinetics = b.slider(
            "Kinetics importance",
            0, 100, 20,
        )

        stability = c.slider(
            "Stability importance",
            0, 100, 50,
        )

        weights = np.array(
            [
                activity,
                kinetics,
                stability,
            ],
            dtype=float,
        )

        if weights.sum() == 0:

            st.warning(
                "Choose at least one "
                "nonzero preference."
            )

        else:

            weights /= weights.sum()

            values = pareto[
                OBJECTIVES
            ].to_numpy()

            scale = np.maximum(
                np.ptp(values, axis=0),
                1e-12,
            )

            normalized = (
                values - values.min(axis=0)
            ) / scale

            distance = np.sqrt(
                np.sum(
                    weights * normalized**2,
                    axis=1,
                )
            )

            display = pareto.copy()

            display["preference_score"] = distance
            display["Category"] = "Pareto candidate"

            best_index = display[
                "preference_score"
            ].idxmin()

            display.loc[
                best_index,
                "Category",
            ] = "Selected compromise"

            best = display.loc[best_index]

            a, b, c, d = st.columns(4)

            a.metric(
                "Selected candidate",
                int(best["candidate_id"]),
            )

            b.metric(
                "Overpotential",
                f"{best[OBJECTIVES[0]]:.2f} mV",
            )

            c.metric(
                "Tafel slope",
                f"{best[OBJECTIVES[1]]:.2f} mV/dec",
            )

            d.metric(
                "Degradation",
                f"{best[OBJECTIVES[2]]:.3f} mV/h",
            )

            fig = px.scatter_3d(
                display,
                x=OBJECTIVES[0],
                y=OBJECTIVES[1],
                z=OBJECTIVES[2],
                color="Category",
                hover_data=[
                    "candidate_id",
                    "preference_score",
                ],
                labels=LABELS,
                color_discrete_map={
                    "Pareto candidate":
                        "#9CD6BE",
                    "Selected compromise":
                        "#D58D6C",
                },
            )

            fig.update_traces(
                marker=dict(size=8)
            )

            fig.update_layout(
                height=650
            )

            show_chart(
                fig,
                "pareto_3d",
            )

            show_data(
                display.sort_values(
                    "preference_score"
                ),
                "preference_ranked_catalysts.csv",
                "pareto_export",
            )

    st.caption(
        "Preference-based selection changes the "
        "recommended candidate, not the existing "
        "Pareto set. These are synthetic "
        "performance estimates."
    )


# ==================================================
# 5. SCIENTIFIC ANALYTICS
# ==================================================

elif page == "Scientific Analytics":

    st.title(
        "Scientific Analytics"
    )

    studies = {

        "Exploratory data analysis":
            "figures",

        "Design of Experiments":
            "doe",

        "Gaussian Process Regression":
            "gp",

        "Bayesian Optimization":
            "bo",

        "Active Learning":
            "active_learning",

        "Autonomous campaign archive":
            "autonomous",

        "Scientific benchmarking":
            "benchmark",

        "Multi-objective optimization":
            "multi_objective",

        "Uncertainty calibration":
            "calibration",

        "Sensitivity analysis":
            "sensitivity",

        "Budget and scalability":
            "budget_analysis",
    }

    selected = st.selectbox(
        "Select research study",
        list(studies),
    )

    result_browser(
        studies[selected],
        "analytics",
    )


# ==================================================
# 6. DIGITAL LABORATORY NOTEBOOK
# ==================================================

elif page == "Digital Lab Notebook":

    st.title(
        "Digital Laboratory Notebook"
    )

    with closing(
        connect_database(DATABASE)
    ) as conn:

        initialize_database(conn)

        experiments = get_experiment_log(conn)
        campaigns = get_campaigns(conn)
        artifacts = get_artifacts(conn)

        a, b, c = st.columns(3)

        a.metric(
            "Saved studio experiments",
            len(experiments),
        )

        b.metric(
            "Registered result groups",
            len(campaigns),
        )

        c.metric(
            "Scientific artifacts",
            len(artifacts),
        )

        notebook, archive, integrity = st.tabs([
            "Virtual experiments",
            "Research archive",
            "Database integrity",
        ])

        # Virtual experiment records

        with notebook:

            show_data(
                experiments,
                "laboratory_notebook.csv",
                "notebook_export",
            )

        # Archived research data

        with archive:

            if not artifacts.empty:

                source = st.selectbox(
                    "Select archived scientific results",
                    artifacts["source_path"].tolist(),
                )

                show_data(
                    load_artifact(conn, source),
                    Path(source).name,
                    "archive_download",
                )

            else:

                st.info(
                    "Import your scientific results "
                    "using python -m src.database."
                )

        # Database integrity verification

        with integrity:

            st.json(
                verify_database(conn)
            )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "AEM-Catalyst AI · Virtual Self-Driving Laboratory "
    "· Scientific Machine Learning · Synthetic Data"
)