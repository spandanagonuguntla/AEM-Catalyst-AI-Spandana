# AEM Catalyst AI

## Virtual Self-Driving Laboratory for Electrocatalyst Discovery

An independent scientific AI project exploring closed-loop experimental design and electrocatalyst optimisation for anion-exchange-membrane (AEM) water electrolysis.

## Methodology

- Synthetic electrochemical data generation and catalyst performance simulation.
- Gaussian process regression for predictive modelling and uncertainty estimation.
- Bayesian optimisation and active learning for autonomous experimental selection.
- Multi-objective optimisation, experimental budget analysis and sensitivity analysis.
- SQLite-based campaign and experimental data management.
- Interactive Streamlit dashboard and automated workflow tests using pytest.

## Benchmark Results

| Experimental selection strategy | Mean best simulated overpotential |
|---|---:|
| Expected improvement | 268.10 mV |
| Lower confidence bound | 268.10 mV |
| Thompson sampling | 268.10 mV |
| Random selection | 279.40 mV |

Across three reported runs per strategy, expected improvement achieved a mean best simulated overpotential approximately 11.3 mV lower than random selection.

## Scientific Limitations

All results are derived from synthetic data. This project demonstrates computational experimental selection rather than experimentally validated catalyst discovery or physical robotic laboratory integration. The limited number of benchmark runs does not establish general algorithm superiority.

Future extensions include experimental data validation, scientific literature retrieval, LLM-based agent orchestration, and laboratory instrument integration.﻿
## Interactive Dashboard Gallery

Explore the virtual research platform, from catalyst design
and electrochemical performance estimation to autonomous
experiment selection and multi-objective optimization.

Click the screenshots to view them at full resolution.

| Research Overview | Catalyst Design Studio |
| :---: | :---: |
| [![Research Overview](assets/screenshots/research_overview.png)](assets/screenshots/research_overview.png) | [![Catalyst Studio](assets/screenshots/catalyst_studio.png)](assets/screenshots/catalyst_studio.png) |
| **Autonomous Laboratory** | **Pareto Decision Studio** |
| [![Autonomous Laboratory](assets/screenshots/autonomous_lab_dashboard.png)](assets/screenshots/autonomous_lab_dashboard.png) | [![Pareto Studio](assets/screenshots/pareto_studio.png)](assets/screenshots/pareto_studio.png) |

*All scientific results shown are based on synthetic data.*

