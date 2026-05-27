# FraudGuard AI (Prototype)

A conceptual machine learning pipeline designed to detect fraudulent financial transactions using federated learning and Generative AI for contextual risk profiling. 

## Architecture Overview

This project bridges traditional machine learning with modern LLM capabilities, prioritizing data privacy through federated architecture. It is broken down into three core phases:

1. **The Detection Engine (XGBoost):** Processing synthetic financial logs (inspired by the PaySim dataset) to engineer features and classify anomalies.
2. **Federated Learning Simulation (Flower):** Utilizing the `flwr` framework to simulate distributed model training across multiple clients, ensuring that raw transactional data never leaves the local node.
3. **Contextual Risk Profiler (Local LLM):** Passing flagged, high-risk transactions to a local open-source LLM (e.g., Qwen) to generate human-readable security profiles and natural language explanations for the anomaly.

## Tech Stack
* **Data Processing:** Python, Pandas, NumPy
* **Machine Learning:** XGBoost, scikit-learn
* **Distributed Systems:** Flower (`flwr`) Framework
* **Generative AI:** Local Open-Source LLM Agents

## Repository Structure
```text
├── data/                  # Local dataset storage (ignored in git)
├── notebooks/             # Jupyter notebooks for EDA and feature engineering
├── src/
│   ├── data_pipeline.py     # Data cleaning and transformation
│   ├── federated_server.py  # Central aggregation node for federated learning
│   ├── federated_client.py  # Local training nodes
│   └── llm_profiler.py      # LLM integration for contextual risk summaries
├── requirements.txt
└── README.md 