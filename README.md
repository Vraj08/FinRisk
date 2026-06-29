# FinRisk Nexus

**Made by [Vraj Patel](https://www.linkedin.com/in/vraj-patel-585902235)**  
AI/ML financial risk intelligence workspace for equity risk scoring, SEC filing retrieval, and analyst-grade decision support.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-risk_scoring-FF6600?style=flat-square)
![LangChain](https://img.shields.io/badge/LangChain-filing_RAG-1C3C3C?style=flat-square)
![ChromaDB](https://img.shields.io/badge/ChromaDB-vector_memory-5B4BFF?style=flat-square)
![DuckDB](https://img.shields.io/badge/DuckDB-analytics_warehouse-FFF000?style=flat-square)
![MLflow](https://img.shields.io/badge/MLflow-model_tracking-0194E2?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-interactive_UI-FF4B4B?style=flat-square)

## Project Identity

FinRisk Nexus is a full-stack AI/ML risk analytics system designed around the workflow of a financial analyst: screen a portfolio, identify risk concentration, inspect a single equity, and ask filing-grounded questions with source evidence.

The project combines:

| Layer | What it contributes |
| --- | --- |
| Market data warehouse | Five years of OHLCV history organized in DuckDB |
| Feature engineering | Rolling volatility, moving averages, return momentum, and relative-price signals |
| Risk model | XGBoost classifier trained to score next-day downside-risk probability |
| Retrieval system | ChromaDB vector memory over SEC 10-K filing excerpts |
| AI analyst | Groq-hosted Llama 3.1 with LangChain retrieval and citation-first prompting |
| UI | Streamlit cockpit with dark/light mode, risk scorecards, charts, and evidence views |

Live demo: [financial-risk-copilot.streamlit.app](https://financial-risk-copilot.streamlit.app)

## Why This Project Is Different

This is not just a dashboard. It is a compact financial AI system that shows how Vraj Patel approaches applied ML work: measurable data pipelines, explainable model outputs, source-grounded generation, and a product-like interface.

The app is intentionally built around three workflows:

| Workflow | User question it answers | Engineering value |
| --- | --- | --- |
| Risk Dashboard | Which tracked equities look most risky right now? | Fast portfolio triage with model scores |
| AI Risk Analyst | What do company filings say about risk exposure? | Retrieval-grounded qualitative analysis |
| Equity Lens | What is happening inside one ticker's risk profile? | Single-name review with price, risk, volatility, and return views |

## Measured Project Snapshot

These are repository-level metrics from local artifacts, notebooks, and MLflow outputs.

| Area | Metric | Value |
| --- | ---: | --- |
| Market universe | Curated tracked equities | 10 tickers |
| Market warehouse | Daily OHLCV records | 15,090 rows |
| Feature table | Rolling-risk feature records | 15,080 rows |
| Modeling dataset | Labeled observations | 15,010 rows |
| Train split | Time-ordered training set | 12,008 rows |
| Test split | Time-ordered holdout set | 3,002 rows |
| SEC corpus | Indexed 10-K filings | 30 filings |
| Filing extraction | Text retained per filing | 50,000 characters |
| Vector memory | RAG chunks created | 1,982 chunks |
| Retrieval depth | Similarity search | Top 5 chunks |
| Model tracking | Logged ROC-AUC | 0.67993 |
| Holdout accuracy | Classification accuracy | 92% |
| Weighted F1 | Holdout weighted average | 0.89 |

## Latest Risk Output

Latest warehouse date: `2024-12-27`

| Ticker | Latest close | Risk score | Category | 30D volatility |
| --- | ---: | ---: | --- | ---: |
| MSFT | 426.40 | 0.2428 | Low Risk | 12.4406 |
| AAPL | 254.20 | 0.3185 | Medium Risk | 10.2797 |
| AMZN | 223.75 | 0.2799 | Low Risk | 11.4006 |
| WMT | 90.79 | 0.3239 | Medium Risk | 3.4207 |
| TSLA | 431.66 | 0.8228 | High Risk | 49.8999 |
| JPM | 235.11 | 0.1419 | Low Risk | 4.5865 |
| BAC | 43.09 | 0.1816 | Low Risk | 1.1338 |
| GS | 561.70 | 0.1622 | Low Risk | 13.7357 |
| XOM | 102.03 | 0.1271 | Low Risk | 5.3936 |
| JNJ | 140.00 | 0.0623 | Low Risk | 3.8118 |

Distribution: 1 high-risk equity, 2 medium-risk equities, and 7 low-risk equities.

## Architecture

```mermaid
flowchart LR
    A[Yahoo Finance OHLCV] --> B[DuckDB warehouse]
    B --> C[Rolling feature engineering]
    C --> D[XGBoost risk classifier]
    D --> E[Risk scores table]

    F[SEC EDGAR 10-K filings] --> G[Filing text extraction]
    G --> H[Chunking and embeddings]
    H --> I[ChromaDB vector memory]
    I --> J[LangChain retrieval chain]

    E --> K[FinRisk Nexus Streamlit app]
    J --> K
    K --> L[Dashboard]
    K --> M[AI Risk Analyst]
    K --> N[Equity Lens]
```

## Machine Learning Model Card

| Item | Implementation |
| --- | --- |
| Objective | Predict whether a ticker experiences next-day return below `-2%` |
| Model | XGBoost binary classifier |
| Validation | Time-ordered 80/20 split to reduce look-ahead leakage |
| Tracking | MLflow run with parameters, metrics, and model artifacts |
| Features | `daily_return`, `volatility_30d`, `volatility_7d`, `return_7d`, `price_vs_ma7`, `price_vs_ma30`, `volume_change`, `close`, `volume` |
| Top drivers | `volatility_30d`, `price_vs_ma30`, `daily_return`, `volatility_7d` |
| Artifacts | `models/xgboost_risk_model.pkl`, `models/scaler.pkl`, `mlruns/` |

### Holdout Performance

| Class | Precision | Recall | F1-score | Support |
| --- | ---: | ---: | ---: | ---: |
| Low Risk | 0.93 | 0.99 | 0.96 | 2,780 |
| High Risk | 0.27 | 0.05 | 0.08 | 222 |
| Weighted average | 0.88 | 0.92 | 0.89 | 3,002 |

The model is strongest as a conservative ranking signal. Because high-risk events are sparse, production hardening should add threshold tuning, PR-AUC, calibration curves, richer features, and cost-sensitive evaluation.

## Retrieval And AI Analyst Card

| Component | Implementation |
| --- | --- |
| Corpus | 30 SEC 10-K filings across the tracked universe |
| Chunking | 1,000-character chunks with 200-character overlap |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` |
| Vector store | ChromaDB persisted under `data/chroma_db/` |
| Retrieval | Similarity search with `k=5` |
| LLM | Groq-hosted Llama 3.1 8B instant |
| Guardrail | Prompt requires ticker/date citation and clear uncertainty when context is insufficient |

The retrieval layer is designed to make the app more than a score display. It lets the analyst connect model risk signals to filing language around supply chains, credit exposure, inflation, margin pressure, liquidity, regulation, and operating uncertainty.

## AI/ML Engineering Positioning

This project aligns with Vraj Patel's AI/ML background in financial intelligence, RAG systems, production data pipelines, model validation, and MLOps.

| Professional signal | Resume-backed metric |
| --- | ---: |
| Agentic financial investigation workflows | 36% operational efficiency improvement |
| RAG-based investment intelligence retrieval | 7% retrieval accuracy improvement |
| Transformer/NLP financial automation | 35% manual effort reduction |
| Reusable feature and embedding pipelines | 22% model retraining effort reduction |
| Graph-based risk prediction validation | 0.92 F1-score and 94% precision |
| Production market-data pipelines | 5M+ daily event streams processed |

These are professional experience metrics. Repository benchmark metrics are reported separately in the project snapshot above.

## Technical Stack

| Layer | Tools |
| --- | --- |
| Data ingestion | `yfinance`, `sec-edgar-downloader`, `pandas` |
| Warehouse | `DuckDB` |
| Feature engineering | SQL window functions, rolling returns, volatility, moving averages |
| Modeling | `XGBoost`, `scikit-learn`, `StandardScaler` |
| Tracking | `MLflow` |
| Retrieval | `LangChain`, `ChromaDB`, HuggingFace embeddings |
| LLM inference | `Groq`, Llama 3.1 8B |
| Frontend | `Streamlit`, `Plotly` |

## Repository Structure

```text
financial-risk-copilot/
|-- asset/
|   `-- dashboard.png
|-- data/
|   |-- financial_warehouse.duckdb
|   |-- chroma_db/
|   `-- processed/
|       `-- sec_text/
|-- mlruns/
|-- models/
|   |-- scaler.pkl
|   `-- xgboost_risk_model.pkl
|-- notebook/
|   |-- 01_data_ingestion.ipynb
|   |-- 02_sec_filings_ingestion.ipynb
|   |-- 03_rag_pipeline.ipynb
|   `-- 04_risk_scoring_model.ipynb
|-- sec-edgar-filings/
|-- src/
|   `-- api/
|       `-- app.py
|-- requirements.txt
`-- README.md
```

## Run Locally

```bash
git clone <repo-url>
cd financial-risk-copilot

conda create -n finrisk python=3.11 -y
conda activate finrisk

pip install -r requirements.txt
```

Create a repo-root `.env` file:

```bash
GROQ_API_KEY=<groq-api-key>
SEC_EDGAR_EMAIL=<contact-email-for-sec-edgar>
HF_TOKEN=<optional-huggingface-token>
```

Rebuild artifacts by running notebooks in order:

```text
01_data_ingestion.ipynb
02_sec_filings_ingestion.ipynb
03_rag_pipeline.ipynb
04_risk_scoring_model.ipynb
```

Launch the app:

```bash
streamlit run src/api/app.py
```

## Analyst Question Starters

```text
Trace Tesla's battery, pricing, and supply-chain risk themes.
Compare JPMorgan credit controls against Bank of America disclosures.
Which filings flag inflation, rates, or margin pressure most clearly?
Where does Apple disclose supply-chain concentration risk?
Compare Amazon and Microsoft risk language across recent filings.
```

## Robustness Roadmap

| Upgrade | Why it matters | Expected impact |
| --- | --- | --- |
| Add PR-AUC and calibration metrics | Accuracy is inflated by class imbalance | Better risk-threshold selection |
| Tune decision threshold by cost function | Risk alerts have asymmetric costs | More useful high-risk flags |
| Add ticker-aware retrieval filters | Prevents irrelevant filing chunks | Higher citation precision |
| Add reranking after vector search | Improves context quality for broad questions | Stronger answer relevance |
| Add SHAP explanations | Makes model drivers auditable | Better model governance |
| Add scheduled ingestion | Keeps prices and filings current | Production-like refresh workflow |
| Add drift monitoring | Tracks changing volatility regimes | Safer deployment lifecycle |

## Limitations

| Limitation | Current state | Production direction |
| --- | --- | --- |
| Universe size | 10 tracked equities | Dynamic ticker onboarding and scheduled refresh |
| SEC parsing | First 50,000 characters per filing | Section-aware parsing for Item 1A, MD&A, notes, and controls |
| High-risk recall | 0.05 on holdout set | Threshold tuning, richer labels, resampling, and PR-AUC optimization |
| Retrieval quality | Top-5 vector similarity | Hybrid search, metadata filters, reranking, and answer evaluation |
| Deployment | Streamlit application | API-backed service with auth, observability, and CI/CD |

## Author And Copyright

**Vraj Nileshkumar Patel**  
AI/ML Engineer focused on financial risk intelligence, RAG systems, agentic workflows, MLOps, and production-scale data pipelines.

LinkedIn: [linkedin.com/in/vraj-patel-585902235](https://www.linkedin.com/in/vraj-patel-585902235)

Copyright (c) 2026 Vraj Patel. All rights reserved.
