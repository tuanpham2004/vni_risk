# VN-Risk AI — VN-Index Volatility Forecasting & Risk Analytics

**A Streamlit-based research platform for VN-Index volatility forecasting, model evaluation, and portfolio risk analysis.**

[![Python](https://img.shields.io/badge/Python-3.13-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Framework-Streamlit-red.svg)](https://streamlit.io/)
[![Status](https://img.shields.io/badge/Status-Active-success.svg)]()

**Live application:** [VN-Risk AI](https://tuanpham2004vnindex-risk.streamlit.app/)  
**Source code:** [GitHub Repository](https://github.com/tuanpham2004/vni_risk)

---

## 1. Overview

VN-Risk AI is an interactive research platform designed to analyze and forecast **VN-Index volatility** and support quantitative risk management.

The application combines traditional econometric models, Deep Learning models, and hybrid forecasting approaches. It provides a unified interface for exploring market data, comparing volatility forecasts, evaluating model performance, and estimating Value at Risk (VaR).

The system is built with Python and Streamlit, using pre-trained model artifacts and research results. It also includes an integrated research assistant with Offline and AI Beta modes.

### Key objectives

- Analyze historical VN-Index market behavior and volatility.
- Forecast next-session volatility using eight forecasting models.
- Compare econometric, Deep Learning, and hybrid approaches.
- Evaluate forecasting performance using statistical metrics and tests.
- Estimate and visualize Value at Risk.
- Provide an interactive research interface for exploring results.

> **Important:** VN-Risk AI is a research and analytical tool, not a trading system or investment recommendation service. Forecasts and risk estimates depend on the available data, saved model artifacts, and statistical assumptions.

---

## 2. Key Features

| Feature | Description |
|---|---|
| Market Analytics | Explore VN-Index price, volume, log returns, and volatility-related series |
| Volatility Forecasting | Generate next-session volatility forecasts using eight models |
| Historical Forecasts | Compare historical predictions with realized volatility on the Test period |
| Model Evaluation | Compare MSE, MAE, and Diebold–Mariano test results |
| Risk Management | Calculate and visualize VaR thresholds and historical violations |
| Extended Risk Charts | Extend risk-related time series beyond the original Test period using rolling inference |
| Hybrid Analysis | Compare volatility target, econometric baseline, and hybrid forecasts |
| Market Data Updates | Retrieve and append newly completed VN-Index sessions |
| Research Assistant | Ask questions using local research knowledge and analytical tools |
| Interactive Visualization | Explore time-series and model-comparison charts |

---

## 3. Application Modules

The application contains eight main modules.

### 3.1. Overview

Provides a high-level summary of VN-Index market conditions.

- Market overview and key indicators.
- Historical index development.
- Interactive date-range controls.
- Charts that support zooming and navigation.

### 3.2. Market

Provides detailed exploration of historical market data.

Available time series include:

- VN-Index Close.
- Trading Volume.
- Log Return.
- Sigma Target / volatility proxy.

The charts support synchronized exploration, zooming, and historical date navigation.

### 3.3. Methodology

Presents the research methodology, including the data, forecasting framework, model families, and analytical approach used in the project.

### 3.4. Forecast T+1

Displays next-session volatility forecasts from eight models.

Users can:

- Compare predicted volatility across models.
- Examine model-specific forecasts.
- Review the latest forecast results.
- Explore the saved Test cutoff forecast history.

### 3.5. Historical Forecast

Compares predicted volatility against the realized volatility proxy over the original Test period.

The underlying Test dataset is retained while chart windows can be adjusted for easier visualization.

### 3.6. Risk Management

Provides portfolio risk analysis through Value at Risk.

Main functions:

- Historical VaR threshold visualization.
- Actual returns versus estimated VaR thresholds.
- Identification of VaR violations.
- Backtesting results.
- Comparison of volatility target, econometric baseline, and hybrid forecasts.

**Extended risk history:** The risk charts combine the original Test predictions with rolling out-of-sample forecasts for later market sessions. The original Test predictions remain unchanged and are retained for historical backtesting.

### 3.7. Model Evaluation

Provides quantitative comparison of model performance.

- MSE (Mean Squared Error).
- MAE (Mean Absolute Error).
- Diebold–Mariano (DM) test.
- Holm-adjusted p-values.

Results are read from saved evaluation artifacts rather than recalculated through model training.

### 3.8. Research Assistant

An integrated assistant for exploring the research methodology, model results, market data, and risk analysis.

Two operating modes are available:

**Offline Mode**
- Uses local Python logic and curated research knowledge.
- Retrieves information from local datasets and model artifacts.
- Can run saved-model inference and calculate VaR.
- Does not require an external LLM service or API token.

**AI Beta Mode**
- Uses Cloudflare Workers AI.
- Python prepares relevant research context and evidence.
- The Cloudflare Worker forwards the request to the AI model.
- Requires explicit user consent before sending questions and relevant conversation context to the external service.

---

## 4. Forecasting Models

VN-Risk AI provides eight forecasting models grouped into three categories.

| Category | Model |
|---|---|
| Econometric | GARCH |
| Econometric | APARCH |
| Econometric | FIAPARCH |
| Deep Learning | LSTM |
| Deep Learning | GRU |
| Hybrid | GRU-APARCH |
| Hybrid | GRU-GARCH |
| Hybrid | GRU-FIAPARCH |

### Model artifacts

The application loads pre-trained artifacts from the `models/` directory.

The repository includes five Keras neural-network models:

- `LSTM.keras`
- `GRU.keras`
- `GRU_APARCH.keras`
- `GRU_GARCH.keras`
- `GRU_FIAPARCH.keras`

Additional artifacts include:

| Artifact | Purpose |
|---|---|
| `feature_scaler.pkl` | Saved feature scaler |
| `econometric_params.csv` | Estimated econometric model parameters |
| `residual_params.csv` | Residual statistics for hybrid models |
| `lambda_params.csv` | Hybrid adjustment parameters |
| `model_config.json` | Feature definitions, lookback, scaling, and inference configuration |

The econometric models use saved parameters rather than separate Keras files.

**The application performs inference only. It does not retrain the models when launched or when market data is updated.**

---

## 5. System Architecture

The project follows a modular structure separating the user interface, business logic, model inference, datasets, and research artifacts.

```text
VNI_Risk/
│
├── .devcontainer/
│   └── devcontainer.json
│
├── .streamlit/
│   └── config.toml
│
├── assets/
│   ├── echarts.min.js
│   ├── lightweight-charts.js
│   ├── vnindex_tvchart.js
│   └── licenses/
│
├── data/
│   ├── market_data.csv
│   └── updates/
│       └── vnindex_updates.csv
│
├── models/
│   ├── *.keras
│   ├── feature_scaler.pkl
│   ├── econometric_params.csv
│   ├── residual_params.csv
│   ├── lambda_params.csv
│   └── model_config.json
│
├── pages/
│   ├── 1_Overview.py
│   ├── 2_Market.py
│   ├── 3_Methodology.py
│   ├── 4_Forecast.py
│   ├── 5_Historical.py
│   ├── 6_Risk_Management.py
│   ├── 7_Model_Evaluation.py
│   └── 8_Assistant.py
│
├── results/
│   ├── model_scores.csv
│   ├── dm_results.csv
│   ├── test_predictions.csv
│   └── var_backtest.csv
│
├── scripts/
│   ├── update_prices.py
│   ├── scheduled_update.py
│   ├── register_task.ps1
│   ├── remove_task.ps1
│   └── test_cloudflare_worker.py
│
├── src/
│   ├── assistant.py
│   ├── assistant_cloudflare.py
│   ├── assistant_knowledge.py
│   ├── assistant_tools.py
│   ├── chart_components.py
│   ├── data_loader.py
│   ├── evaluation.py
│   ├── forecast_history.py
│   ├── market_updates.py
│   ├── prediction.py
│   ├── risk.py
│   ├── ui.py
│   └── ui_components.py
│
├── tests/
│
├── app.py
├── config.py
├── requirements.txt
├── run_vni_risk.ps1
├── .gitignore
└── README.md
```

### Core components

| Component | Responsibility |
|---|---|
| `app.py` | Application entry point and page navigation |
| `config.py` | Project paths and environment configuration |
| `src/data_loader.py` | Load and merge original market data with updates |
| `src/prediction.py` | Feature engineering and model inference |
| `src/market_updates.py` | Retrieve, validate, and append new market sessions |
| `src/risk.py` | VaR calculations and extended risk-series construction |
| `src/evaluation.py` | Read model evaluation and backtesting artifacts |
| `src/forecast_history.py` | Prepare historical forecast data |
| `src/chart_components.py` | Interactive chart rendering |
| `src/ui.py` | Sidebar, data caching, model access, and update controls |
| `src/ui_components.py` | Shared styling and interface components |
| `src/assistant.py` | Offline research assistant |
| `src/assistant_cloudflare.py` | Cloudflare AI integration |
| `src/assistant_knowledge.py` | Curated research knowledge |
| `src/assistant_tools.py` | Data retrieval, model inference, and VaR tools |

---

## 6. Data and Result Artifacts

### Market data

The application uses two market-data sources stored locally:

| File | Description |
|---|---|
| `data/market_data.csv` | Original research dataset |
| `data/updates/vnindex_updates.csv` | Additional market sessions appended after the original dataset |

The original research dataset is preserved. New market sessions are stored separately and merged at runtime.

### Evaluation results

The `results/` directory contains exported research artifacts:

| File | Description |
|---|---|
| `model_scores.csv` | Model performance metrics |
| `dm_results.csv` | Diebold–Mariano test results and Holm adjustment |
| `test_predictions.csv` | Predictions and realized values on the Test period |
| `var_backtest.csv` | Historical VaR backtesting results |

These files are inputs to the application's evaluation and visualization modules.

---

## 7. Technology Stack

| Technology | Usage |
|---|---|
| Python | Core application and analytical logic |
| Streamlit | Web application framework |
| NumPy | Numerical computation |
| Pandas | Data processing |
| SciPy | Statistical calculations |
| Scikit-learn | Feature scaling and preprocessing |
| Keras | Neural-network model loading and inference |
| PyTorch | Keras backend |
| TradingView Lightweight Charts | Interactive time-series visualization |
| Apache ECharts | Statistical and categorical comparison charts |
| Cloudflare Workers AI | AI Beta research assistant |

---

## 8. Installation and Local Setup

### Requirements

- Windows 10/11 64-bit.
- Python 3.13 64-bit for the documented local setup.
- PowerShell.
- Internet connection for dependency installation, market-data updates, and AI Beta.

### Step 1. Clone the repository

```powershell
git clone https://github.com/tuanpham2004/vni_risk.git
cd vni_risk
```

### Step 2. Create a virtual environment

```powershell
py -3.13 -m venv .venv
```

### Step 3. Install dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Step 4. Run the application

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local address displayed in the terminal. By default:

```text
http://localhost:8501
```

Alternatively, use the provided PowerShell script:

```powershell
.\run_vni_risk.ps1
```

The script requires the `.venv` environment and dependencies to be installed first.

---

## 9. AI Assistant Configuration

The Offline assistant works without external credentials.

To enable AI Beta, configure the following environment variables:

```text
CLOUDFLARE_WORKER_URL
CLOUDFLARE_WORKER_TOKEN
```

### Local configuration

Create a `.env` file in the project root:

```dotenv
CLOUDFLARE_WORKER_URL=https://YOUR-WORKER.workers.dev
CLOUDFLARE_WORKER_TOKEN=YOUR_SECRET_TOKEN
```

### Streamlit Cloud configuration

Open the application settings and navigate to **Secrets**.

Add the following TOML configuration:

```toml
CLOUDFLARE_WORKER_URL = "https://YOUR-WORKER.workers.dev"
CLOUDFLARE_WORKER_TOKEN = "YOUR_SECRET_TOKEN"
```

Replace the placeholders with the actual Worker URL and token.

**Security requirements:**
- Never commit `.env` or `secrets.toml`.
- Never expose the Cloudflare token in source code or public logs.
- Do not publish real credentials in screenshots or documentation.

---

## 10. Market Data Updates

VN-Risk AI retrieves additional VN-Index sessions through the public VNDirect DChart endpoint.

```text
https://dchart-api.vndirect.com.vn/dchart/history
```

The endpoint is public and unofficial; its availability and response format may change.

### Update workflow

The update process:

1. Retrieves daily VNINDEX market data.
2. Excludes the current trading session before 15:30 Vietnam time.
3. Checks overlapping closing prices against existing history.
4. Normalizes OHLCV fields to the project's data convention.
5. Appends only new sessions to `vnindex_updates.csv`.
6. Optionally performs a forecast sanity check before saving.

The original `market_data.csv` is not overwritten.

### Update from the application

Use the **Cập nhật giá VN-Index** button in the sidebar.

### Update from PowerShell

```powershell
.\.venv\Scripts\python.exe scripts\update_prices.py
```

### Scheduled update on Windows

Register the scheduled task:

```powershell
.\scripts\register_task.ps1
```

Remove the task:

```powershell
.\scripts\remove_task.ps1
```

Windows Task Scheduler requires the configured computer and task environment to be available. It does not automatically schedule updates on Streamlit Community Cloud.

---

## 11. Testing

Run the full test suite from the project root:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Run a specific test module:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_chart_history.py -q
```

Testing is recommended after changes to:
- Data processing and market updates.
- Forecasting and model inference.
- VaR calculations.
- Chart rendering.
- Assistant functionality.

Always run the tests locally before pushing changes to the deployment branch.

---

## 12. Deployment — Streamlit Community Cloud

The application is deployed using GitHub as the source repository.

### Deployment configuration

| Setting | Value |
|---|---|
| Repository | `tuanpham2004/vni_risk` |
| Branch | `main` |
| Main file path | `app.py` |
| Framework | Streamlit |
| Secrets | Configured in Streamlit Cloud |

### Initial deployment

1. Open [Streamlit Community Cloud](https://share.streamlit.io/).
2. Sign in using GitHub.
3. Create a new application.
4. Select the `tuanpham2004/vni_risk` repository.
5. Select branch `main`.
6. Set the main file path to `app.py`.
7. Configure the required Cloudflare secrets if AI Beta is enabled.
8. Deploy the application.

Use the Python version configured for the current Cloud deployment and verify dependency compatibility before changing it.

### Updating the live application

After modifying the local project:

```powershell
git status
git add .
git commit -m "Describe your changes"
git push origin main
```

Streamlit Community Cloud detects new commits on the connected branch and automatically starts a new deployment.

Check deployment logs if the application fails to rebuild or start.

---

## 13. Security, Assumptions, and Limitations

- The application uses saved model artifacts and does not retrain models during normal operation.
- Forecast quality depends on input data, saved parameters, feature definitions, and model assumptions.
- VaR is a statistical risk estimate, not a guaranteed maximum loss.
- The market-data update endpoint is unofficial and may change.
- AI Beta sends user questions, relevant conversation history, and research context to Cloudflare after explicit consent.
- Offline Assistant answers are limited to the curated knowledge and implemented Python tools.
- The application does not execute trades or provide personalized investment advice.
- Preserve all required model artifacts, datasets, and evaluation files used by the application.
- Keep third-party license files in `assets/licenses/` when distributing the project.

---

## 14. Future Improvements

Potential areas for further development include:

- More robust data-source validation and update monitoring.
- Expanded volatility forecasting and risk evaluation.
- Additional statistical diagnostics and model comparison tools.
- Improved automated regression testing.
- More detailed deployment monitoring and error reporting.
- Expanded research knowledge and assistant capabilities.

---

## 15. Repository

**GitHub:** [https://github.com/tuanpham2004/vni_risk](https://github.com/tuanpham2004/vni_risk)

**Live application:** [VN-Risk AI](https://tuanpham2004vnindex-risk.streamlit.app/)

---

*VN-Risk AI — VN-Index Volatility Forecasting & Risk Analytics.*