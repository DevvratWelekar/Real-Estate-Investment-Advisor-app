# Estate IQ - Real Estate Investment Advisor

Estate IQ is a Streamlit application for exploring Indian housing listings,
screening properties, and reviewing the machine-learning models used in the
advisor.

**Live app:** [Open Estate IQ](https://devvratwelekar-real-estate-investment-advi-streamlit-app-ddhgfk.streamlit.app/)

## Author

**Devvrat Welekar**
GitHub: [@DevvratWelekar](https://github.com/DevvratWelekar)

## Features

- **Market overview** - filter listings, compare prices and areas, inspect
  city and state patterns, and download the filtered dataset.
- **Investment advisor** - enter property details, assess the local
  price-per-square-foot benchmark, and test a five-year appreciation scenario.
- **Model insights** - review held-out metrics, classification diagnostics,
  and model limitations.
- **Custom data** - upload a compatible CSV from the sidebar.

## Project structure

```text
Real-Estate-Investment-Advisor/
|-- .devcontainer/
|   `-- devcontainer.json
|-- .streamlit/
|   `-- config.toml
|-- app_pages/
|   |-- __init__.py
|   |-- advisor.py
|   |-- models.py
|   `-- overview.py
|-- data/
|   |-- processed/
|   |   `-- india_housing_prices_cleaned.csv
|   `-- raw/
|       `-- india_housing_prices.csv
|-- models/
|   |-- benchmarks.json
|   |-- classifier.joblib
|   |-- regressor.joblib
|   `-- training_metadata.json
|-- scripts/
|   |-- __init__.py
|   `-- train.py
|-- src/
|   |-- __init__.py
|   |-- pipeline.py
|   `-- ui.py
|-- tests/
|   |-- __init__.py
|   `-- test_pipeline.py
|-- app.py
|-- mlflow.db
|-- README.md
|-- requirements.txt
|-- requirements-training.txt
|-- run.bat
|-- run.ps1
|-- streamlit_app.py
`-- train.py
```

## Run locally

Install Python 3.10 or newer:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
.\run.bat
```

Start the app directly with:

```powershell
python -m streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

## Train or retrain the models

```powershell
python train.py
```

This creates cleaned data, exports the classifier and regressor to `models/`,
and refreshes `models/training_metadata.json`.

## Run tests

```powershell
python -m unittest discover -s tests -v
```

## Data and model limitations

The repository dataset contains listing prices, not verified historical sale
transactions. The investment classifier uses a local
price-per-square-foot median as a disclosed screening proxy. The five-year
regression target is scenario-derived from the listed price and a fixed growth
rate. Estimates do not account for taxes, transaction costs, financing, rent,
realized appreciation, or market shocks.
