# Food Access Prediction App

A full-stack machine learning application for predicting Low-Income and Low-Access (LILA) census tracts using data from the USDA Economic Research Service (ERS) Food Access Research Atlas.

The project includes:

- **Backend:** FastAPI
- **Frontend:** Streamlit
- **Models:** Logistic Regression, Random Forest, and XGBoost
- **Deployment:** Local setup or Docker Compose

## Project Structure

```text
.
├── backend/
│   ├── app.py
│   ├── models/
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── app.py
│   ├── requirements.txt
│   └── Dockerfile
├── docker-compose.yml
└── README.md
```

## Prerequisites

Before running the project, install:

- Python 3.10 or later
- Git
- Docker and Docker Compose, if using containers
- USDA Food Access Research Atlas dataset

A Python virtual environment is recommended for local development.

## Clone the Repository

Using HTTPS:

```bash
git clone https://github.com/USERNAME/REPOSITORY.git
cd REPOSITORY
```

## Data and Model Training

The model training workflow uses the following target and input features:

- Target: `LILATracts_1And10`
- `HUNVFlag`
- `PovertyRate`
- `LA1and10`

The workflow performs median imputation, feature scaling, train/test splitting, model training, and evaluation.

Supported models:

- Logistic Regression
- Random Forest
- XGBoost

Evaluation includes accuracy, precision, recall, F1 score, ROC AUC, confusion matrix, and classification report.

The trained models and preprocessing objects are saved with `joblib` and loaded by the FastAPI service.

## Backend

The backend is implemented with FastAPI and exposes a prediction endpoint at:

```text
POST /predict/simple
```

The endpoint accepts the three input features and a `model_type` query parameter.

Supported values for `model_type` are:

```text
logistic
rf
xgb
```

Example request:

```bash
curl -X POST "http://localhost:8000/predict/simple?model_type=logistic" \
  -H "Content-Type: application/json" \
  -d '{"HUNVFlag":0.0,"PovertyRate":25.0,"LA1and10":1.0}'
```

The response includes the predicted class, probability, and model used.

## Frontend

The frontend is built with Streamlit and provides:

- Exploratory data analysis
- Feature distributions
- Model selection
- Prediction inputs
- Prediction results

By default, the frontend connects to the API at:

```text
http://localhost:8000
```

When running with Docker Compose, the frontend uses:

```text
http://backend:8000
```

## Run Locally

### 1. Start the backend

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

On Windows, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

FastAPI documentation will be available at:

```text
http://localhost:8000/docs
```

### 2. Start the frontend

Open a second terminal from the repository root:

```bash
cd frontend
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

The Streamlit application will be available at:

```text
http://localhost:8501
```

## Run with Docker Compose

From the repository root:

```bash
docker compose up --build
```

Then open:

```text
http://localhost:8501
```

The backend is exposed on port `8000`, and the frontend is exposed on port `8501`.

To stop the containers:

```bash
docker compose down
```

## Docker Configuration

The backend container:

- Uses Python 3.10
- Installs backend dependencies
- Loads saved model files
- Runs Uvicorn on port `8000`

The frontend container:

- Uses Python 3.10
- Installs frontend dependencies
- Runs Streamlit on port `8501`
- Connects to the backend through the Docker Compose network

## Testing the API

### Logistic Regression

```bash
curl -X POST "http://localhost:8000/predict/simple?model_type=logistic" \
  -H "Content-Type: application/json" \
  -d '{"HUNVFlag":0.0,"PovertyRate":25.0,"LA1and10":1.0}'
```

### Random Forest

```bash
curl -X POST "http://localhost:8000/predict/simple?model_type=rf" \
  -H "Content-Type: application/json" \
  -d '{"HUNVFlag":0.0,"PovertyRate":25.0,"LA1and10":1.0}'
```

### XGBoost

```bash
curl -X POST "http://localhost:8000/predict/simple?model_type=xgb" \
  -H "Content-Type: application/json" \
  -d '{"HUNVFlag":0.0,"PovertyRate":25.0,"LA1and10":1.0}'
```

## Troubleshooting

| Issue | Possible Cause | Fix |
|---|---|---|
| Model expects more features than provided | Model was trained with a different feature set | Retrain the model using the same features used by the API |
| Predictions always return class `0` | Payload or preprocessing mismatch | Verify request fields and backend logs |
| Frontend cannot reach backend in Docker | Incorrect API URL | Set `API_URL=http://backend:8000` |
| Frontend cannot reach local backend | Local API URL is incorrect | Use `API_URL=http://localhost:8000` |
| XGBoost installation fails | Package version is unavailable for the current platform | Install a supported XGBoost version |
| Backend is not reachable | Uvicorn is bound incorrectly | Run with `--host 0.0.0.0` |

## Possible Extensions

Potential improvements include:

- Add additional Food Access Research Atlas features
- Add a full-feature prediction endpoint
- Add feature importance or SHAP analysis
- Add authentication and API logging
- Add automated model retraining
- Add CI/CD workflows
- Deploy to AWS, Azure, or Google Cloud

## Data Source

This project uses data from the **USDA Economic Research Service Food Access Research Atlas**.

Users should download the dataset separately and place it in the location expected by the training and frontend code.
