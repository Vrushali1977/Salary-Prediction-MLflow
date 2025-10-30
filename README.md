# Salary Prediction using MLflow Pipeline and FastAPI

This project demonstrates an end-to-end Machine Learning workflow for **salary prediction** using linear, ridge, and lasso regression models.  
It includes a complete **MLflow-based training and tracking pipeline**, along with a **FastAPI model serving interface** and support for hyperparameter tuning, version control, and Docker deployment.

---

## Project Contents
- `train.py` – Trains regression models (Linear, Ridge, Lasso), logs metrics and models to MLflow, and exports the final model to `exported_model/`.
- `hyperparameter_search.py` – Performs randomized hyperparameter tuning and logs the best model to MLflow.
- `predict_api/` – FastAPI application and Dockerfile for serving the exported model.
- `MLproject`, `conda.yaml` – MLflow project metadata (optional, for advanced experiment management).
- `requirements.txt` – Dependencies for model training.
- `predict_api/requirements.txt` – Dependencies for the API.
- `sample_input_for_regression.csv` – Sample dataset for demonstration.

---

## Quick Start (Local Setup)

### 1. Create and Activate a Virtual Environment

Using `venv`:
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
Or with Conda:

bash
Copy code
conda env create -f conda.yaml
conda activate mlflow-linear-env
2. Start the MLflow Tracking Server
To store experiment metadata and model artifacts locally:

bash
Copy code
mlflow server ^
  --backend-store-uri sqlite:///mlflow.db ^
  --default-artifact-root ./mlruns ^
  --host 0.0.0.0 ^
  --port 5000
Then open the MLflow UI in your browser:

cpp
Copy code
http://127.0.0.1:5000
If you skip this step, MLflow will still track locally using the default mlruns/ folder.

3. Train the Model and Log to MLflow
Basic training:

bash
Copy code
python train.py --data-path sample_input_for_regression.csv --target salary
Train with tuning (for Ridge/Lasso):

bash
Copy code
python train.py --data-path sample_input_for_regression.csv --target salary --model-type ridge --tune --alpha 0.001 0.01 0.1 1 10 100 --cv 5
This step:

Creates a new MLflow experiment run.

Logs parameters, metrics (RMSE, MAE, R²), and trained model.

Saves a local copy in the exported_model/ directory.

Model Serving Options
Option A — Serve using MLflow’s Built-in Model Server
bash
Copy code
mlflow models serve -m exported_model --no-conda -p 1234
Test the API:
POST JSON to http://127.0.0.1:1234/invocations

json
Copy code
{
    "dataframe_records": [
        {
            "id": 101,
            "age": 35,
            "years_experience": 10,
            "department": "Sales",
            "education": "Bachelors",
            "education_level": "Undergraduate",
            "performance_score": 4.2,
            "remote_work_pct": 20,
            "bonus": 5000,
            "hire_date": "2015-06-01",
            "certifications": 2
        }
    ]
}
Option B — Serve using FastAPI
Install API dependencies:

bash
Copy code
pip install -r predict_api/requirements.txt
Run the FastAPI app:

bash
Copy code
set MODEL_PATH=./exported_model
uvicorn predict_api.app:app --host 0.0.0.0 --port 8000
Then send a POST request to:

arduino
Copy code
http://127.0.0.1:8000/predict
Example input:

json
Copy code
{
    "records": [
        {
            "id": 102,
            "age": 35,
            "years_experience": 10,
            "department": "Sales",
            "education": "Bachelors",
            "education_level": "Undergraduate",
            "performance_score": 5.2,
            "remote_work_pct": 20,
            "bonus": 5000,
            "hire_date": "2015-06-01",
            "certifications": 2
        }
    ]
}
Expected output:

json
Copy code
{
    "predictions": [77211.19]
}
Hyperparameter Tuning
You can fine-tune models using:

bash
Copy code
python hyperparameter_search.py --data-path sample_input_for_regression.csv --target salary --n-iter 20
For more extensive sweeps:

Use RandomizedSearchCV for large parameter spaces.

Enable mlflow.sklearn.autolog() for automatic experiment tracking.

Parallelize runs across multiple workers or remote MLflow servers.

Docker Deployment
Build the image:

bash
Copy code
docker build -t salary-predict-api:latest -f predict_api/Dockerfile .
Run the container:

bash
Copy code
docker run --rm -p 9000:9000 ^
  -e MODEL_PATH=/app/exported_model ^
  -v "%cd%\exported_model:/app/exported_model:ro" ^
  --name salary-predict-api salary-predict-api:latest
Then access:

arduino
Copy code
http://127.0.0.1:9000/predict
Model Versioning with MLflow
Each training run is automatically versioned in MLflow.
To create a new version of the same model:

bash
Copy code
python train.py --data-path sample_input_for_regression.csv --target salary --experiment-name SalaryPrediction_V2
Results Summary
Metric	Value
RMSE	46,805,966
MAE	2,905.75
R² Score	0.836

Future Improvements
Extend pipeline for other ML models (e.g., Random Forest, XGBoost).

Integrate CI/CD workflows for automated retraining and deployment.

Add Streamlit or React-based visualization dashboard.

Support cloud-based MLflow servers (AWS/GCP/Azure).