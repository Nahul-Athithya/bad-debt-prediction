# Run the customer prediction app

Run these commands from the bad-debt-prediction project root.

## 1. Install the app dependencies

```powershell
python -m pip install -r requirements.txt
```

## 2. Attach the notebook preprocessor to the registered model

The notebook registered a CatBoost classifier that expects 172 transformed features, but it did not log its fitted preprocessor. Run this once to rebuild that exact preprocessor, attach it to a new version of the same registered CatBoost model, and move the `challenger` alias to that version. It does not retrain CatBoost. The setup script skips the notebook cell that writes to MySQL.

```powershell
python scripts/register_notebook_preprocessor.py
```

The script reads the workbooks under `data/raw` and uses the notebook's MLflow database at `notebooks/mlflow.db`.

## 3. Start FastAPI in terminal 1

Create the local database settings file once, then edit its URL with your MySQL credentials. The local file is ignored by Git.

```powershell
Copy-Item config/local_settings.ini.example config/local_settings.ini
notepad config/local_settings.ini
```

Then start FastAPI:

```powershell
uvicorn bad_debt_prediction.web_app:app --reload
```

FastAPI docs are at `http://127.0.0.1:8000/docs`.

## 4. Start Streamlit in terminal 2

```powershell
streamlit run frontend/app.py
```

Open the local URL Streamlit prints, usually `http://localhost:8501`. Enter a `Customer` value that exists in `bad_debt.customer_history`.
