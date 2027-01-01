# Customer Bad Debt Prediction App: Implementation Plan

## Goal

Let a user enter a customer ID in a Streamlit page. FastAPI looks up that customer's row in `bad_debt.customer_history` and uses the CatBoost model registered by the notebook to predict the customer's `OUTCOME` (`Bad` or `Good`).

## Notebook findings

- The notebook merges the `DataV2` and `Additional_Info` workbooks on `Customer`, cleans the merged data, and trains classifiers against `OUTCOME`.
- `LabelEncoder` maps the outcome labels `Bad` and `Good` to 0 and 1 respectively.
- The notebook's registered model reference is `models:/bad-dept-catboost@challenger`.
- The CatBoost model is fitted on preprocessed data. The fitted `ColumnTransformer` applies median imputation and scaling to numeric columns, and most-frequent imputation and one-hot encoding to categorical columns. The notebook reports 172 transformed features.
- In the notebook's MLflow logging cell, only the classifier is logged as `model`; the fitted preprocessor is not logged. The registered classifier therefore expects transformed inputs and cannot receive a raw SQL row directly.
- `Customer` is a lookup key and is not a model feature. `OUTCOME` must also be excluded from prediction inputs to avoid target leakage.

## Implementation plan

1. **Make the notebook model usable for inference**
   - Keep the CatBoost model referenced by `models:/bad-dept-catboost@challenger` as the model to serve.
   - Save the exact fitted preprocessor used for that CatBoost run alongside the model in MLflow, or register the fitted preprocessor-plus-CatBoost pipeline under the same registered model name and move the `challenger` alias to that equivalent model version.
   - Preserve the CatBoost fit and verify that the packaged inference path produces the same predictions as the notebook on the same transformed rows.

2. **Add the customer lookup API**
   - Extend the existing FastAPI app with `POST /predict-customer`, accepting a customer ID.
   - Read the MySQL URL from a local Git-ignored INI file, and use the notebook's `notebooks/mlflow.db` directly. No environment variables are required.
   - Use a parameterized query against `bad_debt.customer_history` to select the customer ID and the notebook's model feature columns only.
   - Apply the matching notebook preprocessor, then call the registered model loaded through `models:/bad-dept-catboost@challenger`.
   - Return customer ID, predicted `Bad`/`Good` label, the probability for `Bad`, and model registry identity/version. Return clear errors for a missing customer or unavailable database/model.

3. **Add the Streamlit frontend**
   - Accept a customer ID, call the FastAPI endpoint, and display the predicted `Bad`/`Good` result and Bad probability.
   - Show clear messages for missing customer IDs and backend errors.

4. **Document local setup**
   - Document dependency installation, the local INI file setup, and commands to start FastAPI and Streamlit.

## Model and data boundaries

- Use the model registry alias `bad-dept-catboost@challenger`; do not use the separate V3 CatBoost deployment artifact.
- Query only model inputs. Do not use the stored `OUTCOME` column as a feature.
- The notebook predicts historical `Bad`/`Good` outcome, not an explicit EMI approval label. The UI must present the model outcome and probability without claiming that the notebook directly decides EMI eligibility.
- Keep database credentials in the Git-ignored `config/local_settings.ini`, not in tracked source files.
