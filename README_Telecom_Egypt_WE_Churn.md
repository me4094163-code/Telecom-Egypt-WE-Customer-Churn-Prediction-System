# Telecom Egypt (WE) — Customer Churn Prediction System

A machine-learning project that analyzes customer information and predicts whether a telecom customer is likely to leave the service (churn). The project uses customer, internet-service, and churn datasets, compares three classification models, and saves the best-performing pipeline for later use.

## Project Overview

Customer churn is an important business problem for telecom companies. Identifying customers who may leave can help the business investigate customer issues and plan retention activities.

**Project objective:** Build and evaluate a binary classification model that predicts the `Churn` target:

- `0` — Retained (customer does not churn)
- `1` — Churn (customer leaves)

> This repository contains a prediction model workflow. It does not currently implement a live WE customer system, API, dashboard, or automated retention process.

## Dataset

The notebook loads and merges three CSV files using the `customerID` column:

| File | Description |
|---|---|
| `customer_data.csv` | Customer profile and account information |
| `internet_data.csv` | Internet and related service information |
| `churn_data.csv` | Customer churn labels |

The merged dataset contains **7,043 customer records** and **21 columns** before the identifier and target are removed for model training.

### Target distribution

| Churn status | Customers | Percentage |
|---|---:|---:|
| No (Retained) | 5,174 | 73.46% |
| Yes (Churn) | 1,869 | 26.54% |

The classes are imbalanced, so the notebook uses stratified train/test splitting and class weighting for Logistic Regression and Random Forest.

## Features

The notebook uses the following feature groups:

**Numerical features**
- `SeniorCitizen`
- `tenure`
- `MonthlyCharges`
- `TotalCharges`

**Categorical features**
- `gender`
- `Partner`
- `Dependents`
- `PhoneService`
- `MultipleLines`
- `InternetService`
- `OnlineSecurity`
- `OnlineBackup`
- `DeviceProtection`
- `TechSupport`
- `StreamingTV`
- `StreamingMovies`
- `Contract`
- `PaperlessBilling`
- `PaymentMethod`

`customerID` is excluded from model training because it is an identifier rather than a customer behavior feature. `TotalCharges` is converted to numeric values; invalid or blank values are filled with `0.0`.

## Machine Learning Workflow

1. Load the three CSV datasets with Pandas.
2. Merge them using `customerID`.
3. Inspect the data and target distribution.
4. Convert `TotalCharges` to numeric and handle invalid values.
5. Encode the target as `0` and `1`.
6. Separate the input features (`X`) and target (`y`).
7. Split the data into training and testing sets:
   - Test size: 20%
   - Random state: 42
   - Stratification: enabled
8. Preprocess the data using a `ColumnTransformer`:
   - `StandardScaler` for numerical features.
   - `OneHotEncoder(handle_unknown="ignore")` for categorical features.
9. Train and compare three classification models.
10. Evaluate each model using ROC-AUC and a classification report.
11. Save the model pipeline with the highest ROC-AUC score.

Preprocessing is included inside each Scikit-learn pipeline, so the transformations are fitted on the training data as part of model training.

## Models Evaluated

- **Logistic Regression** — `max_iter=1000`, `class_weight="balanced"`.
- **Random Forest** — 300 estimators, maximum depth 10, `class_weight="balanced"`.
- **Gradient Boosting** — 200 estimators, learning rate 0.05, maximum depth 3.

## Results

The following results are taken from the notebook's recorded test-set output.

| Model | Accuracy | ROC-AUC | Churn Precision | Churn Recall | Churn F1-score |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.74 | 0.8416 | 0.50 | 0.78 | 0.61 |
| Random Forest | 0.77 | 0.8391 | 0.55 | 0.72 | 0.63 |
| Gradient Boosting | 0.80 | **0.8441** | 0.67 | 0.52 | 0.59 |

**Selected model:** Gradient Boosting, selected by the notebook because it achieved the highest ROC-AUC score (**0.8441**).

Model selection is based on ROC-AUC, not accuracy alone. For a churn-retention use case, churn recall is also important because missed churn-risk customers may represent lost retention opportunities. The selected model's churn recall is 0.52, so its decision threshold and business suitability should be reviewed before operational use.

## Saved Model

After training, the notebook creates the `models` directory and saves the best complete preprocessing-and-model pipeline to:

```text
models/
└── churn_model.joblib
```

The saved file is created by `joblib.dump(best_pipeline, model_path)`.

## Project Structure

A suggested folder structure for running the notebook:

```text
Telecom-WE-Customer-Churn/
│
├── Notbook.ipynb
├── customer_data.csv
├── internet_data.csv
├── churn_data.csv
│
└── models/
    └── churn_model.joblib
```

The notebook currently uses the filename `Notbook.ipynb`. You can rename it to `notebook.ipynb` if desired, and update this README accordingly.

## Requirements

The notebook uses:

- Python
- pandas
- NumPy
- scikit-learn
- joblib
- Jupyter Notebook

Install the required packages:

```bash
pip install pandas numpy scikit-learn joblib jupyter
```

## How to Run

1. Clone or download the project.
2. Place `customer_data.csv`, `internet_data.csv`, and `churn_data.csv` in the same directory as the notebook.
3. Install the requirements.
4. Open Jupyter Notebook:

   ```bash
   jupyter notebook
   ```

5. Open `Notbook.ipynb`.
6. Run the notebook cells in order.
7. After successful training, find the saved pipeline in `models/churn_model.joblib`.

## Possible Future Improvements

These are potential next steps and are **not implemented in the current notebook**:

- Tune classification thresholds based on the cost of missed churners versus unnecessary retention offers.
- Use cross-validation and hyperparameter tuning for more reliable model comparison.
- Add precision-recall curves, a confusion matrix, and feature-importance or model-explanation analysis.
- Build a FastAPI endpoint to serve predictions.
- Create a dashboard for churn trends and customer-risk monitoring.
- Connect predictions to a controlled retention workflow after business validation.

## Limitations

- The notebook evaluates models on a single stratified train/test split.
- The saved model is not exposed through an API or user interface.
- No live WE operational data connection is implemented.
- Model performance may change when applied to new customer populations or real operational data.
- Predictions should be validated and monitored before being used to make customer-level business decisions.

## Disclaimer

This is an educational and portfolio machine-learning project. It is not an official Telecom Egypt (WE) product and is not affiliated with or endorsed by Telecom Egypt.
