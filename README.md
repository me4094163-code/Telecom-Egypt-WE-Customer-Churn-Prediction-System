# Telecom-Egypt-WE-Customer-Churn-Prediction-System
{
 "cells": [
  {
   "cell_type": "markdown",
   "id": "912b71d1",
   "metadata": {},
   "source": [
    "# Telecom Egypt (WE) — Customer Churn Prediction System\n",
    "\n",
    "**Machine Learning Project | Customer Retention & Churn Risk Analysis**\n",
    "\n",
    "## Project objective\n",
    "Build a classification system that estimates whether a telecom customer is likely to leave the service (`Churn = Yes`). The output can help a telecom retention team prioritize customers for proactive follow-up.\n",
    "\n",
    "> **Dataset note:** This notebook is based on the uploaded notebook's three-file structure: `customer_data.csv`, `internet_data.csv`, and `churn_data.csv`. Place these files in the same folder as this notebook before running it. The uploaded notebook did not include the CSV data files, so no new performance results are claimed here.\n",
    "\n",
    "### Workflow\n",
    "1. Load and merge the three source tables.\n",
    "2. Validate the data and prepare the target.\n",
    "3. Explore churn distribution and customer characteristics.\n",
    "4. Split data into training and test sets.\n",
    "5. Build preprocessing + classification pipelines.\n",
    "6. Compare models using recall, F1-score, ROC-AUC, and confusion matrix.\n",
    "7. Save the best fitted pipeline for later use.\n",
    "\n",
    "**Important:** This is a portfolio / educational prototype. It is not an official Telecom Egypt production model, and the dataset may be a public/sample telecom churn dataset rather than actual WE customer records."
   ]
  },
  {
   "cell_type": "markdown",
   "id": "fa30543c",
   "metadata": {},
   "source": [
    "## 1. Import libraries"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "3f56baf5",
   "metadata": {},
   "outputs": [],
   "source": [
    "import os\n",
    "import warnings\n",
    "import joblib\n",
    "import numpy as np\n",
    "import pandas as pd\n",
    "import matplotlib.pyplot as plt\n",
    "\n",
    "from sklearn.compose import ColumnTransformer\n",
    "from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier\n",
    "from sklearn.impute import SimpleImputer\n",
    "from sklearn.linear_model import LogisticRegression\n",
    "from sklearn.metrics import (\n",
    "    accuracy_score, precision_score, recall_score, f1_score,\n",
    "    roc_auc_score, classification_report, ConfusionMatrixDisplay,\n",
    "    RocCurveDisplay\n",
    ")\n",
    "from sklearn.model_selection import train_test_split, cross_validate\n",
    "from sklearn.pipeline import Pipeline\n",
    "from sklearn.preprocessing import OneHotEncoder, StandardScaler\n",
    "\n",
    "warnings.filterwarnings(\"ignore\")\n",
    "pd.set_option(\"display.max_columns\", None)\n",
    "pd.set_option(\"display.max_colwidth\", 100)\n",
    "\n",
    "RANDOM_STATE = 42\n",
    "TEST_SIZE = 0.20\n",
    "DATA_DIR = \".\"  # Change this if your CSV files are stored in another folder"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "69998af6",
   "metadata": {},
   "source": [
    "## 2. Load and merge the source data\n",
    "The original project uses three tables connected by `customerID`. We validate that each file and key exists before merging."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "5013074e",
   "metadata": {},
   "outputs": [],
   "source": [
    "def load_csv(filename):\n",
    "    path = os.path.join(DATA_DIR, filename)\n",
    "    if not os.path.exists(path):\n",
    "        raise FileNotFoundError(\n",
    "            f\"Could not find {filename!r}. Put it in {os.path.abspath(DATA_DIR)!r} \"\n",
    "            \"or update DATA_DIR.\"\n",
    "        )\n",
    "    return pd.read_csv(path)\n",
    "\n",
    "customer_df = load_csv(\"customer_data.csv\")\n",
    "internet_df = load_csv(\"internet_data.csv\")\n",
    "churn_df = load_csv(\"churn_data.csv\")\n",
    "\n",
    "for table_name, table in {\n",
    "    \"customer_data\": customer_df,\n",
    "    \"internet_data\": internet_df,\n",
    "    \"churn_data\": churn_df\n",
    "}.items():\n",
    "    if \"customerID\" not in table.columns:\n",
    "        raise KeyError(f\"'customerID' is missing from {table_name}.\")\n",
    "    print(f\"{table_name}: {table.shape}\")\n",
    "\n",
    "# Prevent accidental many-to-many merges caused by duplicate customer IDs.\n",
    "for table_name, table in {\n",
    "    \"customer_data\": customer_df,\n",
    "    \"internet_data\": internet_df,\n",
    "    \"churn_data\": churn_df\n",
    "}.items():\n",
    "    if table[\"customerID\"].duplicated().any():\n",
    "        raise ValueError(f\"Duplicate customerID values found in {table_name}.\")\n",
    "\n",
    "df = (\n",
    "    customer_df\n",
    "    .merge(internet_df, on=\"customerID\", how=\"inner\", validate=\"one_to_one\")\n",
    "    .merge(churn_df, on=\"customerID\", how=\"inner\", validate=\"one_to_one\")\n",
    ")\n",
    "\n",
    "print(\"Merged dataset shape:\", df.shape)\n",
    "display(df.head())"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "383a1284",
   "metadata": {},
   "source": [
    "## 3. Initial data inspection"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "0d57befa",
   "metadata": {},
   "outputs": [],
   "source": [
    "display(df.info())\n",
    "display(df.describe(include=\"all\").T)\n",
    "print(\"Duplicate rows:\", df.duplicated().sum())\n",
    "print(\"Missing values (top 20):\")\n",
    "display(df.isna().sum().sort_values(ascending=False).head(20).to_frame(\"missing_count\"))"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "f100a35e",
   "metadata": {},
   "source": [
    "## 4. Data cleaning and target preparation\n",
    "`TotalCharges` is converted to numeric because blank strings may be present in the source data. Missing feature values are imputed inside the preprocessing pipeline, so imputation statistics are learned from training data only."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "48618d6a",
   "metadata": {},
   "outputs": [],
   "source": [
    "if \"Churn\" not in df.columns:\n",
    "    raise KeyError(\"The target column 'Churn' was not found.\")\n",
    "\n",
    "# Clean whitespace in text columns.\n",
    "for col in df.select_dtypes(include=[\"object\"]).columns:\n",
    "    df[col] = df[col].astype(\"string\").str.strip()\n",
    "\n",
    "# Convert TotalCharges safely when this field exists.\n",
    "if \"TotalCharges\" in df.columns:\n",
    "    df[\"TotalCharges\"] = pd.to_numeric(df[\"TotalCharges\"], errors=\"coerce\")\n",
    "\n",
    "# Normalize target labels and map to binary values.\n",
    "target_values = df[\"Churn\"].dropna().astype(str).str.strip().str.lower().unique()\n",
    "print(\"Target values found:\", target_values)\n",
    "\n",
    "target_map = {\"no\": 0, \"yes\": 1, \"0\": 0, \"1\": 1}\n",
    "df[\"Churn\"] = df[\"Churn\"].astype(\"string\").str.strip().str.lower().map(target_map)\n",
    "\n",
    "# Rows with an unknown/missing target cannot be used for supervised learning.\n",
    "before = len(df)\n",
    "df = df.dropna(subset=[\"Churn\"]).copy()\n",
    "df[\"Churn\"] = df[\"Churn\"].astype(int)\n",
    "print(f\"Removed {before - len(df)} rows with missing/unknown target.\")\n",
    "\n",
    "# Remove duplicate records if any.\n",
    "df = df.drop_duplicates().reset_index(drop=True)\n",
    "\n",
    "print(\"Cleaned shape:\", df.shape)\n",
    "print(\"Churn counts:\")\n",
    "display(df[\"Churn\"].value_counts().rename(index={0: \"No Churn\", 1: \"Churn\"}))"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "e6f617c1",
   "metadata": {},
   "source": [
    "## 5. Exploratory data analysis — target distribution"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "28175852",
   "metadata": {},
   "outputs": [],
   "source": [
    "churn_counts = df[\"Churn\"].value_counts().sort_index()\n",
    "churn_percent = df[\"Churn\"].value_counts(normalize=True).sort_index() * 100\n",
    "\n",
    "display(pd.DataFrame({\n",
    "    \"Customer_Count\": churn_counts,\n",
    "    \"Percentage\": churn_percent.round(2)\n",
    "}).rename(index={0: \"Retained\", 1: \"Churned\"}))\n",
    "\n",
    "ax = churn_counts.rename(index={0: \"Retained\", 1: \"Churned\"}).plot(\n",
    "    kind=\"bar\", figsize=(7, 4), rot=0\n",
    ")\n",
    "ax.set_title(\"Customer Churn Distribution\")\n",
    "ax.set_xlabel(\"Customer status\")\n",
    "ax.set_ylabel(\"Number of customers\")\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "220f8a58",
   "metadata": {},
   "source": [
    "## 6. Churn patterns in selected customer features\n",
    "These plots are descriptive only; they do not establish causation."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "8c23e880",
   "metadata": {},
   "outputs": [],
   "source": [
    "candidate_features = [\n",
    "    col for col in [\"Contract\", \"InternetService\", \"PaymentMethod\", \"SeniorCitizen\"]\n",
    "    if col in df.columns\n",
    "]\n",
    "\n",
    "for col in candidate_features:\n",
    "    rate = df.groupby(col, dropna=False)[\"Churn\"].mean().sort_values(ascending=False) * 100\n",
    "    plt.figure(figsize=(8, 4))\n",
    "    rate.plot(kind=\"bar\", rot=25)\n",
    "    plt.title(f\"Churn Rate by {col}\")\n",
    "    plt.xlabel(col)\n",
    "    plt.ylabel(\"Churn rate (%)\")\n",
    "    plt.tight_layout()\n",
    "    plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "fef83c07",
   "metadata": {},
   "source": [
    "## 7. Define features and target\n",
    "`customerID` is an identifier, not a predictive customer characteristic, so it is excluded. All other available columns are passed through a data-driven preprocessing pipeline."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "6ddcf6f9",
   "metadata": {},
   "outputs": [],
   "source": [
    "X = df.drop(columns=[\"Churn\", \"customerID\"], errors=\"ignore\").copy()\n",
    "y = df[\"Churn\"].copy()\n",
    "\n",
    "# Ensure the target contains both classes.\n",
    "if y.nunique() != 2:\n",
    "    raise ValueError(f\"Expected a binary Churn target, but found {y.nunique()} class(es).\")\n",
    "\n",
    "numeric_features = X.select_dtypes(include=[\"number\"]).columns.tolist()\n",
    "categorical_features = X.select_dtypes(exclude=[\"number\"]).columns.tolist()\n",
    "\n",
    "print(\"Numeric features:\", numeric_features)\n",
    "print(\"Categorical features:\", categorical_features)\n",
    "print(\"Feature matrix:\", X.shape)"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "c3036304",
   "metadata": {},
   "source": [
    "## 8. Train-test split\n",
    "A stratified split preserves the churn / non-churn proportion in both sets. The test set is held out for final evaluation."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "0fc20578",
   "metadata": {},
   "outputs": [],
   "source": [
    "X_train, X_test, y_train, y_test = train_test_split(\n",
    "    X, y,\n",
    "    test_size=TEST_SIZE,\n",
    "    random_state=RANDOM_STATE,\n",
    "    stratify=y\n",
    ")\n",
    "\n",
    "print(\"Training rows:\", len(X_train))\n",
    "print(\"Testing rows:\", len(X_test))\n",
    "print(\"\\nTraining target proportions:\")\n",
    "display(y_train.value_counts(normalize=True).rename(\"proportion\"))\n",
    "print(\"\\nTesting target proportions:\")\n",
    "display(y_test.value_counts(normalize=True).rename(\"proportion\"))"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "d99c29ad",
   "metadata": {},
   "source": [
    "## 9. Preprocessing pipeline\n",
    "- Numeric columns: median imputation + standardization.\n",
    "- Categorical columns: most-frequent imputation + one-hot encoding.\n",
    "- `handle_unknown='ignore'` allows the model to process categories not seen during training.\n",
    "\n",
    "All preprocessing is fitted within each model pipeline to avoid data leakage."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "0cf4bead",
   "metadata": {},
   "outputs": [],
   "source": [
    "numeric_pipeline = Pipeline(steps=[\n",
    "    (\"imputer\", SimpleImputer(strategy=\"median\")),\n",
    "    (\"scaler\", StandardScaler())\n",
    "])\n",
    "\n",
    "categorical_pipeline = Pipeline(steps=[\n",
    "    (\"imputer\", SimpleImputer(strategy=\"most_frequent\")),\n",
    "    (\"encoder\", OneHotEncoder(handle_unknown=\"ignore\"))\n",
    "])\n",
    "\n",
    "preprocessor = ColumnTransformer(\n",
    "    transformers=[\n",
    "        (\"numeric\", numeric_pipeline, numeric_features),\n",
    "        (\"categorical\", categorical_pipeline, categorical_features)\n",
    "    ],\n",
    "    remainder=\"drop\"\n",
    ")"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "4b3b03d3",
   "metadata": {},
   "source": [
    "## 10. Train and compare classification models\n",
    "The original notebook compared Logistic Regression, Random Forest, and Gradient Boosting. We retain these model families. Because churn classes may be imbalanced, churn-class recall and F1-score are reported alongside ROC-AUC and accuracy."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "a3617db1",
   "metadata": {},
   "outputs": [],
   "source": [
    "models = {\n",
    "    \"Logistic Regression\": LogisticRegression(\n",
    "        max_iter=1500,\n",
    "        class_weight=\"balanced\",\n",
    "        random_state=RANDOM_STATE\n",
    "    ),\n",
    "    \"Random Forest\": RandomForestClassifier(\n",
    "        n_estimators=300,\n",
    "        max_depth=10,\n",
    "        class_weight=\"balanced\",\n",
    "        random_state=RANDOM_STATE,\n",
    "        n_jobs=-1\n",
    "    ),\n",
    "    \"Gradient Boosting\": GradientBoostingClassifier(\n",
    "        n_estimators=200,\n",
    "        learning_rate=0.05,\n",
    "        max_depth=3,\n",
    "        random_state=RANDOM_STATE\n",
    "    )\n",
    "}\n",
    "\n",
    "results = []\n",
    "fitted_models = {}\n",
    "\n",
    "for model_name, classifier in models.items():\n",
    "    pipeline = Pipeline(steps=[\n",
    "        (\"preprocessor\", preprocessor),\n",
    "        (\"classifier\", classifier)\n",
    "    ])\n",
    "\n",
    "    pipeline.fit(X_train, y_train)\n",
    "    predictions = pipeline.predict(X_test)\n",
    "    probabilities = pipeline.predict_proba(X_test)[:, 1]\n",
    "\n",
    "    metrics = {\n",
    "        \"Model\": model_name,\n",
    "        \"Accuracy\": accuracy_score(y_test, predictions),\n",
    "        \"Precision\": precision_score(y_test, predictions, zero_division=0),\n",
    "        \"Recall\": recall_score(y_test, predictions, zero_division=0),\n",
    "        \"F1-score\": f1_score(y_test, predictions, zero_division=0),\n",
    "        \"ROC-AUC\": roc_auc_score(y_test, probabilities)\n",
    "    }\n",
    "    results.append(metrics)\n",
    "    fitted_models[model_name] = pipeline\n",
    "\n",
    "    print(f\"\\n{'=' * 60}\\n{model_name}\\n{'=' * 60}\")\n",
    "    print(classification_report(\n",
    "        y_test, predictions,\n",
    "        labels=[0, 1],\n",
    "        target_names=[\"Retained\", \"Churn\"],\n",
    "        zero_division=0\n",
    "    ))\n",
    "\n",
    "results_df = pd.DataFrame(results).sort_values(\n",
    "    by=[\"ROC-AUC\", \"Recall\", \"F1-score\"],\n",
    "    ascending=False\n",
    ").reset_index(drop=True)\n",
    "\n",
    "display(results_df.style.format({\n",
    "    \"Accuracy\": \"{:.3f}\",\n",
    "    \"Precision\": \"{:.3f}\",\n",
    "    \"Recall\": \"{:.3f}\",\n",
    "    \"F1-score\": \"{:.3f}\",\n",
    "    \"ROC-AUC\": \"{:.3f}\"\n",
    "}))"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "e6aa7cdc",
   "metadata": {},
   "source": [
    "## 11. Select the best model\n",
    "For this baseline comparison, ROC-AUC is the primary selection metric because it evaluates ranking quality across classification thresholds. In a real retention operation, the final choice should also consider the cost of missed churners, false alarms, and the team's outreach capacity."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "24dd2163",
   "metadata": {},
   "outputs": [],
   "source": [
    "best_model_name = results_df.loc[0, \"Model\"]\n",
    "best_pipeline = fitted_models[best_model_name]\n",
    "\n",
    "print(\"Selected model:\", best_model_name)\n",
    "print(\"Test ROC-AUC:\", round(results_df.loc[0, \"ROC-AUC\"], 4))"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "7c60bdd1",
   "metadata": {},
   "source": [
    "## 12. Evaluate the selected model"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "a153bedd",
   "metadata": {},
   "outputs": [],
   "source": [
    "best_predictions = best_pipeline.predict(X_test)\n",
    "best_probabilities = best_pipeline.predict_proba(X_test)[:, 1]\n",
    "\n",
    "fig, ax = plt.subplots(figsize=(6, 5))\n",
    "ConfusionMatrixDisplay.from_predictions(\n",
    "    y_test,\n",
    "    best_predictions,\n",
    "    display_labels=[\"Retained\", \"Churn\"],\n",
    "    cmap=\"Blues\",\n",
    "    values_format=\"d\",\n",
    "    ax=ax\n",
    ")\n",
    "ax.set_title(f\"Confusion Matrix — {best_model_name}\")\n",
    "plt.tight_layout()\n",
    "plt.show()\n",
    "\n",
    "RocCurveDisplay.from_predictions(y_test, best_probabilities)\n",
    "plt.title(f\"ROC Curve — {best_model_name}\")\n",
    "plt.tight_layout()\n",
    "plt.show()\n",
    "\n",
    "print(classification_report(\n",
    "    y_test,\n",
    "    best_predictions,\n",
    "    labels=[0, 1],\n",
    "    target_names=[\"Retained\", \"Churn\"],\n",
    "    zero_division=0\n",
    "))"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "34b19c5b",
   "metadata": {},
   "source": [
    "## 13. Create a customer churn risk table\n",
    "The probability is a model estimate, not a certainty. The risk bands below are simple illustrative thresholds and should be calibrated using business costs and validation data before operational use."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "46ad4e83",
   "metadata": {},
   "outputs": [],
   "source": [
    "risk_output = X_test.copy()\n",
    "risk_output[\"Actual_Churn\"] = y_test.values\n",
    "risk_output[\"Predicted_Churn_Probability\"] = best_probabilities\n",
    "risk_output[\"Predicted_Churn\"] = best_predictions\n",
    "\n",
    "risk_output[\"Risk_Level\"] = pd.cut(\n",
    "    risk_output[\"Predicted_Churn_Probability\"],\n",
    "    bins=[-0.001, 0.30, 0.60, 1.0],\n",
    "    labels=[\"Low\", \"Medium\", \"High\"]\n",
    ")\n",
    "\n",
    "display(\n",
    "    risk_output.sort_values(\n",
    "        \"Predicted_Churn_Probability\", ascending=False\n",
    "    ).head(15)\n",
    ")"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "1445e050",
   "metadata": {},
   "source": [
    "## 14. Save the trained pipeline\n",
    "The saved object includes both preprocessing and the classifier. Use the same input feature columns when loading it for inference."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "2285a9fc",
   "metadata": {},
   "outputs": [],
   "source": [
    "os.makedirs(\"models\", exist_ok=True)\n",
    "model_path = os.path.join(\"models\", \"we_customer_churn_pipeline.joblib\")\n",
    "\n",
    "joblib.dump(best_pipeline, model_path)\n",
    "print(f\"Saved {best_model_name} pipeline to: {model_path}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "05405b0d",
   "metadata": {},
   "source": [
    "## 15. Load model and predict for new customers\n",
    "Provide a DataFrame containing the same feature columns used during training. Do not include `customerID` or `Churn`."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "83e79df5",
   "metadata": {},
   "outputs": [],
   "source": [
    "# Example template (replace the placeholder values with a real customer record).\n",
    "# The column names are taken from the training feature matrix.\n",
    "#\n",
    "# new_customer = pd.DataFrame([{\n",
    "#     column: X_train[column].mode(dropna=True).iloc[0]\n",
    "#     if column in categorical_features\n",
    "#     else X_train[column].median()\n",
    "#     for column in X_train.columns\n",
    "# }])\n",
    "#\n",
    "# loaded_model = joblib.load(model_path)\n",
    "# churn_probability = loaded_model.predict_proba(new_customer)[:, 1][0]\n",
    "# churn_prediction = loaded_model.predict(new_customer)[0]\n",
    "#\n",
    "# print(f\"Churn probability: {churn_probability:.1%}\")\n",
    "# print(\"Prediction:\", \"Churn\" if churn_prediction == 1 else \"Retained\")"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "80751e52",
   "metadata": {},
   "source": [
    "## 16. Business interpretation and next steps\n",
    "\n",
    "### How a telecom retention team could use the output\n",
    "- Prioritize customers with high predicted churn probability for a retention review.\n",
    "- Review contract type, tenure, service usage, and billing patterns alongside the prediction.\n",
    "- Track retention campaign outcomes to determine whether interventions reduce churn.\n",
    "- Monitor model performance over time as customer behavior and products change.\n",
    "\n",
    "### Limitations\n",
    "- The notebook's uploaded source referenced CSV files that were not included with the notebook; the project expects those files at runtime.\n",
    "- The dataset's identity as real Telecom Egypt / WE customer data has not been verified. Do not present it as proprietary WE data unless you have authorization and evidence.\n",
    "- Risk thresholds are illustrative, not optimized.\n",
    "- Model performance should be re-evaluated on a recent, representative, authorized dataset before any business deployment.\n",
    "\n",
    "### Suggested future improvements\n",
    "1. Tune the classification threshold using business costs.\n",
    "2. Add cross-validation and hyperparameter tuning.\n",
    "3. Add model explainability (for example, permutation importance or SHAP).\n",
    "4. Build a FastAPI endpoint and a dashboard for retention teams."
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "name": "python",
   "version": "3"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
