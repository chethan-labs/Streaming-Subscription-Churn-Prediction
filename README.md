# Streaming Subscription Churn Prediction

A machine learning project that predicts which subscribers of a music streaming service are likely to cancel, so the business can act before they leave rather than after. The project covers the full pipeline: exploratory analysis, feature selection, model comparison, hyperparameter tuning, and deployment as a live web app.

## Why this project

Subscription businesses lose revenue silently — a customer doesn't complain, they just stop renewing. The goal here was to turn raw usage data (listening habits, session activity, support interactions) into an early-warning signal: a churn probability score per customer, paired with a suggested retention action.

## Dataset

Sourced from Kaggle, the dataset tracks user-level behavior for a music streaming service across three categories:

- **Account & subscription info** — customer ID, age, location, subscription type, payment plan and method, number of subscription pauses
- **Engagement metrics** — weekly listening hours, average session length, song skip rate, songs played, unique songs played
- **Social & support signals** — favorite artists, platform friends, playlists created/shared, notifications clicked, customer service inquiries
- **Target** — `churned` (1 = cancelled, 0 = still active)

## Approach

**Exploratory analysis** — distribution plots for numerical features, bar charts for categorical class balance, boxplots to catch outliers, and a correlation heatmap to spot redundant or highly correlated features before modeling.

**Preprocessing** — label encoding for categorical fields, train/test split, and feature pruning based on SHAP value analysis to drop variables that weren't pulling their weight.

**Modeling** — trained and compared three classifiers: Random Forest, Decision Tree, and XGBoost. XGBoost came out ahead and was the one taken forward into tuning and deployment.

**Tuning** — used `RandomizedSearchCV` across XGBoost's key hyperparameters (n_estimators, learning_rate, max_depth, subsample, colsample_bytree, gamma, lambda, alpha) to land on the best-performing configuration rather than relying on defaults.

**Result** — the final model reached roughly 85% recall on the churn class, prioritizing catching at-risk customers over chasing raw accuracy, since missing a churner is more costly than a false alarm in a retention context.

## Deployment

The trained model and label encoders are stored in an AWS S3 bucket and loaded at runtime by a Streamlit app. The app takes a customer's details as input and returns:

1. A churn probability score
2. A retention action tied to that risk level — loyalty discount for high risk, personalized recommendations for moderate risk, or just maintaining normal engagement for low risk

The app itself runs on an AWS EC2 instance.

## Repository structure

```
├── dataset/
│   ├── train.csv
│   └── test.csv
├── models/
│   ├── churn_prediction_model.pkl
│   └── encoders.pkl
├── notebooks/
│   └── understanding-dataset.ipynb   # EDA, preprocessing, model comparison
├── src/
│   ├── train-and-dump.py             # Final training script + S3 upload
│   └── app.py                        # Streamlit app
└── README.md
```

## Running it locally

```bash
pip install pandas numpy scikit-learn xgboost imbalanced-learn shap streamlit boto3 joblib

# Retrain the model
python src/train-and-dump.py

# Run the app (requires AWS credentials configured for S3 access)
streamlit run src/app.py
```

## What this project reinforced

Working through this end-to-end — from messy behavioral data to a deployed, usable tool — was a good exercise in keeping the business question front and center. It's easy to get pulled toward chasing accuracy, but for a churn problem, recall on the positive class matters more: every customer the model misses is one the business never gets a chance to retain.
