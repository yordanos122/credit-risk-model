import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

RANDOM_STATE = 42

def load_data(path):
    return pd.read_csv(path)

def train_and_log_model(model, params, X_train, y_train, X_test, y_test, model_name):
    with mlflow.start_run(run_name=model_name):

        grid = GridSearchCV(
            model,
            params,
            cv=5,
            scoring="roc_auc",
            n_jobs=-1
        )
        grid.fit(X_train, y_train)

        best_model = grid.best_estimator_

        y_pred = best_model.predict(X_test)
        y_prob = best_model.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1_score": f1_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, y_prob)
        }

        mlflow.log_params(grid.best_params_)
        for k, v in metrics.items():
            mlflow.log_metric(k, v)

        mlflow.sklearn.log_model(
            best_model,
            artifact_path="model",
            registered_model_name=model_name
        )

        return metrics

if __name__ == "__main__":
    mlflow.set_experiment("Credit_Risk_Task_5")

    df = load_data("data/processed/processed_data.csv")

    X = df.drop(columns=["is_high_risk"])
    y = df["is_high_risk"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # Logistic Regression
    lr_params = {
        "C": [0.01, 0.1, 1, 10]
    }

    train_and_log_model(
        LogisticRegression(max_iter=1000),
        lr_params,
        X_train, y_train,
        X_test, y_test,
        "Logistic_Regression"
    )

    # Random Forest
    rf_params = {
        "n_estimators": [100, 200],
        "max_depth": [None, 5, 10]
    }

    train_and_log_model(
        RandomForestClassifier(random_state=RANDOM_STATE),
        rf_params,
        X_train, y_train,
        X_test, y_test,
        "Random_Forest"
    )
