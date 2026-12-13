"""
MODEL BUILDING AND EXPERIMENT TRACKING
Predictive Maintenance - Engine Failure Classification

Workflow:
1. Load prepared train/test datasets.
2. Train and tune four classification algorithms.
3. Track experiments using MLflow.
4. Compare models using cross-validation Recall.
5. Evaluate the selected model on untouched test data.
6. Save the best model and evaluation artifacts.
"""

import json
import joblib
import warnings
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn

from pathlib import Path

from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, BaggingClassifier, AdaBoostClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ==================================================
# 1. DEFINE PROJECT PATHS AND CONFIGURATIONS
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_DIR / "data" / "processed"
MODEL_DIR = PROJECT_DIR / "models"
REPORT_DIR = MODEL_DIR / "evaluation"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Engine Condition"
RANDOM_STATE = 42
SCORING = "balanced_accuracy"

# ==================================================
# 2. LOAD PREPARED DATA
# ==================================================

X_train = pd.read_csv(DATA_DIR / "X_train.csv")
X_test = pd.read_csv(DATA_DIR / "X_test.csv")

y_train = pd.read_csv(DATA_DIR / "y_train.csv").iloc[:, 0]
y_test = pd.read_csv(DATA_DIR / "y_test.csv").iloc[:, 0]

print("Datasets loaded successfully.")

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

# ==================================================
# 3. VALIDATE DATA
# ==================================================

assert list(X_train.columns) == list(X_test.columns), \
    "Training and testing features do not match."

assert set(y_train.unique()) == {0, 1}, \
    "Expected binary target labels 0 and 1."

assert set(y_test.unique()) == {0, 1}, \
    "Expected binary target labels 0 and 1."

assert X_train.isnull().sum().sum() == 0, \
    "Missing values detected in training data."

assert X_test.isnull().sum().sum() == 0, \
    "Missing values detected in test data."

print("\nData validation successful.")
print("Class 1 = Engine Failure")
print("Class 0 = No Engine Failure")

# ==========================================================
# 3A. CALCULATE CLASS WEIGHT TO HANDLE IMBALANCE
# ==========================================================

class_counts = y_train.value_counts()

class_weight = (
    class_counts.get(0, 0) /
    class_counts.get(1, 1)
)

print("Calculated class weight:", class_weight)

# ==================================================
# 4. DEFINE CROSS-VALIDATION
# ==================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)


# ==================================================
# 5. DEFINE MODELS AND SEARCH PARAMETERS
# ==================================================

models = {
    "Logistic Regression": {
        "pipeline": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=2000,
                random_state=RANDOM_STATE
            ))
        ]),
        "params": {
            "classifier__C": [0.1, 1, 10]
        }
    },

    "Decision Tree": {
        "pipeline": DecisionTreeClassifier(
            random_state=RANDOM_STATE
        ),
        "params": {
            "max_depth": [3, 5, None],
            "min_samples_leaf": [1, 5]
        }
    },

    "Bagging Classifier": {
        "pipeline": BaggingClassifier(
            random_state=RANDOM_STATE
        ),
        "params": {
            "n_estimators": [100, 200]
        }
    },

    "Random Forest": {
        "pipeline": RandomForestClassifier(
            random_state=RANDOM_STATE,
            n_jobs=1
        ),
        "params": {
            "n_estimators": [100, 200],
            "max_depth": [None, 10],
            "min_samples_leaf": [1, 2]
        }
    },

    "AdaBoost": {
        "pipeline": AdaBoostClassifier(
            random_state=RANDOM_STATE
        ),
        "params": {
            "n_estimators": [100, 200],
            "learning_rate": [0.01, 0.1]
        }
    },

    "Gradient Boosting": {
        "pipeline": GradientBoostingClassifier(
            random_state=RANDOM_STATE
        ),
        "params": {
            "n_estimators": [100, 200],
            "learning_rate": [0.01, 0.1]
        }
    },

    "XGBoost": {
        "pipeline": XGBClassifier(
            scale_pos_weight=class_weight,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=1
        ),
        "params": {
            "n_estimators": [100, 200],
            "max_depth": [3, 5],
            "learning_rate": [0.05, 0.1]
        }
    }
}

# ==================================================
# 6. INITIALISE MLFLOW
# ==================================================

mlflow.set_tracking_uri("file:./mlruns")

mlflow.set_experiment(
    "predictive-maintenance-engine-failure"
)

print("\nMLflow experiment initialised.")

# ==================================================
# 7. MODEL EXPERIMENTATION AND TUNING
# ==================================================

results = []
trained_models = {}

with mlflow.start_run(
    run_name="Engine_Failure_Model_Comparison"
) as main_run:

    mlflow.log_param("target", TARGET)
    mlflow.log_param("positive_class", 1)
    mlflow.log_param("negative_class", 0)
    mlflow.log_param("cv_strategy", "StratifiedKFold")
    mlflow.log_param("cv_folds", 5)
    mlflow.log_param("primary_metric", SCORING)
    mlflow.log_param("random_state", RANDOM_STATE)

    for model_name, config in models.items():

        print("\n" + "=" * 55)
        print("Training:", model_name)
        print("=" * 55)

        grid = GridSearchCV(
            estimator=config["pipeline"],
            param_grid=config["params"],
            scoring= SCORING,
            cv=cv,
            n_jobs=-1,
            refit=True,
            return_train_score=True
        )

        # Fit using training data only
        grid.fit(X_train, y_train)

        best_model = grid.best_estimator_

        trained_models[model_name] = best_model

        best_index = grid.best_index_

        cv_recall = grid.best_score_

        cv_std = grid.cv_results_[
            "std_test_score"
        ][best_index]

        # ------------------------------------------
        # LOG PARENT RUN FOR EACH MODEL
        # ------------------------------------------

        with mlflow.start_run(
            run_name=model_name.replace(" ", "_"),
            nested=True
        ):

            mlflow.log_param("model_name", model_name)
            mlflow.log_param("tuning_method", "GridSearchCV")
            mlflow.log_param("cv_folds", 5)
            mlflow.log_param("scoring", "balanced_accuracy")

            mlflow.log_params({
                key: str(value)
                for key, value in grid.best_params_.items()
            })

            mlflow.log_metric(
                "cv_best_balanced_accuracy", float(cv_recall)
            )

            mlflow.log_metric(
                "cv_balanced_accuracy_std", float(cv_std)
            )

            # Log every parameter combination
            for idx, candidate in enumerate(
                grid.cv_results_["params"]
            ):

                with mlflow.start_run(
                    run_name=f"Candidate_{idx + 1}",
                    nested=True
                ):

                    mlflow.log_params({
                        key: str(value)
                        for key, value in candidate.items()
                    })

                    mlflow.log_metric(
                        "mean_cv_balanced_accuracy",
                        float(grid.cv_results_[
                            "mean_test_score"
                        ][idx])
                    )

                    mlflow.log_metric(
                        "std_cv_balanced_accuracy",
                        float(grid.cv_results_[
                            "std_test_score"
                        ][idx])
                    )

        results.append({
            "Model": model_name,
            "Best CV Balanced Acc": cv_recall,
            "CV Balanced Acc Std": cv_std,
            "Best Parameters": str(grid.best_params_)
        })

        print("Best Parameters:", grid.best_params_)
        print("Mean CV Balanced Acc:", round(cv_recall, 4))
        print("CV Balanced Acc Std:", round(cv_std, 4))

# ==================================================
# 8. COMPARE MODELS
# ==================================================

comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    by="Best CV Balanced Acc",
    ascending=False
).reset_index(drop=True)

print("\nMODEL COMPARISON")
print(comparison.to_string(index=False))

comparison.to_csv(
    REPORT_DIR / "model_comparison.csv",
    index=False
)

# ==================================================
# 9. SELECT BEST MODEL USING CV BALANCED ACCURACY
# ==================================================

best_model_name = comparison.iloc[0]["Model"]

best_model = trained_models[best_model_name]

print("\nSelected model:", best_model_name)

# ==================================================
# 10. FINAL TEST EVALUATION
# ==================================================

# Test data is used only after model selection.

y_pred = best_model.predict(X_test)

y_probability = best_model.predict_proba(X_test)[:, 1]

test_metrics = {
    "Test Accuracy": accuracy_score(y_test, y_pred),
    "Test Precision": precision_score(
        y_test, y_pred, zero_division=0
    ),
    "Test Recall": recall_score(
        y_test, y_pred, pos_label=1, zero_division=0
    ),
    "Test F1 Score": f1_score(
        y_test, y_pred, pos_label=1, zero_division=0
    )
}

print("\nFINAL TEST PERFORMANCE")

for metric, value in test_metrics.items():
    print(metric, ":", round(value, 4))

# ==================================================
# 11. CONFUSION MATRIX AND CLASSIFICATION REPORT
# ==================================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

print("\nCONFUSION MATRIX")
print(cm)

report = classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["No Failure", "Failure"],
    zero_division=0
)

print("\nCLASSIFICATION REPORT")
print(report)

with open(
    REPORT_DIR / "classification_report.txt",
    "w"
) as file:
    file.write(report)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Failure", "Failure"]
)

disp.plot()
plt.title(f"Confusion Matrix - {best_model_name}")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "confusion_matrix.png"
)

plt.close()

# ==================================================
# 12. FINAL MLFLOW RUN
# ==================================================

with mlflow.start_run(
    run_name="Final_Selected_Engine_Model"
):

    mlflow.log_param("selected_model", best_model_name)

    for metric, value in test_metrics.items():
        mlflow.log_metric(metric, float(value))

    mlflow.log_artifact(
        str(REPORT_DIR / "model_comparison.csv")
    )

    mlflow.log_artifact(
        str(REPORT_DIR / "classification_report.txt")
    )

    mlflow.log_artifact(
        str(REPORT_DIR / "confusion_matrix.png")
    )

    mlflow.sklearn.log_model(
        best_model,
        artifact_path="best_engine_model"
    )

# ==================================================
# 13. SAVE SELECTED MODEL LOCALLY
# ==================================================

joblib.dump(
    best_model,
    MODEL_DIR / "best_engine_condition_model.joblib"
)

# ==================================================
# 14. SAVE FINAL MODEL METADATA
# ==================================================

metadata = {
    "project": "Predictive Maintenance",
    "target": TARGET,
    "positive_class": 1,
    "negative_class": 0,
    "selected_model": best_model_name,
    "selection_metric": "Cross-validation Balanced Accuracy",
    "cv_folds": 5,
    "test_metrics": {
        key: round(float(value), 4)
        for key, value in test_metrics.items()
    },
    "features": list(X_train.columns)
}

with open(
    MODEL_DIR / "model_metadata.json",
    "w"
) as file:
    json.dump(metadata, file, indent=4)

print("\n" + "=" * 55)
print("MODEL BUILDING COMPLETED SUCCESSFULLY")
print("=" * 55)

print("Selected model:", best_model_name)
print("Saved model:", MODEL_DIR / "best_engine_condition_model.joblib")
print("MLflow tracking directory: mlruns/")
print("Evaluation artifacts:", REPORT_DIR)

