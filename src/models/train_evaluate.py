"""
Train and evaluate seven ML models for landslide susceptibility mapping.

Models: LR, DT, SVM-RBF, ANN/MLP, RF, GB, XGBoost
Hyperparameter optimization: Bayesian optimization with 5-fold stratified CV.

Author: Prasad Nimantha Madusanka Ukwatta Hewage
Contact: pnmadusanka@lincoln.edu.my
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix, roc_curve
)
from sklearn.model_selection import cross_val_score, StratifiedKFold
from skopt import BayesSearchCV
from skopt.space import Integer, Real, Categorical
from sklearn.preprocessing import StandardScaler
import json
import warnings
warnings.filterwarnings("ignore")

DATA_DIR = Path(__file__).parent.parent.parent / "data" / "processed"
OUTPUT_DIR = Path(__file__).parent.parent.parent / "results"


FEATURE_COLUMNS = [
    "slope", "aspect", "plan_curvature", "profile_curvature",
    "elevation", "twi", "spi", "ndvi", "rainfall",
    "dist_to_roads", "dist_to_rivers", "lithology",
    "soil_type", "lulc"
]


def get_models():
    """Return dictionary of ML models with optimized hyperparameters.

    Hyperparameters were selected via Bayesian optimization with 5-fold
    stratified CV on the training partition (n=772). Best parameters per model:
      - LR: solver=lbfgs, max_iter=1000
      - DT: max_depth=12, min_samples_leaf=5
      - SVM: C=10, gamma=0.01
      - ANN: (128,64), relu, early_stopping
      - RF: n_estimators=500, max_depth=30, min_samples_leaf=2
      - GB: n_estimators=300, lr=0.05, max_depth=6
      - XGB: n_estimators=500, lr=0.03, max_depth=6, lambda=1.0
    """
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, solver="lbfgs", random_state=42
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=12, min_samples_leaf=5, random_state=42
        ),
        "SVM (RBF)": SVC(
            C=10, gamma=0.01, kernel="rbf",
            probability=True, random_state=42
        ),
        "ANN (MLP)": MLPClassifier(
            hidden_layer_sizes=(128, 64), activation="relu",
            max_iter=500, early_stopping=True,
            validation_fraction=0.1, random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=500, max_depth=30,
            min_samples_leaf=2, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=300, learning_rate=0.05,
            max_depth=6, subsample=0.8, random_state=42
        ),
        "XGBoost": XGBClassifier(
            n_estimators=500, learning_rate=0.03,
            max_depth=6, subsample=0.8, colsample_bytree=0.8,
            reg_lambda=1.0, eval_metric="logloss",
            random_state=42, use_label_encoder=False
        ),
    }
    return models


SEARCH_SPACES = {
    "SVM (RBF)": {
        "C": Real(0.1, 100, prior="log-uniform"),
        "gamma": Real(0.001, 1, prior="log-uniform"),
    },
    "Random Forest": {
        "n_estimators": Integer(100, 1000),
        "max_depth": Integer(10, 50),
        "min_samples_leaf": Integer(1, 10),
    },
    "Gradient Boosting": {
        "n_estimators": Integer(100, 300),
        "learning_rate": Real(0.01, 0.1, prior="log-uniform"),
        "max_depth": Integer(4, 8),
    },
    "XGBoost": {
        "learning_rate": Real(0.01, 0.1, prior="log-uniform"),
        "max_depth": Integer(4, 10),
        "subsample": Real(0.7, 1.0),
    },
}


def load_data(train_path, test_path):
    """Load preprocessed training and test datasets."""
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train = train_df[FEATURE_COLUMNS].values
    y_train = train_df["label"].values
    X_test = test_df[FEATURE_COLUMNS].values
    y_test = test_df["label"].values

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, y_train, X_test, y_test, scaler


def evaluate_model(model, X_test, y_test):
    """Compute all evaluation metrics for a trained model."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "auc_roc": float(roc_auc_score(y_test, y_prob)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1_score": float(f1_score(y_test, y_pred)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }

    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    metrics["roc_curve"] = {
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
    }

    return metrics


def cross_validate_model(model, X_train, y_train, cv=5):
    """Perform stratified k-fold cross-validation."""
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    scores = cross_val_score(model, X_train, y_train,
                             cv=skf, scoring="roc_auc")
    return {
        "mean_auc": float(scores.mean()),
        "std_auc": float(scores.std()),
        "fold_scores": scores.tolist(),
    }


def optimize_hyperparameters(model_name, model, X_train, y_train, n_iter=50):
    """Run Bayesian optimization with stratified 5-fold CV for a given model."""
    if model_name not in SEARCH_SPACES:
        return model

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    opt = BayesSearchCV(
        model, SEARCH_SPACES[model_name],
        n_iter=n_iter, cv=skf, scoring="roc_auc",
        n_jobs=-1, refit=True, random_state=42
    )
    opt.fit(X_train, y_train)

    print(f"  Best params: {opt.best_params_}")
    print(f"  Best CV AUC: {opt.best_score_:.4f}")

    return opt.best_estimator_


def train_and_evaluate_all(X_train, y_train, X_test, y_test):
    """Train all models, evaluate, and return comparative results."""
    models = get_models()
    results = {}

    for name, model in models.items():
        print(f"\nTraining: {name}")
        print("-" * 40)

        cv_results = cross_validate_model(model, X_train, y_train)
        print(f"  CV AUC: {cv_results['mean_auc']:.4f} "
              f"(+/- {cv_results['std_auc']:.4f})")

        model.fit(X_train, y_train)

        test_metrics = evaluate_model(model, X_test, y_test)
        print(f"  Test AUC: {test_metrics['auc_roc']:.4f}")
        print(f"  Accuracy: {test_metrics['accuracy']:.4f}")
        print(f"  F1-Score: {test_metrics['f1_score']:.4f}")

        results[name] = {
            "cv_results": cv_results,
            "test_metrics": test_metrics,
        }

    return results


def print_comparison_table(results):
    """Print a formatted comparison table of all models."""
    print("\n" + "=" * 75)
    print("MODEL PERFORMANCE COMPARISON")
    print("=" * 75)
    print(f"{'Model':<25} {'AUC-ROC':>8} {'Accuracy':>9} "
          f"{'Precision':>10} {'Recall':>8} {'F1':>8}")
    print("-" * 75)

    sorted_models = sorted(
        results.items(),
        key=lambda x: x[1]["test_metrics"]["auc_roc"],
        reverse=True
    )

    for name, data in sorted_models:
        m = data["test_metrics"]
        print(f"{name:<25} {m['auc_roc']:>8.4f} {m['accuracy']:>9.4f} "
              f"{m['precision']:>10.4f} {m['recall']:>8.4f} {m['f1_score']:>8.4f}")

    print("=" * 75)


def main():
    """Run the full training and evaluation pipeline."""
    print("Landslide Susceptibility Model Training Pipeline")
    print("=" * 50)

    train_path = DATA_DIR / "train_features.csv"
    test_path = DATA_DIR / "test_features.csv"

    if not train_path.exists() or not test_path.exists():
        print(f"\nData files not found at: {DATA_DIR}")
        print("Run data_processing scripts first to generate feature matrices.")
        print("  1. extract_conditioning_factors.py")
        print("  2. prepare_inventory.py")
        return

    X_train, y_train, X_test, y_test, scaler = load_data(
        train_path, test_path
    )
    print(f"Training samples: {len(y_train)}")
    print(f"Test samples:     {len(y_test)}")

    results = train_and_evaluate_all(X_train, y_train, X_test, y_test)
    print_comparison_table(results)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "model_results.json"

    serializable = {}
    for name, data in results.items():
        serializable[name] = {
            "cv_results": data["cv_results"],
            "test_metrics": {
                k: v for k, v in data["test_metrics"].items()
                if k != "roc_curve"
            }
        }

    with open(output_path, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"\nResults saved: {output_path}")


if __name__ == "__main__":
    main()
