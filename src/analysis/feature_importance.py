"""
Feature importance analysis for landslide conditioning factors.

Methods:
  - Built-in feature importance (RF, GB, XGBoost)
  - Permutation importance (model-agnostic)
  - Recursive Feature Elimination (RFE)

Author: Prasad Nimantha Madusanka Ukwatta Hewage
Contact: pnmadusanka@lincoln.edu.my
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.inspection import permutation_importance
from sklearn.feature_selection import RFE
from sklearn.ensemble import RandomForestClassifier


FEATURE_NAMES = [
    "Slope", "Aspect", "Plan Curvature", "Profile Curvature",
    "Elevation", "TWI", "SPI", "NDVI", "Rainfall",
    "Dist. to Roads", "Dist. to Rivers", "Lithology",
    "Soil Type", "Land Use"
]


def compute_builtin_importance(model, feature_names=None):
    """
    Extract built-in feature importance from tree-based models.
    """
    if feature_names is None:
        feature_names = FEATURE_NAMES

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    else:
        raise AttributeError(
            f"{type(model).__name__} does not have feature_importances_"
        )

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values("importance", ascending=False)

    importance_df["importance_pct"] = (
        importance_df["importance"] / importance_df["importance"].sum() * 100
    )

    return importance_df


def compute_permutation_importance(model, X_test, y_test,
                                    n_repeats=30, feature_names=None):
    """
    Compute permutation-based feature importance (model-agnostic).
    """
    if feature_names is None:
        feature_names = FEATURE_NAMES

    result = permutation_importance(
        model, X_test, y_test,
        n_repeats=n_repeats,
        scoring="roc_auc",
        random_state=42,
        n_jobs=-1
    )

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    }).sort_values("importance_mean", ascending=False)

    return importance_df


def recursive_feature_elimination(X_train, y_train, feature_names=None):
    """
    Rank features using Recursive Feature Elimination with RF.
    """
    if feature_names is None:
        feature_names = FEATURE_NAMES

    estimator = RandomForestClassifier(
        n_estimators=200, random_state=42, n_jobs=-1
    )

    rfe = RFE(estimator=estimator, n_features_to_select=1, step=1)
    rfe.fit(X_train, y_train)

    ranking_df = pd.DataFrame({
        "feature": feature_names,
        "rfe_ranking": rfe.ranking_,
    }).sort_values("rfe_ranking")

    return ranking_df


def ablation_study(model_class, model_params, X_train, y_train,
                   X_test, y_test, feature_names=None):
    """
    Leave-one-out ablation: retrain model without each feature
    and measure AUC drop.
    """
    from sklearn.metrics import roc_auc_score

    if feature_names is None:
        feature_names = FEATURE_NAMES

    base_model = model_class(**model_params)
    base_model.fit(X_train, y_train)
    base_auc = roc_auc_score(
        y_test, base_model.predict_proba(X_test)[:, 1]
    )

    results = []
    for i, feat in enumerate(feature_names):
        mask = [j for j in range(len(feature_names)) if j != i]
        X_train_reduced = X_train[:, mask]
        X_test_reduced = X_test[:, mask]

        reduced_model = model_class(**model_params)
        reduced_model.fit(X_train_reduced, y_train)
        reduced_auc = roc_auc_score(
            y_test, reduced_model.predict_proba(X_test_reduced)[:, 1]
        )

        results.append({
            "feature_removed": feat,
            "reduced_auc": reduced_auc,
            "auc_drop": base_auc - reduced_auc,
        })

    ablation_df = pd.DataFrame(results).sort_values(
        "auc_drop", ascending=False
    )

    print(f"\nAblation Study Results (base AUC: {base_auc:.4f})")
    print("-" * 50)
    for _, row in ablation_df.iterrows():
        direction = "drop" if row["auc_drop"] > 0 else "gain"
        print(f"  Remove {row['feature_removed']:<20s}: "
              f"AUC = {row['reduced_auc']:.4f} "
              f"({direction}: {abs(row['auc_drop']):.4f})")

    return ablation_df


def main():
    print("Feature Importance Analysis Pipeline")
    print("=" * 50)
    print()
    print("This module provides:")
    print("  1. Built-in importance (tree-based models)")
    print("  2. Permutation importance (model-agnostic)")
    print("  3. Recursive Feature Elimination ranking")
    print("  4. Leave-one-out ablation study")
    print()
    print("Import functions and pass trained models + data.")


if __name__ == "__main__":
    main()
