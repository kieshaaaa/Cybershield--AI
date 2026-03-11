

import time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from config import LOGISTIC_REGRESSION as LR_CFG, RANDOM_FOREST as RF_CFG, EVALUATION, DATASET



def train_logistic_regression(X_train, y_train):
  
    print("\nTraining Logistic Regression...")
    model = LogisticRegression(
        C            = LR_CFG["C"],
        max_iter     = LR_CFG["max_iter"],
        solver       = LR_CFG["solver"],
        class_weight = LR_CFG["class_weight"],
        random_state = DATASET["random_seed"],
    )

    start = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - start

    print(f"  [LR] Training complete  ({elapsed:.3f}s)")
    print(f"  [LR] Solver iterations : {model.n_iter_[0]}")

    return model




def train_random_forest(X_train, y_train):
   
    print("\nTraining Random Forest...")

    model = RandomForestClassifier(
        n_estimators     = RF_CFG["n_estimators"],
        max_depth        = RF_CFG["max_depth"],
        min_samples_split= RF_CFG["min_samples_split"],
        min_samples_leaf = RF_CFG["min_samples_leaf"],
        max_features     = RF_CFG["max_features"],
        class_weight     = RF_CFG["class_weight"],
        n_jobs           = RF_CFG["n_jobs"],
        random_state     = DATASET["random_seed"],
    )

    start = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - start

    print(f"  [RF] Training complete  ({elapsed:.3f}s)")
    print(f"  [RF] Trees built        : {model.n_estimators}")
    print(f"  [RF] Features used      : {model.n_features_in_}")

    return model




def cross_validate_model(model, X_train, y_train, model_name):
    """Runs Stratified K-Fold CV and returns mean F1 score."""
    k   = EVALUATION["cross_val_folds"]
    cv  = StratifiedKFold(n_splits=k, shuffle=True, random_state=DATASET["random_seed"])

    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1)
    print(f"  [{model_name}] {k}-Fold CV F1 Scores : {[round(s, 4) for s in scores]}")
    print(f"  [{model_name}] Mean CV F1            : {scores.mean():.4f} ± {scores.std():.4f}")
    return scores




def run_model_training(X_train, y_train):
    print("\n" + "=" * 60)
    print("  STEP 3 — MODEL TRAINING")
    print("=" * 60)

    trained_models = {}

    
    if LR_CFG["enabled"]:
        lr_model = train_logistic_regression(X_train, y_train)
        lr_cv    = cross_validate_model(lr_model, X_train, y_train, "LR")
        trained_models["Logistic Regression"] = {
            "model"  : lr_model,
            "cv_f1"  : lr_cv.mean(),
            "cv_std" : lr_cv.std(),
        }
    else:
        print("  [LR] Skipped (set 'enabled': True in config.py to activate)")

   
    if RF_CFG["enabled"]:
        rf_model = train_random_forest(X_train, y_train)
        rf_cv    = cross_validate_model(rf_model, X_train, y_train, "RF")
        trained_models["Random Forest"] = {
            "model"  : rf_model,
            "cv_f1"  : rf_cv.mean(),
            "cv_std" : rf_cv.std(),
        }
    else:
        print("  [RF] Skipped (set 'enabled': True in config.py to activate)")

    if not trained_models:
        raise RuntimeError("No models were trained. Enable at least one model in config.py.")

    print(f"\n  Models trained: {list(trained_models.keys())}")
    return trained_models


if __name__ == "__main__":
    from data_preprocessing import run_preprocessing
    from feature_selection import run_feature_selection
    X_train, X_test, y_train, y_test, features, scaler, _ = run_preprocessing()
    X_train_s, X_test_s, sel_features, _ = run_feature_selection(X_train, X_test, y_train, features)
    run_model_training(X_train_s, y_train)
