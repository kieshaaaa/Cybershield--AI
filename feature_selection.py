import pandas as pd
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from config import FEATURE_SELECTION



def anova_selection(X_train, y_train, feature_names):
    
    k = FEATURE_SELECTION["top_k"] or X_train.shape[1]
    k = min(k, X_train.shape[1])

    selector = SelectKBest(score_func=f_classif, k=k)
    selector.fit(X_train, y_train)

    scores_df = pd.DataFrame({
        "Feature" : feature_names,
        "F-Score" : selector.scores_,
        "P-Value" : selector.pvalues_,
    }).sort_values("F-Score", ascending=False).reset_index(drop=True)

    scores_df["Significant"] = scores_df["P-Value"] < 0.05
    return selector, scores_df




def mutual_info_selection(X_train, y_train, feature_names):
   
    k = FEATURE_SELECTION["top_k"] or X_train.shape[1]
    k = min(k, X_train.shape[1])

    selector = SelectKBest(score_func=mutual_info_classif, k=k)
    selector.fit(X_train, y_train)

    scores_df = pd.DataFrame({
        "Feature"    : feature_names,
        "MI-Score"   : selector.scores_,
        "P-Value"    : [None] * len(feature_names),
        "Significant": [True if s > 0 else False for s in selector.scores_],
    }).sort_values("MI-Score", ascending=False).reset_index(drop=True)

    return selector, scores_df



def print_scores(scores_df, method, selected_features):
    score_col = "F-Score" if method == "anova" else "MI-Score"
    print(f"\n  Feature Rankings ({method.upper()}):")
    print(f"  {'Rank':<5} {'Feature':<28} {'Score':>10}  {'Selected'}")
    print("  " + "-" * 58)
    for i, row in scores_df.iterrows():
        selected = "yes" if row["Feature"] in selected_features else "  no"
        score    = f"{row[score_col]:>10.2f}" if row[score_col] is not None else f"{'N/A':>10}"
        print(f"  {i+1:<5} {row['Feature']:<28} {score}  {selected}")



def apply_selection(selector, X_train, X_test, feature_names):
    
    selected_mask     = selector.get_support()
    selected_features = [f for f, s in zip(feature_names, selected_mask) if s]

    X_train_sel = X_train[selected_features]
    X_test_sel  = X_test[selected_features]

    return X_train_sel, X_test_sel, selected_features




def run_feature_selection(X_train, X_test, y_train, feature_names):
    
    

    method = FEATURE_SELECTION["method"].lower()

    if method == "none":
        print("  Feature selection: DISABLED — using all features")
        return X_train, X_test, feature_names, None

    elif method == "anova":
        selector, scores_df = anova_selection(X_train, y_train, feature_names)

    elif method == "mutual_info":
        selector, scores_df = mutual_info_selection(X_train, y_train, feature_names)

    else:
        raise ValueError(f"Unknown method '{method}'. Use 'anova', 'mutual_info', or 'none'.")

    X_train_sel, X_test_sel, selected = apply_selection(selector, X_train, X_test, feature_names)
    print_scores(scores_df, method, selected)

    print(f"\n  Top {len(selected)} features selected: {selected}")

    return X_train_sel, X_test_sel, selected, scores_df


if __name__ == "__main__":
    from data_preprocessing import run_preprocessing
    X_train, X_test, y_train, y_test, features, scaler, _ = run_preprocessing()
    run_feature_selection(X_train, X_test, y_train, features)
