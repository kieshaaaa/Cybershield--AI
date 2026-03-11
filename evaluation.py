
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score,
)
from config import EVALUATION, DATASET


C = {
    "lr"       : "#E74C3C",   
    "rf"       : "#2980B9",  
    "benign"   : "#27AE60",   
    "malicious": "#C0392B",   
    "bg"       : "#F4F6F7",
    "dark"     : "#2C3E50",
    "accent"   : "#F39C12",
}

MODEL_COLORS = ["#E74C3C", "#2980B9", "#8E44AD", "#16A085"]




def evaluate_model(model, X_test, y_test, model_name):
    threshold = EVALUATION["decision_threshold"]
    y_proba   = model.predict_proba(X_test)[:, 1]

   
    y_pred    = (y_proba >= threshold).astype(int)

    metrics = {
        "name"       : model_name,
        "y_pred"     : y_pred,
        "y_proba"    : y_proba,
        "accuracy"   : accuracy_score(y_test, y_pred),
        "precision"  : precision_score(y_test, y_pred, zero_division=0),
        "recall"     : recall_score(y_test, y_pred, zero_division=0),
        "f1"         : f1_score(y_test, y_pred, zero_division=0),
        "roc_auc"    : roc_auc_score(y_test, y_proba),
        "avg_prec"   : average_precision_score(y_test, y_proba),
        "conf_matrix": confusion_matrix(y_test, y_pred),
    }
    return metrics




def print_metrics_table(all_metrics):
    print(f"\n  {'Model':<22} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>8} {'ROC-AUC':>9}")
    
    for m in all_metrics:
        print(f"  {m['name']:<22} {m['accuracy']:>10.4f} {m['precision']:>10.4f} "
              f"{m['recall']:>10.4f} {m['f1']:>8.4f} {m['roc_auc']:>9.4f}")


def print_detailed_report(metrics, y_test):
    class_names = EVALUATION["class_names"]
    print(f"\n Detailed Report: {metrics['name']} ")
    print(classification_report(y_test, metrics["y_pred"],
                                target_names=class_names, digits=4))

    cm   = metrics["conf_matrix"]
    tn, fp, fn, tp = cm.ravel()
    print(f"  Confusion Matrix:")
    print(f"    True Negatives  (Benign  → Benign)    : {tn}")
    print(f"    False Positives (Benign  → Malicious) : {fp}  ← False alarm")
    print(f"    False Negatives (Malicious → Benign)  : {fn}  ← MISSED ATTACK ⚠")
    print(f"    True Positives  (Malicious → Malicious): {tp}")




def _save_or_show(fig, filename):
    out_dir = EVALUATION["plots_output_dir"]
    os.makedirs(out_dir, exist_ok=True)
    if EVALUATION["save_plots"]:
        path = os.path.join(out_dir, filename)
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=C["bg"])
        print(f"  Plot saved → {path}")
    if EVALUATION["show_plots"]:
        plt.show()
    plt.close(fig)


def plot_confusion_matrices(all_metrics, y_test):
    """Side-by-side confusion matrices for each model."""
    n    = len(all_metrics)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    fig.patch.set_facecolor(C["bg"])
    if n == 1:
        axes = [axes]

    class_names = EVALUATION["class_names"]

    for ax, m, col in zip(axes, all_metrics, MODEL_COLORS):
        cm  = m["conf_matrix"]
        cmn = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        sns.heatmap(cmn, annot=False, ax=ax, cmap="Blues",
                    xticklabels=class_names, yticklabels=class_names,
                    linewidths=0.5, cbar_kws={"label": "Proportion"})

        labels = [["TN", "FP"], ["FN", "TP"]]
        for i in range(2):
            for j in range(2):
                color = "white" if cmn[i, j] > 0.5 else C["dark"]
                ax.text(j + 0.5, i + 0.32, labels[i][j], ha="center", va="center",
                        fontsize=14, fontweight="bold", color=color)
                ax.text(j + 0.5, i + 0.68,
                        f"{cm[i,j]:,}\n({cmn[i,j]*100:.1f}%)",
                        ha="center", va="center", fontsize=9, color=color)

        ax.set_title(f"Confusion Matrix\n{m['name']}", fontweight="bold",
                     color=C["dark"], pad=10)
        ax.set_ylabel("Actual")
        ax.set_xlabel("Predicted")

    fig.suptitle("Confusion Matrix Comparison", fontsize=14,
                 fontweight="bold", color=C["dark"], y=1.02)
    _save_or_show(fig, "confusion_matrices.png")


def plot_roc_curves(all_metrics, y_test):
    """ROC curves for all models on one chart."""
    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor(C["bg"])
    ax.set_facecolor(C["bg"])

    for m, col in zip(all_metrics, MODEL_COLORS):
        fpr, tpr, _ = roc_curve(y_test, m["y_proba"])
        ax.plot(fpr, tpr, color=col, linewidth=2.5,
                label=f"{m['name']}  (AUC = {m['roc_auc']:.4f})")
        ax.fill_between(fpr, tpr, alpha=0.05, color=col)

    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, alpha=0.6, label="Random Classifier")
    ax.set_title("ROC Curves — Model Comparison", fontweight="bold",
                 color=C["dark"], fontsize=13)
    ax.set_xlabel("False Positive Rate  (1 − Specificity)")
    ax.set_ylabel("True Positive Rate  (Recall / Sensitivity)")
    ax.legend(fontsize=10, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.05])
    _save_or_show(fig, "roc_curves.png")


def plot_precision_recall_curves(all_metrics, y_test):
    """Precision-Recall curves — better for imbalanced datasets."""
    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor(C["bg"])
    ax.set_facecolor(C["bg"])

    for m, col in zip(all_metrics, MODEL_COLORS):
        prec, rec, _ = precision_recall_curve(y_test, m["y_proba"])
        ax.plot(rec, prec, color=col, linewidth=2.5,
                label=f"{m['name']}  (AP = {m['avg_prec']:.4f})")

    baseline = y_test.mean()
    ax.axhline(baseline, color="gray", linestyle=":", linewidth=1.2,
               label=f"Baseline (no-skill = {baseline:.2f})")

    ax.set_title("Precision–Recall Curves", fontweight="bold",
                 color=C["dark"], fontsize=13)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    _save_or_show(fig, "precision_recall_curves.png")


def plot_metrics_comparison(all_metrics):
    """Grouped bar chart comparing all metrics across models."""
    metric_keys  = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    metric_labels= ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]

    x     = np.arange(len(metric_labels))
    width = 0.8 / len(all_metrics)

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor(C["bg"])
    ax.set_facecolor(C["bg"])

    for i, (m, col) in enumerate(zip(all_metrics, MODEL_COLORS)):
        vals   = [m[k] for k in metric_keys]
        offset = (i - len(all_metrics) / 2 + 0.5) * width
        bars   = ax.bar(x + offset, vals, width * 0.9, label=m["name"],
                        color=col, alpha=0.85, edgecolor="white")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.005,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylim(0, 1.12)
    ax.set_title("Model Performance Comparison — All Metrics",
                 fontweight="bold", color=C["dark"], fontsize=13)
    ax.set_ylabel("Score")
    ax.legend(fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    _save_or_show(fig, "metrics_comparison.png")


def plot_feature_importance(trained_models, selected_features):
    
    n_models = sum(1 for name in trained_models if name in
                   ["Random Forest", "Logistic Regression"])
    if n_models == 0:
        return

    fig, axes = plt.subplots(1, n_models, figsize=(7 * n_models, 5))
    fig.patch.set_facecolor(C["bg"])
    if n_models == 1:
        axes = [axes]

    ax_idx = 0
    for name, info in trained_models.items():
        model = info["model"]
        ax    = axes[ax_idx]
        ax.set_facecolor(C["bg"])

        if name == "Random Forest":
            importances = pd.Series(model.feature_importances_, index=selected_features)
            title       = "Feature Importances\n(Random Forest — Mean Decrease Impurity)"
            color       = C["rf"]

        elif name == "Logistic Regression":
            importances = pd.Series(np.abs(model.coef_[0]), index=selected_features)
            title       = "Feature Weights |coef|\n(Logistic Regression — absolute value)"
            color       = C["lr"]

        else:
            continue

        importances = importances.sort_values()
        bar_colors  = [color if v >= importances.mean() else "#AED6F1"
                       for v in importances.values]
        importances.plot(kind="barh", ax=ax, color=bar_colors, edgecolor="white")
        ax.axvline(importances.mean(), color=C["accent"], linestyle="--",
                   linewidth=1.5, label=f"Mean = {importances.mean():.4f}")
        ax.set_title(title, fontweight="bold", color=C["dark"])
        ax.set_xlabel("Importance / |Weight|")
        ax.legend(fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax_idx += 1

    fig.suptitle("Feature Importance by Model", fontsize=13,
                 fontweight="bold", color=C["dark"])
    _save_or_show(fig, "feature_importance.png")


def plot_summary_scorecard(all_metrics, cv_data):
    """Clean visual scorecard with all key numbers."""
    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor(C["dark"])
    ax.set_facecolor(C["dark"])
    ax.axis("off")

    cols  = ["Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "CV F1"]
    rows  = []
    for m in all_metrics:
        cv_f1 = cv_data.get(m["name"], {}).get("cv_f1", "—")
        cv_f1_str = f"{cv_f1:.4f}" if isinstance(cv_f1, float) else cv_f1
        rows.append([
            m["name"],
            f"{m['accuracy']:.4f}",
            f"{m['precision']:.4f}",
            f"{m['recall']:.4f}",
            f"{m['f1']:.4f}",
            f"{m['roc_auc']:.4f}",
            cv_f1_str,
        ])

    table = ax.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 2.2)

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#4A4A4A")
        if row == 0:
            cell.set_facecolor("#1A252F")
            cell.set_text_props(color="white", fontweight="bold")
        elif col == 0:
            cell.set_facecolor("#2E4057")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#2C3E50")
            cell.set_text_props(color="#ECF0F1")

    ax.set_title("Final Performance Scorecard", fontsize=14,
                 fontweight="bold", color="white", pad=20)
    _save_or_show(fig, "scorecard.png")




def run_evaluation(trained_models, X_test, y_test, selected_features):
    
    
    

    all_metrics = []
    cv_data     = {}

    for name, info in trained_models.items():
        m = evaluate_model(info["model"], X_test, y_test, name)
        m["cv_f1"] = info["cv_f1"]
        all_metrics.append(m)
        cv_data[name] = {"cv_f1": info["cv_f1"], "cv_std": info["cv_std"]}

 
    print_metrics_table(all_metrics)
    for m in all_metrics:
        print_detailed_report(m, y_test)

    
    best = max(all_metrics, key=lambda x: x["f1"])
    print(f"\n Best Model (by F1): {best['name']}  "
          f"F1={best['f1']:.4f}  AUC={best['roc_auc']:.4f}")

    
    print("\n  Generating plots...")
    plot_confusion_matrices(all_metrics, y_test)
    plot_roc_curves(all_metrics, y_test)
    plot_precision_recall_curves(all_metrics, y_test)
    plot_metrics_comparison(all_metrics)
    plot_feature_importance(trained_models, selected_features)
    plot_summary_scorecard(all_metrics, cv_data)

    return all_metrics


if __name__ == "__main__":
    from data_preprocessing import run_preprocessing
    from feature_selection import run_feature_selection
    from model_training import run_model_training

    X_train, X_test, y_train, y_test, features, scaler, _ = run_preprocessing()
    X_tr, X_te, sel_f, _ = run_feature_selection(X_train, X_test, y_train, features)
    models = run_model_training(X_tr, y_train)
    run_evaluation(models, X_te, y_test, sel_f)
