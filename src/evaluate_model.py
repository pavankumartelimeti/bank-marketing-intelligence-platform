"""Evaluate all trained candidates on the held-out TEST set and produce reports + charts.

Usage:  python -m src.evaluate_model      (run after src.train_model)
Outputs (reports/): metrics.json, roc_curves.json, pr_curves.json, feature_importance.csv,
lr_coefficients.csv, lift_table.csv, model_interpretation.md, figures/*.png
It also adds the test metrics to models/model_metadata.json.
"""
import json

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report,  # noqa: E402
                             confusion_matrix, f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)

from src.config import (CANDIDATES_DIR, CLEAN_CSV, FIGURES_DIR, METADATA_PATH, RANDOM_STATE, REPORTS_DIR)
from src.feature_engineering import CATEGORICAL, get_train_test
from src.train_model import slug

MODEL_NAMES = ["Logistic Regression", "Decision Tree", "Random Forest"]


def threshold_metrics(y_true, proba, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "classification_report": classification_report(y_true, pred, target_names=["no", "yes"], output_dict=True,
                                                       zero_division=0),
    }


def lift_table(y_true, proba, n_bins: int = 10) -> pd.DataFrame:
    """Decile table: customers ranked by score; shows how many subscribers each slice captures."""
    d = pd.DataFrame({"y": np.asarray(y_true), "p": proba}).sort_values("p", ascending=False).reset_index(drop=True)
    d["decile"] = pd.qcut(d.index, n_bins, labels=range(1, n_bins + 1))
    g = d.groupby("decile", observed=True).agg(customers=("y", "size"), subscribers=("y", "sum"),
                                               avg_score=("p", "mean")).reset_index()
    g["conversion_rate_pct"] = (100 * g["subscribers"] / g["customers"]).round(2)
    g["cum_customers_pct"] = (100 * g["customers"].cumsum() / g["customers"].sum()).round(1)
    g["cum_capture_pct"] = (100 * g["subscribers"].cumsum() / g["subscribers"].sum()).round(1)
    g["lift"] = (g["conversion_rate_pct"] / (100 * d["y"].mean())).round(2)
    return g


def aggregate_ohe(names, values) -> pd.Series:
    """Sum encoded-column importances back to their original feature."""
    out = {}
    for n, v in zip(names, values):
        base = next((c for c in CATEGORICAL if n.startswith(c + "_")), n)
        out[base] = out.get(base, 0.0) + float(v)
    return pd.Series(out).sort_values(ascending=False)


def native_importance(pipe) -> pd.Series | None:
    model = pipe.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        names = pipe.named_steps["prep"].get_feature_names_out()
        return aggregate_ohe(names, model.feature_importances_)
    return None


def run() -> dict:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CLEAN_CSV)
    X_train, X_test, y_train, y_test = get_train_test(df)
    meta = json.loads(METADATA_PATH.read_text())
    cv = meta["cv_summary"]

    metrics, roc_data, pr_data, probas = {}, {}, {}, {}
    pipes = {n: joblib.load(CANDIDATES_DIR / f"{slug(n)}.joblib") for n in MODEL_NAMES}
    for name, pipe in pipes.items():
        proba = pipe.predict_proba(X_test)[:, 1]
        probas[name] = proba
        thr = cv[name]["tuned_threshold"]
        metrics[name] = {
            "roc_auc": roc_auc_score(y_test, proba),
            "average_precision": average_precision_score(y_test, proba),
            "cv_roc_auc": cv[name]["cv_roc_auc"],
            "cv_roc_auc_std": cv[name]["cv_roc_auc_std"],
            "best_params": cv[name]["best_params"],
            "at_default_0.5": threshold_metrics(y_test, proba, 0.5),
            "at_tuned_threshold": threshold_metrics(y_test, proba, thr),
        }
        fpr, tpr, _ = roc_curve(y_test, proba)
        idx = np.linspace(0, len(fpr) - 1, min(400, len(fpr))).astype(int)
        roc_data[name] = {"fpr": fpr[idx].tolist(), "tpr": tpr[idx].tolist()}
        pr, rc, _ = precision_recall_curve(y_test, proba)
        idx = np.linspace(0, len(pr) - 1, min(400, len(pr))).astype(int)
        pr_data[name] = {"precision": pr[idx].tolist(), "recall": rc[idx].tolist()}

    best = meta["model_name"]
    metrics["_best_model"] = best
    metrics["_test_positive_rate"] = float(np.mean(y_test))
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (REPORTS_DIR / "roc_curves.json").write_text(json.dumps(roc_data))
    (REPORTS_DIR / "pr_curves.json").write_text(json.dumps(pr_data))

    # ---- text report
    rep_lines = []
    for n in MODEL_NAMES:
        for key in ("at_default_0.5", "at_tuned_threshold"):
            m = metrics[n][key]
            rep_lines.append(f"=== {n} | {key} (threshold={m['threshold']}) | test ROC-AUC={metrics[n]['roc_auc']:.4f}")
            rep_lines.append(classification_report(y_test, (probas[n] >= m["threshold"]).astype(int),
                                                   target_names=["no", "yes"], zero_division=0))
    (REPORTS_DIR / "classification_reports.txt").write_text("\n".join(rep_lines))

    # ---- lift / gain for the best model
    lift = lift_table(y_test, probas[best])
    lift.to_csv(REPORTS_DIR / "lift_table.csv", index=False)

    # ---- importance for the best model
    best_pipe = pipes[best]
    perm = permutation_importance(best_pipe, X_test, y_test, scoring="roc_auc", n_repeats=5,
                                  random_state=RANDOM_STATE, n_jobs=1)
    imp = pd.DataFrame({"feature": X_test.columns, "importance": perm.importances_mean,
                        "std": perm.importances_std}).sort_values("importance", ascending=False)
    imp.to_csv(REPORTS_DIR / "feature_importance.csv", index=False)
    native = native_importance(best_pipe)
    if native is not None:
        native.rename("native_importance").to_csv(REPORTS_DIR / "feature_importance_native.csv")

    # ---- Logistic Regression coefficients (direction of association)
    lr = pipes["Logistic Regression"]
    names = lr.named_steps["prep"].get_feature_names_out()
    coef = pd.DataFrame({"feature": names, "coefficient": lr.named_steps["model"].coef_[0]})
    coef["odds_ratio"] = np.exp(coef["coefficient"])
    coef = coef.reindex(coef["coefficient"].abs().sort_values(ascending=False).index)
    coef.to_csv(REPORTS_DIR / "lr_coefficients.csv", index=False)

    # ---- charts
    make_charts(metrics, roc_data, imp, lift, coef, best)

    # ---- metadata + interpretation
    meta["test_metrics"] = {k: metrics[best][k] for k in ("roc_auc", "average_precision")}
    meta["test_metrics"]["at_tuned_threshold"] = {k: v for k, v in metrics[best]["at_tuned_threshold"].items()
                                                  if k != "classification_report"}
    meta["test_metrics"]["at_default_0.5"] = {k: v for k, v in metrics[best]["at_default_0.5"].items()
                                              if k != "classification_report"}
    META = json.dumps(meta, indent=2)
    METADATA_PATH.write_text(META)
    write_interpretation(metrics, best, imp, lift, coef)
    print_summary(metrics, best, lift)
    return metrics


def make_charts(metrics, roc_data, imp, lift, coef, best):
    colors = {"Logistic Regression": "#1f77b4", "Decision Tree": "#2ca02c", "Random Forest": "#d62728"}
    # 1 model comparison
    rows = []
    for n in MODEL_NAMES:
        t = metrics[n]["at_tuned_threshold"]
        rows.append({"model": n, "ROC-AUC": metrics[n]["roc_auc"], "Precision": t["precision"],
                     "Recall": t["recall"], "F1": t["f1"], "Accuracy": t["accuracy"]})
    comp = pd.DataFrame(rows).set_index("model")
    ax = comp.plot(kind="bar", figsize=(10, 5.5), width=0.8, colormap="viridis")
    ax.set_title("Model comparison on held-out test set (tuned threshold)")
    ax.set_ylabel("score"); ax.set_ylim(0, 1); plt.xticks(rotation=0); ax.legend(loc="upper right", ncol=5, fontsize=8)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", fontsize=7, padding=1)
    plt.tight_layout(); plt.savefig(FIGURES_DIR / "model_comparison.png", dpi=140); plt.close()
    # 2 ROC
    plt.figure(figsize=(6.5, 5.5))
    for n in MODEL_NAMES:
        plt.plot(roc_data[n]["fpr"], roc_data[n]["tpr"], color=colors[n], label=f"{n} (AUC={metrics[n]['roc_auc']:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=.5, label="Random")
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.title("ROC curves (test set)")
    plt.legend(loc="lower right"); plt.tight_layout(); plt.savefig(FIGURES_DIR / "roc_curves.png", dpi=140); plt.close()
    # 3 confusion matrices
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, n in zip(axes, MODEL_NAMES):
        cm = metrics[n]["at_tuned_threshold"]["confusion_matrix"]
        arr = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        ax.imshow(arr, cmap="Blues")
        for (i, j), v in np.ndenumerate(arr):
            ax.text(j, i, f"{v:,}", ha="center", va="center", color="white" if v > arr.max() / 2 else "black", fontsize=12)
        ax.set_xticks([0, 1], ["No", "Yes"]); ax.set_yticks([0, 1], ["No", "Yes"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.set_title(f"{n}\n(threshold {metrics[n]['at_tuned_threshold']['threshold']})")
    plt.tight_layout(); plt.savefig(FIGURES_DIR / "confusion_matrices.png", dpi=140); plt.close()
    # 4 permutation importance
    top = imp.head(15).iloc[::-1]
    plt.figure(figsize=(8, 6))
    plt.barh(top["feature"], top["importance"], xerr=top["std"], color="#4c72b0")
    plt.xlabel("Drop in test ROC-AUC when feature is shuffled"); plt.title(f"Permutation importance - {best}")
    plt.tight_layout(); plt.savefig(FIGURES_DIR / "feature_importance.png", dpi=140); plt.close()
    # 5 cumulative gains
    plt.figure(figsize=(6.5, 5.5))
    x = [0] + lift["cum_customers_pct"].tolist(); y = [0] + lift["cum_capture_pct"].tolist()
    plt.plot(x, y, marker="o", color="#d62728", label=f"{best}"); plt.plot([0, 100], [0, 100], "k--", label="Random targeting")
    plt.xlabel("% of customers contacted (highest score first)"); plt.ylabel("% of subscribers captured")
    plt.title("Cumulative gains (test set)"); plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(FIGURES_DIR / "cumulative_gains.png", dpi=140); plt.close()
    # 6 LR coefficients
    c = coef.head(20).iloc[::-1]
    plt.figure(figsize=(8, 7))
    plt.barh(c["feature"], c["coefficient"], color=["#2ca02c" if v > 0 else "#d62728" for v in c["coefficient"]])
    plt.xlabel("Logistic Regression coefficient (scaled inputs)"); plt.title("Top associations: green = higher subscription odds")
    plt.tight_layout(); plt.savefig(FIGURES_DIR / "lr_coefficients.png", dpi=140); plt.close()


def write_interpretation(metrics, best, imp, lift, coef):
    m = metrics[best]["at_tuned_threshold"]
    base = 100 * metrics["_test_positive_rate"]
    l10, l20, l30 = (lift.loc[i, "cum_capture_pct"] for i in (0, 1, 2))
    top = imp.head(6)
    pos = coef[coef["coefficient"] > 0].head(5)
    neg = coef[coef["coefficient"] < 0].head(5)
    lines = [
        "# Model Interpretation (generated from measured test-set results)", "",
        f"**Selected model:** {best} (highest cross-validated ROC-AUC on the training set).",
        f"Test ROC-AUC = {metrics[best]['roc_auc']:.3f}; at threshold {m['threshold']}: precision {m['precision']:.3f}, "
        f"recall {m['recall']:.3f}, F1 {m['f1']:.3f}, accuracy {m['accuracy']:.3f}.",
        f"Baseline subscription rate in the test set is {base:.1f}%, so a model that always predicts 'no' scores "
        f"{100 - base:.1f}% accuracy while finding zero subscribers - this is why accuracy alone is not used.", "",
        "## Business value (targeting)",
        f"Contacting the top-scored 10% / 20% / 30% of customers would reach {l10}% / {l20}% / {l30}% of all subscribers "
        f"(random targeting would reach 10% / 20% / 30%). Top-decile lift = {lift.loc[0, 'lift']}x.", "",
        "## Most important predictors (permutation importance, drop in ROC-AUC)",
    ]
    lines += [f"- **{r.feature}**: {r.importance:.4f}" for r in top.itertuples()]
    lines += ["", "## Direction of association (Logistic Regression coefficients on standardised inputs)",
              "Higher subscription odds: " + ", ".join(f"`{f}`" for f in pos["feature"]),
              "Lower subscription odds: " + ", ".join(f"`{f}`" for f in neg["feature"]), "",
              "## Association vs causation",
              "These models find patterns that *co-occur* with subscription in historical data. They do not prove that "
              "changing a feature (e.g. calling in March, or choosing cellular) would cause more subscriptions. "
              "Past campaigns chose whom to call and when, so the data contains selection effects and confounding "
              "(e.g. previous 'success' customers were already interested). Use the scores to PRIORITISE outreach, "
              "and validate strategy changes with controlled experiments (A/B tests).", "",
              "## Limitations",
              "- Single Portuguese bank, 2008-2010 campaign data; behaviour and economy have changed.",
              "- `duration` is excluded on purpose (not known before the call), so performance is lower but realistic.",
              "- `month` and `day` describe when the call happened; use with care when scoring future customers."]
    (REPORTS_DIR / "model_interpretation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def print_summary(metrics, best, lift):
    print("\n[evaluate] TEST-SET RESULTS")
    print(f"{'model':22s} {'AUC':>6s} {'prec':>6s} {'rec':>6s} {'F1':>6s} {'acc':>6s}  (tuned threshold)")
    for n in MODEL_NAMES:
        t = metrics[n]["at_tuned_threshold"]
        print(f"{n:22s} {metrics[n]['roc_auc']:6.3f} {t['precision']:6.3f} {t['recall']:6.3f} {t['f1']:6.3f} "
              f"{t['accuracy']:6.3f}  thr={t['threshold']}")
    print(f"[evaluate] best = {best}; top-20% capture = {lift.loc[1, 'cum_capture_pct']}%")


if __name__ == "__main__":
    run()
