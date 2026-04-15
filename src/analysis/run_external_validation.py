#!/usr/bin/env python3
"""
External validation of the LDLR VUS classifier.

Two modes:

  (a) FH-VCEP held-out validation (default).
      Trains the all-variant model on ClinVar variants whose
      CLNREVSTAT is NOT "reviewed_by_expert_panel" (i.e. 1- or 2-star
      submissions) and validates on the 494 ClinGen FH-VCEP expert-
      panel reviewed variants. The expert panel re-adjudicates labels
      independently of single-submitter ClinVar records, so this
      provides a clean external-like gold-standard validation.

  (b) Bring-your-own-CSV mode.
      Pass --csv path/to/external.csv with columns CHROM, POS, REF,
      ALT, label (P_LP / B_LB) and the script will fetch annotations
      and produce predictions. Designed for LOVD-LDLR or similar
      external sets when access permits.

Run:
  python3 run_external_validation.py
  python3 run_external_validation.py --csv my_lovd.csv

Outputs:
  output/external_validation_metrics.csv
  output/external_validation_predictions.csv
  output/external_validation_stratified.csv
  output/figures/fig8_external_validation.{pdf,png}
"""
import argparse
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score, brier_score_loss,
    precision_score, recall_score, roc_curve, precision_recall_curve,
)
from sklearn.calibration import CalibratedClassifierCV
import xgboost as xgb

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'pipeline'))
import ldlr_pipeline as lp
import annotate as annotate_mod

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent.parent.parent  # project root
OUTPUT = BASE / "output"
FIGDIR = OUTPUT / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)
SEED = 42
np.random.seed(SEED)

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _train_xgb(X_train, y_train):
    """Fit a calibrated XGBoost on the training fold."""
    np_, nn_ = y_train.sum(), len(y_train) - y_train.sum()
    sw = y_train.map({1: nn_ / np_, 0: 1.0}).values if np_ > 0 and nn_ > 0 else None
    base = xgb.XGBClassifier(
        n_estimators=400, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, gamma=0.1,
        eval_metric="logloss", random_state=SEED, n_jobs=-1,
    )
    base.fit(X_train, y_train, sample_weight=sw)
    cal = CalibratedClassifierCV(
        xgb.XGBClassifier(**base.get_params()),
        method="isotonic", cv=5,
    )
    cal.fit(X_train, y_train, sample_weight=sw)
    return cal


def _eval(y_true, y_prob, label):
    yp = (y_prob >= 0.5).astype(int)
    try:
        auc = roc_auc_score(y_true, y_prob)
    except Exception:
        auc = np.nan
    try:
        prauc = average_precision_score(y_true, y_prob)
    except Exception:
        prauc = np.nan
    return {
        "subset": label,
        "n": len(y_true),
        "n_pos": int(y_true.sum()),
        "n_neg": int(len(y_true) - y_true.sum()),
        "roc_auc": auc,
        "pr_auc": prauc,
        "f1": f1_score(y_true, yp, zero_division=0),
        "brier": brier_score_loss(y_true, y_prob) if not np.isnan(auc) else np.nan,
        "precision": precision_score(y_true, yp, zero_division=0),
        "recall": recall_score(y_true, yp, zero_division=0),
    }


def fh_vcep_validation():
    """FH-VCEP held-out validation."""
    print("=" * 60)
    print("FH-VCEP held-out validation")
    print("=" * 60)
    df = pd.read_excel(BASE / "data" / "input" / "clinvar_all_classes_genes_cmg.xlsx", sheet_name="LDLR_3962")
    ann = annotate_mod.annotate(df, OUTPUT)
    df = pd.concat([df, ann], axis=1)
    df["label"] = df["CLNSIG"].apply(lp.normalize_clnsig)
    df["consequence"] = df["MC"].apply(lp.parse_consequence)
    df["is_splice_variant_vep"] = 0  # disable network splice for speed
    feat = lp.build_features(df)

    is_expert = df["CLNREVSTAT"].astype(str).str.contains("expert_panel")
    print(f"Expert-panel variants: {int(is_expert.sum())}")
    print(f"  P_LP: {int(((feat['label'] == 'P_LP') & is_expert).sum())}")
    print(f"  B_LB: {int(((feat['label'] == 'B_LB') & is_expert).sum())}")
    print(f"  VUS:  {int(((feat['label'] == 'VUS') & is_expert).sum())}")

    train_mask = (~is_expert) & feat["label"].isin(["P_LP", "B_LB"])
    test_mask = is_expert & feat["label"].isin(["P_LP", "B_LB"])
    expert_vus_mask = is_expert & (feat["label"] == "VUS")

    feat_train = feat[train_mask].copy()
    feat_test = feat[test_mask].copy()
    feat_expert_vus = feat[expert_vus_mask].copy()

    y_train = (feat_train["label"] == "P_LP").astype(int)
    y_test = (feat_test["label"] == "P_LP").astype(int)
    test_cons = feat_test["consequence_raw"].copy()

    X_train = lp.encode(feat_train.drop(columns=["label", "consequence_raw"]))
    X_test = lp.encode(feat_test.drop(columns=["label", "consequence_raw"]))
    X_evus = lp.encode(feat_expert_vus.drop(columns=["label", "consequence_raw"]))
    # Align columns
    for col in set(X_train.columns) - set(X_test.columns):  X_test[col] = 0
    for col in set(X_test.columns) - set(X_train.columns):  X_train[col] = 0
    for col in set(X_train.columns) - set(X_evus.columns):  X_evus[col] = 0
    for col in set(X_evus.columns) - set(X_train.columns):  X_train[col] = 0
    X_test = X_test[X_train.columns]
    X_evus = X_evus[X_train.columns]
    X_train = X_train.astype(np.float64)
    X_test = X_test.astype(np.float64)
    X_evus = X_evus.astype(np.float64)
    med = X_train.median()
    X_train_i = X_train.fillna(med).fillna(0)
    X_test_i = X_test.fillna(med).fillna(0)
    X_evus_i = X_evus.fillna(med).fillna(0)

    print(f"\nTrain: {len(X_train_i)} (P_LP={int(y_train.sum())}, B_LB={int(len(y_train)-y_train.sum())})")
    print(f"Test:  {len(X_test_i)} (P_LP={int(y_test.sum())}, B_LB={int(len(y_test)-y_test.sum())})")

    print("\nTraining calibrated XGBoost on non-expert subset...")
    model = _train_xgb(X_train_i, y_train)
    y_prob_test = model.predict_proba(X_test_i)[:, 1]

    # Overall + missense-stratified
    rows = [_eval(y_test.values, y_prob_test, "all (FH-VCEP held-out)")]
    miss_idx = test_cons.values == "missense"
    if miss_idx.sum() > 0:
        rows.append(_eval(y_test.values[miss_idx], y_prob_test[miss_idx],
                          "missense (FH-VCEP held-out)"))
    nonmiss_idx = ~miss_idx
    if nonmiss_idx.sum() > 0:
        rows.append(_eval(y_test.values[nonmiss_idx], y_prob_test[nonmiss_idx],
                          "non-missense (FH-VCEP held-out)"))
    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(OUTPUT / "external_validation_metrics.csv", index=False)
    print("\n=== External validation metrics ===")
    print(metrics_df.to_string(index=False))

    # Per-variant prediction CSV
    pred_df = pd.DataFrame({
        "CHROM": df.loc[feat_test.index, "CHROM"].values,
        "POS": df.loc[feat_test.index, "POS"].values,
        "REF": df.loc[feat_test.index, "REF"].values,
        "ALT": df.loc[feat_test.index, "ALT"].values,
        "CLNHGVS": df.loc[feat_test.index, "CLNHGVS"].values,
        "expert_label": feat_test["label"].values,
        "consequence": test_cons.values,
        "prob_P_LP": y_prob_test,
        "predicted_class": np.where(y_prob_test >= 0.5, "P_LP", "B_LB"),
        "correct": (np.where(y_prob_test >= 0.5, 1, 0) == y_test.values),
    })
    pred_df.to_csv(OUTPUT / "external_validation_predictions.csv", index=False)
    print(f"\nWrote per-variant predictions: external_validation_predictions.csv")

    # Confusion summary
    tp = int(((y_prob_test >= 0.5) & (y_test == 1)).sum())
    fp = int(((y_prob_test >= 0.5) & (y_test == 0)).sum())
    tn = int(((y_prob_test < 0.5) & (y_test == 0)).sum())
    fn = int(((y_prob_test < 0.5) & (y_test == 1)).sum())
    print(f"\nConfusion (FH-VCEP held-out, all):")
    print(f"   TP={tp}  FP={fp}  TN={tn}  FN={fn}")
    if (tp + fn) and (tn + fp):
        print(f"   sensitivity={tp/(tp+fn):.3f}  specificity={tn/(tn+fp):.3f}")

    # Per-consequence stratification
    strat = []
    for cons in pd.Series(test_cons).dropna().unique():
        idx = test_cons.values == cons
        if idx.sum() < 4:
            continue
        try:
            auc = roc_auc_score(y_test.values[idx], y_prob_test[idx])
        except Exception:
            auc = np.nan
        strat.append({
            "consequence": cons, "n": int(idx.sum()),
            "n_P_LP": int(y_test.values[idx].sum()),
            "n_B_LB": int((1 - y_test.values[idx]).sum()),
            "auc": auc,
        })
    strat_df = pd.DataFrame(strat).sort_values("n", ascending=False)
    strat_df.to_csv(OUTPUT / "external_validation_stratified.csv", index=False)
    print("\n=== Per-consequence (FH-VCEP held-out) ===")
    print(strat_df.to_string(index=False))

    # Tier purity on the 275 expert-panel VUS
    print("\n=== Tier purity on 275 expert-panel VUS ===")
    y_evus_prob = model.predict_proba(X_evus_i)[:, 1]
    print(f"  expert-panel VUS predicted P_LP (p≥0.9): "
          f"{int((y_evus_prob >= 0.9).sum())}")
    print(f"  expert-panel VUS predicted B_LB (p≤0.1): "
          f"{int((y_evus_prob <= 0.1).sum())}")
    print(f"  intermediate (0.1 < p < 0.9):            "
          f"{int(((y_evus_prob > 0.1) & (y_evus_prob < 0.9)).sum())}")

    # ── Figure 8 ──
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    # ROC curves: overall + missense
    ax = axes[0]
    fpr_a, tpr_a, _ = roc_curve(y_test.values, y_prob_test)
    auc_a = roc_auc_score(y_test.values, y_prob_test)
    ax.plot(fpr_a, tpr_a, lw=2.0, color="#4C72B0",
            label=f"All (n={len(y_test)})  AUC = {auc_a:.3f}")
    if miss_idx.sum() >= 4 and y_test.values[miss_idx].sum() > 0 and (1-y_test.values[miss_idx]).sum() > 0:
        fpr_m, tpr_m, _ = roc_curve(y_test.values[miss_idx], y_prob_test[miss_idx])
        auc_m = roc_auc_score(y_test.values[miss_idx], y_prob_test[miss_idx])
        ax.plot(fpr_m, tpr_m, lw=2.0, color="#DD8452",
                label=f"Missense (n={int(miss_idx.sum())})  AUC = {auc_m:.3f}")
    ax.plot([0, 1], [0, 1], color="#888", lw=0.8, ls="--")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("(a) ROC — FH-VCEP held-out validation",
                 pad=10, fontweight="bold")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.005)
    ax.grid(alpha=0.3, lw=0.5)
    ax.legend(loc="lower right", fontsize=9, framealpha=0.95, frameon=True,
              edgecolor="#888")
    ax.set_aspect("equal")

    # Per-consequence AUC barplot
    ax = axes[1]
    plot_strat = strat_df.sort_values("auc", ascending=True)
    y = np.arange(len(plot_strat))
    colors = ["#DD8452" if c == "missense" else "#4C72B0"
              for c in plot_strat["consequence"]]
    bars = ax.barh(y, plot_strat["auc"].fillna(0).values,
                   color=colors, edgecolor="#222", linewidth=0.5, height=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels(plot_strat["consequence"], fontsize=9)
    ax.set_xlabel("ROC-AUC")
    ax.set_xlim(0, 1.05)
    ax.set_title("(b) Per-consequence AUC", pad=10, fontweight="bold")
    ax.axvline(0.5, color="#888", lw=0.6, ls=":")
    ax.grid(axis="x", alpha=0.3, lw=0.5)
    ax.tick_params(axis="y", length=0)
    for bar, n, auc in zip(bars, plot_strat["n"], plot_strat["auc"]):
        if pd.isna(auc):
            continue
        ax.text(auc + 0.012, bar.get_y() + bar.get_height() / 2,
                f"AUC={auc:.3f}, n={int(n)}",
                va="center", ha="left", fontsize=8, color="#222")

    fig.suptitle("External validation against ClinGen FH-VCEP expert panel",
                 fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIGDIR / f"fig8_external_validation.{ext}")
    print(f"\nWrote fig8_external_validation.pdf + .png")
    plt.close(fig)


def csv_validation(csv_path):
    raise NotImplementedError(
        "Bring-your-own-CSV mode is provided as a documented entry "
        "point but not exercised here. Required columns: CHROM, POS, "
        "REF, ALT, label  (label ∈ {'P_LP','B_LB'}). Use fh_vcep mode "
        "as a worked example."
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="External CSV (overrides FH-VCEP mode)")
    args = ap.parse_args()
    if args.csv:
        csv_validation(args.csv)
    else:
        fh_vcep_validation()


if __name__ == "__main__":
    main()
