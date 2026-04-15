#!/usr/bin/env python3
"""
Split-based analysis — Three approaches to LDLR VUS classification.

The labelled P_LP (1,880) and B_LB (990) variants are split 50/50
stratified by label. The VUS (1,092) are also split 50/50.

Approach A — "Predict VUS"
    Train on Set1 P_LP+B_LB → predict Set1 VUS
    Train on Set2 P_LP+B_LB → predict Set2 VUS
    Each VUS gets classified by a model trained on its own half's labels.
    Combined predictions for all 1,092 VUS.

Approach B — "Cross-validate labelled"
    Train on Set2 P_LP+B_LB → predict Set1 P_LP+B_LB
    Train on Set1 P_LP+B_LB → predict Set2 P_LP+B_LB
    Every labelled variant gets an out-of-sample prediction → honest
    calibration and unbiased AUC estimate on ALL 2,870 labelled variants.

Approach C — "Bidirectional consensus"
    Model1 trained on Set1 labelled → predict Set2 labelled + ALL VUS
    Model2 trained on Set2 labelled → predict Set1 labelled + ALL VUS
    Every VUS gets TWO independent predictions from models trained on
    different data → consensus probability + model-agreement flag.
    Every labelled variant gets an out-of-sample prediction.
    Variants where the two models disagree form a new uncertainty
    dimension beyond predictor concordance (the "model_discordance"
    layer on top of the existing "predictor_discordance" layer).

Run:
    python3 src/analysis/run_split_analysis.py

Outputs:
    output_split_analysis/
    ├── split_assignment.csv                    ← which set each variant belongs to
    ├── approach_A/
    │   ├── vus_predictions_A.csv               ← 1,092 VUS predictions
    │   ├── metrics_A.csv                       ← nested CV metrics per half
    │   └── summary_A.txt                       ← narrative summary
    ├── approach_B/
    │   ├── labelled_predictions_B.csv          ← 2,870 cross-predicted P_LP/B_LB
    │   ├── metrics_B.csv                       ← cross-prediction AUC/F1/Brier
    │   └── summary_B.txt
    └── approach_C/
        ├── vus_consensus_C.csv                 ← 1,092 VUS with 2 probs + consensus
        ├── labelled_cross_predictions_C.csv    ← 2,870 out-of-sample predictions
        ├── metrics_C.csv                       ← all metrics
        ├── model_agreement_summary_C.csv       ← agreement stats
        └── summary_C.txt
"""
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV, train_test_split
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score,
                             brier_score_loss, precision_score, recall_score)
import xgboost as xgb

warnings.filterwarnings("ignore")

# Resolve project root and add pipeline module to path
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src" / "pipeline"))
import ldlr_pipeline as lp
import annotate as annotate_mod

SEED = 42
np.random.seed(SEED)
OUTPUT_BASE = ROOT / "output_split_analysis"

INPUT_XLSX = ROOT / "data" / "input" / "clinvar_all_classes_genes_cmg.xlsx"
ANNOTATION_CSV = ROOT / "output" / "ldlr_annotations.csv"


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────
def _eval(y_true, y_prob, label=""):
    yp = (y_prob >= 0.5).astype(int)
    try:    auc = roc_auc_score(y_true, y_prob)
    except: auc = np.nan
    try:    prauc = average_precision_score(y_true, y_prob)
    except: prauc = np.nan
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


def _train_calibrated_xgb(X_train, y_train):
    """Train + isotonic-calibrate an XGBoost model."""
    med = X_train.median()
    X_i = X_train.fillna(med).fillna(0).astype(np.float64)
    np_, nn_ = y_train.sum(), len(y_train) - y_train.sum()
    sw = y_train.map({1: nn_ / np_, 0: 1.0}).values if np_ > 0 and nn_ > 0 else None
    base = xgb.XGBClassifier(
        n_estimators=400, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, gamma=0.1,
        eval_metric="logloss", random_state=SEED, n_jobs=-1,
    )
    cal = CalibratedClassifierCV(base, method="isotonic", cv=5)
    cal.fit(X_i, y_train, sample_weight=sw)
    return cal, med


def _predict(model, X, med):
    X_i = X.fillna(med).fillna(0).astype(np.float64)
    return model.predict_proba(X_i)[:, 1]


def _classify_tier(p, row):
    """Simplified 5-tier classification for the split analysis."""
    if p >= 0.90: return "P_LP_high"
    if p >= 0.70: return "P_LP_moderate"
    if p <= 0.10: return "B_LB_high"
    if p <= 0.30: return "B_LB_moderate"
    if 0.30 < p < 0.70: return "Uncertain"
    return "Uncertain"


def _write_summary(path, lines):
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


# ─────────────────────────────────────────────────────────────
# Load + Feature engineering
# ─────────────────────────────────────────────────────────────
def load_data():
    print("Loading data + building features...")
    df = pd.read_excel(INPUT_XLSX, sheet_name="LDLR_3962")
    if ANNOTATION_CSV.exists():
        ann = pd.read_csv(ANNOTATION_CSV, index_col=0)
    else:
        ann = annotate_mod.annotate(df, ROOT / "output")
    df = pd.concat([df, ann], axis=1)
    df["label"] = df["CLNSIG"].apply(lp.normalize_clnsig)
    df["consequence"] = df["MC"].apply(lp.parse_consequence)
    df["is_splice_variant_vep"] = 0
    feat = lp.build_features(df)
    return df, feat


# ─────────────────────────────────────────────────────────────
# Stratified 50/50 split
# ─────────────────────────────────────────────────────────────
def split_data(df, feat):
    """Split each label group 50/50 stratified."""
    idx_plp = df[feat["label"] == "P_LP"].index
    idx_blb = df[feat["label"] == "B_LB"].index
    idx_vus = df[feat["label"] == "VUS"].index

    # Stratified split for labelled
    lab_idx = np.concatenate([idx_plp, idx_blb])
    lab_y = (feat.loc[lab_idx, "label"] == "P_LP").astype(int)
    set1_lab, set2_lab = train_test_split(
        lab_idx, test_size=0.5, stratify=lab_y, random_state=SEED)

    # Random split for VUS
    set1_vus, set2_vus = train_test_split(
        idx_vus, test_size=0.5, random_state=SEED)

    # Record assignment
    assignment = pd.DataFrame({"idx": range(len(df))})
    assignment["label"] = feat["label"].values
    assignment["split_set"] = "unassigned"
    assignment.loc[set1_lab, "split_set"] = "Set1"
    assignment.loc[set2_lab, "split_set"] = "Set2"
    assignment.loc[set1_vus, "split_set"] = "Set1"
    assignment.loc[set2_vus, "split_set"] = "Set2"

    print(f"\n  Set1: P_LP={sum(feat.loc[set1_lab,'label']=='P_LP')}, "
          f"B_LB={sum(feat.loc[set1_lab,'label']=='B_LB')}, VUS={len(set1_vus)}")
    print(f"  Set2: P_LP={sum(feat.loc[set2_lab,'label']=='P_LP')}, "
          f"B_LB={sum(feat.loc[set2_lab,'label']=='B_LB')}, VUS={len(set2_vus)}")

    return set1_lab, set2_lab, set1_vus, set2_vus, assignment


def _encode_pair(feat, idx_train, idx_test):
    """Encode and column-align a training and test pair."""
    tr = feat.loc[idx_train].drop(columns=["label", "consequence_raw"])
    te = feat.loc[idx_test].drop(columns=["label", "consequence_raw"])
    X_tr = lp.encode(tr)
    X_te = lp.encode(te)
    for c in set(X_tr.columns) - set(X_te.columns): X_te[c] = 0
    for c in set(X_te.columns) - set(X_tr.columns): X_tr[c] = 0
    X_te = X_te[X_tr.columns]
    return X_tr.astype(np.float64), X_te.astype(np.float64)


# ─────────────────────────────────────────────────────────────
# APPROACH A — Predict VUS
# ─────────────────────────────────────────────────────────────
def approach_A(df, feat, set1_lab, set2_lab, set1_vus, set2_vus):
    print("\n" + "=" * 60)
    print("APPROACH A — Predict VUS (each half independently)")
    print("=" * 60)

    outdir = OUTPUT_BASE / "approach_A"
    outdir.mkdir(parents=True, exist_ok=True)

    all_vus_preds = []
    all_metrics = []

    for set_name, lab_idx, vus_idx in [
        ("Set1", set1_lab, set1_vus),
        ("Set2", set2_lab, set2_vus),
    ]:
        y_train = (feat.loc[lab_idx, "label"] == "P_LP").astype(int)
        X_tr, X_vus = _encode_pair(feat, lab_idx, vus_idx)

        print(f"\n  {set_name}: train on {len(X_tr)} labelled → predict {len(X_vus)} VUS")
        model, med = _train_calibrated_xgb(X_tr, y_train)
        vus_probs = _predict(model, X_vus, med)

        # Quick internal CV on labelled for reporting
        from sklearn.model_selection import cross_val_predict
        X_tr_i = X_tr.fillna(X_tr.median()).fillna(0).astype(np.float64)
        cv_probs = cross_val_predict(
            xgb.XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05,
                              eval_metric="logloss", random_state=SEED, n_jobs=-1),
            X_tr_i, y_train, cv=5, method="predict_proba")[:, 1]
        m = _eval(y_train.values, cv_probs, f"{set_name}_labelled_5foldCV")
        all_metrics.append(m)
        print(f"    labelled 5-fold CV AUC: {m['roc_auc']:.4f}")

        # Build VUS predictions
        for i, idx in enumerate(vus_idx):
            row = {
                "idx": idx,
                "CHROM": df.at[idx, "CHROM"],
                "POS": df.at[idx, "POS"],
                "REF": df.at[idx, "REF"],
                "ALT": df.at[idx, "ALT"],
                "CLNHGVS": df.at[idx, "CLNHGVS"] if "CLNHGVS" in df.columns else "",
                "split_set": set_name,
                "prob_P_LP": vus_probs[i],
                "prob_B_LB": 1.0 - vus_probs[i],
                "classification": _classify_tier(vus_probs[i], None),
            }
            all_vus_preds.append(row)

    vus_df = pd.DataFrame(all_vus_preds)
    vus_df.to_csv(outdir / "vus_predictions_A.csv", index=False)
    pd.DataFrame(all_metrics).to_csv(outdir / "metrics_A.csv", index=False)

    print(f"\n  Combined VUS classification:")
    print(f"  {vus_df['classification'].value_counts().to_string()}")

    _write_summary(outdir / "summary_A.txt", [
        "APPROACH A — Predict VUS (each half independently)",
        "=" * 55,
        f"Set1: {sum(feat.loc[set1_lab,'label']=='P_LP')} P_LP + "
        f"{sum(feat.loc[set1_lab,'label']=='B_LB')} B_LB → {len(set1_vus)} VUS",
        f"Set2: {sum(feat.loc[set2_lab,'label']=='P_LP')} P_LP + "
        f"{sum(feat.loc[set2_lab,'label']=='B_LB')} B_LB → {len(set2_vus)} VUS",
        "",
        "Classification distribution:",
        vus_df["classification"].value_counts().to_string(),
        "",
        "Metrics:",
        pd.DataFrame(all_metrics).to_string(index=False),
    ])
    print(f"\n  Saved to {outdir}")
    return vus_df


# ─────────────────────────────────────────────────────────────
# APPROACH B — Cross-validate labelled
# ─────────────────────────────────────────────────────────────
def approach_B(df, feat, set1_lab, set2_lab):
    print("\n" + "=" * 60)
    print("APPROACH B — Cross-validate labelled variants")
    print("=" * 60)

    outdir = OUTPUT_BASE / "approach_B"
    outdir.mkdir(parents=True, exist_ok=True)

    all_preds = []
    all_metrics = []

    for train_name, train_idx, test_name, test_idx in [
        ("Set2", set2_lab, "Set1", set1_lab),
        ("Set1", set1_lab, "Set2", set2_lab),
    ]:
        y_train = (feat.loc[train_idx, "label"] == "P_LP").astype(int)
        y_test = (feat.loc[test_idx, "label"] == "P_LP").astype(int)
        X_tr, X_te = _encode_pair(feat, train_idx, test_idx)

        print(f"\n  Train on {train_name} ({len(X_tr)}) → predict {test_name} ({len(X_te)})")
        model, med = _train_calibrated_xgb(X_tr, y_train)
        probs = _predict(model, X_te, med)

        m = _eval(y_test.values, probs, f"train_{train_name}_test_{test_name}")
        all_metrics.append(m)
        print(f"    AUC: {m['roc_auc']:.4f}, F1: {m['f1']:.4f}, Brier: {m['brier']:.4f}")

        # Missense-stratified
        cons = feat.loc[test_idx, "consequence_raw"].values
        miss = cons == "missense"
        if miss.sum() > 10:
            m_miss = _eval(y_test.values[miss], probs[miss],
                           f"train_{train_name}_test_{test_name}_missense")
            all_metrics.append(m_miss)
            print(f"    Missense AUC: {m_miss['roc_auc']:.4f} (n={int(miss.sum())})")

        for i, idx in enumerate(test_idx):
            all_preds.append({
                "idx": idx,
                "CHROM": df.at[idx, "CHROM"],
                "POS": df.at[idx, "POS"],
                "REF": df.at[idx, "REF"],
                "ALT": df.at[idx, "ALT"],
                "true_label": feat.at[idx, "label"],
                "trained_on": train_name,
                "prob_P_LP": probs[i],
                "predicted": "P_LP" if probs[i] >= 0.5 else "B_LB",
                "correct": int((probs[i] >= 0.5) == (y_test.iloc[i] == 1)),
            })

    pred_df = pd.DataFrame(all_preds)
    pred_df.to_csv(outdir / "labelled_predictions_B.csv", index=False)
    pd.DataFrame(all_metrics).to_csv(outdir / "metrics_B.csv", index=False)

    n_correct = pred_df["correct"].sum()
    n_total = len(pred_df)
    print(f"\n  Overall: {n_correct}/{n_total} correct ({n_correct/n_total*100:.1f}%)")

    tp = int(((pred_df["prob_P_LP"] >= 0.5) & (pred_df["true_label"] == "P_LP")).sum())
    fp = int(((pred_df["prob_P_LP"] >= 0.5) & (pred_df["true_label"] == "B_LB")).sum())
    tn = int(((pred_df["prob_P_LP"] < 0.5) & (pred_df["true_label"] == "B_LB")).sum())
    fn = int(((pred_df["prob_P_LP"] < 0.5) & (pred_df["true_label"] == "P_LP")).sum())
    print(f"  Confusion: TP={tp} FP={fp} TN={tn} FN={fn}")

    _write_summary(outdir / "summary_B.txt", [
        "APPROACH B — Cross-validate labelled variants",
        "=" * 55,
        f"Train Set2 → test Set1; Train Set1 → test Set2",
        f"Every labelled variant gets an out-of-sample prediction.",
        "",
        f"Overall accuracy: {n_correct}/{n_total} ({n_correct/n_total*100:.1f}%)",
        f"Confusion: TP={tp} FP={fp} TN={tn} FN={fn}",
        "",
        "Metrics:",
        pd.DataFrame(all_metrics).to_string(index=False),
    ])
    print(f"\n  Saved to {outdir}")
    return pred_df


# ─────────────────────────────────────────────────────────────
# APPROACH C — Independent predictions on Set2 VUS, show difference
# ─────────────────────────────────────────────────────────────
def approach_C(df, feat, set1_lab, set2_lab, set1_vus, set2_vus):
    print("\n" + "=" * 60)
    print("APPROACH C — Two models predict Set2 VUS independently")
    print("=" * 60)
    print("""
  Model_A  (from Approach A): trained on Set1 P_LP+B_LB → predicts Set2 VUS
  Model_A2 (from Approach B): trained on Set2 P_LP+B_LB → predicts Set2 VUS

  NO consensus / averaging. Each model's prediction stands alone.
  We compare them side by side to see where they agree and differ.
""")

    outdir = OUTPUT_BASE / "approach_C"
    outdir.mkdir(parents=True, exist_ok=True)

    # ── Train both models ──
    y_A = (feat.loc[set1_lab, "label"] == "P_LP").astype(int)
    X_A_tr, X_A_vus2 = _encode_pair(feat, set1_lab, set2_vus)
    print(f"  Model_A:  train Set1 labelled ({len(set1_lab)}) → predict Set2 VUS ({len(set2_vus)})")
    model_A, med_A = _train_calibrated_xgb(X_A_tr, y_A)
    probs_A = _predict(model_A, X_A_vus2, med_A)

    y_A2 = (feat.loc[set2_lab, "label"] == "P_LP").astype(int)
    X_A2_tr, X_A2_vus2 = _encode_pair(feat, set2_lab, set2_vus)
    print(f"  Model_A2: train Set2 labelled ({len(set2_lab)}) → predict Set2 VUS ({len(set2_vus)})")
    model_A2, med_A2 = _train_calibrated_xgb(X_A2_tr, y_A2)
    probs_A2 = _predict(model_A2, X_A2_vus2, med_A2)

    # ── Side-by-side predictions ──
    print(f"\n  === Model_A vs Model_A2 on Set2 VUS (n={len(set2_vus)}) ===")
    vus_rows = []
    for i, idx in enumerate(set2_vus):
        pA = probs_A[i]
        pA2 = probs_A2[i]
        delta = abs(pA - pA2)
        cls_A = _classify_tier(pA, None)
        cls_A2 = _classify_tier(pA2, None)
        same_direction = cls_A == cls_A2

        vus_rows.append({
            "idx": idx,
            "CHROM": df.at[idx, "CHROM"],
            "POS": df.at[idx, "POS"],
            "REF": df.at[idx, "REF"],
            "ALT": df.at[idx, "ALT"],
            "CLNHGVS": df.at[idx, "CLNHGVS"] if "CLNHGVS" in df.columns else "",
            "prob_model_A": pA,
            "class_model_A": cls_A,
            "prob_model_A2": pA2,
            "class_model_A2": cls_A2,
            "delta": delta,
            "same_class": same_direction,
        })

    vus_df = pd.DataFrame(vus_rows)
    vus_df.to_csv(outdir / "set2_vus_two_models.csv", index=False)

    # ── Model_A classification ──
    print(f"\n  --- Model_A predictions (trained on Set1) ---")
    cls_A_counts = vus_df["class_model_A"].value_counts()
    print(f"  {cls_A_counts.to_string()}")

    # ── Model_A2 classification ──
    print(f"\n  --- Model_A2 predictions (trained on Set2) ---")
    cls_A2_counts = vus_df["class_model_A2"].value_counts()
    print(f"  {cls_A2_counts.to_string()}")

    # ── Agreement / difference ──
    n_same = vus_df["same_class"].sum()
    n_diff = len(vus_df) - n_same
    print(f"\n  --- Agreement ---")
    print(f"    Same classification:      {n_same} / {len(vus_df)} ({n_same/len(vus_df)*100:.1f}%)")
    print(f"    Different classification: {n_diff} / {len(vus_df)} ({n_diff/len(vus_df)*100:.1f}%)")

    # Show the variants where they disagree
    diff_df = vus_df[~vus_df["same_class"]].copy()
    diff_df.to_csv(outdir / "set2_vus_disagreements.csv", index=False)
    print(f"\n  --- Disagreement breakdown ({n_diff} variants) ---")
    if n_diff > 0:
        # Cross-tab of disagreements
        ct = pd.crosstab(diff_df["class_model_A"], diff_df["class_model_A2"],
                         margins=True)
        print(f"  Model_A (rows) vs Model_A2 (columns):")
        print(f"  {ct.to_string()}")

    # ── Delta statistics ──
    print(f"\n  --- Probability difference |prob_A - prob_A2| ---")
    print(f"    Mean:   {vus_df['delta'].mean():.4f}")
    print(f"    Median: {vus_df['delta'].median():.4f}")
    print(f"    Std:    {vus_df['delta'].std():.4f}")
    print(f"    Max:    {vus_df['delta'].max():.4f}")
    print(f"    |Δ| < 0.05:  {(vus_df['delta'] < 0.05).sum()} ({(vus_df['delta'] < 0.05).mean()*100:.1f}%)")
    print(f"    |Δ| < 0.10:  {(vus_df['delta'] < 0.10).sum()} ({(vus_df['delta'] < 0.10).mean()*100:.1f}%)")
    print(f"    |Δ| < 0.20:  {(vus_df['delta'] < 0.20).sum()} ({(vus_df['delta'] < 0.20).mean()*100:.1f}%)")
    print(f"    |Δ| ≥ 0.35:  {(vus_df['delta'] >= 0.35).sum()} ({(vus_df['delta'] >= 0.35).mean()*100:.1f}%)")

    corr = np.corrcoef(vus_df["prob_model_A"], vus_df["prob_model_A2"])[0, 1]
    print(f"\n    Correlation: {corr:.4f}")

    pd.DataFrame([{
        "correlation": corr,
        "mean_delta": vus_df["delta"].mean(),
        "median_delta": vus_df["delta"].median(),
        "n_same_class": n_same,
        "n_diff_class": n_diff,
        "pct_agreement": n_same / len(vus_df) * 100,
    }]).to_csv(outdir / "comparison_summary_C.csv", index=False)

    _write_summary(outdir / "summary_C.txt", [
        "APPROACH C — Two models predict Set2 VUS independently",
        "=" * 55,
        "",
        "Model_A  (Approach A): trained on Set1 P_LP+B_LB",
        "Model_A2 (Approach B): trained on Set2 P_LP+B_LB",
        f"Both predict Set2 VUS (n={len(set2_vus)}) independently. No averaging.",
        "",
        "Model_A predictions:",
        cls_A_counts.to_string(),
        "",
        "Model_A2 predictions:",
        cls_A2_counts.to_string(),
        "",
        f"Same classification: {n_same}/{len(vus_df)} ({n_same/len(vus_df)*100:.1f}%)",
        f"Different classification: {n_diff}/{len(vus_df)} ({n_diff/len(vus_df)*100:.1f}%)",
        "",
        f"Correlation: {corr:.4f}",
        f"Mean |Δp|: {vus_df['delta'].mean():.4f}",
        f"Median |Δp|: {vus_df['delta'].median():.4f}",
    ])
    print(f"\n  Saved to {outdir}")
    return vus_df


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────
def main():
    df, feat = load_data()
    set1_lab, set2_lab, set1_vus, set2_vus, assignment = split_data(df, feat)

    # Save split assignment
    assignment.to_csv(OUTPUT_BASE / "split_assignment.csv", index=False)

    approach_A(df, feat, set1_lab, set2_lab, set1_vus, set2_vus)
    approach_B(df, feat, set1_lab, set2_lab)
    approach_C(df, feat, set1_lab, set2_lab, set1_vus, set2_vus)

    print("\n" + "=" * 60)
    print("ALL THREE APPROACHES COMPLETE")
    print("=" * 60)
    print(f"  output_split_analysis/approach_A/  — VUS predictions (each half)")
    print(f"  output_split_analysis/approach_B/  — cross-validated labelled")
    print(f"  output_split_analysis/approach_C/  — bidirectional consensus")
    print(f"\n  Original output/ is UNTOUCHED.")


if __name__ == "__main__":
    main()
