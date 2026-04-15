#!/usr/bin/env python3
"""
Ablation study — quantify the contribution of each feature group to
classification performance.

Strategy:
  Fixed XGBoost (the best all-variant model), 5-fold StratifiedKFold,
  ROC-AUC + PR-AUC reported. For each feature-group drop we recompute
  mean AUC for both the all-variant and the missense-only tier and
  report ΔAUC = AUC_full – AUC_dropped.

Run:
  python3 run_ablation.py

Outputs:
  output/ablation_study.csv   — tidy per-run metrics
  output/ablation_summary.csv — per-group ΔAUC table (all-variant + missense)
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
import xgboost as xgb

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'pipeline'))
import ldlr_pipeline as lp
import annotate as annotate_mod

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent.parent.parent  # project root
OUTPUT = BASE / "output"
OUTPUT.mkdir(exist_ok=True)

SEED = 42
np.random.seed(SEED)

# Feature groups to drop (patterns matched against encoded column names)
GROUPS = {
    "in_silico": [
        "revel_score", "cadd_phred", "polyphen2_hdiv", "sift_score",
        "sift_inverted", "alphamissense_score", "mutationtaster_rankscore",
        "revel_score_available", "cadd_phred_available",
        "polyphen2_hdiv_available", "sift_score_available",
        "alphamissense_score_available",
        "consensus_pathogenicity", "n_predictors_available",
        "revel_high_rare", "revel_low_common",
    ],
    "allele_frequency": [
        "af_esp", "af_esp_measured", "af_exac", "af_exac_measured",
        "af_tgp", "af_tgp_measured", "af_max", "af_max_log",
        "any_af_measured", "af_bin_",
    ],
    "aa_biochemistry": [
        "grantham_dist", "hydro_change", "abs_hydro_change",
        "charge_change", "has_aa_change", "loses_cysteine", "to_proline",
    ],
    "splice": ["is_splice_variant_vep"],
    "consequence": ["consequence_", "variant_class_"],
    "interactions": [
        "rare_missense", "rare_lof", "revel_high_rare", "revel_low_common",
    ],
    "sequence": [
        "ref_len", "alt_len", "len_diff", "is_snv", "is_indel", "transition",
    ],
}


def _load_full_training_matrix():
    """Run the pipeline front-half (load + annotate + features) and return
    the encoded training matrix, labels, and per-variant consequence vector."""
    df = pd.read_excel(BASE / "data" / "input" / "clinvar_all_classes_genes_cmg.xlsx", sheet_name="LDLR_3962")
    ann = annotate_mod.annotate(df, OUTPUT)
    df = pd.concat([df, ann], axis=1)
    df["label"] = df["CLNSIG"].apply(lp.normalize_clnsig)
    df["consequence"] = df["MC"].apply(lp.parse_consequence)
    df["is_splice_variant_vep"] = 0  # splice is slow; disable for ablation
    feat = lp.build_features(df)
    mask_tr = feat["label"].isin(["P_LP", "B_LB"])
    feat_tr = feat[mask_tr].copy()
    y = (feat_tr["label"] == "P_LP").astype(int)
    cons = feat_tr["consequence_raw"].copy()
    X = lp.encode(feat_tr.drop(columns=["label", "consequence_raw"])).astype(np.float64)
    return X, y, cons


def _drop_group(X, patterns):
    to_drop = [c for c in X.columns if any(c == p or c.startswith(p) for p in patterns)]
    return X.drop(columns=to_drop), to_drop


def _cv_auc(X, y, k=5):
    """Mean ROC-AUC and PR-AUC across k stratified folds with fixed XGBoost."""
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=SEED)
    aucs, praucs = [], []
    for tri, tei in skf.split(X, y):
        Xtr, Xte = X.iloc[tri], X.iloc[tei]
        ytr, yte = y.iloc[tri], y.iloc[tei]
        med = Xtr.median()
        Xtri = Xtr.fillna(med).fillna(0)
        Xtei = Xte.fillna(med).fillna(0)
        np_, nn_ = ytr.sum(), len(ytr) - ytr.sum()
        sw = ytr.map({1: nn_ / np_, 0: 1.0}).values if np_ > 0 and nn_ > 0 else None
        m = xgb.XGBClassifier(
            n_estimators=400, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, gamma=0.1,
            eval_metric="logloss", random_state=SEED, n_jobs=-1,
        )
        m.fit(Xtri, ytr, sample_weight=sw)
        yp = m.predict_proba(Xtei)[:, 1]
        try:
            aucs.append(roc_auc_score(yte.values, yp))
            praucs.append(average_precision_score(yte.values, yp))
        except Exception:
            aucs.append(np.nan); praucs.append(np.nan)
    return (np.nanmean(aucs), np.nanstd(aucs),
            np.nanmean(praucs), np.nanstd(praucs))


def main():
    print("Loading data + building features...")
    X, y, cons = _load_full_training_matrix()
    miss_mask = cons.fillna("") == "missense"
    X_miss = X[miss_mask]
    y_miss = y[miss_mask]
    print(f"  all-variant: {len(X)}  (P_LP={int(y.sum())}, B_LB={int(len(y)-y.sum())})")
    print(f"  missense:    {len(X_miss)}  (P_LP={int(y_miss.sum())}, B_LB={int(len(y_miss)-y_miss.sum())})")
    print(f"  encoded features: {X.shape[1]}")

    print("\nFitting full model (baseline)...")
    full_all = _cv_auc(X, y)
    full_miss = _cv_auc(X_miss, y_miss)
    print(f"  full all-variant:   AUC={full_all[0]:.4f} ± {full_all[1]:.4f}")
    print(f"  full missense-only: AUC={full_miss[0]:.4f} ± {full_miss[1]:.4f}")

    rows = []
    rows.append({
        "feature_group_dropped": "(none: full)",
        "n_features_dropped": 0,
        "n_features_used": X.shape[1],
        "auc_all_variant": full_all[0],
        "auc_all_std": full_all[1],
        "prauc_all": full_all[2],
        "delta_auc_all": 0.0,
        "auc_missense": full_miss[0],
        "auc_missense_std": full_miss[1],
        "prauc_missense": full_miss[2],
        "delta_auc_missense": 0.0,
    })

    for group, patterns in GROUPS.items():
        print(f"\nDropping group: {group}")
        X_drop, dropped = _drop_group(X, patterns)
        if not dropped:
            print(f"  (no columns matched, skipping)")
            continue
        print(f"  dropped {len(dropped)} columns; using {X_drop.shape[1]}")
        all_res = _cv_auc(X_drop, y)
        miss_res = _cv_auc(X_drop[miss_mask.values if hasattr(miss_mask, 'values') else miss_mask], y_miss)
        print(f"  all-variant:   AUC={all_res[0]:.4f} ± {all_res[1]:.4f}   ΔAUC={full_all[0]-all_res[0]:+.4f}")
        print(f"  missense-only: AUC={miss_res[0]:.4f} ± {miss_res[1]:.4f}   ΔAUC={full_miss[0]-miss_res[0]:+.4f}")
        rows.append({
            "feature_group_dropped": group,
            "n_features_dropped": len(dropped),
            "n_features_used": X_drop.shape[1],
            "auc_all_variant": all_res[0],
            "auc_all_std": all_res[1],
            "prauc_all": all_res[2],
            "delta_auc_all": full_all[0] - all_res[0],
            "auc_missense": miss_res[0],
            "auc_missense_std": miss_res[1],
            "prauc_missense": miss_res[2],
            "delta_auc_missense": full_miss[0] - miss_res[0],
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT / "ablation_study.csv", index=False)
    print(f"\nSaved {OUTPUT / 'ablation_study.csv'}")
    print("\n=== Ablation summary (sorted by missense ΔAUC) ===")
    summary = df[df["feature_group_dropped"] != "(none: full)"].sort_values(
        "delta_auc_missense", ascending=False)
    summary[["feature_group_dropped", "n_features_dropped",
             "auc_all_variant", "delta_auc_all",
             "auc_missense", "delta_auc_missense"]].to_csv(
        OUTPUT / "ablation_summary.csv", index=False)
    print(summary[["feature_group_dropped", "n_features_dropped",
                   "delta_auc_all", "delta_auc_missense"]].to_string(index=False))


if __name__ == "__main__":
    main()
