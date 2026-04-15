#!/usr/bin/env python3
"""
SHAP feature-importance analysis for Figure 7.

Trains a single XGBoost on the full training set, computes SHAP values
on a held-out test split, and renders a two-panel publication figure:
  (a) mean |SHAP| bar chart for the top 15 features
  (b) beeswarm summary of the same features

Run:
  python3 run_shap.py
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import shap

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
    "axes.linewidth": 0.8,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "legend.frameon": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _pretty(name):
    """Make encoded feature names publication-friendly."""
    mapping = {
        "revel_score": "REVEL score",
        "alphamissense_score": "AlphaMissense score",
        "cadd_phred": "CADD Phred",
        "polyphen2_hdiv": "PolyPhen-2 HumDiv",
        "sift_score": "SIFT score",
        "sift_inverted": "SIFT (inverted)",
        "mutationtaster_rankscore": "MutationTaster rank",
        "consensus_pathogenicity": "Consensus pathogenicity",
        "n_predictors_available": "# predictors available",
        "grantham_dist": "Grantham distance",
        "hydro_change": "Δ hydrophobicity",
        "abs_hydro_change": "|Δ hydrophobicity|",
        "charge_change": "Δ charge",
        "loses_cysteine": "Cysteine loss",
        "to_proline": "→ Proline",
        "has_aa_change": "AA change",
        "af_max": "Max AF",
        "af_max_log": "Max AF (log)",
        "any_af_measured": "AF measured",
        "af_esp": "AF ESP",
        "af_exac": "AF ExAC",
        "af_tgp": "AF TGP",
        "rare_missense": "Rare × missense",
        "rare_lof": "Rare × LoF",
        "revel_high_rare": "REVEL≥0.7 × rare",
        "revel_low_common": "REVEL<0.3 × common",
        "is_snv": "SNV",
        "is_indel": "Indel",
        "transition": "Transition",
        "len_diff": "Length difference",
        "ref_len": "REF length",
        "alt_len": "ALT length",
        "origin": "Allele origin",
        "is_splice_variant_vep": "Splice variant",
    }
    if name in mapping:
        return mapping[name]
    if name.startswith("consequence_"):
        return f"Consequence: {name.replace('consequence_', '')}"
    if name.startswith("variant_class_"):
        return f"CLNVC: {name.replace('variant_class_', '')}"
    if name.startswith("af_bin_"):
        return f"AF bin: {name.replace('af_bin_', '')}"
    if name.endswith("_available"):
        return f"{mapping.get(name[:-10], name[:-10])} available"
    if name.endswith("_measured"):
        return f"{name.replace('_measured', '')} measured"
    return name


def main():
    print("Loading data + building features...")
    df = pd.read_excel(BASE / "data" / "input" / "clinvar_all_classes_genes_cmg.xlsx", sheet_name="LDLR_3962")
    ann = annotate_mod.annotate(df, OUTPUT)
    df = pd.concat([df, ann], axis=1)
    df["label"] = df["CLNSIG"].apply(lp.normalize_clnsig)
    df["consequence"] = df["MC"].apply(lp.parse_consequence)
    df["is_splice_variant_vep"] = 0
    feat = lp.build_features(df)
    mask_tr = feat["label"].isin(["P_LP", "B_LB"])
    feat_tr = feat[mask_tr].copy()
    y = (feat_tr["label"] == "P_LP").astype(int)
    X = lp.encode(feat_tr.drop(columns=["label", "consequence_raw"])).astype(np.float64)
    print(f"  training: {len(X)} variants × {X.shape[1]} features")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=SEED)
    med = X_train.median()
    X_train_i = X_train.fillna(med).fillna(0)
    X_test_i = X_test.fillna(med).fillna(0)

    print("Training RandomForest (SHAP surrogate)...")
    model = RandomForestClassifier(
        n_estimators=500, max_depth=15, min_samples_leaf=2,
        class_weight="balanced", random_state=SEED, n_jobs=-1,
    )
    model.fit(X_train_i, y_train)
    from sklearn.metrics import roc_auc_score
    test_auc = roc_auc_score(y_test.values, model.predict_proba(X_test_i)[:, 1])
    print(f"  test AUC: {test_auc:.4f}")

    print("Computing SHAP values (TreeExplainer)...")
    explainer = shap.TreeExplainer(model)
    raw = explainer.shap_values(X_test_i)
    # For RF binary classifier SHAP returns either a list of two arrays or
    # a 3-D array with trailing class dimension. Select the P_LP (class 1) slice.
    if isinstance(raw, list):
        shap_values = raw[1]
    elif isinstance(raw, np.ndarray) and raw.ndim == 3:
        shap_values = raw[:, :, 1]
    else:
        shap_values = raw
    print(f"  SHAP values: {shap_values.shape}")

    # Mean |SHAP| per feature
    mean_abs = np.abs(shap_values).mean(axis=0)
    feat_names = list(X_test_i.columns)
    pretty_names = [_pretty(f) for f in feat_names]
    importance_df = pd.DataFrame({
        "feature": feat_names,
        "pretty": pretty_names,
        "mean_abs_shap": mean_abs,
    }).sort_values("mean_abs_shap", ascending=False)
    importance_df.to_csv(OUTPUT / "shap_feature_importance.csv", index=False)
    print(f"  saved shap_feature_importance.csv")

    top_k = 15
    top = importance_df.head(top_k).copy()
    top_idx = [feat_names.index(f) for f in top["feature"]]
    top_shap = shap_values[:, top_idx]
    top_data = X_test_i.iloc[:, top_idx].values
    top_names = top["pretty"].tolist()

    # ──────────────────────────────────────────────────────────
    # Figure 7 — two-panel SHAP summary
    # ──────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.8),
                             gridspec_kw={"width_ratios": [1.0, 1.4]})

    # (a) mean |SHAP| bar chart
    ax = axes[0]
    y_pos = np.arange(len(top_names))
    ax.barh(y_pos, top["mean_abs_shap"].values[::-1],
            color="#4C72B0", edgecolor="#222", linewidth=0.6, height=0.72)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_names[::-1], fontsize=9)
    ax.set_xlabel("mean |SHAP value|")
    ax.set_title("(a) Global feature importance (top 15)",
                 pad=10, fontweight="bold")
    ax.grid(axis="x", alpha=0.3, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    max_v = top["mean_abs_shap"].max()
    ax.set_xlim(0, max_v * 1.12)
    for i, v in enumerate(top["mean_abs_shap"].values[::-1]):
        ax.text(v + max_v * 0.01, i, f"{v:.3f}",
                va="center", ha="left", fontsize=8, color="#222")

    # (b) beeswarm (manual — more compact than shap.summary_plot)
    ax = axes[1]
    # Normalise feature values to 0..1 for colour, using percentile clipping
    norm_data = np.zeros_like(top_data, dtype=float)
    for j in range(top_data.shape[1]):
        col = top_data[:, j]
        finite = col[np.isfinite(col)]
        if len(finite) == 0:
            continue
        lo, hi = np.percentile(finite, [2, 98])
        if hi - lo < 1e-9:
            norm_data[:, j] = 0.5
        else:
            norm_data[:, j] = np.clip((col - lo) / (hi - lo), 0, 1)

    cmap = plt.get_cmap("coolwarm")
    rng = np.random.default_rng(SEED)
    # Plot rows in reversed order so the most important feature is at the top
    for plot_i, j in enumerate(reversed(range(len(top_names)))):
        y_base = plot_i
        xs = top_shap[:, j]
        cs = norm_data[:, j]
        # Vertical jitter proportional to local density
        jitter = rng.uniform(-0.28, 0.28, size=len(xs))
        ax.scatter(xs, y_base + jitter, c=cs, cmap=cmap, s=14,
                   alpha=0.75, edgecolor="none", vmin=0, vmax=1, zorder=3)

    ax.set_yticks(np.arange(len(top_names)))
    ax.set_yticklabels(top_names[::-1], fontsize=9)
    ax.axvline(0, color="#888", lw=0.6, ls="--")
    ax.set_xlabel("SHAP value (impact on P_LP probability)")
    ax.set_title("(b) Per-variant feature contributions", pad=10, fontweight="bold")
    ax.grid(axis="x", alpha=0.3, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)

    # Colour bar for feature value
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=mpl.colors.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.032, pad=0.03)
    cbar.set_label("feature value   (low → high)", fontsize=8.5)
    cbar.ax.tick_params(labelsize=7)
    cbar.set_ticks([0, 0.5, 1])
    cbar.set_ticklabels(["low", "mid", "high"])

    fig.suptitle("SHAP feature importance for the all-variant model "
                 "(RandomForest surrogate, n_test = 718)",
                 fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIGDIR / f"fig7_shap_importance.{ext}")
    print(f"  wrote fig7_shap_importance.pdf + fig7_shap_importance.png")
    plt.close(fig)

    # Print top 10 summary
    print("\n=== Top 10 features by mean |SHAP| ===")
    for _, row in importance_df.head(10).iterrows():
        print(f"  {row['pretty']:40s}  {row['mean_abs_shap']:.4f}")


if __name__ == "__main__":
    main()
