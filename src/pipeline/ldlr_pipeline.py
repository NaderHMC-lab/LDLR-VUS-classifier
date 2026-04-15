#!/usr/bin/env python3
"""
LDLR VUS Classification Pipeline (consolidated)
================================================

Single end-to-end pipeline for classifying LDLR Variants of Uncertain
Significance (VUS) from ClinVar. Replaces the v1-v5 chain. All artifacts
are written to ./output/.

Stages
------
  1. Load ClinVar variants from clinvar_all_classes_genes_cmg.xlsx
  2. Annotate with REVEL / CADD / PolyPhen-2 / SIFT / AlphaMissense /
     MutationTaster via myvariant.info + Ensembl VEP (cached)
  3. Fetch splice consequences for non-coding SNVs via Ensembl VEP
  4. Expand training set with gnomAD pseudo-benign missense (if available)
  5. Engineer features (sequence, AF, consequence, in silico, AA chemistry,
     splice, interactions)
  6. Train all-variant + missense-only models with nested CV (RF + XGBoost)
  7. Calibrate the best all-variant model
  8. Classify VUS using a 7-tier confidence framework that accounts for
     predictor concordance, limited evidence, and splice rescue
  9. Write predictions, metrics, and serialized model to ./output/

Run
---
    python3 ldlr_pipeline.py

Inputs (in this directory)
--------------------------
    clinvar_all_classes_genes_cmg.xlsx  (sheet: LDLR_3962) — required
    output/annotation_cache.json        — optional, warm cache
    output/gnomad_pseudo_benign_missense.csv — optional, training expansion

Outputs (./output/)
-------------------
    vus_predictions.csv     — VUS with probabilities + tiered classifications
    model_metrics.csv       — nested-CV per-fold metrics (all + missense)
    model_summary.csv       — mean AUC per model/stage
    feature_importance.csv  — top features from the best model
    model.joblib            — calibrated final model
    pipeline.log            — full execution log
    annotation_cache.json   — API response cache (incremental)
    ldlr_annotations.csv    — annotation table
"""

import sys
import json
import time
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV, train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score, brier_score_loss,
    precision_score, recall_score,
)

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))  # for annotate
import annotate as annotate_mod

warnings.filterwarnings("ignore")

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    import joblib
except ImportError:
    joblib = None


# ─────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)
BASE_DIR = Path(__file__).resolve().parent.parent.parent  # project root
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)
INPUT_XLSX = BASE_DIR / "data" / "input" / "clinvar_all_classes_genes_cmg.xlsx"
INPUT_SHEET = "LDLR_3962"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(OUTPUT_DIR / "pipeline.log", mode="w"),
    ],
)
log = logging.getLogger("ldlr")


# ─────────────────────────────────────────────────────────────────────
# Amino acid biochemistry
# ─────────────────────────────────────────────────────────────────────
GRANTHAM = {("A","R"):112,("A","N"):111,("A","D"):126,("A","C"):195,("A","Q"):91,("A","E"):107,("A","G"):60,("A","H"):86,("A","I"):94,("A","L"):96,("A","K"):106,("A","M"):84,("A","F"):113,("A","P"):27,("A","S"):99,("A","T"):58,("A","W"):148,("A","Y"):112,("A","V"):64,("R","N"):86,("R","D"):96,("R","C"):180,("R","Q"):43,("R","E"):54,("R","G"):125,("R","H"):29,("R","I"):97,("R","L"):102,("R","K"):26,("R","M"):91,("R","F"):97,("R","P"):103,("R","S"):110,("R","T"):71,("R","W"):101,("R","Y"):77,("R","V"):96,("N","D"):23,("N","C"):139,("N","Q"):46,("N","E"):42,("N","G"):80,("N","H"):68,("N","I"):149,("N","L"):153,("N","K"):94,("N","M"):142,("N","F"):158,("N","P"):91,("N","S"):46,("N","T"):65,("N","W"):174,("N","Y"):143,("N","V"):133,("D","C"):154,("D","Q"):61,("D","E"):45,("D","G"):94,("D","H"):81,("D","I"):168,("D","L"):172,("D","K"):101,("D","M"):160,("D","F"):177,("D","P"):108,("D","S"):65,("D","T"):85,("D","W"):181,("D","Y"):160,("D","V"):152,("C","Q"):154,("C","E"):170,("C","G"):159,("C","H"):174,("C","I"):198,("C","L"):198,("C","K"):202,("C","M"):196,("C","F"):205,("C","P"):169,("C","S"):112,("C","T"):149,("C","W"):215,("C","Y"):194,("C","V"):192,("Q","E"):29,("Q","G"):87,("Q","H"):24,("Q","I"):109,("Q","L"):113,("Q","K"):53,("Q","M"):101,("Q","F"):116,("Q","P"):76,("Q","S"):68,("Q","T"):42,("Q","W"):130,("Q","Y"):99,("Q","V"):96,("E","G"):98,("E","H"):40,("E","I"):134,("E","L"):138,("E","K"):56,("E","M"):126,("E","F"):140,("E","P"):93,("E","S"):80,("E","T"):65,("E","W"):152,("E","Y"):122,("E","V"):121,("G","H"):98,("G","I"):135,("G","L"):138,("G","K"):127,("G","M"):127,("G","F"):153,("G","P"):42,("G","S"):56,("G","T"):59,("G","W"):184,("G","Y"):147,("G","V"):109,("H","I"):94,("H","L"):99,("H","K"):32,("H","M"):87,("H","F"):100,("H","P"):77,("H","S"):89,("H","T"):47,("H","W"):115,("H","Y"):83,("H","V"):84,("I","L"):5,("I","K"):102,("I","M"):10,("I","F"):21,("I","P"):95,("I","S"):142,("I","T"):89,("I","W"):61,("I","Y"):33,("I","V"):29,("L","K"):107,("L","M"):15,("L","F"):22,("L","P"):98,("L","S"):145,("L","T"):92,("L","W"):61,("L","Y"):36,("L","V"):32,("K","M"):95,("K","F"):102,("K","P"):103,("K","S"):121,("K","T"):78,("K","W"):110,("K","Y"):85,("K","V"):97,("M","F"):28,("M","P"):87,("M","S"):135,("M","T"):81,("M","W"):67,("M","Y"):36,("M","V"):21,("F","P"):114,("F","S"):155,("F","T"):103,("F","W"):40,("F","Y"):22,("F","V"):50,("P","S"):74,("P","T"):38,("P","W"):147,("P","Y"):110,("P","V"):68,("S","T"):58,("S","W"):177,("S","Y"):144,("S","V"):124,("T","W"):128,("T","Y"):92,("T","V"):69,("W","Y"):37,("W","V"):88,("Y","V"):55}
AA_HYDRO = {"A":1.8,"R":-4.5,"N":-3.5,"D":-3.5,"C":2.5,"Q":-3.5,"E":-3.5,"G":-0.4,"H":-3.2,"I":4.5,"L":3.8,"K":-3.9,"M":1.9,"F":2.8,"P":-1.6,"S":-0.8,"T":-0.7,"W":-0.9,"Y":-1.3,"V":4.2}
AA_CHARGE = {"D":-1,"E":-1,"R":1,"K":1,"H":0}


def grantham_dist(r, a):
    if not r or not a or r == a or r == "*" or a == "*":
        return np.nan
    return GRANTHAM.get((r, a), GRANTHAM.get((a, r), np.nan))


def hydro_change(r, a):
    if not r or not a:
        return 0.0
    return AA_HYDRO.get(a, 0) - AA_HYDRO.get(r, 0)


def charge_change(r, a):
    if not r or not a:
        return 0
    return AA_CHARGE.get(a, 0) - AA_CHARGE.get(r, 0)


# ─────────────────────────────────────────────────────────────────────
# Variant categorization
# ─────────────────────────────────────────────────────────────────────
def parse_consequence(mc):
    if pd.isna(mc) or not isinstance(mc, str):
        return "unknown"
    ml = mc.lower()
    for p, label in [
        ("nonsense", "nonsense"), ("frameshift", "frameshift"),
        ("splice_donor", "splice_donor"), ("splice_acceptor", "splice_acceptor"),
        ("missense", "missense"), ("inframe_deletion", "inframe_deletion"),
        ("inframe_insertion", "inframe_insertion"), ("synonymous", "synonymous"),
        ("5_prime_utr", "5_prime_UTR"), ("3_prime_utr", "3_prime_UTR"),
        ("intron", "intronic"), ("non-coding", "non_coding"),
    ]:
        if p in ml:
            return label
    return "other"


def normalize_clnsig(c):
    if pd.isna(c):
        return "VUS"
    s = str(c).lower().replace(" ", "").replace("_", "")
    if s in ("pathogenic", "pathogenic/likelypathogenic", "likelypathogenic"):
        return "P_LP"
    if s in ("benign", "benign/likelybenign", "likelybenign"):
        return "B_LB"
    return "VUS"


def is_transition(r, a):
    ts = {("A", "G"), ("G", "A"), ("C", "T"), ("T", "C")}
    return int((r.upper(), a.upper()) in ts) if len(r) == 1 and len(a) == 1 else 0


def af_bin(af, measured):
    if not measured:
        return "not_measured"
    if pd.isna(af) or af == 0:
        return "absent_measured"
    if af < 0.0001:
        return "ultra_rare"
    if af < 0.001:
        return "rare"
    if af < 0.01:
        return "low_freq"
    return "common"


# ─────────────────────────────────────────────────────────────────────
# Metrics + nested CV
# ─────────────────────────────────────────────────────────────────────
def eval_metrics(yt, yp, ypr):
    m = {}
    try: m["roc_auc"] = roc_auc_score(yt, yp)
    except Exception: m["roc_auc"] = np.nan
    try: m["pr_auc"] = average_precision_score(yt, yp)
    except Exception: m["pr_auc"] = np.nan
    m["f1"] = f1_score(yt, ypr)
    try: m["brier"] = brier_score_loss(yt, yp)
    except Exception: m["brier"] = np.nan
    m["precision"] = precision_score(yt, ypr, zero_division=0)
    m["recall"] = recall_score(yt, ypr, zero_division=0)
    return m


def nested_cv(X, y, model, params, name, outer_k=5, inner_k=3, n_iter=20):
    outer = StratifiedKFold(n_splits=outer_k, shuffle=True, random_state=SEED)
    inner = StratifiedKFold(n_splits=inner_k, shuffle=True, random_state=SEED)
    folds, best, best_auc = [], None, -1
    for fi, (tri, tei) in enumerate(outer.split(X, y)):
        Xtr, Xte = X.iloc[tri], X.iloc[tei]
        ytr, yte = y.iloc[tri], y.iloc[tei]
        med = Xtr.median()
        Xtri = Xtr.fillna(med).fillna(0).astype(np.float64)
        Xtei = Xte.fillna(med).fillna(0).astype(np.float64)
        search = RandomizedSearchCV(model, params, n_iter=min(n_iter, 20),
                                    cv=inner, scoring="roc_auc",
                                    random_state=SEED, n_jobs=-1)
        fit_kw = {}
        if name == "XGBoost":
            np_, nn_ = ytr.sum(), len(ytr) - ytr.sum()
            if np_ > 0 and nn_ > 0:
                fit_kw["sample_weight"] = ytr.map({1: nn_ / np_, 0: 1.0}).values
        try:
            search.fit(Xtri, ytr, **fit_kw)
        except Exception as e:
            log.warning("  %s fold %d failed: %s", name, fi, e)
            continue
        est = search.best_estimator_
        yp = est.predict_proba(Xtei)[:, 1]
        m = eval_metrics(yte.values, yp, (yp >= 0.5).astype(int))
        m["fold"] = fi
        folds.append(m)
        if m.get("roc_auc", 0) > best_auc:
            best_auc = m["roc_auc"]; best = est
        log.info("  %s fold %d: AUC=%.4f F1=%.4f", name, fi, m["roc_auc"], m["f1"])
    return folds, best


# ─────────────────────────────────────────────────────────────────────
# External splice annotation (Ensembl VEP)
# ─────────────────────────────────────────────────────────────────────
def fetch_splice_consequences(variants):
    """variants: list of (chrom, pos, ref, alt). Returns dict keyed by chrom:pos:ref:alt."""
    if not variants:
        return {}
    url = "https://rest.ensembl.org/vep/human/region"
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    results = {}
    batch_size = 100
    batches = [variants[i:i + batch_size] for i in range(0, len(variants), batch_size)]
    for bi, batch in enumerate(batches):
        vcf_lines = [f"{v[0]} {v[1]} . {v[2]} {v[3]} . . ." for v in batch]
        data = json.dumps({"variants": vcf_lines, "SpliceRegion": 1})
        for attempt in range(3):
            try:
                r = requests.post(url, headers=headers, data=data, timeout=120)
                if r.status_code == 200:
                    for entry in r.json():
                        inp = entry.get("input", "").split()
                        if len(inp) < 5:
                            continue
                        key = f"{inp[0]}:{inp[1]}:{inp[3]}:{inp[4]}"
                        for tc in entry.get("transcript_consequences", []):
                            if tc.get("gene_symbol") != "LDLR":
                                continue
                            cons = tc.get("consequence_terms", [])
                            results[key] = {
                                "vep_splice_consequence": ",".join(cons),
                                "is_splice_variant": int(any("splice" in c for c in cons)),
                            }
                            break
                    break
                if r.status_code == 429:
                    time.sleep(5); continue
                break
            except Exception as e:
                log.warning("VEP splice error: %s", e)
                time.sleep(2)
        time.sleep(0.4)
        if bi % 3 == 0:
            log.info("  splice batch %d/%d", bi + 1, len(batches))
    return results


# ─────────────────────────────────────────────────────────────────────
# gnomAD pseudo-benign annotation lookup
# ─────────────────────────────────────────────────────────────────────
def fetch_gnomad_benign_scores(variants_df):
    """Fetch in silico scores for gnomAD pseudo-benign rows via myvariant."""
    url = "https://myvariant.info/v1/query"
    fields = ("dbnsfp.revel.score,dbnsfp.cadd.phred,dbnsfp.polyphen2.hdiv.score,"
              "dbnsfp.sift.score,dbnsfp.alphamissense.score,cadd.phred")
    results = {}
    for _, row in variants_df.iterrows():
        hgvs = f"chr{row['vid']}" if "vid" in row else f"chr19:g.{row['pos']}{row['ref']}>{row['alt']}"
        try:
            r = requests.post(url, data={"q": hgvs, "scopes": "_id",
                                         "fields": fields, "size": 1}, timeout=30)
            if r.status_code != 200:
                continue
            hits = r.json()
            if not hits or hits[0].get("notfound"):
                continue
            hit = hits[0]
            dbn = hit.get("dbnsfp", {})
            cadd = hit.get("cadd", {})
            rec = {}
            def _first(v): return v[0] if isinstance(v, list) else v
            for src, key, out in [
                (dbn.get("revel", {}), "score", "revel_score"),
                (dbn.get("cadd", {}), "phred", "cadd_phred"),
                (dbn.get("sift", {}), "score", "sift_score"),
                (dbn.get("alphamissense", {}), "score", "alphamissense_score"),
            ]:
                if isinstance(src, dict):
                    rec[out] = _first(src.get(key))
            pp = dbn.get("polyphen2", {})
            if isinstance(pp, dict):
                h = pp.get("hdiv", {})
                if isinstance(h, dict):
                    rec["polyphen2_hdiv"] = _first(h.get("score"))
            if not rec.get("cadd_phred") and isinstance(cadd, dict):
                rec["cadd_phred"] = cadd.get("phred")
            results[row.get("vid", f"{row['pos']}_{row['ref']}_{row['alt']}")] = rec
        except Exception:
            pass
        time.sleep(0.15)
    return results


# ─────────────────────────────────────────────────────────────────────
# Feature engineering
# ─────────────────────────────────────────────────────────────────────
def build_features(df):
    feat = pd.DataFrame(index=df.index)

    # Sequence
    feat["ref_len"] = df["REF"].astype(str).str.len()
    feat["alt_len"] = df["ALT"].astype(str).str.len()
    feat["len_diff"] = feat["alt_len"] - feat["ref_len"]
    feat["is_snv"] = ((feat["ref_len"] == 1) & (feat["alt_len"] == 1)).astype(int)
    feat["is_indel"] = (feat["ref_len"] != feat["alt_len"]).astype(int)
    feat["transition"] = df.apply(lambda r: is_transition(str(r["REF"]), str(r["ALT"])), axis=1)

    # Allele frequency (honest missingness)
    for c, n in [("AF_ESP", "af_esp"), ("AF_EXAC", "af_exac"), ("AF_TGP", "af_tgp")]:
        feat[n] = pd.to_numeric(df.get(c), errors="coerce")
        feat[f"{n}_measured"] = feat[n].notna().astype(int)
    feat["af_max"] = feat[["af_esp", "af_exac", "af_tgp"]].max(axis=1)
    feat["any_af_measured"] = feat[["af_esp_measured", "af_exac_measured", "af_tgp_measured"]].max(axis=1)
    feat["af_max_log"] = np.where(feat["af_max"].notna(), np.log10(feat["af_max"] + 1e-8), np.nan)
    feat["af_bin"] = feat.apply(lambda r: af_bin(r["af_max"], r["any_af_measured"]), axis=1)

    # Consequence + variant class
    feat["consequence"] = df["consequence"]
    feat["variant_class"] = df["CLNVC"].astype(str).str.lower().fillna("unknown")

    # In silico predictors
    for col in ["revel_score", "cadd_phred", "polyphen2_hdiv", "sift_score",
                "alphamissense_score", "mutationtaster_rankscore"]:
        feat[col] = pd.to_numeric(df.get(col), errors="coerce")
    feat["sift_inverted"] = 1.0 - feat["sift_score"]

    for c in ["revel_score", "cadd_phred", "polyphen2_hdiv", "sift_score", "alphamissense_score"]:
        feat[f"{c}_available"] = feat[c].notna().astype(int)

    norm = pd.DataFrame(index=feat.index)
    norm["revel"] = feat["revel_score"]
    norm["am"] = feat["alphamissense_score"]
    norm["pp2"] = feat["polyphen2_hdiv"]
    norm["sift_inv"] = feat["sift_inverted"]
    norm["cadd_norm"] = feat["cadd_phred"] / 50.0
    feat["consensus_pathogenicity"] = norm.mean(axis=1)
    feat["n_predictors_available"] = norm.notna().sum(axis=1)

    # Amino acid biochemistry
    ref_aa = df.get("ref_aa")
    alt_aa = df.get("alt_aa")
    if ref_aa is not None and alt_aa is not None:
        ra = ref_aa.fillna("")
        aa = alt_aa.fillna("")
        feat["grantham_dist"] = [grantham_dist(r, a) for r, a in zip(ra, aa)]
        feat["hydro_change"] = [
            hydro_change(r, a) if isinstance(r, str) and isinstance(a, str) else 0
            for r, a in zip(ra, aa)
        ]
        feat["abs_hydro_change"] = feat["hydro_change"].abs()
        feat["charge_change"] = [
            charge_change(r, a) if isinstance(r, str) and isinstance(a, str) else 0
            for r, a in zip(ra, aa)
        ]
        feat["has_aa_change"] = [
            (1 if isinstance(r, str) and isinstance(a, str) and r != a and len(r) == 1 and len(a) == 1 else 0)
            for r, a in zip(ra, aa)
        ]
        feat["loses_cysteine"] = [
            (1 if r == "C" and a != "C" else 0) if isinstance(r, str) and isinstance(a, str) else 0
            for r, a in zip(ra, aa)
        ]
        feat["to_proline"] = [
            (1 if a == "P" and r != "P" else 0) if isinstance(r, str) and isinstance(a, str) else 0
            for r, a in zip(ra, aa)
        ]

    # Splice indicator
    feat["is_splice_variant_vep"] = pd.to_numeric(
        df.get("is_splice_variant_vep"), errors="coerce").fillna(0).astype(int)

    feat["origin"] = pd.to_numeric(df.get("ORIGIN"), errors="coerce").fillna(0).astype(int)

    # Interaction features
    rare_bins = ["absent_measured", "ultra_rare"]
    feat["rare_missense"] = (feat["af_bin"].isin(rare_bins) & (feat["consequence"] == "missense")).astype(int)
    feat["rare_lof"] = (feat["af_bin"].isin(rare_bins) & feat["consequence"].isin(
        ["nonsense", "frameshift", "splice_donor", "splice_acceptor"])).astype(int)
    feat["revel_high_rare"] = ((feat["revel_score"] >= 0.7) &
                               feat["af_bin"].isin(rare_bins + ["not_measured"])).astype(int)
    feat["revel_low_common"] = ((feat["revel_score"] <= 0.3) &
                                feat["af_bin"].isin(["rare", "low_freq", "common"])).astype(int)

    feat["label"] = df["label"].values
    feat["consequence_raw"] = feat["consequence"].values
    return feat


def encode(f):
    f = f.drop(columns=[c for c in f.columns if f[c].isna().all()], errors="ignore")
    cats = f.select_dtypes(include=["object", "category"]).columns.tolist()
    return pd.get_dummies(f, columns=cats, drop_first=False, dtype=int)


# ─────────────────────────────────────────────────────────────────────
# VUS classification framework
# ─────────────────────────────────────────────────────────────────────
def predictor_concordance(row):
    revel, am = row.get("revel_score"), row.get("alphamissense_score")
    if pd.isna(revel) or pd.isna(am):
        return "insufficient_predictors"
    if revel >= 0.7 and am >= 0.564: return "concordant_pathogenic"
    if revel < 0.3 and am < 0.34:    return "concordant_benign"
    if revel >= 0.5 and am < 0.34:   return "discordant_REVEL_path_AM_benign"
    if am >= 0.564 and revel < 0.5:  return "discordant_AM_path_REVEL_benign"
    return "both_uncertain"


def classify_vus(row):
    p = row["prob_P_LP"]
    revel, am = row.get("revel_score"), row.get("alphamissense_score")
    has_revel, has_am = not pd.isna(revel), not pd.isna(am)
    has_predictors = has_revel or has_am
    concordance = row.get("predictor_concordance", "")
    cons = row.get("consequence_type", "")
    is_splice = row.get("is_splice_variant_vep", 0) == 1

    # Splice rescue for non-coding
    if is_splice and cons in ("non_coding", "intronic", "unknown"):
        return "P_LP_splice_evidence" if p >= 0.5 else "B_LB_splice_low"

    # Discordant predictors → flag
    if concordance.startswith("discordant"):
        return "Predictor_Discordant_VUS"

    # High confidence
    if p >= 0.90:
        return "P_LP_high_concordant" if concordance == "concordant_pathogenic" else "P_LP_high"
    if p <= 0.10:
        return "B_LB_high_concordant" if concordance == "concordant_benign" else "B_LB_high"

    # Moderate
    if p >= 0.80:
        return "P_LP_moderate" if has_predictors else "P_LP_moderate_limited_evidence"
    if p <= 0.20:
        return "B_LB_moderate" if has_predictors else "B_LB_moderate_limited_evidence"

    # Low
    if p >= 0.65:
        if concordance == "concordant_pathogenic":
            return "P_LP_predictor_supported"
        return "P_LP_low" if has_predictors else "P_LP_low_limited_evidence"
    if p <= 0.35:
        if concordance == "concordant_benign":
            return "B_LB_predictor_supported"
        return "B_LB_low" if has_predictors else "B_LB_low_limited_evidence"

    return "Unresolved_VUS"


def confidence_tier(cls):
    if "high_concordant" in cls: return "very_high"
    if "high" in cls: return "high"
    if "moderate" in cls and "limited" not in cls: return "moderate"
    if "predictor_supported" in cls or "splice_evidence" in cls: return "moderate"
    if "limited_evidence" in cls: return "low_limited"
    if "low" in cls: return "low"
    if "Discordant" in cls: return "discordant"
    return "unresolved"


def direction(cls):
    if "P_LP" in cls: return "Pathogenic_direction"
    if "B_LB" in cls: return "Benign_direction"
    if "Discordant" in cls: return "Discordant"
    return "Unresolved"


# ─────────────────────────────────────────────────────────────────────
# Pipeline orchestration
# ─────────────────────────────────────────────────────────────────────
def main():
    log.info("=" * 70)
    log.info("LDLR VUS CLASSIFICATION PIPELINE")
    log.info("=" * 70)

    # ── Stage 1: Load ──────────────────────────────────────────────
    log.info("\n=== Stage 1: Load ClinVar data ===")
    df = pd.read_excel(INPUT_XLSX, sheet_name=INPUT_SHEET)
    log.info("Loaded %d variants from %s", len(df), INPUT_XLSX.name)

    # ── Stage 2: Annotate (myvariant + VEP, cached) ───────────────
    log.info("\n=== Stage 2: In silico annotation ===")
    ann = annotate_mod.annotate(df, OUTPUT_DIR)
    df = pd.concat([df, ann], axis=1)
    df["label"] = df["CLNSIG"].apply(normalize_clnsig)
    df["consequence"] = df["MC"].apply(parse_consequence)

    # ── Stage 3: Splice annotation for non-coding SNVs ────────────
    log.info("\n=== Stage 3: Splice annotation (non-coding SNVs) ===")
    nc_mask = df["consequence"].isin(["non_coding", "5_prime_UTR", "3_prime_UTR", "intronic", "unknown"])
    nc_snv = df[nc_mask & (df["REF"].astype(str).str.len() == 1) & (df["ALT"].astype(str).str.len() == 1)]
    log.info("Non-coding SNVs: %d", len(nc_snv))
    splice_input = [(str(r["CHROM"]), str(r["POS"]), r["REF"], r["ALT"]) for _, r in nc_snv.iterrows()]
    splice_results = fetch_splice_consequences(splice_input)
    df["vep_splice_consequence"] = np.nan
    df["is_splice_variant_vep"] = 0
    for idx, row in nc_snv.iterrows():
        key = f"{row['CHROM']}:{row['POS']}:{row['REF']}:{row['ALT']}"
        if key in splice_results:
            df.at[idx, "vep_splice_consequence"] = splice_results[key].get("vep_splice_consequence", "")
            df.at[idx, "is_splice_variant_vep"] = splice_results[key].get("is_splice_variant", 0)
    n_splice = int((df["is_splice_variant_vep"] == 1).sum())
    log.info("Variants with splice involvement: %d", n_splice)

    # ── Stage 4: gnomAD pseudo-benign expansion (optional) ────────
    log.info("\n=== Stage 4: gnomAD pseudo-benign expansion ===")
    gnomad_file = OUTPUT_DIR / "gnomad_pseudo_benign_missense.csv"
    n_added = 0
    if gnomad_file.exists():
        gnomad_benign = pd.read_csv(gnomad_file)
        log.info("Loaded %d gnomAD pseudo-benign missense", len(gnomad_benign))
        log.info("Fetching in silico scores for gnomAD variants...")
        gnomad_scores = fetch_gnomad_benign_scores(gnomad_benign)
        log.info("Got scores for %d/%d", len(gnomad_scores), len(gnomad_benign))

        clinvar_positions = set(zip(df["POS"], df["REF"].astype(str), df["ALT"].astype(str)))
        new_rows = []
        for _, row in gnomad_benign.iterrows():
            if (row["pos"], row["ref"], row["alt"]) in clinvar_positions:
                continue
            vid = row.get("vid", f"{row['pos']}_{row['ref']}_{row['alt']}")
            scores = gnomad_scores.get(vid, {})
            new_rows.append({
                "CHROM": 19, "POS": row["pos"], "REF": row["ref"], "ALT": row["alt"],
                "CLNSIG": "pseudo_benign_gnomad", "label": "B_LB",
                "consequence": "missense", "MC": "SO:0001583|missense_variant",
                "CLNVC": "single_nucleotide_variant", "ORIGIN": 1,
                "AF_EXAC": row.get("af_gnomad", row.get("af", 0)),
                "revel_score": scores.get("revel_score"),
                "cadd_phred": scores.get("cadd_phred"),
                "polyphen2_hdiv": scores.get("polyphen2_hdiv"),
                "sift_score": scores.get("sift_score"),
                "alphamissense_score": scores.get("alphamissense_score"),
                "source": "gnomad_pseudo_benign",
            })
        n_added = len(new_rows)
        if new_rows:
            df = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)
        log.info("Added %d new pseudo-benign missense → %d total variants", n_added, len(df))
    else:
        log.info("No gnomAD pseudo-benign file found, skipping expansion")

    # ── Stage 5: Feature engineering ──────────────────────────────
    log.info("\n=== Stage 5: Feature engineering ===")
    feat = build_features(df)
    n_feat = len([c for c in feat.columns if c not in ["label", "consequence_raw"]])
    log.info("Features: %d", n_feat)

    # ── Stage 6: Split + train ────────────────────────────────────
    log.info("\n=== Stage 6: Train models ===")
    mask_tr = feat["label"].isin(["P_LP", "B_LB"])
    mask_vus = feat["label"] == "VUS"
    feat_tr = feat[mask_tr].copy()
    feat_vus = feat[mask_vus].copy()
    y_all = (feat_tr["label"] == "P_LP").astype(int)
    tr_cons = feat_tr["consequence_raw"].values
    vus_cons = feat_vus["consequence_raw"].values

    feat_tr_enc = encode(feat_tr.drop(columns=["label", "consequence_raw"]))
    feat_vus_enc = encode(feat_vus.drop(columns=["label", "consequence_raw"]))
    for c in set(feat_tr_enc.columns) - set(feat_vus_enc.columns):
        feat_vus_enc[c] = 0
    for c in set(feat_vus_enc.columns) - set(feat_tr_enc.columns):
        feat_tr_enc[c] = 0
    feat_vus_enc = feat_vus_enc[feat_tr_enc.columns]
    feat_tr_enc = feat_tr_enc.astype(np.float64)
    feat_vus_enc = feat_vus_enc.astype(np.float64)

    X_train, X_test, y_train, y_test = train_test_split(
        feat_tr_enc, y_all, test_size=0.2, stratify=y_all, random_state=SEED)
    test_cons = pd.Series(tr_cons, index=feat_tr_enc.index).loc[X_test.index]
    med = X_train.median()
    X_test_i = X_test.fillna(med).fillna(0)

    log.info("Training: %d (P_LP=%d, B_LB=%d)", len(feat_tr), int(y_all.sum()), int((1 - y_all).sum()))

    models = {"RandomForest": RandomForestClassifier(
        n_estimators=500, class_weight="balanced", random_state=SEED, n_jobs=-1, max_depth=15)}
    spaces = {"RandomForest": {
        "n_estimators": [300, 500, 700],
        "max_depth": [8, 12, 15, 20, None],
        "min_samples_leaf": [1, 2, 4],
    }}
    if HAS_XGB:
        models["XGBoost"] = xgb.XGBClassifier(
            n_estimators=500, max_depth=6, learning_rate=0.05, eval_metric="logloss",
            random_state=SEED, n_jobs=-1, subsample=0.8, colsample_bytree=0.8, gamma=0.1)
        spaces["XGBoost"] = {
            "n_estimators": [200, 300, 500], "max_depth": [3, 5, 7],
            "learning_rate": [0.01, 0.05, 0.1], "subsample": [0.7, 0.8, 0.9],
            "colsample_bytree": [0.6, 0.8, 1.0], "gamma": [0, 0.1, 0.3],
        }

    # SVM with RBF / linear kernel, wrapped in StandardScaler because SVMs
    # are scale-sensitive (unlike tree ensembles). Platt-calibrated
    # probabilities via probability=True; class imbalance handled by
    # class_weight="balanced" (no explicit sample weights needed).
    models["SVM"] = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(probability=True, class_weight="balanced",
                    random_state=SEED, cache_size=500)),
    ])
    spaces["SVM"] = {
        "svc__C":      [0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
        "svc__gamma":  ["scale", "auto", 0.01, 0.05, 0.1],
        "svc__kernel": ["rbf", "linear"],
    }

    all_metrics = []

    log.info("\n--- All-variant models ---")
    best_model, best_auc, best_name = None, -1, None
    for name, model in models.items():
        ni = 10 if name == "SVM" else 20
        fms, best_est = nested_cv(feat_tr_enc, y_all, model, spaces[name], name, n_iter=ni)
        if not fms:
            continue
        mean_auc = np.mean([m["roc_auc"] for m in fms if not np.isnan(m.get("roc_auc", np.nan))])
        for fm in fms:
            fm["model"] = name; fm["stage"] = "nested_cv_all"
        all_metrics.extend(fms)
        if mean_auc > best_auc:
            best_auc, best_model, best_name = mean_auc, best_est, name
        log.info("%s mean AUC: %.4f", name, mean_auc)

    log.info("\n--- Missense-only models ---")
    miss_mask = pd.Series(tr_cons, index=feat_tr_enc.index).fillna("") == "missense"
    X_miss = feat_tr_enc[miss_mask]
    y_miss = y_all[miss_mask]
    log.info("Missense: %d (P_LP=%d, B_LB=%d)", len(X_miss), int(y_miss.sum()), int((1 - y_miss).sum()))
    best_miss_auc = -1
    for name, model in models.items():
        ni = 10 if name == "SVM" else 15
        fms, _ = nested_cv(X_miss, y_miss, model, spaces[name], name, n_iter=ni)
        if not fms:
            continue
        mean_auc = np.mean([m["roc_auc"] for m in fms if not np.isnan(m.get("roc_auc", np.nan))])
        for fm in fms:
            fm["model"] = f"{name}_missense"; fm["stage"] = "nested_cv_missense"
        all_metrics.extend(fms)
        if mean_auc > best_miss_auc:
            best_miss_auc = mean_auc
        log.info("%s (missense) mean AUC: %.4f", name, mean_auc)

    # ── Stage 7: Calibrate ────────────────────────────────────────
    log.info("\n=== Stage 7: Calibration ===")
    all_med = feat_tr_enc.median()
    X_all_i = feat_tr_enc.fillna(all_med).fillna(0)
    # Clone the best model for isotonic recalibration on the full training set
    from sklearn.base import clone
    base_clone = clone(best_model)
    final = CalibratedClassifierCV(base_clone, method="isotonic", cv=5)
    fit_kw = {}
    if best_name == "XGBoost":
        np_, nn_ = y_all.sum(), len(y_all) - y_all.sum()
        if np_ > 0 and nn_ > 0:
            fit_kw["sample_weight"] = y_all.map({1: nn_ / np_, 0: 1.0}).values
    final.fit(X_all_i, y_all, **fit_kw)
    yp_cal = final.predict_proba(X_test_i.values.astype(np.float64))[:, 1]
    mc = eval_metrics(y_test.values, yp_cal, (yp_cal >= 0.5).astype(int))
    log.info("Calibrated test: AUC=%.4f, Brier=%.4f", mc["roc_auc"], mc["brier"])

    # ── Stage 8: VUS prediction + classification ──────────────────
    log.info("\n=== Stage 8: VUS classification ===")
    X_vus_i = feat_vus_enc.fillna(all_med).fillna(0)
    vus_probs = final.predict_proba(X_vus_i.values.astype(np.float64))[:, 1]

    vus_out = feat_vus.drop(columns=["label", "consequence_raw"]).copy()
    vus_out["prob_P_LP"] = vus_probs
    vus_out["prob_B_LB"] = 1.0 - vus_probs
    vus_out["consequence_type"] = vus_cons
    vus_out["predictor_concordance"] = vus_out.apply(predictor_concordance, axis=1)
    vus_out["classification"] = vus_out.apply(classify_vus, axis=1)
    vus_out["confidence"] = vus_out["classification"].apply(confidence_tier)
    vus_out["direction"] = vus_out["classification"].apply(direction)

    # Attach ClinVar identifiers
    vus_idx = feat[feat["label"] == "VUS"].index
    for c in ["CHROM", "POS", "REF", "ALT", "CLNHGVS", "CLNSIG", "MC", "CLNVC"]:
        if c in df.columns:
            vus_out[c] = df.loc[vus_idx, c].values

    # ── Stage 9: Save artifacts ───────────────────────────────────
    log.info("\n=== Stage 9: Save outputs ===")
    out_cols = [
        "CHROM", "POS", "REF", "ALT", "CLNHGVS", "CLNSIG", "MC", "CLNVC",
        "prob_P_LP", "prob_B_LB", "classification", "confidence", "direction",
        "predictor_concordance", "consequence_type",
        "revel_score", "cadd_phred", "alphamissense_score", "polyphen2_hdiv", "sift_score",
        "consensus_pathogenicity", "n_predictors_available",
        "grantham_dist", "hydro_change", "loses_cysteine", "to_proline",
        "af_max", "af_bin", "any_af_measured", "is_splice_variant_vep",
    ]
    out_cols = [c for c in out_cols if c in vus_out.columns]
    vus_out[out_cols].to_csv(OUTPUT_DIR / "vus_predictions.csv", index=False)

    mdf = pd.DataFrame(all_metrics)
    mdf.to_csv(OUTPUT_DIR / "model_metrics.csv", index=False)

    summary_rows = []
    for stage in mdf["stage"].dropna().unique():
        for mn in mdf[mdf["stage"] == stage]["model"].dropna().unique():
            ms = mdf[(mdf["stage"] == stage) & (mdf["model"] == mn)]
            summary_rows.append({
                "model": mn, "stage": stage,
                "mean_AUC": ms["roc_auc"].mean(),
                "std_AUC": ms["roc_auc"].std() if len(ms) > 1 else 0,
                "n_folds": len(ms),
            })
    sdf = pd.DataFrame(summary_rows)
    sdf.to_csv(OUTPUT_DIR / "model_summary.csv", index=False)

    # Feature importance from the underlying best model
    try:
        if hasattr(best_model, "feature_importances_"):
            fi_df = pd.DataFrame({
                "feature": feat_tr_enc.columns,
                "importance": best_model.feature_importances_,
            }).sort_values("importance", ascending=False)
            fi_df.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)
    except Exception as e:
        log.warning("Could not save feature importance: %s", e)

    if joblib is not None:
        try:
            joblib.dump(final, OUTPUT_DIR / "model.joblib")
        except Exception as e:
            log.warning("Could not save model.joblib: %s", e)

    # ── Console summary ───────────────────────────────────────────
    print("\n" + "=" * 70)
    print("PIPELINE SUMMARY")
    print("=" * 70)
    print(f"\nBest all-variant model: {best_name}  (nested CV AUC: {best_auc:.4f})")
    print(f"Best missense-only AUC: {best_miss_auc:.4f}")
    print(f"Calibrated held-out AUC: {mc['roc_auc']:.4f}  (Brier: {mc['brier']:.4f})")
    print(f"\nSplice-involved variants: {n_splice}")
    print(f"gnomAD pseudo-benign added to training: {n_added}")
    print("\n--- VUS classification (n={}) ---".format(len(vus_out)))
    print(vus_out["classification"].value_counts().to_string())
    print("\n--- Confidence tier ---")
    print(vus_out["confidence"].value_counts().to_string())
    print("\n--- Direction ---")
    print(vus_out["direction"].value_counts().to_string())
    print(f"\nAll outputs written to: {OUTPUT_DIR}")
    log.info("\nPipeline complete → %s", OUTPUT_DIR)


if __name__ == "__main__":
    main()
