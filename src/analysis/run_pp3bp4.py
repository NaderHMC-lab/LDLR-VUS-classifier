#!/usr/bin/env python3
"""
ACMG/AMP PP3/BP4 evidence-code mapping for each VUS, following the
ClinGen SVI calibrated thresholds of Pejaver et al. 2022 for REVEL and
the Cheng et al. 2023 AlphaMissense default boundaries.

Pejaver 2022 calibrated REVEL thresholds:
  PP3_Very_Strong   not applied for REVEL (not supported in paper)
  PP3_Strong        REVEL ≥ 0.932
  PP3_Moderate      REVEL ≥ 0.773
  PP3_Supporting    REVEL ≥ 0.644
  BP4_Strong        REVEL ≤ 0.016
  BP4_Moderate      REVEL ≤ 0.183
  BP4_Supporting    REVEL ≤ 0.290
  Indeterminate     0.290 < REVEL < 0.644

AlphaMissense (Cheng 2023) default boundaries (supporting only):
  PP3_Supporting    AM ≥ 0.564
  BP4_Supporting    AM < 0.340
  Indeterminate     0.340 ≤ AM < 0.564

Combined rule:
  Take the stronger of the two codes when they agree in direction.
  When they disagree (e.g. REVEL → PP3, AM → BP4), output "Conflicting"
  regardless of strength — this is equivalent to the
  Predictor_Discordant_VUS tier from the main pipeline.

Run:
  python3 run_pp3bp4.py

Outputs:
  output/vus_predictions_with_acmg.csv   — VUS predictions plus ACMG columns
  output/acmg_summary.csv                — aggregate counts per code / strength
"""
from pathlib import Path
import pandas as pd
import numpy as np

BASE = Path(__file__).resolve().parent.parent.parent  # project root
OUTPUT = BASE / "output"


def _load_vus():
    primary = OUTPUT / "vus_predictions.csv"
    fallback = BASE / "archive" / "output_v5" / "v5_vus_predictions.csv"
    return pd.read_csv(primary if primary.exists() else fallback)


def revel_pp3bp4(revel):
    if pd.isna(revel):
        return "NA"
    if revel >= 0.932: return "PP3_Strong"
    if revel >= 0.773: return "PP3_Moderate"
    if revel >= 0.644: return "PP3_Supporting"
    if revel <= 0.016: return "BP4_Strong"
    if revel <= 0.183: return "BP4_Moderate"
    if revel <= 0.290: return "BP4_Supporting"
    return "Indeterminate"


def am_pp3bp4(am):
    if pd.isna(am):
        return "NA"
    if am >= 0.564: return "PP3_Supporting"
    if am < 0.340:  return "BP4_Supporting"
    return "Indeterminate"


_STRENGTH = {
    "PP3_Strong": 3, "PP3_Moderate": 2, "PP3_Supporting": 1,
    "BP4_Strong": -3, "BP4_Moderate": -2, "BP4_Supporting": -1,
    "Indeterminate": 0, "NA": None,
}
_FROM_STRENGTH = {v: k for k, v in _STRENGTH.items() if v is not None}


def combine_codes(revel_code, am_code):
    r = _STRENGTH.get(revel_code)
    a = _STRENGTH.get(am_code)
    if r is None and a is None: return "NA"
    if r is None: return am_code
    if a is None: return revel_code
    # If both are indeterminate
    if r == 0 and a == 0: return "Indeterminate"
    # Direction disagreement = conflicting
    if r > 0 and a < 0: return "Conflicting"
    if r < 0 and a > 0: return "Conflicting"
    # Concordant (or one is indeterminate): take the stronger absolute value
    if abs(r) >= abs(a):
        return revel_code
    return am_code


def main():
    vus = _load_vus()
    print(f"Loaded {len(vus)} VUS records")

    vus["pp3_bp4_revel"] = vus["revel_score"].apply(revel_pp3bp4)
    vus["pp3_bp4_am"] = vus["alphamissense_score"].apply(am_pp3bp4)
    vus["pp3_bp4_combined"] = [
        combine_codes(r, a) for r, a in zip(vus["pp3_bp4_revel"], vus["pp3_bp4_am"])
    ]

    out_path = OUTPUT / "vus_predictions_with_acmg.csv"
    vus.to_csv(out_path, index=False)
    print(f"Wrote {out_path}")

    # ── Summary table ─────────────────────────────────────────────
    print("\n=== REVEL PP3/BP4 distribution ===")
    print(vus["pp3_bp4_revel"].value_counts().to_string())

    print("\n=== AlphaMissense PP3/BP4 distribution ===")
    print(vus["pp3_bp4_am"].value_counts().to_string())

    print("\n=== Combined PP3/BP4 (stronger of concordant codes) ===")
    print(vus["pp3_bp4_combined"].value_counts().to_string())

    # Save summary CSV
    rows = []
    for col in ["pp3_bp4_revel", "pp3_bp4_am", "pp3_bp4_combined"]:
        vc = vus[col].value_counts()
        for code, n in vc.items():
            rows.append({"source": col, "code": code, "n": int(n),
                         "pct": round(n / len(vus) * 100, 2)})
    pd.DataFrame(rows).to_csv(OUTPUT / "acmg_summary.csv", index=False)
    print(f"\nWrote {OUTPUT / 'acmg_summary.csv'}")

    # ── Cross-tab: tier vs combined code ──────────────────────────
    print("\n=== Tier × combined PP3/BP4 ===")
    ct = pd.crosstab(vus["classification"], vus["pp3_bp4_combined"])
    # Order columns by strength
    code_order = ["PP3_Strong", "PP3_Moderate", "PP3_Supporting",
                  "Indeterminate", "Conflicting",
                  "BP4_Supporting", "BP4_Moderate", "BP4_Strong", "NA"]
    existing = [c for c in code_order if c in ct.columns]
    ct = ct[existing]
    ct.to_csv(OUTPUT / "acmg_tier_crosstab.csv")
    print(ct.to_string())
    print(f"\nWrote {OUTPUT / 'acmg_tier_crosstab.csv'}")


if __name__ == "__main__":
    main()
