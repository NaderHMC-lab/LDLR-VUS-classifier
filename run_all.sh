#!/bin/bash
# ──────────────────────────────────────────────────────────────
# LDLR VUS Classification Pipeline — run all 7 steps
# ──────────────────────────────────────────────────────────────
# Usage:  bash run_all.sh
#         bash run_all.sh --skip-pipeline   (skip step 1, reuse existing output/)
# ──────────────────────────────────────────────────────────────
set -e
cd "$(dirname "$0")"

echo "================================================================"
echo "  LDLR VUS Classification Pipeline"
echo "  Project root: $(pwd)"
echo "================================================================"

if [ "$1" != "--skip-pipeline" ]; then
    echo ""
    echo "[Step 1/7] Main pipeline (ldlr_pipeline.py)..."
    python3 src/pipeline/ldlr_pipeline.py
fi

echo ""
echo "[Step 2/7] Feature-group ablation..."
python3 src/analysis/run_ablation.py

echo ""
echo "[Step 3/7] SHAP feature importance..."
python3 src/analysis/run_shap.py

echo ""
echo "[Step 4/7] PP3/BP4 ACMG mapping..."
python3 src/analysis/run_pp3bp4.py

echo ""
echo "[Step 5/7] External validation (FH-VCEP)..."
python3 src/analysis/run_external_validation.py

echo ""
echo "[Step 6/7] Generate figures..."
python3 src/reporting/make_figures.py

echo ""
echo "[Step 7/7] Build manuscript..."
python3 src/reporting/build_manuscript.py

echo ""
echo "================================================================"
echo "  All steps complete."
echo "  Final manuscript: output/manuscript.docx"
echo "  All outputs:      output/"
echo "================================================================"
