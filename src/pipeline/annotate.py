#!/usr/bin/env python3
"""
Fast LDLR annotation using myvariant.info POST batch API + Ensembl VEP batch.
~10 minutes total vs ~70 minutes for individual queries.
"""
import json, time, sys, logging
from pathlib import Path
import numpy as np, pandas as pd, requests

log = logging.getLogger("annotate")

BASE_DIR = Path(__file__).resolve().parent.parent.parent  # project root

FIELDS = ",".join([
    "dbnsfp.revel.score", "dbnsfp.cadd.phred",
    "dbnsfp.polyphen2.hdiv.score", "dbnsfp.polyphen2.hvar.score",
    "dbnsfp.sift.score", "dbnsfp.sift.converted_rankscore",
    "dbnsfp.mutationtaster.converted_rankscore",
    "dbnsfp.alphamissense.score", "dbnsfp.alphamissense.pred",
    "dbnsfp.gerp++.rs", "cadd.phred",
])

def safe_first(v):
    if isinstance(v, list):
        for x in v:
            if x is not None and not (isinstance(x, float) and np.isnan(x)):
                return x
        return v[0] if v else np.nan
    return v

def extract_scores(hit):
    """Extract score dict from a myvariant.info hit."""
    dbn = hit.get("dbnsfp", {})
    cadd = hit.get("cadd", {})
    rec = {}
    # REVEL
    r = dbn.get("revel", {})
    if isinstance(r, dict): rec["revel_score"] = safe_first(r.get("score"))
    # CADD
    c = dbn.get("cadd", {})
    if isinstance(c, dict): rec["cadd_phred"] = safe_first(c.get("phred"))
    if not rec.get("cadd_phred") and isinstance(cadd, dict):
        rec["cadd_phred"] = cadd.get("phred")
    # PolyPhen2
    p = dbn.get("polyphen2", {})
    if isinstance(p, dict):
        h = p.get("hdiv", {})
        if isinstance(h, dict): rec["polyphen2_hdiv"] = safe_first(h.get("score"))
        h2 = p.get("hvar", {})
        if isinstance(h2, dict): rec["polyphen2_hvar"] = safe_first(h2.get("score"))
    # SIFT
    s = dbn.get("sift", {})
    if isinstance(s, dict):
        rec["sift_score"] = safe_first(s.get("score"))
        rec["sift_rankscore"] = safe_first(s.get("converted_rankscore"))
    # MutationTaster
    m = dbn.get("mutationtaster", {})
    if isinstance(m, dict):
        rec["mutationtaster_rankscore"] = safe_first(m.get("converted_rankscore"))
    # AlphaMissense
    a = dbn.get("alphamissense", {})
    if isinstance(a, dict):
        rec["alphamissense_score"] = safe_first(a.get("score"))
        rec["alphamissense_pred"] = safe_first(a.get("pred"))
    # GERP
    g = dbn.get("gerp++", {})
    if isinstance(g, dict): rec["gerp_rs"] = safe_first(g.get("rs"))
    return rec


def batch_myvariant(rs_ids, batch_size=200):
    """POST batch query to myvariant.info — much faster than individual GETs."""
    url = "https://myvariant.info/v1/query"
    results = {}
    batches = [rs_ids[i:i+batch_size] for i in range(0, len(rs_ids), batch_size)]

    for bi, batch in enumerate(batches):
        ids_str = ",".join([f"rs{int(r)}" for r in batch if not pd.isna(r)])
        if not ids_str:
            continue
        if bi % 5 == 0:
            log.info("  myvariant batch %d/%d (%d ids)...", bi+1, len(batches), len(batch))

        for attempt in range(3):
            try:
                r = requests.post(url, data={
                    "q": ids_str,
                    "scopes": "dbsnp.rsid",
                    "fields": FIELDS,
                    "size": batch_size,
                }, timeout=60)

                if r.status_code == 200:
                    for hit in r.json():
                        if hit.get("notfound"):
                            continue
                        query_id = hit.get("query", "")
                        scores = extract_scores(hit)
                        if scores:
                            results[query_id] = scores
                    break
                else:
                    log.warning("  batch %d: HTTP %d, retry %d", bi, r.status_code, attempt)
                    time.sleep(2)
            except Exception as e:
                log.warning("  batch %d error: %s, retry %d", bi, e, attempt)
                time.sleep(2)

        time.sleep(0.3)

    return results


def batch_vep(variants, batch_size=150):
    """Ensembl VEP POST for protein-level annotation."""
    url = "https://rest.ensembl.org/vep/human/region"
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    results = {}
    batches = [variants[i:i+batch_size] for i in range(0, len(variants), batch_size)]

    for bi, batch in enumerate(batches):
        if bi % 3 == 0:
            log.info("  VEP batch %d/%d (%d variants)...", bi+1, len(batches), len(batch))

        vcf_lines = [f"{v[0]} {v[1]} . {v[2]} {v[3]} . . ." for v in batch]
        data = json.dumps({"variants": vcf_lines})

        for attempt in range(3):
            try:
                r = requests.post(url, headers=headers, data=data, timeout=120)
                if r.status_code == 200:
                    for entry in r.json():
                        inp = entry.get("input", "").split()
                        if len(inp) >= 5:
                            key = f"{inp[0]}:{inp[1]}:{inp[3]}:{inp[4]}"
                        else:
                            continue
                        # Find LDLR canonical transcript
                        best = None
                        for tc in entry.get("transcript_consequences", []):
                            if tc.get("gene_symbol") == "LDLR":
                                if tc.get("canonical"):
                                    best = tc; break
                                if not best: best = tc
                        if best:
                            results[key] = {
                                "protein_position": best.get("protein_start"),
                                "amino_acids": best.get("amino_acids", ""),
                                "codons": best.get("codons", ""),
                                "vep_consequence": ",".join(best.get("consequence_terms", [])),
                                "vep_impact": best.get("impact", ""),
                                "vep_sift_score": best.get("sift_score"),
                                "vep_polyphen_score": best.get("polyphen_score"),
                                "exon": best.get("exon", ""),
                            }
                    break
                elif r.status_code == 429:
                    time.sleep(5)
                else:
                    log.warning("  VEP batch %d: HTTP %d", bi, r.status_code)
                    time.sleep(2)
                    break
            except Exception as e:
                log.warning("  VEP error: %s", e)
                time.sleep(3)

        time.sleep(0.4)

    return results


def annotate(df, output_dir):
    """Fetch in silico predictor scores for all variants in df.

    Returns a DataFrame indexed identically to df with annotation columns
    (revel_score, cadd_phred, polyphen2_hdiv, sift_score, alphamissense_score,
    mutationtaster_rankscore, gerp_rs, protein_position, ref_aa, alt_aa, ...).

    Caches API responses to <output_dir>/annotation_cache.json so reruns
    are fast.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    cache_file = output_dir / "annotation_cache.json"

    log.info("=" * 60)
    log.info("LDLR ANNOTATION (myvariant.info + Ensembl VEP)")
    log.info("=" * 60)
    log.info("Variants to annotate: %d", len(df))

    cache = {}
    if cache_file.exists():
        with open(cache_file) as f:
            cache = json.load(f)
        log.info("Loaded cache: %d entries", len(cache))

    # ── STEP 1: myvariant.info batch ──
    log.info("\nSTEP 1: myvariant.info batch annotation")
    rs_available = df["RS"].dropna().unique()
    uncached = [r for r in rs_available if f"rs{int(r)}" not in cache]
    log.info("RS IDs: %d total, %d uncached", len(rs_available), len(uncached))

    if uncached:
        mv = batch_myvariant(uncached, batch_size=200)
        for k, v in mv.items():
            cache[k] = v
        with open(cache_file, "w") as f:
            json.dump(cache, f)
        log.info("Fetched %d from myvariant, cache now %d", len(mv), len(cache))

    # ── STEP 2: Ensembl VEP for protein info ──
    log.info("\nSTEP 2: Ensembl VEP (protein position + amino acids)")
    snv = df[(df["REF"].str.len() == 1) & (df["ALT"].str.len() == 1)]
    vep_input = []
    for _, row in snv.iterrows():
        key = f"{row['CHROM']}:{row['POS']}:{row['REF']}:{row['ALT']}"
        if key not in cache:
            vep_input.append((str(row["CHROM"]), str(row["POS"]), row["REF"], row["ALT"]))
    log.info("SNVs for VEP: %d uncached", len(vep_input))

    if vep_input:
        vep = batch_vep(vep_input, batch_size=150)
        for k, v in vep.items():
            if k in cache:
                cache[k].update(v)
            else:
                cache[k] = v
        with open(cache_file, "w") as f:
            json.dump(cache, f)
        log.info("Fetched %d from VEP, cache now %d", len(vep), len(cache))

    # ── STEP 3: Build annotation table ──
    log.info("\nSTEP 3: Building annotation table")
    rows = []
    for idx, row in df.iterrows():
        rec = {"idx": idx}
        # RS lookup
        if not pd.isna(row.get("RS")):
            rs_key = f"rs{int(row['RS'])}"
            if rs_key in cache and isinstance(cache[rs_key], dict):
                rec.update(cache[rs_key])
        # VEP lookup
        vep_key = f"{row['CHROM']}:{row['POS']}:{row['REF']}:{row['ALT']}"
        if vep_key in cache and isinstance(cache[vep_key], dict):
            for k, v in cache[vep_key].items():
                if k not in rec or rec.get(k) is None:
                    rec[k] = v
        rows.append(rec)

    ann = pd.DataFrame(rows).set_index("idx")

    # Numeric conversion
    for col in ["revel_score", "cadd_phred", "polyphen2_hdiv", "polyphen2_hvar",
                "sift_score", "sift_rankscore", "mutationtaster_rankscore",
                "alphamissense_score", "gerp_rs", "vep_sift_score", "vep_polyphen_score",
                "protein_position"]:
        if col in ann.columns:
            ann[col] = pd.to_numeric(ann[col], errors="coerce")

    # Merge SIFT/PolyPhen sources
    if "vep_sift_score" in ann.columns:
        if "sift_score" not in ann.columns:
            ann["sift_score"] = np.nan
        ann["sift_score"] = ann["sift_score"].fillna(ann["vep_sift_score"])
    if "vep_polyphen_score" in ann.columns:
        if "polyphen2_hdiv" not in ann.columns:
            ann["polyphen2_hdiv"] = np.nan
        ann["polyphen2_hdiv"] = ann["polyphen2_hdiv"].fillna(ann["vep_polyphen_score"])

    # Parse amino acids from VEP
    if "amino_acids" in ann.columns:
        def parse_aa(s):
            if pd.isna(s) or not isinstance(s, str) or "/" not in s:
                return None, None
            parts = s.split("/")
            return (parts[0], parts[1]) if len(parts) == 2 else (None, None)
        aa = ann["amino_acids"].apply(parse_aa)
        ann["ref_aa"] = aa.apply(lambda x: x[0])
        ann["alt_aa"] = aa.apply(lambda x: x[1])

    # Save
    ann.to_csv(output_dir / "ldlr_annotations.csv")
    merged = pd.concat([df, ann], axis=1)
    merged.to_csv(output_dir / "ldlr_variants_annotated.csv", index=False)

    # Summary
    log.info("\n=== ANNOTATION COVERAGE ===")
    for col in ["revel_score", "cadd_phred", "polyphen2_hdiv", "sift_score",
                "alphamissense_score", "mutationtaster_rankscore", "gerp_rs",
                "protein_position", "amino_acids", "ref_aa", "alt_aa"]:
        if col in ann.columns:
            n = ann[col].notna().sum()
            log.info("  %-25s %4d / %4d  (%.1f%%)", col, n, len(ann), n/len(ann)*100)

    log.info("Saved: ldlr_annotations.csv, ldlr_variants_annotated.csv")
    return ann


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    df = pd.read_excel(BASE_DIR / "data" / "input" / "clinvar_all_classes_genes_cmg.xlsx", sheet_name="LDLR_3962")
    annotate(df, BASE_DIR / "output")
