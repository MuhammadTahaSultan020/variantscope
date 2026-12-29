"""Block B2 prep: ProteinGym v1.3 human DMS single substitutions.

- Human assays only (taxon == Human in reference file), single mutants,
  standard amino acids, wt != mut, WT residue validated vs target_seq.
- target_seq mapped to canonical UniProt (repo reviewed-human TSV, entry
  name match): exact / substring offset / other. Canonical position =
  offset + assay position when substring/exact; else unknown.
- ClinVar training overlap flagged by (gene, canonical position, mut_aa)
  against the 66,133 mapped variants; also (uniprot accession base,
  position, mut) as a secondary flag.
ProteinGym DMS_score: higher = higher fitness (README), harmonised across
assays (raw_DMS_directionality records the original orientation).
"""
from __future__ import annotations
import hashlib, json, re
import numpy as np
import pandas as pd
from b_common import PAPER, REPO, RESULTS, DATA, load_clinvar

PG = DATA / "proteingym"
AA = set("ARNDCQEGHILKMFPSTWYV")
MUT = re.compile(r"^([A-Z])(\d+)([A-Z])$")


def main():
    ref = pd.read_csv(PG / "DMS_substitutions_reference.csv")
    human = ref[ref["taxon"] == "Human"].copy()
    print(f"{len(ref)} assays total, {len(human)} human")

    uni = pd.read_csv(REPO / "data/external/uniprot_human_reviewed.tsv", sep="\t")
    by_entry = {r["Entry Name"]: r for _, r in uni.iterrows()}
    by_acc = {r["Entry"]: r for _, r in uni.iterrows()}

    def infer_offset(seq, canon):
        """Best ungapped offset of seq in canon by 12-mer voting + identity."""
        from collections import Counter
        votes = Counter()
        k = 12
        for i in range(0, max(1, len(seq) - k + 1), 5):
            j = canon.find(seq[i:i + k])
            while j != -1:
                votes[j - i] += 1
                j = canon.find(seq[i:i + k], j + 1)
        best = None
        for off, _ in votes.most_common(5):
            lo, hi = max(0, -off), min(len(seq), len(canon) - off)
            if hi - lo < 0.8 * len(seq):
                continue
            ident = np.mean([seq[i] == canon[i + off] for i in range(lo, hi)])
            if best is None or ident > best[1]:
                best = (off, float(ident), hi - lo)
        return best

    clin, _ = load_clinvar()
    clin_gene_key = set(zip(clin["gene"].astype(str), clin["position"].astype(int),
                            clin["mut_aa"].astype(str)))
    clin_acc_key = set(zip(clin["uniprot"].astype(str).str.split("-").str[0],
                           clin["position"].astype(int), clin["mut_aa"].astype(str)))

    frames, assay_rows = [], []
    for _, a in human.iterrows():
        seq = str(a["target_seq"])
        entry = by_entry.get(a["UniProt_ID"], by_acc.get(a["UniProt_ID"]))
        gene = accession = None; offset = None; map_type = "no_uniprot_entry"
        identity = None
        if entry is not None:
            gene = entry["Gene Names (primary)"]
            accession = entry["Entry"]
            canon = str(entry["Sequence"])
            if seq == canon:
                offset, map_type, identity = 0, "exact_canonical", 1.0
            elif seq in canon:
                offset, map_type, identity = canon.index(seq), "substring_of_canonical", 1.0
            else:
                best = infer_offset(seq, canon)
                if best is not None and best[1] >= 0.85:
                    offset, identity = best[0], best[1]
                    map_type = "inferred_offset_high_identity"
                else:
                    map_type = "differs_from_canonical"
                    identity = best[1] if best else None
        path = PG / "DMS_ProteinGym_substitutions" / a["DMS_filename"]
        d = pd.read_csv(path, usecols=["mutant", "DMS_score", "DMS_score_bin"])
        n_raw = len(d)
        parsed = d["mutant"].astype(str).str.extract(r"^([A-Z])(\d+)([A-Z])$")
        d["wt_aa"], d["position"], d["mut_aa"] = parsed[0], parsed[1], parsed[2]
        d = d.dropna(subset=["wt_aa", "mut_aa"]).copy()
        d["position"] = d["position"].astype(int)
        d = d[d["wt_aa"].isin(AA) & d["mut_aa"].isin(AA) & (d["wt_aa"] != d["mut_aa"])]
        d = d[(d["position"] >= 1) & (d["position"] <= len(seq))]
        wt_ok = np.array([seq[p - 1] == w for p, w in zip(d["position"], d["wt_aa"])])
        n_wt_bad = int((~wt_ok).sum())
        d = d[wt_ok].copy()
        d["assay_id"] = a["DMS_id"]
        d["uniprot_entry"] = a["UniProt_ID"]
        d["accession"] = accession
        d["gene"] = gene
        d["seq_len"] = len(seq)
        d["seq_sha1"] = hashlib.sha1(seq.encode()).hexdigest()[:12]
        d["canonical_position"] = (d["position"] + offset) if offset is not None else np.nan
        d["map_type"] = map_type
        if offset is not None and isinstance(gene, str):
            d["clinvar_overlap_gene"] = [
                (gene, int(p), m) in clin_gene_key
                for p, m in zip(d["canonical_position"], d["mut_aa"])]
            d["clinvar_overlap_accession"] = [
                (accession, int(p), m) in clin_acc_key
                for p, m in zip(d["canonical_position"], d["mut_aa"])]
        else:
            d["clinvar_overlap_gene"] = False
            d["clinvar_overlap_accession"] = False
        frames.append(d)
        assay_rows.append({
            "assay_id": a["DMS_id"], "uniprot_entry": a["UniProt_ID"],
            "accession": accession, "gene": gene, "seq_len": len(seq),
            "map_type": map_type, "offset": offset, "identity_at_offset": identity,
            "selection_type": a["selection_type"],
            "coarse_selection_type": a["coarse_selection_type"],
            "raw_dms_directionality": a["raw_DMS_directionality"],
            "n_raw_rows": n_raw, "n_single_valid": len(d),
            "n_wt_mismatch_dropped": n_wt_bad,
            "n_clinvar_overlap_gene": int(d["clinvar_overlap_gene"].sum()),
            "n_unique_positions": int(d["position"].nunique())})
        print(a["DMS_id"], gene, map_type, offset, len(d),
              "overlap", int(d["clinvar_overlap_gene"].sum()))

    allv = pd.concat(frames, ignore_index=True)
    assays = pd.DataFrame(assay_rows)
    allv.to_csv(RESULTS / "b_dms_human_variants.csv.gz", index=False)
    assays.to_csv(RESULTS / "b_dms_assays.csv", index=False)
    # dedupe keys for embedding
    wt_keys = allv.drop_duplicates(["seq_sha1", "position"])
    mut_keys = allv.drop_duplicates(["seq_sha1", "position", "mut_aa"])
    summary = {
        "source": "ProteinGym v1.3 DMS_ProteinGym_substitutions.zip",
        "url": "https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/DMS_ProteinGym_substitutions.zip",
        "zip_sha256": "3a83766254ac9ac9984ec25cb73c6e010ea4418f5e35f143933e6b6e6473b921",
        "zip_size_bytes": 43021128,
        "licence": "MIT (repo LICENSE); individual assays cite original papers (assays.bib)",
        "downloaded": "2026-12-27",
        "n_assays_total": int(len(ref)), "n_human_assays": int(len(human)),
        "n_human_single_valid_variants": int(len(allv)),
        "n_unique_wt_positions_by_seq": int(len(wt_keys)),
        "n_unique_mutant_tasks_by_seq": int(len(mut_keys)),
        "n_clinvar_overlap_gene": int(allv["clinvar_overlap_gene"].sum()),
        "n_clinvar_overlap_accession": int(allv["clinvar_overlap_accession"].sum()),
        "map_type_counts_assays": assays["map_type"].value_counts().to_dict(),
        "map_type_counts_variants": allv["map_type"].value_counts().to_dict(),
        "dms_score_direction": "higher DMS_score = higher fitness (harmonised)",
    }
    with open(RESULTS / "b_dms_prep_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
