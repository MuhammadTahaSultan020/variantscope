"""Phase 2: UniProt sequence mapping + ESM2-8M embedding features.

Maps each ClinVar variant to a UniProt (reviewed, human) canonical or
isoform sequence and validates that the wild-type residue at the stated
position matches. Variants that cannot be validated are reported and
excluded from phase-2 modelling (never silently forced).

Embeddings come from ESM2-8M (esm2_t6_8M_UR50D, Lin et al., Science 2023)
run through ONNX Runtime using the int8-quantized ONNX export. Quantized
vs FP32 on this machine: 34 vs 17 sequences/s (batch 64, length 203) and
hidden-state correlation 0.997, so the quantized model is used; it is also
the same form factor planned for the browser demo, keeping train/serve
consistent. The ONNX graph is modified at load time to also expose the
final encoder hidden states (320-d) alongside the masked-LM logits.

Per variant, from a +/-100 aa window around the substitution:
  - wt_hidden      ESM hidden state at the mutated position (wild type)
  - delta_hidden   mutant minus wild-type hidden state at that position
  - mean_hidden    mean wild-type hidden state over the window
  - wt_log_odds    log P(mutant) - log P(wild type) at the position from
                   the wild-type forward pass (WT-marginal zero-shot score;
                   Meier et al. 2021). More negative = mutant less
                   compatible with evolutionary context.

Usage:
    python src/esm_features.py            # map + embed (checkpointed)
Outputs:
    data/processed/variants_mapped.csv.gz
    data/processed/esm_embeddings.npz     (large; not tracked in git)
    data/processed/esm_mapping_report.json
"""
from __future__ import annotations

import collections
import json
import re
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
EXTERNAL = ROOT / "data" / "external"
MODELS = ROOT / "models" / "esm2_8m_onnx"
WINDOW = 100
BATCH = 64
CHUNK = 4096  # tasks per checkpoint file

UNIPROT_TSV = (
    "https://rest.uniprot.org/uniprotkb/stream?query="
    "%28reviewed%3Atrue%29%20AND%20%28organism_id%3A9606%29"
    "&format=tsv&fields=accession,id,gene_primary,gene_names,sequence,length"
)
UNIPROT_FASTA = (
    "https://rest.uniprot.org/uniprotkb/stream?query="
    "%28reviewed%3Atrue%29%20AND%20%28organism_id%3A9606%29"
    "&format=fasta&includeIsoform=true"
)
HF_BASE = "https://huggingface.co/Xenova/esm2_t6_8M_UR50D/resolve/main"


def download(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url} -> {dest}")
    urllib.request.urlretrieve(url, dest)
    return dest


def load_sequences() -> tuple[dict[str, str], dict[str, list[str]], dict]:
    """Return (accession -> sequence, gene -> accessions, provenance)."""
    tsv = download(UNIPROT_TSV, EXTERNAL / "uniprot_human_reviewed.tsv")
    fasta = download(UNIPROT_FASTA, EXTERNAL / "uniprot_human_isoforms.fasta")

    uni = pd.read_csv(tsv, sep="\t")
    sequences: dict[str, str] = dict(zip(uni["Entry"], uni["Sequence"]))
    gene_to_acc: dict[str, list[str]] = collections.defaultdict(list)
    primary: dict[str, str] = {}
    for _, r in uni.iterrows():
        if isinstance(r["Gene Names (primary)"], str):
            primary.setdefault(r["Gene Names (primary)"], r["Entry"])
        if isinstance(r["Gene Names"], str):
            for g in set(r["Gene Names"].split()):
                gene_to_acc[g].append(r["Entry"])

    # Isoform sequences (accessions like P04637-2), keyed by GN= gene.
    acc, buf = None, []

    def flush():
        if acc:
            sequences.setdefault(acc, "".join(buf))

    for line in open(fasta):
        line = line.strip()
        if line.startswith(">"):
            flush()
            buf = []
            m = re.match(r">\w+\|([^|]+)\|", line)
            acc = m.group(1) if m else line[1:].split()[0]
            gn = re.search(r"GN=(\S+)", line)
            if gn and acc not in gene_to_acc[gn.group(1)]:
                gene_to_acc[gn.group(1)].append(acc)
        else:
            buf.append(line)
    flush()

    provenance = {
        "source": "UniProt reviewed human proteome (canonical + isoforms)",
        "downloaded": time.strftime("%Y-%m-%d"),
        "canonical_entries": int(len(uni)),
        "total_sequences": len(sequences),
    }
    return sequences, gene_to_acc, primary, provenance


def map_variants(df: pd.DataFrame, sequences, gene_to_acc, primary):
    """Validate WT residue against candidate sequences for the gene.

    Preference order: canonical primary-gene entry, other canonical/alias
    entries, then isoforms. Multi-gene ClinVar symbols (``A;B``) are split.
    """
    uniprot, prot_len, match_type = [], [], []
    for row in df.itertuples():
        found = None
        for gene in str(row.gene).split(";"):
            candidates = list(gene_to_acc.get(gene, []))
            candidates.sort(key=lambda a: (
                0 if primary.get(gene) == a else 1 if "-" not in a else 2))
            for acc in candidates:
                seq = sequences.get(acc, "")
                if row.position <= len(seq) and seq[row.position - 1] == row.wt_aa:
                    kind = ("primary" if primary.get(gene) == acc
                            else "isoform" if "-" in acc else "alias")
                    found = (acc, len(seq), kind)
                    break
            if found:
                break
        if found:
            uniprot.append(found[0]); prot_len.append(found[1])
            match_type.append(found[2])
        else:
            uniprot.append(None); prot_len.append(0)
            match_type.append("unmatched")
    df = df.copy()
    df["uniprot"] = uniprot
    df["prot_len"] = prot_len
    df["match_type"] = match_type
    return df


def ensure_model() -> Path:
    """Download quantized ONNX + vocab; expose hidden states as an output."""
    download(f"{HF_BASE}/onnx/model_quantized.onnx",
             MODELS / "model_quantized.onnx")
    download(f"{HF_BASE}/vocab.txt", MODELS / "vocab.txt")
    hidden = MODELS / "model_quantized_hidden.onnx"
    if not hidden.exists():
        import onnx
        from onnx import TensorProto, helper
        model = onnx.load(str(MODELS / "model_quantized.onnx"))
        model.graph.output.append(helper.make_tensor_value_info(
            "/esm/encoder/emb_layer_norm_after/Add_1_output_0",
            TensorProto.FLOAT, ["batch_size", "sequence_length", 320]))
        onnx.save(model, str(hidden))
    return hidden


def window(seq: str, position: int) -> tuple[str, int]:
    """+/-WINDOW aa around 1-based position; returns (window, index in it)."""
    start = max(0, position - 1 - WINDOW)
    end = min(len(seq), position + WINDOW)
    return seq[start:end], position - 1 - start


def embed_tasks(tasks: list[tuple[str, int]], sequences, session, tok):
    """Run ESM on (accession, position) WT windows and mutant windows.

    tasks entries are dicts with accession/position/mut_aa (mut_aa None for
    the wild-type pass). Returns hidden-at-position, mean hidden, logits
    at position for each task, in order. Sorted by window length for
    efficient padding, then unsorted.
    """
    prepared = []
    for t in tasks:
        seq = sequences[t["accession"]]
        win, idx = window(seq, t["position"])
        if t["mut_aa"]:
            win = win[:idx] + t["mut_aa"] + win[idx + 1:]
        prepared.append((win, idx))
    order = np.argsort([len(w) for w, _ in prepared])
    hidden_pos = np.zeros((len(tasks), 320), dtype=np.float16)
    mean_hidden = np.zeros((len(tasks), 320), dtype=np.float16)
    logits_pos = np.zeros((len(tasks), 33), dtype=np.float32)
    for start in range(0, len(order), BATCH):
        batch_idx = order[start:start + BATCH]
        batch = [prepared[i] for i in batch_idx]
        maxlen = max(len(w) for w, _ in batch) + 2
        ids = np.full((len(batch), maxlen), tok["<pad>"], dtype=np.int64)
        att = np.zeros((len(batch), maxlen), dtype=np.int64)
        for j, (win, _) in enumerate(batch):
            encoded = [tok["<cls>"]] + [tok.get(c, tok["<unk>"]) for c in win] \
                + [tok["<eos>"]]
            ids[j, :len(encoded)] = encoded
            att[j, :len(encoded)] = 1
        logits, hidden = session.run(
            None, {"input_ids": ids, "attention_mask": att})
        for j, (_, idx) in enumerate(batch):
            i = batch_idx[j]
            hidden_pos[i] = hidden[j, idx + 1]
            mean_hidden[i] = hidden[j, 1:len(batch[j][0]) + 1].mean(axis=0)
            logits_pos[i] = logits[j, idx + 1]
    return hidden_pos, mean_hidden, logits_pos


def run_chunked(tasks, sequences, session, tok, cache_dir: Path, tag: str):
    cache_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    for start in range(0, len(tasks), CHUNK):
        cache = cache_dir / f"{tag}_{start:06d}.npz"
        if cache.exists():
            parts.append(np.load(cache))
            continue
        t0 = time.time()
        hp, mh, lp = embed_tasks(tasks[start:start + CHUNK],
                                 sequences, session, tok)
        np.savez_compressed(cache, hidden_pos=hp, mean_hidden=mh, logits=lp)
        parts.append(np.load(cache))
        print(f"{tag} {start + len(tasks[start:start + CHUNK])}/{len(tasks)}"
              f"  ({time.time() - t0:.0f}s)", flush=True)
    return (np.concatenate([p["hidden_pos"] for p in parts]),
            np.concatenate([p["mean_hidden"] for p in parts]),
            np.concatenate([p["logits"] for p in parts]))


def main() -> None:
    import onnxruntime as ort

    df = pd.read_csv(DATA / "clinvar_missense_labeled.csv.gz")
    sequences, gene_to_acc, primary, provenance = load_sequences()
    df = map_variants(df, sequences, gene_to_acc, primary)
    matched = df[df["uniprot"].notna()].reset_index(drop=True)
    report = {
        **provenance,
        "variants_total": int(len(df)),
        "variants_matched": int(len(matched)),
        "match_rate": round(float(len(matched) / len(df)), 4),
        "match_types": df["match_type"].value_counts().to_dict(),
        "genes_matched": int(matched["gene"].nunique()),
        "unique_accessions": int(matched["uniprot"].nunique()),
        "label_balance_matched": round(float(matched["label"].mean()), 4),
        "label_balance_unmatched": round(
            float(df[df["uniprot"].isna()]["label"].mean()), 4),
    }
    print(json.dumps(report, indent=2))
    matched.to_csv(DATA / "variants_mapped.csv.gz", index=False)
    with open(DATA / "esm_mapping_report.json", "w") as fh:
        json.dump(report, fh, indent=2)

    model_path = ensure_model()
    vocab = (MODELS / "vocab.txt").read_text().splitlines()
    tok = {t: i for i, t in enumerate(vocab)}
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    session = ort.InferenceSession(
        str(model_path), opts, providers=["CPUExecutionProvider"])

    cache = DATA / "esm_cache"
    # Wild-type pass once per unique (accession, position).
    wt_keys = matched.drop_duplicates(["uniprot", "position"])[
        ["uniprot", "position"]].reset_index(drop=True)
    wt_tasks = [{"accession": r.uniprot, "position": int(r.position),
                 "mut_aa": None} for r in wt_keys.itertuples()]
    print(f"WT tasks: {len(wt_tasks)}")
    wt_hidden, wt_mean, wt_logits = run_chunked(
        wt_tasks, sequences, session, tok, cache, "wt")
    key_to_i = {(r.uniprot, int(r.position)): i
                for i, r in enumerate(wt_keys.itertuples())}
    wt_idx = np.array([key_to_i[(r.uniprot, int(r.position))]
                       for r in matched.itertuples()])

    mut_tasks = [{"accession": r.uniprot, "position": int(r.position),
                  "mut_aa": r.mut_aa} for r in matched.itertuples()]
    print(f"Mutant tasks: {len(mut_tasks)}")
    mut_hidden, _, _ = run_chunked(
        mut_tasks, sequences, session, tok, cache, "mut")

    def log_softmax(x):
        x = x - x.max(axis=1, keepdims=True)
        return x - np.log(np.exp(x).sum(axis=1, keepdims=True))

    logp = log_softmax(wt_logits[wt_idx].astype(np.float64))
    wt_log_odds = np.array([
        logp[i, tok[r.mut_aa]] - logp[i, tok[r.wt_aa]]
        for i, r in enumerate(matched.itertuples())], dtype=np.float32)

    np.savez_compressed(
        DATA / "esm_embeddings.npz",
        wt_hidden=wt_hidden[wt_idx],
        delta_hidden=(mut_hidden.astype(np.float32)
                      - wt_hidden[wt_idx].astype(np.float32)).astype(np.float16),
        mean_hidden=wt_mean[wt_idx],
        wt_log_odds=wt_log_odds,
        allele_id=matched["allele_id"].to_numpy(),
    )
    print(f"saved embeddings for {len(matched)} variants; "
          f"zero-shot WT log-odds AUROC check in train_phase2.py")


if __name__ == "__main__":
    main()
