"""Block C: ESM2 scaling / efficiency (8M vs 35M vs 150M vs 650M).

Same feature recipe as repo/src/esm_features.py + train_phase2.py:
  +/-100 aa window, WT + mutant forward passes, features =
  delta_hidden + mean_hidden (WT window) + wt_log_odds (+ AA features
  from repo/src/features.py for the combined head), LightGBM
  (500 trees, lr 0.05, leaves 63, subsample 0.9, colsample 0.25,
  class_weight balanced, seed 42), gene-disjoint 5-fold CV.

Models: Xenova int8-quantized ONNX exports of facebook ESM2
(MIT licence upstream; Xenova repos carry no licence field).
Revisions pinned below. The ONNX graph is patched to also expose the
final encoder hidden states, exactly as in esm_features.py, but via a
protobuf wire-format append so the 650M weights are never loaded into
Python objects.

Subcommands:
  download <size>          fetch quantized ONNX + vocab + config (pinned rev)
  smoke <size> [n]         embed n variants (WT+mut), timing + peak RSS
  make-subsample [n]       fixed stratified subsample + gene-disjoint splits
  embed <size>             checkpointed embedding of the subsample
  train                    LightGBM CV for every size with embeddings present
Sizes: 8m 35m 150m 650m. 8m embeddings are reused from the repo for the
subsample rows (identical computation); 8m is still smoke-tested here for
latency/memory on the same footing.
"""
from __future__ import annotations

import hashlib
import json
import os
import resource
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

PAPER = Path(__file__).resolve().parent.parent  # experiments/
PROJECT = PAPER.parent
REPO = PROJECT  # repository root
DATA = PAPER / "data"
RESULTS = PAPER / "results"
WINDOW = 100
SEED = 42

MODELS = {
    "8m": dict(repo="Xenova/esm2_t6_8M_UR50D", params_m=8, layers=6,
               hidden=320, rev="361983e20238c22fad1ae7df9d8a6b2822366145",
               quantized_bytes=8061966, batch=64),
    "35m": dict(repo="Xenova/esm2_t12_35M_UR50D", params_m=35, layers=12,
                hidden=480, rev="545882457bbd444877c1acd8afd4a0b38b2a6a29",
                quantized_bytes=34745487, batch=64),
    "150m": dict(repo="Xenova/esm2_t30_150M_UR50D", params_m=150, layers=30,
                 hidden=640, rev="69d8292a5b5dd9876ed239e362e15bce9387eaae",
                 quantized_bytes=151633416, batch=64),
    "650m": dict(repo="Xenova/esm2_t33_650M_UR50D", params_m=650, layers=33,
                 hidden=1280, rev="c439100f73adc30507ff9cf5ae47dd4cfb3f27d7",
                 quantized_bytes=656791450, batch=32),
}
HIDDEN_NODE = "/esm/encoder/emb_layer_norm_after/Add_1_output_0"


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] {msg}", flush=True)


def model_dir(size: str) -> Path:
    return DATA / f"esm2_{size}_onnx"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --- protobuf wire-format append of a graph output (no weight loading) ---
def _varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _field_bytes(num: int, payload: bytes) -> bytes:
    return _varint((num << 3) | 2) + _varint(len(payload)) + payload


def _field_varint(num: int, val: int) -> bytes:
    return _varint((num << 3) | 0) + _varint(val)


def _value_info(name: str, hidden: int) -> bytes:
    dims = b""
    for dim_param in ("batch_size", "sequence_length"):
        dims += _field_bytes(1, _field_bytes(2, dim_param.encode()))
    dims += _field_bytes(1, _field_varint(1, hidden))
    tensor = _field_varint(1, 1) + _field_bytes(2, dims)  # elem_type=float
    typ = _field_bytes(1, tensor)
    return _field_bytes(1, name.encode()) + _field_bytes(2, typ)


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    result, shift = 0, 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, pos
        shift += 7


def expose_hidden(src: Path, dst: Path, hidden: int) -> None:
    """Append HIDDEN_NODE to GraphProto.output (ModelProto.graph = field 7,
    GraphProto.output = field 12) by rewriting only field framing."""
    data = src.read_bytes()
    assert HIDDEN_NODE.encode() in data, "hidden node name not in graph"
    extra = _field_bytes(12, _value_info(HIDDEN_NODE, hidden))
    out = bytearray()
    pos = 0
    patched = False
    while pos < len(data):
        tag, p2 = _read_varint(data, pos)
        field, wire = tag >> 3, tag & 7
        if wire == 2:
            length, p3 = _read_varint(data, p2)
            payload = data[p3:p3 + length]
            if field == 7 and not patched:
                payload = payload + extra
                patched = True
            out += _field_bytes(field, payload)
            pos = p3 + length
        elif wire == 0:
            val, p3 = _read_varint(data, p2)
            out += _field_varint(field, val)
            pos = p3
        elif wire == 5:
            out += data[pos:p2 + 4]
            pos = p2 + 4
        elif wire == 1:
            out += data[pos:p2 + 8]
            pos = p2 + 8
        else:
            raise ValueError(f"unexpected wire type {wire}")
    assert patched
    dst.write_bytes(bytes(out))


def download(size: str) -> Path:
    cfg = MODELS[size]
    d = model_dir(size)
    d.mkdir(parents=True, exist_ok=True)
    base = f"https://huggingface.co/{cfg['repo']}/resolve/{cfg['rev']}"
    for remote, local in [("onnx/model_quantized.onnx", "model_quantized.onnx"),
                          ("vocab.txt", "vocab.txt"),
                          ("config.json", "config.json")]:
        dest = d / local
        if dest.exists() and dest.stat().st_size > 0:
            log(f"{size} {local} present ({dest.stat().st_size} bytes)")
            continue
        log(f"{size} downloading {remote} from {cfg['repo']}@{cfg['rev'][:12]}")
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(f"{base}/{remote}", tmp)
        tmp.rename(dest)
        log(f"{size} {local} done ({dest.stat().st_size} bytes)")
    q = d / "model_quantized.onnx"
    assert q.stat().st_size == cfg["quantized_bytes"], (
        f"size mismatch {q.stat().st_size} != {cfg['quantized_bytes']}")
    hidden_path = d / "model_quantized_hidden.onnx"
    if not hidden_path.exists():
        expose_hidden(q, hidden_path, cfg["hidden"])
        log(f"{size} hidden-exposed graph written "
            f"({hidden_path.stat().st_size} bytes)")
    meta = dict(size=size, **cfg, sha256_quantized=sha256(q),
                licence="MIT (upstream facebook repo); Xenova repo has "
                        "no licence field",
                downloaded=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    (d / "download_meta.json").write_text(json.dumps(meta, indent=2))
    log(f"{size} sha256 {meta['sha256_quantized']}")
    return hidden_path


def load_variants() -> pd.DataFrame:
    return pd.read_csv(REPO / "data/processed/variants_mapped.csv.gz")


def load_sequences() -> dict:
    return json.loads((PROJECT / "data_phase2/sequences.json").read_text())


def window(seq: str, position: int) -> tuple[str, int]:
    start = max(0, position - 1 - WINDOW)
    end = min(len(seq), position + WINDOW)
    return seq[start:end], position - 1 - start


class Embedder:
    def __init__(self, size: str, batch: int | None = None, threads: int = 4):
        import onnxruntime as ort
        self.size = size
        self.cfg = MODELS[size]
        self.batch = batch or self.cfg["batch"]
        vocab = (model_dir(size) / "vocab.txt").read_text().splitlines()
        self.tok = {t: i for i, t in enumerate(vocab)}
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        t0 = time.time()
        self.session = ort.InferenceSession(
            str(model_dir(size) / "model_quantized_hidden.onnx"), opts,
            providers=["CPUExecutionProvider"])
        self.load_seconds = time.time() - t0
        outs = [o.name for o in self.session.get_outputs()]
        log(f"{size} session loaded in {self.load_seconds:.1f}s outputs={outs}")

    def embed(self, tasks: list[dict], sequences: dict):
        """tasks: accession/position/mut_aa(None=WT). Returns
        hidden_pos f16, mean_hidden f16, logits f32 (as esm_features.py)."""
        prepared = []
        for t in tasks:
            win, idx = window(sequences[t["accession"]], t["position"])
            if t["mut_aa"]:
                win = win[:idx] + t["mut_aa"] + win[idx + 1:]
            prepared.append((win, idx))
        order = np.argsort([len(w) for w, _ in prepared])
        dim = self.cfg["hidden"]
        hidden_pos = np.zeros((len(tasks), dim), dtype=np.float16)
        mean_hidden = np.zeros((len(tasks), dim), dtype=np.float16)
        logits_pos = np.zeros((len(tasks), 33), dtype=np.float32)
        for start in range(0, len(order), self.batch):
            batch_idx = order[start:start + self.batch]
            batch = [prepared[i] for i in batch_idx]
            maxlen = max(len(w) for w, _ in batch) + 2
            ids = np.full((len(batch), maxlen), self.tok["<pad>"],
                          dtype=np.int64)
            att = np.zeros((len(batch), maxlen), dtype=np.int64)
            for j, (win, _) in enumerate(batch):
                enc = [self.tok["<cls>"]] + \
                    [self.tok.get(c, self.tok["<unk>"]) for c in win] + \
                    [self.tok["<eos>"]]
                ids[j, :len(enc)] = enc
                att[j, :len(enc)] = 1
            logits, hidden = self.session.run(
                None, {"input_ids": ids, "attention_mask": att})
            for j, (win, idx) in enumerate(batch):
                i = batch_idx[j]
                hidden_pos[i] = hidden[j, idx + 1]
                mean_hidden[i] = hidden[j, 1:len(win) + 1].mean(axis=0)
                logits_pos[i] = logits[j, idx + 1]
        return hidden_pos, mean_hidden, logits_pos


def peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def smoke(size: str, n: int = 100) -> dict:
    download(size)
    df = load_variants().head(n)
    seqs = load_sequences()
    emb = Embedder(size)
    wt = [{"accession": r.uniprot, "position": int(r.position),
           "mut_aa": None} for r in df.itertuples()]
    mut = [{"accession": r.uniprot, "position": int(r.position),
            "mut_aa": r.mut_aa} for r in df.itertuples()]
    # warm-up (excluded from timing): one full batch (weight packing)
    emb.embed(wt[:emb.batch], seqs)
    t0 = time.time()
    hp, mh, lp = emb.embed(wt, seqs)
    t_wt = time.time() - t0
    t0 = time.time()
    hp2, _, _ = emb.embed(mut, seqs)
    t_mut = time.time() - t0
    batch_used = emb.batch
    # single-sequence latency (browser-like, batch=1), median of 20
    single = emb
    single.batch = 1
    lat = []
    for t in wt[:20]:
        t0 = time.time()
        single.embed([t], seqs)
        lat.append(time.time() - t0)
    result = dict(
        size=size, n_variants=n, batch=batch_used,
        load_seconds=round(emb.load_seconds, 2),
        wt_seconds=round(t_wt, 2), mut_seconds=round(t_mut, 2),
        seq_per_sec=round(2 * n / (t_wt + t_mut), 2),
        sec_per_variant_wt_plus_mut_batched=round((t_wt + t_mut) / n, 3),
        single_seq_latency_median_s=round(float(np.median(lat)), 3),
        single_seq_latency_mean_s=round(float(np.mean(lat)), 3),
        peak_rss_mb=round(peak_rss_mb(), 1),
        hidden_shape=list(hp.shape), hidden_finite=bool(np.isfinite(hp).all()),
        delta_norm_mean=round(float(np.linalg.norm(
            hp2.astype(np.float32) - hp.astype(np.float32), axis=1).mean()), 3),
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        threads=4, cpus=os.cpu_count())
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"c_smoke_{size}.json"
    out.write_text(json.dumps(result, indent=2))
    log(f"SMOKE {json.dumps(result)}")
    return result


def make_subsample(n: int = 12000) -> None:
    from sklearn.model_selection import StratifiedGroupKFold
    df = load_variants().reset_index(drop=True)
    df["row_index"] = np.arange(len(df))
    rng = np.random.default_rng(SEED)
    # stratified by label, seed 42, exact proportional allocation
    parts = []
    for label, group in df.groupby("label"):
        k = int(round(n * len(group) / len(df)))
        idx = rng.choice(group.index.to_numpy(), size=k, replace=False)
        parts.append(idx)
    sel = np.sort(np.concatenate(parts))
    # fix rounding to exactly n by trimming/adding from majority class pool
    if len(sel) > n:
        sel = np.sort(rng.choice(sel, size=n, replace=False))
    sub = df.loc[sel].reset_index(drop=True)
    assert len(sub) == n
    sgkf = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    fold = np.full(n, -1, dtype=int)
    for f, (_, test) in enumerate(sgkf.split(sub, sub["label"],
                                              groups=sub["gene"])):
        fold[test] = f
    assert (fold >= 0).all()
    # verify gene-disjoint
    for f in range(5):
        assert not set(sub.gene[fold == f]) & set(sub.gene[fold != f])
    sub["fold"] = fold
    DATA.mkdir(parents=True, exist_ok=True)
    sub.to_csv(DATA / "c_subsample.csv.gz", index=False)
    meta = dict(n=int(n), seed=SEED, n_genes=int(sub.gene.nunique()),
                prevalence=float(sub.label.mean()),
                full_prevalence=float(df.label.mean()),
                unique_wt_keys=int(sub.drop_duplicates(
                    ["uniprot", "position"]).shape[0]),
                folds=[dict(fold=f, n=int((fold == f).sum()),
                            n_genes=int(sub.gene[fold == f].nunique()),
                            prevalence=float(sub.label[fold == f].mean()))
                       for f in range(5)],
                method="stratified by label (proportional), seed 42; "
                       "StratifiedGroupKFold(5, shuffle, seed 42) on gene")
    (DATA / "c_subsample_meta.json").write_text(json.dumps(meta, indent=2))
    log(f"SUBSAMPLE {json.dumps(meta)}")


def make_nested(n: int = 2000) -> None:
    """Nested subset of the primary subsample, stratified by label x fold
    (seed 42), inheriting the primary gene-disjoint fold assignment so all
    four model sizes are compared on identical rows/splits at this n."""
    sub = pd.read_csv(DATA / "c_subsample.csv.gz").reset_index(drop=True)
    sub["primary_pos"] = np.arange(len(sub))
    rng = np.random.default_rng(SEED)
    parts = []
    for _, group in sub.groupby(["label", "fold"]):
        k = int(round(n * len(group) / len(sub)))
        parts.append(rng.choice(group.index.to_numpy(), size=k,
                                replace=False))
    sel = np.sort(np.concatenate(parts))
    if len(sel) > n:
        sel = np.sort(rng.choice(sel, size=n, replace=False))
    nested = sub.loc[sel].reset_index(drop=True)
    assert len(nested) == n
    for f in range(5):
        assert not set(nested.gene[nested.fold == f]) & \
            set(nested.gene[nested.fold != f])
    nested.to_csv(DATA / "c_subsample_nested.csv.gz", index=False)
    meta = dict(n=int(n), seed=SEED, n_genes=int(nested.gene.nunique()),
                prevalence=float(nested.label.mean()),
                unique_wt_keys=int(nested.drop_duplicates(
                    ["uniprot", "position"]).shape[0]),
                folds=[dict(fold=f, n=int((nested.fold == f).sum()),
                            n_genes=int(nested.gene[nested.fold == f]
                                        .nunique()),
                            prevalence=float(
                                nested.label[nested.fold == f].mean()))
                       for f in range(5)],
                method="stratified by label x fold from primary subsample, "
                       "seed 42; folds inherited (gene-disjoint)")
    (DATA / "c_subsample_nested_meta.json").write_text(
        json.dumps(meta, indent=2))
    log(f"NESTED {json.dumps(meta)}")


def extract_nested(size: str) -> None:
    nested = pd.read_csv(DATA / "c_subsample_nested.csv.gz")
    emb = np.load(DATA / f"c_embeddings_{size}.npz")
    idx = nested["primary_pos"].to_numpy()
    assert (emb["allele_id"][idx] == nested["allele_id"].to_numpy()).all()
    np.savez_compressed(
        DATA / f"c_embeddings_{size}_nested.npz",
        wt_hidden=emb["wt_hidden"][idx],
        delta_hidden=emb["delta_hidden"][idx],
        mean_hidden=emb["mean_hidden"][idx],
        wt_log_odds=emb["wt_log_odds"][idx],
        allele_id=nested["allele_id"].to_numpy(),
        row_index=nested["row_index"].to_numpy())
    log(f"{size} nested embeddings extracted, n={len(nested)}")


def embed_subsample(size: str, chunk: int = 1000,
                    dataset: str = "primary", csv_file: str | None = None,
                    tag: str | None = None) -> None:
    """Checkpointed WT (deduped) + mutant embedding of the fixed subsample.
    Chunk files under data/c_emb_<size>/, resumable."""
    download(size)
    suffix = "" if dataset == "primary" else "_nested"
    stem = tag or f"{size}{suffix}"
    sub = pd.read_csv(DATA / (csv_file or f"c_subsample{suffix}.csv.gz"))
    seqs = load_sequences()
    cache = DATA / f"c_emb_{stem}"
    cache.mkdir(parents=True, exist_ok=True)
    wt_keys = sub.drop_duplicates(["uniprot", "position"])[
        ["uniprot", "position"]].reset_index(drop=True)
    wt_tasks = [{"accession": r.uniprot, "position": int(r.position),
                 "mut_aa": None} for r in wt_keys.itertuples()]
    mut_tasks = [{"accession": r.uniprot, "position": int(r.position),
                  "mut_aa": r.mut_aa} for r in sub.itertuples()]
    log(f"{size} subsample n={len(sub)} wt_tasks={len(wt_tasks)} "
        f"mut_tasks={len(mut_tasks)} total={len(wt_tasks)+len(mut_tasks)}")
    emb = None
    stats = {}
    for tag, tasks in [("wt", wt_tasks), ("mut", mut_tasks)]:
        t_start = time.time()
        done = 0
        for start in range(0, len(tasks), chunk):
            part = cache / f"{tag}_{start:06d}.npz"
            k = len(tasks[start:start + chunk])
            if part.exists():
                done += k
                continue
            if emb is None:
                emb = Embedder(size)
            t0 = time.time()
            hp, mh, lp = emb.embed(tasks[start:start + chunk], seqs)
            np.savez_compressed(part, hidden_pos=hp, mean_hidden=mh,
                                logits=lp)
            done += k
            el = time.time() - t0
            log(f"{size} {tag} {done}/{len(tasks)} chunk {k} in {el:.1f}s "
                f"({k/el:.2f} seq/s) peak_rss={peak_rss_mb():.0f}MB")
        stats[tag] = dict(n=len(tasks),
                          wall_seconds=round(time.time() - t_start, 1))
    # assemble final feature file
    def load_parts(tag, total):
        hp, mh, lp = [], [], []
        for start in range(0, total, chunk):
            z = np.load(cache / f"{tag}_{start:06d}.npz")
            hp.append(z["hidden_pos"]); mh.append(z["mean_hidden"])
            lp.append(z["logits"])
        return np.concatenate(hp), np.concatenate(mh), np.concatenate(lp)
    wt_hp, wt_mh, wt_lp = load_parts("wt", len(wt_tasks))
    mut_hp, _, _ = load_parts("mut", len(mut_tasks))
    key_to_i = {(r.uniprot, int(r.position)): i
                for i, r in enumerate(wt_keys.itertuples())}
    wt_idx = np.array([key_to_i[(r.uniprot, int(r.position))]
                       for r in sub.itertuples()])
    vocab = (model_dir(size) / "vocab.txt").read_text().splitlines()
    tok = {t: i for i, t in enumerate(vocab)}
    logits = wt_lp[wt_idx].astype(np.float64)
    logp = logits - logits.max(axis=1, keepdims=True)
    logp = logp - np.log(np.exp(logp).sum(axis=1, keepdims=True))
    wt_log_odds = np.array(
        [logp[i, tok[r.mut_aa]] - logp[i, tok[r.wt_aa]]
         for i, r in enumerate(sub.itertuples())], dtype=np.float32)
    out = DATA / f"c_embeddings_{stem}.npz"
    np.savez_compressed(
        out, wt_hidden=wt_hp[wt_idx],
        delta_hidden=(mut_hp.astype(np.float32)
                      - wt_hp[wt_idx].astype(np.float32)).astype(np.float16),
        mean_hidden=wt_mh[wt_idx], wt_log_odds=wt_log_odds,
        allele_id=sub["allele_id"].to_numpy(),
        row_index=(sub["row_index"].to_numpy() if "row_index" in sub
                   else np.arange(len(sub))))
    meta = dict(size=size, dataset=dataset, n=len(sub), stats=stats,
                peak_rss_mb=round(peak_rss_mb(), 1),
                finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    (DATA / f"c_embeddings_{stem}_meta.json").write_text(
        json.dumps(meta, indent=2))
    log(f"{size} assembled {out} {json.dumps(meta)}")


def extract_8m_subsample() -> None:
    sub = pd.read_csv(DATA / "c_subsample.csv.gz")
    emb = np.load(REPO / "data/processed/esm_embeddings.npz")
    idx = sub["row_index"].to_numpy()
    assert (emb["allele_id"][idx] == sub["allele_id"].to_numpy()).all()
    np.savez_compressed(
        DATA / "c_embeddings_8m.npz",
        wt_hidden=emb["wt_hidden"][idx], delta_hidden=emb["delta_hidden"][idx],
        mean_hidden=emb["mean_hidden"][idx],
        wt_log_odds=emb["wt_log_odds"][idx],
        allele_id=sub["allele_id"].to_numpy(), row_index=idx)
    log(f"8m subsample embeddings extracted from repo file, n={len(sub)}")


def make_8k(n_total: int = 8000) -> None:
    """Enlarged identical-rows set: primary 5,000 + 3,000 additional
    stratified-by-label rows from the remaining pool (seed 42). Fresh
    StratifiedGroupKFold(5, shuffle, seed 42) gene-disjoint folds for
    the 8,000. Extension row files: rows needing new embeddings per
    size (35/150M: not in primary; 650M: not in nested)."""
    from sklearn.model_selection import StratifiedGroupKFold
    df = load_variants().reset_index(drop=True)
    df["row_index"] = np.arange(len(df))
    primary = pd.read_csv(DATA / "c_subsample.csv.gz")
    nested = pd.read_csv(DATA / "c_subsample_nested.csv.gz")
    pool = df[~df["row_index"].isin(primary["row_index"])]
    n_add = n_total - len(primary)
    rng = np.random.default_rng(SEED)
    parts = []
    for label, group in pool.groupby("label"):
        k = int(round(n_add * len(group) / len(pool)))
        parts.append(rng.choice(group.index.to_numpy(), size=k,
                                replace=False))
    add_idx = np.concatenate(parts)
    if len(add_idx) > n_add:
        add_idx = rng.choice(add_idx, size=n_add, replace=False)
    combined = pd.concat([df.loc[primary["row_index"]],
                          df.loc[add_idx]]).sort_values("row_index")
    combined = combined.reset_index(drop=True)
    assert len(combined) == n_total
    assert combined["allele_id"].is_unique
    sgkf = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    fold = np.full(n_total, -1, dtype=int)
    for f, (_, test) in enumerate(sgkf.split(
            combined, combined["label"], groups=combined["gene"])):
        fold[test] = f
    for f in range(5):
        assert not set(combined.gene[fold == f]) & \
            set(combined.gene[fold != f])
    combined["fold"] = fold
    combined.to_csv(DATA / "c_subsample8k.csv.gz", index=False)
    ext_a = combined[~combined["row_index"].isin(primary["row_index"])]
    ext_b = combined[~combined["row_index"].isin(nested["row_index"])]
    ext_a.to_csv(DATA / "c_ext_primary.csv.gz", index=False)
    ext_b.to_csv(DATA / "c_ext_650m.csv.gz", index=False)
    meta = dict(n=int(n_total), seed=SEED,
                n_genes=int(combined.gene.nunique()),
                prevalence=float(combined.label.mean()),
                unique_wt_keys=int(combined.drop_duplicates(
                    ["uniprot", "position"]).shape[0]),
                ext_primary_n=int(len(ext_a)), ext_650m_n=int(len(ext_b)),
                folds=[dict(fold=f, n=int((fold == f).sum()),
                            n_genes=int(combined.gene[fold == f].nunique()),
                            prevalence=float(
                                combined.label[fold == f].mean()))
                       for f in range(5)],
                method="primary 5000 + 3000 stratified-by-label from "
                       "remaining pool, seed 42; StratifiedGroupKFold(5, "
                       "shuffle, seed 42) on gene (folds reassigned for "
                       "8000; embeddings are fold-independent)")
    (DATA / "c_subsample8k_meta.json").write_text(json.dumps(meta, indent=2))
    log(f"SUBSAMPLE8K {json.dumps(meta)}")


def assemble_8k(size: str) -> None:
    """Assemble 8k embeddings for one size from existing + extension
    embedding files, matched by allele_id, in c_subsample8k order."""
    sub = pd.read_csv(DATA / "c_subsample8k.csv.gz")
    if size == "8m":
        emb = np.load(REPO / "data/processed/esm_embeddings.npz")
        idx = sub["row_index"].to_numpy()
        assert (emb["allele_id"][idx] == sub["allele_id"].to_numpy()).all()
        np.savez_compressed(
            DATA / "c_embeddings_8m_8k.npz",
            wt_hidden=emb["wt_hidden"][idx],
            delta_hidden=emb["delta_hidden"][idx],
            mean_hidden=emb["mean_hidden"][idx],
            wt_log_odds=emb["wt_log_odds"][idx],
            allele_id=sub["allele_id"].to_numpy(),
            row_index=sub["row_index"].to_numpy())
        log("8m 8k embeddings extracted from repo file")
        return
    sources = {"35m": ["c_embeddings_35m.npz", "c_embeddings_35m_ext.npz"],
               "150m": ["c_embeddings_150m.npz",
                        "c_embeddings_150m_ext.npz"],
               "650m": ["c_embeddings_650m_nested.npz",
                        "c_embeddings_650m_ext.npz"]}[size]
    by_allele = {}
    for src in sources:
        z = np.load(DATA / src)
        for i, a in enumerate(z["allele_id"]):
            by_allele[int(a)] = (z, i)
    missing = [a for a in sub["allele_id"] if int(a) not in by_allele]
    assert not missing, f"{size} missing {len(missing)} alleles"
    dim = MODELS[size]["hidden"]
    wt = np.zeros((len(sub), dim), dtype=np.float16)
    delta = np.zeros((len(sub), dim), dtype=np.float16)
    mean = np.zeros((len(sub), dim), dtype=np.float16)
    llo = np.zeros(len(sub), dtype=np.float32)
    for r, a in enumerate(sub["allele_id"]):
        z, i = by_allele[int(a)]
        wt[r] = z["wt_hidden"][i]
        delta[r] = z["delta_hidden"][i]
        mean[r] = z["mean_hidden"][i]
        llo[r] = z["wt_log_odds"][i]
    np.savez_compressed(DATA / f"c_embeddings_{size}_8k.npz",
                        wt_hidden=wt, delta_hidden=delta, mean_hidden=mean,
                        wt_log_odds=llo,
                        allele_id=sub["allele_id"].to_numpy(),
                        row_index=sub["row_index"].to_numpy())
    log(f"{size} 8k embeddings assembled from {sources}")


def train_full() -> None:
    """Supplementary full-data pair: 8M (repo embeddings) vs 35M (full
    embedding run), identical 66,133 rows, original GroupKFold(5)
    gene-disjoint protocol from train_phase2.py."""
    sys.path.insert(0, str(REPO / "src"))
    from features import build_feature_matrix
    from lightgbm import LGBMClassifier
    from sklearn.metrics import (average_precision_score, matthews_corrcoef,
                                 roc_auc_score)
    from sklearn.model_selection import GroupKFold
    df = load_variants().reset_index(drop=True)
    y = df["label"].to_numpy()
    X_aa = build_feature_matrix(df).to_numpy(dtype=np.float32)
    splits = list(GroupKFold(5).split(X_aa, y, groups=df["gene"]))
    results = {"n": int(len(df)), "n_genes": int(df.gene.nunique()),
               "prevalence": float(y.mean()),
               "splits": "GroupKFold(5) gene-disjoint (original "
                         "train_phase2 protocol), identical 8M vs 35M",
               "sizes": {}}
    for size, path in [("8m", REPO / "data/processed/esm_embeddings.npz"),
                       ("35m", DATA / "c_embeddings_35m_full.npz")]:
        if not Path(path).exists():
            log(f"train-full: {size} embeddings missing, skipping")
            continue
        emb = np.load(path)
        assert (emb["allele_id"] == df["allele_id"].to_numpy()).all()
        X_esm = np.hstack([emb["delta_hidden"].astype(np.float32),
                           emb["mean_hidden"].astype(np.float32),
                           emb["wt_log_odds"].reshape(-1, 1)])
        entry = {"zero_shot_wt_log_odds": {
            "auroc": round(float(roc_auc_score(y, -emb["wt_log_odds"])), 4),
            "auprc": round(float(average_precision_score(
                y, -emb["wt_log_odds"])), 4)}}
        for name, X in [("embeddings_only", X_esm),
                        ("combined", np.hstack([X_aa, X_esm]))]:
            prob = np.zeros(len(y))
            t0 = time.time()
            for tr, te in splits:
                m = LGBMClassifier(n_estimators=500, learning_rate=0.05,
                                   num_leaves=63, subsample=0.9,
                                   colsample_bytree=0.25,
                                   class_weight="balanced",
                                   random_state=SEED, verbose=-1)
                m.fit(X[tr], y[tr])
                prob[te] = m.predict_proba(X[te])[:, 1]
            entry[name] = {
                "auroc": round(float(roc_auc_score(y, prob)), 4),
                "auprc": round(float(average_precision_score(y, prob)), 4),
                "mcc_at_0.5": round(float(matthews_corrcoef(
                    y, (prob >= 0.5).astype(int))), 4),
                "train_seconds_5fold": round(time.time() - t0, 1)}
            np.savez_compressed(RESULTS / f"c_oof_{size}_{name}_full.npz",
                                prob=prob, y=y,
                                allele_id=df["allele_id"].to_numpy())
            log(f"train-full {size} {name}: {entry[name]}")
        results["sizes"][size] = entry
        (RESULTS / "c_scaling_results_full.json").write_text(
            json.dumps(results, indent=2))


def train(dataset: str = "primary") -> None:
    sys.path.insert(0, str(REPO / "src"))
    from features import build_feature_matrix
    from lightgbm import LGBMClassifier
    from sklearn.metrics import (average_precision_score, matthews_corrcoef,
                                 roc_auc_score)
    suffix = {"primary": "", "nested": "_nested", "8k": "_8k"}[dataset]
    csv_name = {"primary": "c_subsample.csv.gz",
                "nested": "c_subsample_nested.csv.gz",
                "8k": "c_subsample8k.csv.gz"}[dataset]
    sub = pd.read_csv(DATA / csv_name)
    y = sub["label"].to_numpy()
    folds = sub["fold"].to_numpy()
    X_aa = build_feature_matrix(sub).to_numpy(dtype=np.float32)
    results = {"dataset": dataset, "n": int(len(sub)), "n_genes": int(sub.gene.nunique()),
               "prevalence": float(y.mean()), "seed": SEED,
               "splits": "StratifiedGroupKFold(5, shuffle, seed 42) on gene, "
                         "identical for all sizes",
               "head": "LightGBM n_estimators=500 lr=0.05 num_leaves=63 "
                       "subsample=0.9 colsample_bytree=0.25 "
                       "class_weight=balanced seed=42",
               "sizes": {}}
    for size in MODELS:
        path = DATA / f"c_embeddings_{size}{suffix}.npz"
        if not path.exists():
            log(f"train: {size} embeddings missing, skipping")
            continue
        emb = np.load(path)
        assert (emb["allele_id"] == sub["allele_id"].to_numpy()).all()
        X_esm = np.hstack([emb["delta_hidden"].astype(np.float32),
                           emb["mean_hidden"].astype(np.float32),
                           emb["wt_log_odds"].reshape(-1, 1)])
        entry = {"hidden_dim": MODELS[size]["hidden"],
                 "esm_feature_dim": int(X_esm.shape[1]),
                 "zero_shot_wt_log_odds": {
                     "auroc": round(float(roc_auc_score(
                         y, -emb["wt_log_odds"])), 4),
                     "auprc": round(float(average_precision_score(
                         y, -emb["wt_log_odds"])), 4)}}
        for name, X in [("embeddings_only", X_esm),
                        ("combined", np.hstack([X_aa, X_esm]))]:
            prob = np.zeros(len(y))
            fold_metrics = []
            t0 = time.time()
            for f in range(5):
                tr, te = folds != f, folds == f
                m = LGBMClassifier(n_estimators=500, learning_rate=0.05,
                                   num_leaves=63, subsample=0.9,
                                   colsample_bytree=0.25,
                                   class_weight="balanced",
                                   random_state=SEED, verbose=-1)
                m.fit(X[tr], y[tr])
                prob[te] = m.predict_proba(X[te])[:, 1]
                fold_metrics.append({
                    "fold": f, "n_test": int(te.sum()),
                    "auroc": round(float(roc_auc_score(y[te], prob[te])), 4),
                    "auprc": round(float(average_precision_score(
                        y[te], prob[te])), 4)})
            pred = (prob >= 0.5).astype(int)
            entry[name] = {
                "auroc": round(float(roc_auc_score(y, prob)), 4),
                "auprc": round(float(average_precision_score(y, prob)), 4),
                "mcc_at_0.5": round(float(matthews_corrcoef(y, pred)), 4),
                "per_fold": fold_metrics,
                "auroc_fold_mean": round(float(np.mean(
                    [d["auroc"] for d in fold_metrics])), 4),
                "auroc_fold_sd": round(float(np.std(
                    [d["auroc"] for d in fold_metrics], ddof=1)), 4),
                "train_seconds_5fold": round(time.time() - t0, 1)}
            np.savez_compressed(
                RESULTS / f"c_oof_{size}_{name}{suffix}.npz",
                                prob=prob, y=y, fold=folds,
                                allele_id=sub["allele_id"].to_numpy())
            log(f"train {size} {name}: {entry[name]['auroc']}/"
                f"{entry[name]['auprc']}/{entry[name]['mcc_at_0.5']}")
        results["sizes"][size] = entry
        (RESULTS / f"c_scaling_results{suffix}.json").write_text(
            json.dumps(results, indent=2))
    log(f"train done -> results/c_scaling_results{suffix}.json")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "download":
        download(sys.argv[2])
    elif cmd == "smoke":
        smoke(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 100)
    elif cmd == "make-subsample":
        make_subsample(int(sys.argv[2]) if len(sys.argv) > 2 else 12000)
    elif cmd == "make-nested":
        make_nested(int(sys.argv[2]) if len(sys.argv) > 2 else 2000)
    elif cmd == "embed":
        embed_subsample(sys.argv[2],
                        chunk=int(sys.argv[4]) if len(sys.argv) > 4
                        else 1000,
                        dataset=sys.argv[3] if len(sys.argv) > 3
                        else "primary")
    elif cmd == "extract-nested":
        extract_nested(sys.argv[2])
    elif cmd == "extract-8m":
        extract_8m_subsample()
    elif cmd == "make-8k":
        make_8k()
    elif cmd == "embed-file":
        # embed-file <size> <csv_file> <tag> [chunk]
        embed_subsample(sys.argv[2],
                        chunk=int(sys.argv[5]) if len(sys.argv) > 5
                        else 500,
                        csv_file=sys.argv[3], tag=sys.argv[4])
    elif cmd == "assemble-8k":
        assemble_8k(sys.argv[2])
    elif cmd == "train-full":
        train_full()
    elif cmd == "train":
        train(sys.argv[2] if len(sys.argv) > 2 else "primary")
    else:
        raise SystemExit(f"unknown command {cmd}")
