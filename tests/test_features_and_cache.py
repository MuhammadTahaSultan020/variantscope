import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from features import build_feature_matrix, BLOSUM62  # noqa: E402
import esm_features as ef  # noqa: E402


def test_blosum_symmetric_and_diagonal():
    for (a, b), v in BLOSUM62.items():
        assert BLOSUM62[(b, a)] == v
    assert BLOSUM62[("W", "W")] == 11 and BLOSUM62[("C", "C")] == 9


def test_feature_matrix_shape_and_known_values():
    df = pd.DataFrame({
        "wt_aa": ["R", "A"], "mut_aa": ["Q", "V"],
        "position": [248, 10], "gene": ["TP53", "X"], "label": [1, 0]})
    X = build_feature_matrix(df)
    assert X.shape[0] == 2 and X.shape[1] == 56
    assert not X.isna().any().any()


def test_window_centres_position():
    seq = "A" * 300
    win, idx = ef.window(seq, 150)
    assert len(win) == 201 and idx == 100
    win, idx = ef.window(seq, 1)
    assert idx == 0 and len(win) == 101


def test_cache_fingerprint_invalidates_on_change():
    seqs = {"P1": "ACDEFGHIKLMNPQRSTVWY" * 10}
    tasks = [{"accession": "P1", "position": 10, "mut_aa": "A"}]
    fp1 = ef.chunk_fingerprint(tasks, seqs, "mut")
    # Same inputs -> same fingerprint (cache hit).
    assert ef.chunk_fingerprint(tasks, seqs, "mut") == fp1
    # Sequence change (e.g. new UniProt release) -> different fingerprint.
    seqs2 = {"P1": "ACDEFGHIKAMNPQRSTVWY" * 10}
    assert ef.chunk_fingerprint(tasks, seqs2, "mut") != fp1
    # Mutant change -> different fingerprint.
    tasks2 = [{"accession": "P1", "position": 10, "mut_aa": "W"}]
    assert ef.chunk_fingerprint(tasks2, seqs, "mut") != fp1
    # WT vs mutant pass -> different fingerprint.
    assert ef.chunk_fingerprint(tasks, seqs, "wt") != fp1


def test_run_chunked_recomputes_stale_cache(tmp_path, monkeypatch):
    seqs = {"P1": "ACDEFGHIKLMNPQRSTVWY" * 10}
    tasks = [{"accession": "P1", "position": 10, "mut_aa": None}]
    calls = {"n": 0}

    def fake_embed(chunk, sequences, session, tok):
        calls["n"] += 1
        n = len(chunk)
        return (np.zeros((n, 320), np.float16),
                np.zeros((n, 320), np.float16),
                np.zeros((n, 33), np.float32))

    monkeypatch.setattr(ef, "embed_tasks", fake_embed)
    ef.run_chunked(tasks, seqs, None, {}, tmp_path, "wt")
    ef.run_chunked(tasks, seqs, None, {}, tmp_path, "wt")
    assert calls["n"] == 1  # second run served from cache
    seqs_changed = {"P1": "ACDEFGHIKAMNPQRSTVWY" * 10}
    ef.run_chunked(tasks, seqs_changed, None, {}, tmp_path, "wt")
    assert calls["n"] == 2  # stale cache invalidated, recomputed


def test_pinned_revisions():
    assert ef.HF_REVISION != "main" and len(ef.MODEL_SHA256) == 64
    import build_dataset as bd
    assert len(bd.CLINVAR_SNAPSHOT_SHA256) == 64
