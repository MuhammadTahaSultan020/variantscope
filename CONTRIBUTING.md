# Contributing

Issues and pull requests are welcome. Please:

- Keep evaluation honest: gene-disjoint (GroupKFold by gene) is the
  headline design; random-split numbers must be labelled as leaky.
- Any change to features, model, or dependencies that could move the
  reported metrics must rerun `src/train_evaluate.py` (and phase 2 if
  embeddings/features change) and update the README tables and
  `results/*.json` together — never one without the others.
- Run `python -m pytest tests/ -q` before opening a pull request.
- Pin external inputs (see `PROVENANCE.md`); do not add unpinned
  downloads or `main`-branch model URLs.
