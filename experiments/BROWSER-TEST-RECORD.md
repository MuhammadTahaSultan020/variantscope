# VariantScope browser testing record

Date: 2026-12-29
Tester: automated browser session (cloud Chromium), hard refresh before testing
Page: https://muhammadtahasultan020.github.io/variantscope.html
Application version tested in browser: demo.js?v=5
QC fixes published after the browser test: demo.js?v=6, site commits fae502c (variantscope.html) and b80af77 (variantscope/demo.js). The v6 wording and canonical-check changes were verified by live HTTP fetch and node tests, not by a second browser run.

## Probability convention

The displayed probability is always p(pathogenic), the model-estimated probability of pathogenic classification under the research evaluation setting. It is never the benign probability. The predicted class is pathogenic when p(pathogenic) is at or above 0.50 and benign when it is below 0.50.

Example: APC R99W shows 38%. That means p(pathogenic) = 0.384. The predicted class is benign because 0.384 is below 0.50. It does not mean a 38% probability of benign classification.

## Example variants

Expected class is the label on the example chip. Actual values are the calibrated p(pathogenic) shown on screen, with the raw model score in brackets.

| Input | Expected class | Actual p(pathogenic) | Actual class | Band | Training-gene status | Accession and validation |
|---|---|---:|---|---|---|---|
| TP53 R248Q | Pathogenic | 0.922 (raw 0.935) | Pathogenic | High model score towards pathogenic classification | Represented | P04637, canonical, passed |
| KRAS G12D | Pathogenic | 0.982 (raw 0.988) | Pathogenic | High model score towards pathogenic classification | Represented | P01116, canonical, passed |
| BRCA1 C61G | Pathogenic | 0.989 (raw 0.993) | Pathogenic | High model score towards pathogenic classification | Represented | P38398, canonical, passed |
| APC S79G | Benign | 0.165 (raw 0.113) | Benign | Moderate model score towards benign classification | Represented | P25054, canonical, passed |
| APC R99W | Benign | 0.384 (raw 0.325) | Benign | Moderate model score towards benign classification | Represented | P25054, canonical, passed |
| CFTR G551D | Pathogenic | 0.988 (raw 0.992) | Pathogenic | High model score towards pathogenic classification | Represented | P13569-1 displayed isoform, canonical, passed |
| HBB E7V | Pathogenic | 0.718 (raw 0.709) | Pathogenic | Moderate model score towards pathogenic classification | Represented | P68871, canonical, passed |
| PAH R408W | Pathogenic | 0.980 (raw 0.987) | Pathogenic | High model score towards pathogenic classification | Represented | P00439, canonical, passed |

All eight predicted classes matched the chip labels.

## Invalid inputs

| Input | Expected | Actual error shown |
|---|---|---|
| CFTR p.Phe508del | Rejected, deletion explained | "That is a deletion, not a missense change... Try a missense change in CFTR instead, for example CFTR G551D." |
| XYZABC R1Q | Rejected, unknown gene | No reviewed human UniProt sequence found for gene symbol "XYZABC". |
| TP53 A248Q | Rejected, wild-type mismatch | Expected R at position 248 in P04637, got A. |
| TP53 R9999Q | Rejected, invalid position | Position 9999 is outside the TP53 reference sequence, length 393. |

No prediction was produced for any invalid input.

## Wording checks in the browser test

- "Strong pathogenic evidence" was not present anywhere on the rendered page.
- "VUS-like" was not present anywhere on the rendered page.
- The temporal disclaimer stated that temporal-split scores are raw and uncalibrated, ECE 0.208.
- The cancer-gene subset was labelled exploratory: 19 genes, 2,418 variants, gene-disjoint.
- The prediction report button appeared after a prediction completed.

## Canonical sequence verification, 2026-12-29

Script: scripts/qc_canonical_sequences.py. Method: UniProt REST API, reviewed human entries. For each bundled gene, the bundled accession was fetched and the bundled sequence compared byte for byte with the UniProt entry sequence. Canonical status was checked against the alternative-products annotation: the canonical sequence is the displayed isoform, and the displayed isoform sequence was fetched and compared with the bundled sequence. For genes with no alternative-products comment, the single reviewed sequence is canonical.

Result: 58 of 58 bundled genes verified. Bundled sequence, UniProt entry sequence and displayed isoform sequence are identical for every gene, and the primary gene name matches for every gene.

Important detail: the displayed isoform suffix is not always -1. MEN1 displays O00255-2 and MYC displays P01106-2, and those are their canonical sequences. An earlier demo check required the -1 suffix and would have labelled external MEN1 or MYC lookups as selected rather than canonical, although the sequence itself was correct. The v6 code accepts any displayed isoform of the accession as canonical.

External example genes, replicating the demo lookup (gene_exact, reviewed, human, exact primary gene name preferred): CFTR selected P13569, displayed P13569-1, canonical verified. HBB selected P68871, single reviewed sequence, canonical verified. PAH selected P00439, single reviewed sequence, canonical verified. Result: 3 of 3 verified, entry sequence identical to displayed isoform sequence where applicable.

## Report export testing, 2026-12-29

Script: scripts/qc_report_export.js. It calls buildReportFields, the same function the report button uses, with the on-screen values from the browser test for TP53 R248Q and APC R99W. ESM2 log-odds and delta norm were not recorded in the browser test, so harness values were used for those two fields only. Sample outputs are in qc-reports/TP53_R248Q-report.txt and qc-reports/APC_R99W-report.txt.

Checks passed for both reports: probability matches the on-screen p(pathogenic), percentage matches, accession matches, training-gene status matches, predicted class matches, probability convention is explicit, and the research-only disclaimer is present. The static report sections in variantscope.html carry the model and ClinVar snapshot, evaluation performance, limitations and the same disclaimer.

## Freeze for supervisor demonstration, 2026-12-29
Tag: supervisor-demo-2026-12-29 on MuhammadTahaSultan020/variantscope and MuhammadTahaSultan020/MuhammadTahaSultan020.github.io. Demo.js v6, sha256 1ba8bb3438041d54f0f72a5f81b6e6272da7ed954a98766fa4cc8b34e0df3640, identical local, live and GitHub raw. Germline origin audit and sensitivity added before freeze (see REVIEW-FIX-LOG.md). Final commit SHAs are the tagged commits; verify with git ls-remote or GitHub tags page.
