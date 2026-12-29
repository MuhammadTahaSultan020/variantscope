#!/usr/bin/env python3
"""Verify VariantScope demo reference sequences against UniProt canonical annotation.

Bundled genes: fetch each bundled accession from reviewed human UniProt and
compare the bundled sequence byte for byte with the entry sequence. The entry
sequence is canonical when the alternative-products comment marks the primary
accession (or accession-1) as the displayed isoform, or when the entry has no
alternative-products comment (single reviewed sequence).

External example genes: replicate the demo lookup (gene_exact, reviewed human,
prefer exact primary gene name) and apply the same canonical check to the
selected entry.
"""
import json
import urllib.parse
import urllib.request
from pathlib import Path

SITE = Path.home() / "workspace/github-seo/site/variantscope"
FIELDS = "accession,id,gene_primary,cc_alternative_products,sequence,reviewed"


def fetch(query, size=100):
    url = "https://rest.uniprot.org/uniprotkb/search?" + urllib.parse.urlencode(
        {"query": query, "fields": FIELDS, "format": "json", "size": size}
    )
    req = urllib.request.Request(url, headers={"User-Agent": "VariantScope-QC/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)["results"]


def canonical_status(entry):
    displayed = None
    has_alt = False
    for c in entry.get("comments") or []:
        if c.get("commentType") != "ALTERNATIVE PRODUCTS":
            continue
        has_alt = True
        for iso in c.get("isoforms") or []:
            if iso.get("isoformSequenceStatus") == "Displayed":
                ids = iso.get("isoformIds") or []
                displayed = ids[0] if ids else None
    acc = entry["primaryAccession"]
    # Canonical sequence is the displayed isoform. Suffix is not always -1
    # (MEN1 O00255-2, MYC P01106-2). Sequence equality with the displayed
    # isoform is checked separately by the caller.
    verified = (not has_alt) or (displayed is not None and displayed.startswith(acc + "-"))
    return verified, displayed, has_alt


def fetch_isoform_sequence(isoform_id):
    url = f"https://rest.uniprot.org/uniprotkb/{isoform_id}.json?fields=accession,sequence"
    req = urllib.request.Request(url, headers={"User-Agent": "VariantScope-QC/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)["sequence"]["value"]


def primary_gene(entry):
    genes = entry.get("genes") or []
    if genes and genes[0].get("geneName"):
        return genes[0]["geneName"]["value"]
    return ""


def main():
    genes = json.loads((SITE / "genes.json").read_text())
    accessions = sorted({v["accession"] for v in genes.values()})
    entries = {}
    # Batch accession queries to stay well within API limits.
    for i in range(0, len(accessions), 25):
        batch = accessions[i:i + 25]
        query = "(" + " OR ".join(f"accession:{a}" for a in batch) + ") AND reviewed:true"
        for e in fetch(query, size=50):
            entries[e["primaryAccession"]] = e

    rows, problems = [], []
    for gene in sorted(genes):
        acc, seq = genes[gene]["accession"], genes[gene]["sequence"]
        e = entries.get(acc)
        if e is None:
            problems.append(f"{gene} {acc}: accession not returned by reviewed UniProt")
            rows.append((gene, acc, "-", "MISSING", "-", len(seq)))
            continue
        verified, displayed, has_alt = canonical_status(e)
        seq_match = e["sequence"]["value"] == seq
        if displayed:
            iso_seq = fetch_isoform_sequence(displayed)
            if iso_seq != seq:
                verified = False
                problems.append(f"{gene} {acc}: bundled sequence differs from displayed isoform {displayed}")
        gene_match = primary_gene(e).upper() == gene
        status = "OK" if (verified and seq_match) else "PROBLEM"
        if status != "OK":
            problems.append(
                f"{gene} {acc}: canonical_verified={verified} displayed={displayed} "
                f"sequence_match={seq_match} primary_gene={primary_gene(e)}"
            )
        rows.append((gene, acc, displayed or ("none" if not has_alt else "-"),
                     status, "yes" if gene_match else f"primary={primary_gene(e)}", len(seq)))

    print("BUNDLED GENES")
    print(f"{'gene':10} {'accession':10} {'displayed':12} {'status':8} {'gene match':16} length")
    for r in rows:
        print(f"{r[0]:10} {r[1]:10} {str(r[2]):12} {r[3]:8} {str(r[4]):16} {r[5]}")
    ok = sum(1 for r in rows if r[3] == "OK")
    print(f"Bundled: {ok}/{len(rows)} canonical annotation verified and sequence identical")

    print("\nEXTERNAL EXAMPLE GENES (demo lookup replicated)")
    ext_ok = 0
    for gene in ["CFTR", "HBB", "PAH"]:
        results = fetch(f"gene_exact:{gene} AND organism_id:9606 AND reviewed:true", size=10)
        exact = [e for e in results if primary_gene(e).upper() == gene]
        e = exact[0] if exact else results[0]
        verified, displayed, has_alt = canonical_status(e)
        if displayed and fetch_isoform_sequence(displayed) != e["sequence"]["value"]:
            verified = False
            problems.append(f"{gene}: entry sequence differs from displayed isoform {displayed}")
        print(f"{gene}: selected {e['primaryAccession']} primary_gene={primary_gene(e)} "
              f"displayed={displayed} has_alt={has_alt} canonical_verified={verified} "
              f"length={len(e['sequence']['value'])} returned={[x['primaryAccession'] for x in results]}")
        ext_ok += bool(verified)
        if not verified:
            problems.append(f"{gene}: external selection not canonical verified")
    print(f"External: {ext_ok}/3 canonical annotation verified")

    if problems:
        print("\nPROBLEMS")
        for p in problems:
            print("-", p)
        raise SystemExit(1)
    print("\nAll canonical checks passed.")


if __name__ == "__main__":
    main()
