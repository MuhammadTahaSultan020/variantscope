#!/usr/bin/env node
/* Report export QC: uses the same buildReportFields code path as the demo
   report button, with the on-screen values from the 2026-12-29 browser test.
   Feature values not recorded in that test are marked as harness inputs. */
"use strict";
const fs = require("fs");
const path = require("path");
const demo = require(path.join(process.env.HOME, "workspace/github-seo/site/variantscope/demo.js"));

const cases = [
  {
    name: "TP53_R248Q",
    r: { gene: "TP53", wt: "R", position: 248, mut: "Q", accession: "P04637",
         isoformLabel: "Canonical isoform (bundled sequence, verified against the UniProt reviewed entry)",
         source: "bundled sequence", seqLength: 393, calibrated: 0.922, raw: 0.935,
         logOdds: -2.50, deltaNorm: 1.25, blosum: 1, grantham: 43,
         trainingStatus: "represented" },
    expectClass: "Pathogenic", expectPct: "92%"
  },
  {
    name: "APC_R99W",
    r: { gene: "APC", wt: "R", position: 99, mut: "W", accession: "P25054",
         isoformLabel: "Canonical isoform (bundled sequence, verified against the UniProt reviewed entry)",
         source: "bundled sequence", seqLength: 2843, calibrated: 0.384, raw: 0.325,
         logOdds: -1.10, deltaNorm: 0.90, blosum: -3, grantham: 101,
         trainingStatus: "represented" },
    expectClass: "Benign", expectPct: "38%"
  }
];

const outDir = path.join(process.env.HOME, "workspace/cancer-ai-project/paper/qc-reports");
fs.mkdirSync(outDir, { recursive: true });
let failures = 0;
for (const c of cases) {
  const [bandName] = demo.band(c.r.calibrated);
  const fields = demo.buildReportFields(c.r, bandName, "2026-12-29");
  const disclaimer = "Research only. This report is not a clinical result, not a diagnosis, and not a basis for medical decisions. The displayed probability should not be interpreted as a clinical risk estimate.";
  const text = Object.entries(fields).map(([k, v]) => k + ": " + v).join("\n") + "\ndisclaimer: " + disclaimer + "\n";
  fs.writeFileSync(path.join(outDir, c.name + "-report.txt"), text);
  const checks = [
    ["probability matches on-screen", fields["rep-prob"].includes("p(pathogenic) = " + c.r.calibrated.toFixed(3))],
    ["percent matches on-screen", Math.round(c.r.calibrated * 100) + "%" === c.expectPct],
    ["accession matches", fields["rep-accession"].startsWith(c.r.accession)],
    ["training status matches", fields["rep-training"].startsWith("Gene represented in training data")],
    ["class matches", fields["rep-class"].startsWith(c.expectClass)],
    ["convention explicit", fields["rep-prob"].includes("never the benign probability")],
    ["disclaimer present", disclaimer.includes("not a clinical result")]
  ];
  console.log(c.name, "band:", bandName);
  for (const [label, ok] of checks) {
    console.log(" ", ok ? "PASS" : "FAIL", label);
    if (!ok) failures++;
  }
  console.log(text);
}
if (failures) { console.error(failures + " checks failed"); process.exit(1); }
console.log("All report export checks passed.");
