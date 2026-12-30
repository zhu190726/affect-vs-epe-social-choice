"""Code-level prior-art audit of archived R Markdown scripts (Heffner et al., 2021, 2025)."""
import os, re, json
from pathlib import Path

base = str(Path(__file__).resolve().parent.parent)
manifest = json.load(open(os.path.join(base, "results", "data_manifest.json"), encoding="utf-8"))

print("=== ALL NON-OSCAR DATA CSVs ===")
for k, v in sorted(manifest["csvs"].items()):
    if "/oscar/" in k:
        continue
    print(f"  {k}: rows={v.get('rows')}, subs={v.get('n_subs')}, cols={len(v.get('cols',[]))}")
    print(f"    {v.get('cols')}")

rmd_paths = [
    ("epe_2021_ms", os.path.join(base, "repos", "epe_2021", "analysis", "epe_ms_analyses.Rmd")),
    ("epe_2021_supp", os.path.join(base, "repos", "epe_2021", "analysis", "epe_supp_analyses.Rmd")),
    ("epe_2025_ms", os.path.join(base, "repos", "epe_2025", "analysis", "eeg_epe_ms.Rmd")),
]

model_pat = re.compile(r"\b(glmer|lmer|gam|bam|lm|glm|brm|glmmTMB|polr|clmm)\s*\(")
kw_pat = re.compile(r"(expect|EP_|ep_|feedback_|exp_|EPE_|epe_|Edwards|response surface|RSA|sufficien|cross[- ]?valid|LOO|LOPO|AIC|BIC|anova|linearHypothesis|control.*expect|baseline)", re.I)

lines_out = ["# Code-Level Prior-Art Audit: Heffner et al. (2021) & Heffner et al. (2025)", ""]

for label, path in rmd_paths:
    text = open(path, encoding="utf-8", errors="replace").read()
    lines = text.splitlines()
    lines_out.append(f"## {label} (`{os.path.basename(path)}`, {len(lines)} lines)")
    lines_out.append("")
    headings = []
    models = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        if re.match(r"^\s*#{1,4}\s+\S", ln):
            headings.append(f"L{i+1}: {ln.strip()}")
        if model_pat.search(ln) and not ln.strip().startswith("#"):
            chunk = [ln.strip()]
            j = i + 1
            paren = ln.count("(") - ln.count(")")
            while paren > 0 and j < len(lines) and (j - i) < 12:
                chunk.append(lines[j].strip())
                paren += lines[j].count("(") - lines[j].count(")")
                j += 1
            full_call = " ".join(chunk)
            models.append((i + 1, full_call))
        i += 1
    lines_out.append(f"- Total headings: {len(headings)}, Total model calls: {len(models)}")
    lines_out.append("")
    for kw in ["Edwards", "response surface", "RSA", "sufficien", "LOPO", "cross-valid", "kfold", "EP_X1", "ep_valence", "feedback_X1", "exp_valence", "gam(", "bam(", "linearHypothesis", "car::", "anova("]:
        cnt = len(re.findall(re.escape(kw), text, re.I))
        lines_out.append(f"  - keyword `{kw}`: {cnt}")
    lines_out.append("")
    lines_out.append("### Relevant headings")
    for h in headings[:80]:
        lines_out.append(f"- {h}")
    if len(headings) > 80:
        lines_out.append(f"- ... ({len(headings)-80} more headings)")
    lines_out.append("")
    lines_out.append("### ALL model calls involving expectations / actuals / PEs / GAMs / ERPs")
    for lno, call in models:
        if any(k in call for k in ("EP_", "ep_", "feedback_", "exp_", "EPE_", "epe_", "RP", "rp", "RPE", "rpe", "gam(", "bam(", "FRN", "P2_", "P3a", "P3b", "choice")):
            lines_out.append(f"- L{lno}: `{call[:350]}`")
    lines_out.append("")

audit_path = os.path.join(base, "results", "prior_art_code_audit.md")
with open(audit_path, "w", encoding="utf-8") as f:
    f.write("\n".join(lines_out))

print(f"\nSaved {audit_path} ({len(lines_out)} lines)")
print("\n=== KEYWORD COUNTS & SUMMARY ===")
for label, path in rmd_paths:
    text = open(path, encoding="utf-8", errors="replace").read()
    hits = {kw: len(re.findall(re.escape(kw), text, re.I)) for kw in ["Edwards", "response surface", "sufficien", "LOPO", "cross-valid", "EP_X1", "ep_valence", "feedback_X1", "exp_valence", "gam(", "linearHypothesis", "anova(", "AIC", "BIC"]}
    print(f"{label}: {hits}")

print("\n=== CHECK MODELS WITH BOTH EXPECTED AND (ACTUAL OR PE) ===")
for label, path in rmd_paths:
    text = open(path, encoding="utf-8", errors="replace").read()
    lines = text.splitlines()
    print(f"\n--- {label} ---")
    cnt = 0
    for i, ln in enumerate(lines):
        if model_pat.search(ln) and not ln.strip().startswith("#"):
            chunk = [ln.strip()]
            j = i + 1
            paren = ln.count("(") - ln.count(")")
            while paren > 0 and j < len(lines) and (j - i) < 12:
                chunk.append(lines[j].strip())
                paren += lines[j].count("(") - lines[j].count(")")
                j += 1
            full_call = " ".join(chunk)
            has_exp = bool(re.search(r"\b(EP_X1|EP_Y1|ep_valence|ep_arousal|RP|rp)\b", full_call))
            has_act = bool(re.search(r"\b(feedback_X1|feedback_Y1|exp_valence|exp_arousal|reward)\b", full_call))
            has_pe = bool(re.search(r"\b(EPE_X1|EPE_Y1|epe_valence|epe_arousal|RPE|rpe)\b", full_call))
            if (has_exp and (has_act or has_pe)) or (has_act and has_pe) or ("gam(" in full_call or "bam(" in full_call):
                print(f"  L{i+1}: {full_call[:260]}")
                cnt += 1
    print(f"  [total matching calls: {cnt}]")
