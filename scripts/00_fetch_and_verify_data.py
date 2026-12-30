"""Download upstream public repositories and generate SHA-256 data_manifest.json.

Upstream sources:
  - epe_2021: https://github.com/jpheffne/epe (no explicit LICENSE file; NOT redistributed here)
  - epe_2025: https://github.com/jpheffne/2025_epe_eeg (MIT License; Zenodo 10.5281/zenodo.15739721)
"""
import os, json, hashlib, zipfile, urllib.request, shutil
from pathlib import Path
import pandas as pd

base = str(Path(__file__).resolve().parent.parent)
for sub in ("repos", "scripts", "results"):
    os.makedirs(os.path.join(base, sub), exist_ok=True)

repos = {
    "epe_2021": "jpheffne/epe",
    "epe_2025": "jpheffne/2025_epe_eeg",
}

def download_repo(name, slug):
    dest_dir = os.path.join(base, "repos", name)
    zip_path = os.path.join(base, "repos", f"{name}.zip")
    req = urllib.request.Request(
        f"https://api.github.com/repos/{slug}",
        headers={"User-Agent": "padt-research-audit"}
    )
    meta = json.loads(urllib.request.urlopen(req, timeout=30).read().decode("utf-8"))
    branch = meta.get("default_branch", "main")
    license_info = meta.get("license")
    zip_url = f"https://github.com/{slug}/archive/refs/heads/{branch}.zip"
    print(f"Downloading {slug}@{branch} ({meta.get('size')} KB) ...")
    if not os.path.exists(zip_path):
        zreq = urllib.request.Request(zip_url, headers={"User-Agent": "padt-research-audit"})
        with urllib.request.urlopen(zreq, timeout=120) as resp, open(zip_path, "wb") as f:
            shutil.copyfileobj(resp, f)
    if os.path.exists(dest_dir):
        shutil.rmtree(dest_dir)
    tmp_extract = os.path.join(base, "repos", f"_tmp_{name}")
    if os.path.exists(tmp_extract):
        shutil.rmtree(tmp_extract)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(tmp_extract)
    entries = os.listdir(tmp_extract)
    inner = os.path.join(tmp_extract, entries[0]) if len(entries) == 1 and os.path.isdir(os.path.join(tmp_extract, entries[0])) else tmp_extract
    shutil.move(inner, dest_dir)
    if os.path.exists(tmp_extract):
        shutil.rmtree(tmp_extract, ignore_errors=True)
    return {"slug": slug, "branch": branch, "github_license": license_info, "zip_bytes": os.path.getsize(zip_path), "pushed_at": meta.get("pushed_at")}

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

manifest = {"repos": {}, "files": {}, "csvs": {}}

for name, slug in repos.items():
    manifest["repos"][name] = download_repo(name, slug)
    rdir = os.path.join(base, "repos", name)
    file_list = []
    license_files = []
    for root, dirs, files in os.walk(rdir):
        for fn in sorted(files):
            fp = os.path.join(root, fn)
            rel = os.path.relpath(fp, rdir).replace("\\", "/")
            sz = os.path.getsize(fp)
            file_list.append({"path": rel, "bytes": sz})
            if "license" in fn.lower() or "copying" in fn.lower():
                license_files.append(rel)
            if fn.lower().endswith(".csv"):
                info = {"repo": name, "path": rel, "bytes": sz, "sha256": sha256_file(fp)}
                try:
                    df = pd.read_csv(fp, low_memory=False)
                    info["rows"] = int(len(df))
                    info["cols"] = list(df.columns)
                    for subcol in ("sub", "subject", "subj", "participant", "id", "ID"):
                        if subcol in df.columns:
                            info["sub_col"] = subcol
                            info["n_subs"] = int(df[subcol].nunique(dropna=True))
                            break
                except Exception as e:
                    info["read_error"] = str(e)
                manifest["csvs"][f"{name}/{rel}"] = info
    manifest["files"][name] = file_list
    manifest["repos"][name]["license_files_found"] = license_files

out_path = os.path.join(base, "results", "data_manifest.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)

print("=== REPO SUMMARY ===")
for name, rm in manifest["repos"].items():
    print(name, rm)
    print("  Total files:", len(manifest["files"][name]))
    for item in manifest["files"][name]:
        if any(item["path"].lower().endswith(ext) for ext in (".rmd", ".r", ".md", ".txt", ".html")) or "license" in item["path"].lower():
            print(f"    [SCRIPT/DOC] {item['path']} ({item['bytes']} B)")
print("=== CSV SUMMARY ===")
for k, v in sorted(manifest["csvs"].items()):
    print(f"  {k}: rows={v.get('rows')}, subs={v.get('n_subs')} ({v.get('sub_col')}), n_cols={len(v.get('cols',[]))}, err={v.get('read_error')}")
    if v.get("cols"):
        print(f"    cols: {v['cols'][:30]}{' ...' if len(v['cols'])>30 else ''}")
