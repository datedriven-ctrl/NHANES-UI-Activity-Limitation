"""
Download official NHANES raw SAS transport (.xpt) files for all 17 selected modules
across 7 non-overlapping survey cycles (2007-2016, 2017-March 2020, August 2021-August 2023).

Output directory structure:
    code/dataset/official_raw/
        2007-2008_E/
        2009-2010_F/
        2011-2012_G/
        2013-2014_H/
        2015-2016_I/
        2017-2020_P/
        2021-2023_L/
        download_manifest.csv
"""

from __future__ import annotations

import csv
import hashlib
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT = PROJECT_ROOT / "code" / "dataset" / "official_raw"

CYCLES: List[Dict[str, str]] = [
    {"folder": "2007-2008_E", "year": "2007", "mode": "suffix", "tag": "_E", "cohort": "Dev_2007_2016"},
    {"folder": "2009-2010_F", "year": "2009", "mode": "suffix", "tag": "_F", "cohort": "Dev_2007_2016"},
    {"folder": "2011-2012_G", "year": "2011", "mode": "suffix", "tag": "_G", "cohort": "Dev_2007_2016"},
    {"folder": "2013-2014_H", "year": "2013", "mode": "suffix", "tag": "_H", "cohort": "Dev_2007_2016"},
    {"folder": "2015-2016_I", "year": "2015", "mode": "suffix", "tag": "_I", "cohort": "Dev_2007_2016"},
    {"folder": "2017-2020_P", "year": "2017", "mode": "prefix", "tag": "P_", "cohort": "Val1_2017_2020"},
    {"folder": "2021-2023_L", "year": "2021", "mode": "suffix", "tag": "_L", "cohort": "Val2_2021_2023"},
]

MODULES: List[Tuple[str, str]] = [
    # Core 13 clinical/questionnaire/exam modules
    ("DEMO", "Core_Demographics"),
    ("KIQ_U", "Core_Urology"),
    ("BMX", "Core_Anthropometry"),
    ("DPQ", "Core_Depression"),
    ("HUQ", "Core_HealthUtilization"),
    ("PAQ", "Core_PhysicalActivity"),
    ("SLQ", "Core_Sleep"),
    ("SMQ", "Core_Smoking"),
    ("ALQ", "Core_Alcohol"),
    ("MCQ", "Core_MedicalConditions"),
    ("DIQ", "Core_Diabetes"),
    ("BPQ", "Core_BloodPressure"),
    ("RXQ_RX", "Core_PrescriptionMeds"),
    # Optional 4 routine laboratory modules
    ("BIOPRO", "Lab_Biochemistry"),
    ("CBC", "Lab_CompleteBloodCount"),
    ("GHB", "Lab_Glycohemoglobin"),
    ("ALB_CR", "Lab_UrineAlbuminCreatinine"),
]

XPT_MAGIC = b"HEADER RECORD*******LIBRARY HEADER RECORD"
BASE_URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{filename}"
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) NHANES-Research-Downloader/1.0"


def build_filename(module: str, mode: str, tag: str) -> str:
    if mode == "prefix":
        return f"{tag}{module}.xpt"
    return f"{module}{tag}.xpt"


def verify_xpt(path: Path) -> Tuple[bool, str]:
    if not path.exists() or path.stat().st_size == 0:
        return False, "empty_or_missing"
    with path.open("rb") as f:
        header = f.read(len(XPT_MAGIC))
    if header != XPT_MAGIC:
        return False, f"invalid_xpt_header:{header[:32]!r}"
    return True, "ok"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_one(task: Dict[str, str], retries: int = 3) -> Dict[str, str]:
    folder_path = RAW_ROOT / task["folder"]
    folder_path.mkdir(parents=True, exist_ok=True)
    out_path = folder_path / task["filename"]
    url = task["url"]

    # Skip if already downloaded and valid XPT
    if out_path.exists():
        ok, _ = verify_xpt(out_path)
        if ok:
            return {
                **task,
                "local_path": str(out_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "size_bytes": str(out_path.stat().st_size),
                "sha256": sha256_file(out_path),
                "status": "SKIPPED_VALID",
                "error": "",
                "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
            }

    last_err = ""
    for attempt in range(1, retries + 1):
        tmp_path = out_path.with_suffix(".xpt.part")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as resp:
                expected_len = resp.headers.get("Content-Length")
                with tmp_path.open("wb") as out_f:
                    while True:
                        chunk = resp.read(256 * 1024)
                        if not chunk:
                            break
                        out_f.write(chunk)

            if expected_len is not None and tmp_path.stat().st_size != int(expected_len):
                raise IOError(
                    f"Incomplete download: got {tmp_path.stat().st_size}, expected {expected_len}"
                )

            ok, reason = verify_xpt(tmp_path)
            if not ok:
                raise ValueError(f"Invalid XPT file: {reason}")

            tmp_path.replace(out_path)
            return {
                **task,
                "local_path": str(out_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "size_bytes": str(out_path.stat().st_size),
                "sha256": sha256_file(out_path),
                "status": "DOWNLOADED",
                "error": "",
                "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
            }
        except Exception as exc:
            last_err = f"attempt {attempt}: {exc}"
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(1.5 * attempt)

    return {
        **task,
        "local_path": str(out_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "size_bytes": "0",
        "sha256": "",
        "status": "FAILED",
        "error": last_err,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def main() -> None:
    RAW_ROOT.mkdir(parents=True, exist_ok=True)

    tasks: List[Dict[str, str]] = []
    for cyc in CYCLES:
        for module, category in MODULES:
            fname = build_filename(module, cyc["mode"], cyc["tag"])
            url = BASE_URL.format(year=cyc["year"], filename=fname)
            tasks.append(
                {
                    "cohort": cyc["cohort"],
                    "folder": cyc["folder"],
                    "year": cyc["year"],
                    "module": module,
                    "category": category,
                    "filename": fname,
                    "url": url,
                }
            )

    print(f"Starting download of {len(tasks)} NHANES .xpt files into: {RAW_ROOT}")
    results: List[Dict[str, str]] = []
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=6) as executor:
        future_map = {executor.submit(download_one, t): t for t in tasks}
        completed = 0
        for fut in as_completed(future_map):
            res = fut.result()
            results.append(res)
            completed += 1
            if res["status"] == "FAILED":
                print(f"  [FAIL] {res['folder']}/{res['filename']} -> {res['error']}")
            elif completed % 20 == 0 or completed == len(tasks):
                print(f"  Progress: {completed}/{len(tasks)} files processed...")

    # Sort deterministically by cycle order and module order
    cycle_order = {c["folder"]: i for i, c in enumerate(CYCLES)}
    mod_order = {m[0]: i for i, m in enumerate(MODULES)}
    results.sort(key=lambda r: (cycle_order[r["folder"]], mod_order[r["module"]]))

    manifest_path = RAW_ROOT / "download_manifest.csv"
    fieldnames = [
        "cohort",
        "folder",
        "year",
        "module",
        "category",
        "filename",
        "local_path",
        "size_bytes",
        "sha256",
        "status",
        "error",
        "url",
        "downloaded_at_utc",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    elapsed = time.time() - t0
    ok_rows = [r for r in results if r["status"] in ("DOWNLOADED", "SKIPPED_VALID")]
    fail_rows = [r for r in results if r["status"] == "FAILED"]
    total_mb = sum(int(r["size_bytes"]) for r in ok_rows) / (1024 * 1024)

    print("\n=== Download Summary ===")
    for cyc in CYCLES:
        sub = [r for r in results if r["folder"] == cyc["folder"]]
        sub_ok = sum(1 for r in sub if r["status"] in ("DOWNLOADED", "SKIPPED_VALID"))
        sub_mb = sum(int(r["size_bytes"]) for r in sub) / (1024 * 1024)
        print(f"  {cyc['folder']:<14} | {sub_ok:2d}/{len(sub):2d} OK | {sub_mb:7.2f} MB")

    print(f"\nTotal: {len(ok_rows)}/{len(results)} valid XPT files | {total_mb:.2f} MB | {elapsed:.1f}s")
    print(f"Manifest saved to: {manifest_path}")

    if fail_rows:
        print("\nFailed files:")
        for r in fail_rows:
            print(f"  - {r['folder']}/{r['filename']}: {r['error']}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
