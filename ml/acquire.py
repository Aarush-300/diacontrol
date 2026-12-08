"""Dataset acquisition, local import verification, checksums, and manifests.

Supports:
1. Zenodo record 17380899 (My Seizure Gauge) resumable download or local archive verification.
2. Mendeley Data DOI 10.17632/3hbcscwz44.1 (HUPA-UCM Diabetes Dataset v1) download or local verification.
Generates cryptographic manifests with source terms and member inventories in data/manifests/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_DIR = ROOT / "data" / "manifests"

ZENODO_RECORD_ID = "17380899"
ZENODO_EXPECTED_ARCHIVES = [
    "SeizureTimesOnly.zip",
    "Mayo_1869.zip",
    "Mayo_1110.zip",
    "Mayo_1876.zip",
    "Mayo_1904.zip",
    "Mayo_1927.zip",
    "Mayo_1965.zip",
    "Mayo_1988.zip",
    "Mayo_2002.zip",
]

MENDELEY_DATASET_ID = "3hbcscwz44"
MENDELEY_VERSION = "1"
MENDELEY_DOI = "10.17632/3hbcscwz44.1"


def hash_file(path: Path, algos: tuple[str, ...] = ("sha256", "md5")) -> dict[str, str]:
    hashers = {a: hashlib.new(a) for a in algos}
    with path.open("rb") as fp:
        while True:
            chunk = fp.read(8 * 1024 * 1024)
            if not chunk:
                break
            for h in hashers.values():
                h.update(chunk)
    return {a: h.hexdigest() for a, h in hashers.items()}


def download_resumable(url: str, dest: Path, expected_size: int | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    existing = dest.stat().st_size if dest.exists() else 0
    if expected_size is not None and existing == expected_size:
        return
    req = urllib.request.Request(url)
    if existing > 0:
        req.add_header("Range", f"bytes={existing}-")
    with urllib.request.urlopen(req, timeout=60) as resp:
        mode = "ab" if resp.status == 206 else "wb"
        with dest.open(mode) as out:
            while True:
                buf = resp.read(4 * 1024 * 1024)
                if not buf:
                    break
                out.write(buf)


def fetch_zenodo_metadata(record_id: str = ZENODO_RECORD_ID) -> dict | None:
    url = f"https://zenodo.org/api/records/{record_id}"
    try:
        with urllib.request.urlopen(url, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def fetch_mendeley_metadata() -> dict | None:
    url = f"https://data.mendeley.com/api/datasets/{MENDELEY_DATASET_ID}?version={MENDELEY_VERSION}"
    try:
        with urllib.request.urlopen(url, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def inspect_zip_members(zip_path: Path, limit: int = 250) -> dict:
    with zipfile.ZipFile(zip_path) as zf:
        infos = zf.infolist()
        return {
            "member_count": len(infos),
            "sample_members": [
                {"name": info.filename, "size": info.file_size}
                for info in infos[:limit]
            ],
        }


def find_local_archive(filename: str, raw_dir: Path) -> Path | None:
    candidates = [raw_dir / filename, ROOT / filename]
    for c in candidates:
        if c.exists() and c.is_file():
            return c
    return None


def build_my_seizure_gauge_manifest(verify_remote: bool = False, download_missing: bool = False, quick_hash: bool = False) -> dict:
    raw_dir = ROOT / "data" / "raw" / "my_seizure_gauge" / ZENODO_RECORD_ID
    raw_dir.mkdir(parents=True, exist_ok=True)
    remote_meta = fetch_zenodo_metadata() if (verify_remote or download_missing) else None
    remote_files = {}
    if remote_meta:
        for f in remote_meta.get("files", []):
            remote_files[f["key"]] = f

    if download_missing and remote_files:
        for fname in ZENODO_EXPECTED_ARCHIVES:
            if find_local_archive(fname, raw_dir) is None and fname in remote_files:
                url = remote_files[fname]["links"]["self"]
                print(f"Downloading {fname} from {url} ...")
                download_resumable(url, raw_dir / fname, remote_files[fname].get("size"))

    archives = []
    for fname in ZENODO_EXPECTED_ARCHIVES:
        local_zip = find_local_archive(fname, raw_dir)
        extracted_dir = raw_dir / fname.removesuffix(".zip")
        entry: dict = {
            "filename": fname,
            "zip_path": str(local_zip.relative_to(ROOT)) if local_zip else None,
            "extracted_dir": str(extracted_dir.relative_to(ROOT)) if extracted_dir.exists() else None,
            "present": bool(local_zip or extracted_dir.exists()),
        }
        if local_zip:
            entry["size_bytes"] = local_zip.stat().st_size
            if not quick_hash:
                hashes = hash_file(local_zip, ("sha256", "md5"))
                entry["sha256"] = hashes["sha256"]
                entry["md5"] = hashes["md5"]
                if fname in remote_files:
                    expected_cs = remote_files[fname].get("checksum", "")
                    if expected_cs.startswith("md5:"):
                        entry["remote_md5_match"] = hashes["md5"] == expected_cs.split(":", 1)[1]
            entry["zip_inventory"] = inspect_zip_members(local_zip, limit=50)
        archives.append(entry)

    manifest = {
        "dataset": "My Seizure Gauge",
        "zenodo_record_id": ZENODO_RECORD_ID,
        "source_url": f"https://zenodo.org/records/{ZENODO_RECORD_ID}",
        "reference_paper": "https://pubmed.ncbi.nlm.nih.gov/40411751/",
        "source_license": (remote_meta or {}).get("metadata", {}).get("license", {}).get("id", "Refer to Zenodo record 17380899 terms"),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "archives_expected": len(ZENODO_EXPECTED_ARCHIVES),
        "archives_present": sum(1 for a in archives if a["present"]),
        "archives": archives,
    }
    return manifest


def build_hupa_ucm_manifest(verify_remote: bool = False, quick_hash: bool = False) -> dict:
    raw_dir = ROOT / "data" / "raw" / "hupa_ucm" / "v1"
    raw_dir.mkdir(parents=True, exist_ok=True)
    remote_meta = fetch_mendeley_metadata() if verify_remote else None
    local_zip = find_local_archive("HUPA-UCM Diabetes Dataset.zip", raw_dir)
    extracted = raw_dir / "HUPA-UCM Diabetes Dataset"

    entry: dict = {
        "zip_path": str(local_zip.relative_to(ROOT)) if local_zip else None,
        "extracted_dir": str(extracted.relative_to(ROOT)) if extracted.exists() else None,
        "present": bool(local_zip or extracted.exists()),
    }
    if local_zip:
        entry["size_bytes"] = local_zip.stat().st_size
        if not quick_hash:
            hashes = hash_file(local_zip, ("sha256", "md5"))
            entry["sha256"] = hashes["sha256"]
            entry["md5"] = hashes["md5"]
        entry["zip_inventory"] = inspect_zip_members(local_zip, limit=60)

    preprocessed_files = sorted((extracted / "Preprocessed").glob("*.csv")) if (extracted / "Preprocessed").exists() else []
    raw_participants = sorted(p.name for p in (extracted / "Raw_Data").iterdir() if p.is_dir()) if (extracted / "Raw_Data").exists() else []

    return {
        "dataset": "HUPA-UCM Diabetes Dataset",
        "version": MENDELEY_VERSION,
        "doi": MENDELEY_DOI,
        "source_url": f"https://data.mendeley.com/datasets/{MENDELEY_DATASET_ID}/{MENDELEY_VERSION}",
        "reference_paper": "https://pubmed.ncbi.nlm.nih.gov/38948410/",
        "license": "CC BY 4.0",
        "attribution": "HUPA-UCM Diabetes Dataset, Mendeley Data, V1, DOI: 10.17632/3hbcscwz44.1 (CC BY 4.0).",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "archive": entry,
        "preprocessed_participant_count": len(preprocessed_files),
        "raw_participant_ids": raw_participants,
        "remote_metadata_checked": remote_meta is not None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify/acquire official datasets and emit manifests.")
    parser.add_argument("--verify-remote", action="store_true", help="Query Zenodo/Mendeley metadata APIs")
    parser.add_argument("--download-missing", action="store_true", help="Resumably download missing Zenodo archives")
    parser.add_argument("--quick-hash", action="store_true", help="Skip 40GB SHA256/MD5 pass for fast manifest")
    args = parser.parse_args()

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    msg_manifest = build_my_seizure_gauge_manifest(
        verify_remote=args.verify_remote,
        download_missing=args.download_missing,
        quick_hash=args.quick_hash,
    )
    hupa_manifest = build_hupa_ucm_manifest(
        verify_remote=args.verify_remote,
        quick_hash=args.quick_hash,
    )
    (MANIFEST_DIR / "my_seizure_gauge_manifest.json").write_text(
        json.dumps(msg_manifest, indent=2), encoding="utf-8"
    )
    (MANIFEST_DIR / "hupa_ucm_manifest.json").write_text(
        json.dumps(hupa_manifest, indent=2), encoding="utf-8"
    )
    print(f"My Seizure Gauge: {msg_manifest['archives_present']}/{msg_manifest['archives_expected']} archives present.")
    print(f"HUPA-UCM v1: present={hupa_manifest['archive']['present']}, raw_participants={len(hupa_manifest['raw_participant_ids'])}")


if __name__ == "__main__":
    main()
