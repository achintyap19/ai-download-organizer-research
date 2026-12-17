import csv
import hashlib
import shutil
from pathlib import Path

USER_DOWNLOADS = Path(r"C:\Users\achin\Downloads")
TARGET_DIR = Path("datasets/real_wild_downloads")
MAX_BYTES = 100 * 1024 * 1024  # Skip >100 MB installers during harvest

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()

def load_all_prior_files() -> tuple[set[str], set[str]]:
    known_hashes, known_names = set(), set()

    # 1. Scan any existing dataset folders (e.g., sandbox_raw, raw, ground_truth folders)
    for folder in Path("datasets").iterdir():
        if not folder.is_dir():
            continue
        if folder.name in {"real_wild_downloads", "unseen_base_200", "unseen_stream_20", "__pycache__"}:
            continue
        for p in folder.rglob("*"):
            if p.is_file():
                known_names.add(p.name.strip().lower())
                if p.stat().st_size <= MAX_BYTES:
                    known_hashes.add(sha256_file(p))

    # 2. Also read all prior CSV manifests in datasets/
    for csv_path in Path("datasets").glob("*.csv"):
        if "real_wild" in csv_path.name:
            continue
        with csv_path.open("r", encoding="utf-8", errors="ignore") as f:
            for row in csv.DictReader(f):
                if row.get("sha256"):
                    known_hashes.add(row["sha256"].strip().lower())
                if row.get("filename"):
                    known_names.add(row["filename"].strip().lower())

    return known_hashes, known_names

def main() -> None:
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    known_hashes, known_names = load_all_prior_files()
    print(f"Loaded {len(known_names)} prior filenames and {len(known_hashes)} prior SHA-256 hashes for strict exclusion.")

    seen_new = set()
    copied = skipped_old = skipped_dup = skipped_large = 0

    for p in sorted(USER_DOWNLOADS.iterdir()):
        if not p.is_file() or p.stat().st_size == 0:
            continue
        if p.name.lower() in {"desktop.ini", "thumbs.db"} or p.suffix.lower() in {".tmp", ".crdownload", ".part"}:
            continue
        if p.stat().st_size > MAX_BYTES:
            skipped_large += 1
            continue
        if p.name.strip().lower() in known_names:
            skipped_old += 1
            continue

        digest = sha256_file(p)
        if digest in known_hashes:
            skipped_old += 1
            continue
        if digest in seen_new:
            skipped_dup += 1
            continue

        seen_new.add(digest)
        shutil.copy2(p, TARGET_DIR / p.name)
        copied += 1

    print(f"Copied {copied} genuinely untouched, unique files -> {TARGET_DIR}")
    print(f"Excluded: {skipped_old} overlap with prior datasets | {skipped_dup} exact dups | {skipped_large} >100MB")

if __name__ == "__main__":
    main()
