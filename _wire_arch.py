from __future__ import annotations

import pathlib
import subprocess
import sys

cc_p = pathlib.Path("strategies/05_hybrid_cascade/cascade_classifier.py")
lines = cc_p.read_text(encoding="utf-8-sig").splitlines(keepends=True)

# Print context around ARCHIVE_EXTS or Archives_Compressed in classify / fastpath methods
for idx, line in enumerate(lines):
    if idx > 200 and ("ARCHIVE_EXTS" in line or "Archives_Compressed" in line):
        start = max(0, idx - 6)
        end = min(len(lines), idx + 14)
        print(f"--- Context around line {idx + 1} ---")
        for j in range(start, end):
            print(f"{j + 1}: {lines[j].rstrip()}")
        print("----------------------------------")

# Wire _infer_archive_subcategory into any archive fastpath block after line 200
changed = False
for idx in range(200, len(lines)):
    if "ARCHIVE_EXTS" in lines[idx] or ("Archives_Compressed" in lines[idx] and "fastpath" in "".join(lines[max(0, idx - 4) : min(len(lines), idx + 12)])):
        block_end = min(len(lines), idx + 15)
        for j in range(idx, block_end):
            ln = lines[j]
            if "subcategory:" in ln and "_infer_archive_subcategory" not in ln:
                for token in ('"subcategory:Backup_Other"', "'subcategory:Backup_Other'", '"subcategory:Archive"', "'subcategory:Archive'"):
                    if token in ln:
                        lines[j] = ln.replace(token, 'f"subcategory:{self._infer_archive_subcategory(record.name)}"')
                        changed = True
                        print(f"Wired _infer_archive_subcategory at line {j + 1}.")
            elif "Archives_Compressed" in ln and "subcategory:" not in ln and "_infer_archive_subcategory" not in "".join(lines[idx:block_end]):
                # Also check if a variable holds subcategory in this fastpath block
                pass

if changed:
    cc_p.write_text("".join(lines), encoding="utf-8")
    print("Saved cascade_classifier.py.\n")
else:
    print("No literal subcategory tag matched in archive fastpath window; inspect printout above.\n")

res = subprocess.run([sys.executable, "-m", "pytest", "-v", "tests/"])
sys.exit(res.returncode)