"""Sets the `status` column of governance/traceability_matrix.csv honestly:
'done' only if every artifact file and evidence file named in the row exists, else 'missing: <file>'.
Files in a cell are separated by ';'. Run again after the pipeline writes its reports.
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MATRIX = ROOT / "governance" / "traceability_matrix.csv"


def missing_files(row):
    """List the files named in artifact_path / evidence_path that do not exist."""
    out = []
    for col in ("artifact_path", "evidence_path"):
        for f in filter(None, (x.strip() for x in row[col].split(";"))):
            if not (ROOT / f).exists():
                out.append(f)
    return out


def main():
    with open(MATRIX, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        miss = missing_files(r)
        r["status"] = "done" if not miss else "missing: " + "; ".join(miss)
    with open(MATRIX, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    bad = [r["nist_id"] for r in rows if r["status"] != "done"]
    print(f"{len(rows) - len(bad)}/{len(rows)} rows done", ("- NOT done: " + ", ".join(bad)) if bad else "")


if __name__ == "__main__":
    main()
