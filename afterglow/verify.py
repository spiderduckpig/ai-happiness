"""Check archive integrity and CPU tests. Optionally reproduce every aggregate CSV in memory."""

import argparse
import csv
import hashlib
import io
import math
import unittest
from pathlib import Path
from unittest.mock import patch

import analyze
import test_analysis

ROOT = Path(__file__).resolve().parent


def integrity():
    counts = []
    for file in ("PLANS.sha256", "ARCHIVE.sha256"):
        entries = (ROOT / file).read_text(encoding="utf8").splitlines()
        for line in entries:
            sha, relative = line.split("  ", 1)
            target = (ROOT / relative).resolve()
            if ROOT not in target.parents or not target.is_file():
                raise ValueError(f"Missing or external file {relative}")
            if hashlib.sha256(target.read_bytes()).hexdigest() != sha:
                raise ValueError(f"Content changed in {relative}")
        counts.append(len(entries))
    print(f"All {counts[0]} plans and {counts[1]} archive files match their SHA-256 lists.")


def compare():
    seen = set()
    close = set()

    def compare_csv(file, rows):
        seen.add(file.name)
        text = io.StringIO(newline="")
        writer = csv.DictWriter(text, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        if text.getvalue().encode("utf8") == file.read_bytes():
            return
        # Libm can vary in the final bit across operating systems.
        close.add(file.name)
        text.seek(0)
        with file.open(encoding="utf8", newline="") as handle:
            for expected, actual in zip(csv.reader(handle), csv.reader(text), strict=True):
                for a, b in zip(expected, actual, strict=True):
                    if a != b and not math.isclose(
                        float(a), float(b), rel_tol=1e-12, abs_tol=1e-12
                    ):
                        raise ValueError(f"Computed {file.name} differs from archive: {a} vs {b}")

    with patch.object(analyze, "save", compare_csv):
        analyze.main(ROOT / "data", ("q4", "q06", "olmo"), False)
    expected = {p.name for p in (ROOT / "data").glob("*.csv")}
    if not seen == expected:
        raise ValueError(f"Summaries not matched: {seen ^ expected}")
    print(f"Reproduced {len(seen) - len(close)} CSVs byte for byte and {len(close)} within 1e-12.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions are required for the audit.")
    integrity()
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_analysis)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)
    if args.recompute:
        compare()
