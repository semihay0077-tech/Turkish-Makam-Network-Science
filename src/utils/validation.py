"""Collects named PASS/FAIL checks and turns them into a saved report and an exit code."""
import sys
from pathlib import Path

import pandas as pd

# Distinct from 1, the exit code of an ordinary Python error.
VALIDATION_FAILED = 3


class CheckReport:
    """The report is rewritten after every check, so it is complete up to an unexpected error."""

    def __init__(self, path):
        self.path = Path(path)
        self.checks = []
        self.path.unlink(missing_ok=True)      # never leave the report of an earlier run behind

    def add(self, name, ok, detail=""):
        self.checks.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": str(detail)[:300]})
        pd.DataFrame(self.checks).to_csv(self.path, index=False)

    def finish(self):
        """Print the report and exit: 0 if every check passed, VALIDATION_FAILED otherwise."""
        out = pd.DataFrame(self.checks, columns=["check", "status", "detail"])
        failed = out[out.status == "FAIL"].check.tolist()
        print(out.to_string())
        print("FAIL:", len(failed), flush=True)
        if failed or out.empty:
            print(f"Output validation failed: {failed or 'no checks were run'}. See {self.path}", file=sys.stderr)
            sys.exit(VALIDATION_FAILED)
        sys.exit(0)
