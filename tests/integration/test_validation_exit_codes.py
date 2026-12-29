"""Failed output checks must reach the caller as a non-zero exit code (no dataset needed)."""
import importlib.util
import os
import shutil
import subprocess
import sys

import pandas as pd
import pytest

from src.utils.common import p
from src.utils.validation import VALIDATION_FAILED, CheckReport

spec = importlib.util.spec_from_file_location("smoke_runner", p("tests/smoke/run_synthetic_pipeline.py"))
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)


def write_report(path, failed, passed=("some other check",)):
    pd.DataFrame([{"check": n, "status": s, "detail": ""} for names, s in ((passed, "PASS"), (failed, "FAIL"))
                  for n in names]).to_csv(path, index=False)
    return path


@pytest.mark.parametrize("results, code", [([True, True], 0), ([True, False, True], VALIDATION_FAILED), ([], VALIDATION_FAILED)])
def test_report_is_saved_before_the_exit_code_is_returned(tmp_path, results, code):
    report = CheckReport(tmp_path / "checks.csv")
    for i, ok in enumerate(results):
        report.add(f"check {i}", ok)
    with pytest.raises(SystemExit) as e:
        report.finish()
    assert e.value.code == code
    if results:
        assert pd.read_csv(report.path).status.tolist() == ["PASS" if ok else "FAIL" for ok in results]


def test_results_survive_an_unexpected_error_and_old_reports_do_not(tmp_path):
    path = write_report(tmp_path / "checks.csv", failed=[], passed=["old result"])
    report = CheckReport(path)
    assert not path.exists()
    report.add("first", False)                 # the script stops here with an error
    assert pd.read_csv(path).check.tolist() == ["first"]


def stub_project(root, s10_code):
    """The real entry points and settings, with a validation stage that only returns `s10_code`."""
    for d in ["src", "configs"]:
        shutil.copytree(p(d), root / d, ignore=shutil.ignore_patterns("__pycache__"))
    for f in ["run_core.py", "run_all.py"]:
        shutil.copy(p(f), root)
    (root / "scripts").mkdir()
    for f in p("scripts").glob("*.py"):
        (root / "scripts" / f.name).write_text("")
    (root / "scripts/s10_validate_outputs.py").write_text(f"raise SystemExit({s10_code})")
    for f in ["run_optional.py", "run_tests.py"]:
        (root / f).write_text(f"print('{f} was started')")
    return root


@pytest.mark.parametrize("entry, args", [("run_core.py", []), ("run_core.py", ["s10"]), ("run_all.py", [])])
@pytest.mark.parametrize("code", [0, VALIDATION_FAILED])
def test_entry_points_propagate_validation_failures(tmp_path, entry, args, code):
    root = stub_project(tmp_path / "repo", code)
    r = subprocess.run([sys.executable, entry, *args], cwd=root, capture_output=True, text=True,
                       env={**os.environ, "MAKAM_WORKSPACE": str(tmp_path / "ws")})
    assert (r.returncode == 0) == (code == 0), r.stderr
    if code:
        assert "s10_validate_outputs.py (exit code 3)" in r.stderr and "was started" not in r.stdout


def test_smoke_run_accepts_exactly_the_expected_failures(tmp_path):
    report = write_report(tmp_path / "c.csv", smoke.SIZE_CHECKS)
    assert "5 failed as expected" in smoke.check_validation(VALIDATION_FAILED, report)
    for code in (0, 1):                        # failures not signalled, or s10 crashed
        with pytest.raises(ValueError, match="s10 returned"):
            smoke.check_validation(code, report)


@pytest.mark.parametrize("failed, message", [(smoke.SIZE_CHECKS | {"a real problem"}, "a real problem"),
                                             (smoke.SIZE_CHECKS - {"Experiment A n = 2560"}, "Experiment A n = 2560")])
def test_smoke_run_rejects_any_other_result(tmp_path, failed, message):
    with pytest.raises(ValueError, match=message):
        smoke.check_validation(VALIDATION_FAILED, write_report(tmp_path / "c.csv", failed))


def test_validation_script_has_no_exception_for_artificial_data():
    source = p("scripts/s10_validate_outputs.py").read_text(encoding="utf-8")
    assert source.rstrip().endswith("report.finish()")
    assert not any(word in source for word in ("argv", "argparse", "environ", "synthetic"))
