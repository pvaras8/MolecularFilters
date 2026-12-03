import subprocess
import sys


def test_cli_returns_nonzero_for_missing_input(tmp_path):
    result = subprocess.run(
        [sys.executable, "run_filters.py", "--input-csv", str(tmp_path / "missing.csv"),
         "--output-csv", str(tmp_path / "out.csv")],
        capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "Input CSV not found" in result.stderr
