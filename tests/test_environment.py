"""The installed libraries match the lock file (constraints.txt).

Results are only comparable when they come from the same library versions; this test
makes drift visible instead of silent. To change a version on purpose, update
constraints.txt (see its header) and run the full checks.
"""

import json

import pytest

from opsmind.evaluation.provenance import CONSTRAINTS_FILE, lock_status


def test_installed_packages_match_constraints():
    status = lock_status()
    assert status["file"] == "constraints.txt", f"missing {CONSTRAINTS_FILE}"
    assert status["differs"] == {}, (
        "Installed versions differ from constraints.txt: "
        + json.dumps(status["differs"])
        + '. Reinstall with: python -m pip install -e ".[dev]" -c constraints.txt'
    )


def test_lock_status_reports_drift_and_skips_what_does_not_apply(tmp_path):
    import numpy

    lock = tmp_path / "constraints.txt"
    lock.write_text(
        "# comment\n"
        "numpy==0.0.1\n"
        "not-a-real-package-xyz==1.0\n"
        'pytest==0.0.1 ; sys_platform == "no-such-platform"\n'
    )
    status = lock_status(lock)
    assert status["differs"] == {"numpy": {"pinned": "0.0.1", "installed": numpy.__version__}}


def test_a_pin_must_be_exact(tmp_path):
    lock = tmp_path / "constraints.txt"
    lock.write_text("numpy>=2.0\n")
    with pytest.raises(ValueError, match="exact version"):
        lock_status(lock)


def test_without_a_lock_file_the_record_says_so(tmp_path):
    assert lock_status(tmp_path / "missing.txt") == {"file": None}
