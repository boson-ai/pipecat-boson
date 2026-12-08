# ruff: noqa: CPY001
from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

from pipecat_boson import __version__


def test_package_version_matches_project_metadata():
    pyproject = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())

    assert __version__ == pyproject["project"]["version"]


def test_package_depends_on_supported_pipecat_runtime():
    pyproject = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())

    assert "pipecat-ai>=1.4.0,<1.18" in pyproject["project"]["dependencies"]
    assert "pipecat-ai[runner,webrtc]>=1.4.0,<1.18" in pyproject["project"]["optional-dependencies"]["webrtc"]


def test_manifest_declares_existing_community_integration_files():
    repo_root = Path(__file__).parents[1]
    manifest = (repo_root / "MANIFEST.in").read_text()

    assert "include CHANGELOG.md" in manifest
    assert "recursive-include examples *.py" in manifest

    assert (repo_root / "CHANGELOG.md").is_file()
    assert (repo_root / "examples/pipecat_boson_realtime_agent.py").is_file()
    assert (repo_root / "examples/pipecat_boson_tts_agent.py").is_file()


def test_importing_the_service_raises_no_deprecation_warning_from_this_package():
    # Pipecat warns once per process, when the deprecated module is first imported, so check in a fresh one.
    code = (
        "import warnings\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    warnings.simplefilter('always')\n"
        "    import pipecat_boson.realtime.append_relay, pipecat_boson.realtime.llm, pipecat_boson.tts\n"
        "print([f'{w.filename}: {w.message}' for w in caught\n"
        "       if issubclass(w.category, DeprecationWarning) and 'pipecat_boson' in w.filename])\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=Path(__file__).parents[1]
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == "[]"
