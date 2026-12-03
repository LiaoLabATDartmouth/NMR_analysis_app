"""Installer guardrails protect existing environments and constrain the runtime."""
import importlib.util
from pathlib import Path

import pytest


def installer_module():
    source = Path(__file__).resolve().parents[1] / "setup_env.py"
    spec = importlib.util.spec_from_file_location("nmr_setup", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("version", [(3, 12), (3, 13)])
def test_supported_macos_runtime(version):
    installer_module().validate_runtime(version, "Darwin", "14.0")


@pytest.mark.parametrize("version,system,release", [
    ((3, 11), "Darwin", "14.0"),
    ((3, 14), "Darwin", "14.0"),
    ((3, 12), "Darwin", "13.7"),
    ((3, 12), "Darwin", ""),
    ((3, 12), "Linux", ""),
])
def test_unsupported_runtime_has_actionable_error(version, system, release):
    setup = installer_module()
    with pytest.raises(setup.SetupError, match="macOS|Python"):
        setup.validate_runtime(version, system, release)


def test_incomplete_environment_is_not_replaced_or_cleared(tmp_path):
    setup = installer_module()
    environment = tmp_path / ".venv"
    environment.mkdir()
    sentinel = environment / "existing-work.txt"
    sentinel.write_text("keep this")
    with pytest.raises(setup.SetupError, match="left unchanged"):
        setup.validate_environment(environment)
    assert sentinel.read_text() == "keep this"


def test_environment_with_system_packages_is_refused(tmp_path):
    setup = installer_module()
    environment = tmp_path / ".venv"
    (environment / "bin").mkdir(parents=True)
    (environment / "bin" / "python").write_text("not executed")
    (environment / "pyvenv.cfg").write_text("include-system-site-packages = true\n")
    with pytest.raises(setup.SetupError, match="not isolated"):
        setup.validate_environment(environment)
