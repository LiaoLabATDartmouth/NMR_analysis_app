#!/usr/bin/env python3
"""Install the macOS application into an isolated environment beside this file."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys
import venv


SUPPORTED_PYTHON = ((3, 12), (3, 13))
MINIMUM_MACOS = (14, 0)


class SetupError(RuntimeError):
    """An installation problem with an actionable explanation."""


def validate_runtime(version=None, system=None, mac_version=None):
    version = tuple(sys.version_info[:2] if version is None else version)
    system = platform.system() if system is None else system
    mac_version = platform.mac_ver()[0] if mac_version is None else mac_version
    if system != "Darwin":
        raise SetupError("These launchers support macOS. Use a Mac running macOS 14 or newer.")
    try:
        release = tuple(int(part) for part in mac_version.split(".")[:2])
        release = release + (0,) * (2 - len(release))
    except (ValueError, AttributeError):
        raise SetupError("Could not determine the macOS version; macOS 14 or newer is required.") from None
    if release < MINIMUM_MACOS:
        raise SetupError("macOS 14 or newer is required by this application's numerical packages.")
    if version not in SUPPORTED_PYTHON:
        raise SetupError(
            "Install Python 3.12 (recommended) or 3.13 from https://www.python.org/downloads/macos/, "
            "then reopen Install NMR App.command."
        )


def environment_python(environment):
    return Path(environment) / "bin" / "python"


def validate_environment(environment):
    """Refuse incompatible environments without deleting or replacing them."""
    environment = Path(environment)
    python = environment_python(environment)
    config = environment / "pyvenv.cfg"
    repair = (
        f"The existing environment at {environment} was left unchanged. "
        "Move or rename the .venv folder, then run Install NMR App.command again."
    )
    if environment.is_symlink():
        raise SetupError("The .venv folder must not be a symbolic link. " + repair)
    if not python.is_file() or not config.is_file():
        raise SetupError("The existing .venv is incomplete. " + repair)
    values = {}
    for line in config.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition("=")
        if separator:
            values[key.strip().lower()] = value.strip().lower()
    if values.get("include-system-site-packages") != "false":
        raise SetupError("The existing .venv is not isolated from system packages. " + repair)
    probe = (
        "import json,sys; print(json.dumps({'version':list(sys.version_info[:2]),"
        "'prefix':sys.prefix,'base_prefix':sys.base_prefix}))"
    )
    try:
        completed = subprocess.run([str(python), "-I", "-c", probe],
                                   check=True, capture_output=True, text=True)
        info = json.loads(completed.stdout)
        compatible = (
            tuple(info["version"]) in SUPPORTED_PYTHON
            and Path(info["prefix"]).resolve() == environment.resolve()
            and Path(info["prefix"]).resolve() != Path(info["base_prefix"]).resolve()
        )
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError, TypeError):
        raise SetupError("The existing .venv could not run its Python interpreter. " + repair) from None
    if not compatible:
        raise SetupError("The existing .venv uses an unsupported Python or belongs to another folder. " + repair)
    return python


def install(root, dev=False):
    validate_runtime()
    root = Path(root).resolve()
    constraints = root / "requirements-lock.txt"
    if not (root / "pyproject.toml").is_file() or not constraints.is_file():
        raise SetupError("Application files are missing. Extract the complete downloaded ZIP and try again.")
    environment = root / ".venv"
    if environment.exists() or environment.is_symlink():
        print("Checking the existing isolated environment...", flush=True)
        python = validate_environment(environment)
    else:
        print(f"Creating an isolated Python environment in {environment}", flush=True)
        venv.EnvBuilder(with_pip=True, system_site_packages=False, clear=False).create(environment)
        python = validate_environment(environment)
    project = str(root) + ("[test]" if dev else "")
    print("Installing the application and its pinned dependencies. Internet access is required.", flush=True)
    subprocess.run([str(python), "-I", "-m", "pip", "install", "--constraint", str(constraints),
                    project], cwd=root, check=True)
    subprocess.run([str(python), "-I", "-m", "pip", "check"], cwd=root, check=True)
    print("\nInstallation complete. Open Launch NMR App.command to start the application.", flush=True)
    return python


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", action="store_true", help="also install the synthetic regression test dependencies")
    options = parser.parse_args(argv)
    try:
        install(Path(__file__).resolve().parent, dev=options.dev)
    except (SetupError, OSError, subprocess.CalledProcessError) as error:
        print(f"\nInstallation did not finish: {error}", file=sys.stderr)
        print("Keep this window open to review the error above. Your NMR data were not changed.", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInstallation cancelled. Run Install NMR App.command to try again.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
