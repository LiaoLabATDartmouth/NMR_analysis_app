#!/bin/sh
# Finder launcher: paths are quoted so the extracted folder can contain spaces.
set -u

pause_before_exit() {
    if [ -t 0 ]; then
        printf '\nPress Return to close this window. '
        read -r answer || true
    fi
}

script_dir=$(CDPATH= cd "$(dirname "$0")" && pwd -P) || exit 1
python_binary=""
for version in 3.12 3.13; do
    on_path=$(command -v "python$version" 2>/dev/null || true)
    for candidate in "$on_path" "/Library/Frameworks/Python.framework/Versions/$version/bin/python$version" "/opt/homebrew/bin/python$version" "/usr/local/bin/python$version"; do
        if [ -n "$candidate" ] && [ -x "$candidate" ] && "$candidate" -I -c 'import sys; sys.exit(sys.version_info[:2] not in ((3,12),(3,13)))' 2>/dev/null; then
            python_binary=$candidate
            break
        fi
    done
    [ -z "$python_binary" ] || break
done
if [ -z "$python_binary" ]; then
    candidate=$(command -v python3 2>/dev/null || true)
    if [ -n "$candidate" ] && [ -x "$candidate" ] && "$candidate" -I -c 'import sys; sys.exit(sys.version_info[:2] not in ((3,12),(3,13)))' 2>/dev/null; then
        python_binary=$candidate
    fi
fi
if [ -z "$python_binary" ]; then
    printf '%s\n' 'Python 3.12 is recommended; Python 3.13 is also supported.' 'Install Python from https://www.python.org/downloads/macos/,' 'then open Install NMR App.command again.' >&2
    pause_before_exit
    exit 1
fi

printf 'Using %s\n' "$python_binary"
"$python_binary" -I "$script_dir/setup_env.py" "$@"
status=$?
if [ "$status" -ne 0 ]; then
    printf '\nInstallation failed. Review the error above before trying again.\n' >&2
fi
pause_before_exit
exit "$status"
