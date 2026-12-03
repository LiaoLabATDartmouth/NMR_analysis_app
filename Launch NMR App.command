#!/bin/sh
set -u

pause_before_exit() {
    if [ -t 0 ]; then
        printf '\nPress Return to close this window. '
        read -r answer || true
    fi
}

script_dir=$(CDPATH= cd "$(dirname "$0")" && pwd -P) || exit 1
python_binary="$script_dir/.venv/bin/python"
if [ ! -x "$python_binary" ]; then
    printf '%s\n' 'The application has not been installed in this folder.' 'Open Install NMR App.command first, then launch the app again.' >&2
    pause_before_exit
    exit 1
fi

printf '%s\n' 'Starting NMR App. Keep this Terminal window open while using the browser.' 'Press Control-C here to stop the app.'
"$python_binary" -I -m nmr_app --root "$script_dir" "$@"
status=$?
if [ "$status" -ne 0 ] && [ "$status" -ne 130 ]; then
    printf '\nThe app did not start or stopped with an error. Review the message above.\n' >&2
    printf '%s\n' 'If this folder was moved or the installation is incomplete, open Install NMR App.command again.' >&2
fi
pause_before_exit
exit "$status"
