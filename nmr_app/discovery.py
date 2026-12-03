"""Bounded, read-only discovery of Bruker 1D proton acquisitions."""
from pathlib import Path

import nmrglue as ng


def safe_path(value):
    """Reject excluded components before inspecting or resolving any target."""
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError('Choose an absolute folder path.')
    if any(part == '..' or part.casefold() == 'backup' or part.startswith('.')
           for part in path.parts[1:]):
        raise ValueError('Hidden and backup folders are not browsed.')
    current = Path(path.anchor)
    for part in path.parts[1:]:
        current = current / part
        if current.is_symlink():
            raise ValueError('Linked files and folders are not browsed.')
    return path


def child_folders(folder):
    result = []
    for path in sorted(folder.iterdir(), key=lambda item: item.name.casefold()):
        if path.name.startswith('.') or path.name.casefold() == 'backup':
            continue
        try:
            if not path.is_symlink() and path.is_dir():
                result.append(path)
        except OSError:
            continue
    return result


def acquisition_parameters(folder):
    folder = safe_path(folder)
    for name in ('fid', 'acqus'):
        path = safe_path(folder / name)
        if not path.is_file():
            raise ValueError('A Bruker acquisition needs both fid and acqus files.')
    parameters = ng.bruker.read_jcamp(str(folder / 'acqus'))
    if parameters.get('PARMODE') != 0:
        raise ValueError('Only 1D Bruker acquisitions (PARMODE=0) are supported.')
    if str(parameters.get('NUC1', '')).strip('<> ') not in ('1H', 'H1'):
        raise ValueError('Only proton acquisitions (NUC1=1H) are supported.')
    return parameters


def find_acquisitions(folder, max_depth=2, max_folders=500):
    """Inspect the chosen directory plus at most two levels of children.

    Broad navigation roots (the home directory and filesystem root) are never
    recursively searched. The caller returns diagnostics for skipped datasets.
    """
    folder = safe_path(folder)
    if not folder.is_dir():
        raise ValueError('Folder does not exist or cannot be opened.')
    if not isinstance(max_depth, int) or not 0 <= max_depth <= 2:
        raise ValueError('Discovery depth must be between zero and two.')
    depth_limit = 0 if folder in (Path(folder.anchor), Path.home()) else max_depth
    pending = [(folder, 0)]
    acquisitions, visited, messages = [], [], []
    while pending and len(visited) < max_folders:
        current, depth = pending.pop(0)
        visited.append(current)
        try:
            # Do not follow even a fid/acqus symlink to establish file type.
            raw = safe_path(current / 'fid')
            acqus = safe_path(current / 'acqus')
            if raw.is_file() and acqus.is_file():
                acquisitions.append(current)
                continue
            if depth < depth_limit:
                pending.extend((child, depth + 1) for child in child_folders(current)
                               if child.name != 'pdata')
        except (OSError, ValueError) as error:
            messages.append(f'{current}: {error}')
    if pending:
        messages.append(f'Discovery stopped after {max_folders} folders; open a more specific folder.')
    return acquisitions, visited, messages
