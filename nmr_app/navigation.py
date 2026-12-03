"""Read-only navigation and bounded acquisition discovery."""
from pathlib import Path
from .discovery import safe_path, child_folders


def browse_path(study, location=None):
    path=Path(location).expanduser() if location else (study.data_root if study.data_root.is_dir() else study.root)
    if not path.is_absolute(): path=study.data_root/path
    path=safe_path(path)
    if not path.is_dir(): raise ValueError('Folder does not exist or cannot be opened.')
    return path


def folder_children(study, location=None):
    folder=browse_path(study,location)
    return [dict(label=path.name,value=str(path)) for path in child_folders(folder)]


def folder_entries(study, location=None):
    folder=browse_path(study,location)
    parent=[dict(label='../',value='..')] if folder.parent!=folder else []
    return parent+folder_children(study,folder)


def samples_in_folder(study, location=None):
    folder=browse_path(study,location)
    study.discover(folder)
    result=[]
    for sid,exp in study.experiments.items():
        sample=Path(study.sample_path(sid))
        if sample.is_relative_to(folder) or folder.is_relative_to(sample): result.append(sid)
    return result


def parent_folder(study, location):
    return str(browse_path(study,location).parent)


def update_selected_paths(selected, visible, checked):
    """Edit only this folder's selections; retain others by their full paths."""
    visible=set(visible)
    checked=list(dict.fromkeys(path for path in checked or [] if path in visible))
    kept=[path for path in selected or [] if path not in visible or path in checked]
    return list(dict.fromkeys(kept+checked))
