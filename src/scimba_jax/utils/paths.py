"""Path and file utilities for scimba_torch.

Defaults to saving in the user's home directory under the hidden folder
:code:`.scimba/scimba_jax`.
"""

from __future__ import annotations

import os
from pathlib import Path

# Constants
FOLDER_FOR_SAVED_PROJECTORS = ".scimba/scimba_jax"
DEFAULT_PATH_FOR_SAVING = os.path.expanduser("~")  # Save in the use home directory


def _get_folder_for_save(
    parent_path: str,
    folder_name: str,
) -> str:
    """Get the folder path for saving pytree."""
    # print("parent_path: ", parent_path)
    # print("folder_name: ", folder_name)
    # print("folder_for_save: ", os.path.join(parent_path, folder_name))
    return os.path.join(parent_path, folder_name)


def _get_dirname_from_scriptname(scriptname: str, postfix: str = "") -> str:
    """Get the dirname of the currently running script."""
    script_path = Path(scriptname)
    filename = script_path.stem
    if len(postfix):
        postfix = "_" + postfix
    s_filename = filename + postfix
    return s_filename


def get_dirpath_for_save(
    scriptname: str,
    postfix: str = "",
    parent_path: str = DEFAULT_PATH_FOR_SAVING,
    folder_name: str = FOLDER_FOR_SAVED_PROJECTORS,
) -> str:
    """Get the dirpath of the currently running script.

    This is useful for saving pytree related to the script in a structured way.
    It creates the parent folder if it does not exist.
    The default location of this folder is :code:`~/.scimba/scimba_jax/`.

    Args:
        scriptname: The name of the current script (usually __file__).
        postfix: An optional postfix to append to the filename.
        parent_path: The base path where the folder is located.
            (default: :code:`~/`)
        folder_name: The name of the folder to be used for saving files.
            (default: :code:`.scimba`)

    Returns:
        The full path to the dir with the constructed filename.
    """
    dirname = _get_dirname_from_scriptname(scriptname, postfix)
    path = _get_folder_for_save(parent_path, folder_name)
    Path(path).mkdir(parents=True, exist_ok=True)
    # print("path: ", path)
    # print("dirname: ", dirname)
    # print("path/dirname: ", os.path.join(path, dirname))
    return os.path.expanduser(os.path.join(path, dirname))
