from pathlib import Path

from scimba_torch.utils.paths import (
    DEFAULT_PATH_FOR_SAVING,
    FOLDER_FOR_SAVED_PROJECTORS,
    S_FILEXT,
    _get_filename_from_scriptname,
    _get_folder_for_save,
    get_filepath_for_save,
)


def test_get_folder_for_save():
    test_path = _get_folder_for_save(
        DEFAULT_PATH_FOR_SAVING, FOLDER_FOR_SAVED_PROJECTORS
    )
    assert isinstance(test_path, Path)
    test_path_2 = DEFAULT_PATH_FOR_SAVING / Path(FOLDER_FOR_SAVED_PROJECTORS)
    assert test_path == test_path_2

    test_path = _get_folder_for_save(Path(__file__).parent, "test")
    assert isinstance(test_path, Path)
    test_path_2 = Path(__file__).parent / Path("test")
    assert test_path == test_path_2


def test_get_filename_from_current_scriptname():
    scriptname = "dummy/dummy_dummy.tr/test.py"
    expected = "test" + S_FILEXT
    result = _get_filename_from_scriptname(scriptname)
    assert result == expected

    scriptname = "dummy/dummy_dummy.tr/test.py"
    postfix = "natural"
    expected = "test_natural" + S_FILEXT
    result = _get_filename_from_scriptname(scriptname, postfix)
    assert result == expected


def test_get_filepath_for_save():
    path = Path(__file__).parent
    foldername = "TEST_TEST"

    scriptname = "dummy/dummy_dummy.tr/test.py"
    expected = _get_folder_for_save(path, foldername) / Path("test" + S_FILEXT)
    result = get_filepath_for_save(scriptname, "", path, foldername)
    folder = _get_folder_for_save(path, foldername)
    assert folder.exists()
    assert result == expected

    is_folder_empty = len([_ for _ in folder.iterdir()]) == 0
    if is_folder_empty:
        folder.rmdir()

    scriptname = "dummy/dummy_dummy.tr/test.py"
    postfix = "natural"
    expected = _get_folder_for_save(path, foldername) / Path("test_natural" + S_FILEXT)
    result = get_filepath_for_save(scriptname, postfix, path, foldername)
    folder = _get_folder_for_save(path, foldername)
    assert folder.exists()
    assert result == expected

    is_folder_empty = len([_ for _ in folder.iterdir()]) == 0
    if is_folder_empty:
        folder.rmdir()
