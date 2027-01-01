from pathlib import Path

from scimba_jax.utils.paths import _get_folder_for_save, get_dirpath_for_save


def test_get_filepath_for_save():
    path, foldername = str(Path(__file__).parent), "TEST_TEST"
    scriptname = "dummy/dummy_dummy.tr/test.py"
    for postfix, suffix in (("", "/test"), ("natural", "/test_natural")):
        result = get_dirpath_for_save(scriptname, postfix, path, foldername)
        folder = Path(_get_folder_for_save(path, foldername))
        assert folder.exists()
        assert result == str(folder) + suffix
        if not any(folder.iterdir()):
            folder.rmdir()
