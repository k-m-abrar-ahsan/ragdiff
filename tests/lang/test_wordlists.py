from pathlib import Path

import pytest

from ragdiff.lang.bn import BanglaLanguage
from ragdiff.lang.generic import GenericLanguage
from ragdiff.lang.wordlists import LanguageFileError, read_user_words


def test_user_file_skips_comments_blanks_and_bom(tmp_path: Path) -> None:
    path = tmp_path / "extra.txt"
    path.write_bytes("﻿# titles\r\n\r\n  প্রফে. \r\nProf.\r\n".encode())
    assert read_user_words(path) == ["প্রফে.", "Prof."]


def test_missing_user_file_names_the_path(tmp_path: Path) -> None:
    path = tmp_path / "nope.txt"
    with pytest.raises(LanguageFileError, match="nope.txt: cannot read file"):
        read_user_words(path)


def test_user_file_must_be_utf8(tmp_path: Path) -> None:
    path = tmp_path / "bad.txt"
    path.write_bytes(b"\xff\xfe")
    with pytest.raises(LanguageFileError, match="bad.txt: not valid UTF-8"):
        read_user_words(path)


@pytest.mark.parametrize("language_type", [BanglaLanguage, GenericLanguage])
def test_builtin_abbreviations_can_be_turned_off(
    language_type: type[BanglaLanguage] | type[GenericLanguage],
) -> None:
    language = language_type(builtin_abbreviations=False, extra_abbreviations=["Prof."])
    assert language.split_sentences("Prof. Roy met Dr. Das.") == ["Prof. Roy met Dr.", "Das."]
    assert language.split_sentences("Read No. 5 now.") == ["Read No.", "5 now."]
