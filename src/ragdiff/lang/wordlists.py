"""Read the plain-text lists behind the language layer: one entry per line, # for comments."""

from importlib.resources import files
from pathlib import Path


class LanguageFileError(Exception):
    """A user-supplied language file can't be used."""


def load_builtin_words(kind: str, name: str) -> list[str]:
    """Read a built-in list, such as `abbreviations/bn.txt` or `headings/en.txt`."""
    resource = files("ragdiff.lang") / kind / f"{name}.txt"
    return [entry for _, entry in parse_lines(resource.read_text(encoding="utf-8"))]


def read_user_words(path: Path) -> list[str]:
    """Read a user's list. Raises `LanguageFileError` if the file can't be read."""
    return [entry for _, entry in parse_lines(read_user_text(path))]


def read_user_text(path: Path) -> str:
    """Read a user's UTF-8 file, with or without a BOM."""
    try:
        return path.read_text(encoding="utf-8-sig")
    except OSError as error:
        raise LanguageFileError(f"{path}: cannot read file: {error.strerror}") from error
    except UnicodeDecodeError as error:
        raise LanguageFileError(f"{path}: not valid UTF-8") from error


def parse_lines(text: str) -> list[tuple[int, str]]:
    """Return (line number, entry) pairs, skipping blank lines and # comments."""
    numbered = ((number, line.strip()) for number, line in enumerate(text.split("\n"), start=1))
    return [(number, line) for number, line in numbered if line and not line.startswith("#")]
