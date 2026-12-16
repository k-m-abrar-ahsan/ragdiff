"""Create the starter files for `ragdiff init` (PRD §7, D15, D86, D97)."""

from importlib.resources import files
from pathlib import Path

_IGNORED = b".ragdiff/"


def create_starter_files(config_path: Path) -> list[str]:
    """Write the config, example dataset and .gitignore entry next to each other.

    Existing files are never changed, except that .gitignore gets one more line. Returns what
    happened to each file. Raises `OSError` if a file can't be written.
    """
    folder = config_path.parent
    return [
        _create(config_path, "ragdiff.yaml", folder),
        _create(folder / "datasets" / "golden.jsonl", "golden.jsonl", folder),
        _create(folder / "datasets" / "README.md", "datasets-README.md", folder),
        _ignore_runs(folder / ".gitignore"),
    ]


def _create(path: Path, template: str, folder: Path) -> str:
    name = path.relative_to(folder).as_posix()
    content = (files("ragdiff") / "templates" / template).read_text(encoding="utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        # "x" fails if the file exists, so nothing can be overwritten.
        with path.open("x", encoding="utf-8", newline="\n") as file:
            file.write(content)
    except FileExistsError:
        return f"skipped {name} (already exists)"
    return f"created {name}"


def _ignore_runs(path: Path) -> str:
    """Runs contain document text and answers, so they shouldn't be committed by accident."""
    try:
        content = path.read_bytes()
    except FileNotFoundError:
        path.write_bytes(_IGNORED + b"\n")
        return "created .gitignore with .ragdiff/"
    if any(line.strip().strip(b"/") == b".ragdiff" for line in content.splitlines()):
        return "skipped .gitignore (already has .ragdiff/)"
    newline = b"\r\n" if b"\r\n" in content else b"\n"
    separator = b"" if not content or content.endswith(b"\n") else newline
    with path.open("ab") as file:
        file.write(separator + _IGNORED + newline)
    return "added .ragdiff/ to .gitignore"
