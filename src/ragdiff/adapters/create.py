"""Create the adapter the config asks for."""

from collections.abc import Mapping
from pathlib import Path

from ragdiff.adapters.base import Adapter
from ragdiff.adapters.http import HttpAdapter
from ragdiff.adapters.python import PythonAdapter
from ragdiff.config import Config, HttpTarget
from ragdiff.redact import Redactor


def create_adapter(
    config: Config, folder: Path, environ: Mapping[str, str], redactor: Redactor
) -> Adapter:
    """Raises `ConfigError` if a variable is unset or the callable can't be imported."""
    if isinstance(config.target, HttpTarget):
        return HttpAdapter(config.target, environ, redactor)
    return PythonAdapter(config.target, folder, redactor)
