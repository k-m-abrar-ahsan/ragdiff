"""Load and validate `ragdiff.yaml` (PRD §6.4)."""

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    ValidationInfo,
    field_validator,
)

from ragdiff.dataset.schema import LangCode
from ragdiff.lang.bn import NormalizeStep

# Names of things whose values are secret. Headers also have `Authorization` and `Cookie`.
SECRET_NAME = re.compile(r"key|token|secret|password", re.IGNORECASE)
SECRET_HEADER = re.compile(r"cookie|key|token|secret|password|auth", re.IGNORECASE)

_VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class ConfigError(Exception):
    """The config can't be used. The message lists every problem found.

    `traceback` is set when the user's own code failed. Show it only with --verbose.
    """

    def __init__(self, message: str, traceback: str | None = None) -> None:
        super().__init__(message)
        self.traceback = traceback


def _resolve(path: Path, info: ValidationInfo) -> Path:
    base = (info.context or {}).get("base")
    return base / path if base else path


def _check_variables(value: str) -> str:
    if "${" in _VARIABLE.sub("", value):
        raise ValueError("expected ${NAME} with letters, digits and underscores")
    return value


ConfigPath = Annotated[Path, AfterValidator(_resolve)]
SecretTemplate = Annotated[str, AfterValidator(_check_variables)]


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ContextFields(_Section):
    """Field names inside each item of the target's contexts list."""

    id: str = "id"
    text: str = "text"


class CitationFields(_Section):
    """Field names inside each item of the target's citations list."""

    chunk_id: str = "chunk_id"
    quote: str = "quote"


class ResponseMap(_Section):
    """Dotted paths to each field in the target's response."""

    answer: str = "answer"
    contexts: str = "contexts"
    contexts_item: ContextFields = ContextFields()
    citations: str = "citations"
    citations_item: CitationFields = CitationFields()


class HttpTarget(_Section):
    """A RAG system reached over HTTP."""

    type: Literal["http"]
    url: Annotated[str, Field(pattern=r"^https?://")]
    method: Literal["GET", "POST"] = "POST"
    headers: dict[str, SecretTemplate] = {}
    body: dict[str, Any] = {"question": "{question}"}
    timeout_s: Annotated[float, Field(gt=0)] = 60
    response_map: ResponseMap = ResponseMap()


class PythonTarget(_Section):
    """A RAG system called as a Python function."""

    type: Literal["python"]
    callable: Annotated[str, Field(pattern=r"^[\w.]+:[\w.]+$")]
    timeout_s: Annotated[float, Field(gt=0)] = 60


class RetrievalConfig(_Section):
    """Retrieval check settings."""

    k: Annotated[int, Field(ge=1)] = 5


class CitationConfig(_Section):
    """Citation check settings."""

    method: Literal["fuzzy", "exact"] = "fuzzy"
    threshold: Annotated[float, Field(ge=0, le=100)] = 90
    min_fuzzy_length: Annotated[int, Field(ge=0)] = 15


class RefusalConfig(_Section):
    """Refusal check settings."""

    judge_fallback: bool = True


class ChecksConfig(_Section):
    """Settings for the deterministic checks."""

    retrieval: RetrievalConfig = RetrievalConfig()
    citation: CitationConfig = CitationConfig()
    refusal: RefusalConfig = RefusalConfig()


class ListConfig(_Section):
    """A built-in list that users can extend or replace."""

    builtin: bool = True
    extra: ConfigPath | None = None


class RefusalPatternsConfig(ListConfig):
    """Refusal patterns. `also_match` None means the language's default."""

    also_match: list[LangCode] | None = None


class LanguageConfig(_Section):
    """Settings for one language."""

    normalize: list[NormalizeStep] = list(NormalizeStep)
    abbreviations: ListConfig = ListConfig()
    refusal_patterns: RefusalPatternsConfig = RefusalPatternsConfig()
    boilerplate: ListConfig = ListConfig()


class JudgeConfig(_Section):
    """LLM judge settings (used from M3)."""

    enabled: bool = True
    endpoint: Annotated[str, Field(pattern=r"^https?://")] = "http://localhost:11434/v1"
    api_key: SecretTemplate | None = None
    model: str = "qwen2.5:7b"
    prompt_lang: Literal["en", "native", "translate_first"] = "en"
    repeats: Annotated[int, Field(ge=1)] = 3
    temperature: Annotated[float, Field(ge=0)] = 0.0
    metrics: list[Literal["faithfulness", "answer_correctness"]] = [
        "faithfulness",
        "answer_correctness",
    ]


class RedactionConfig(_Section):
    """Environment variables whose values look like secrets but aren't."""

    ignore_env: list[str] = []


class CompareConfig(_Section):
    """Comparison settings (used from M2)."""

    alpha: Annotated[float, Field(gt=0, lt=1)] = 0.05
    bootstrap_resamples: Annotated[int, Field(ge=1)] = 10000
    seed: int = 42
    strict: bool = False


class Config(_Section):
    """The whole of `ragdiff.yaml`."""

    dataset: ConfigPath
    default_lang: LangCode = "en"
    target: Annotated[HttpTarget | PythonTarget, Field(discriminator="type")]
    concurrency: Annotated[int, Field(ge=1)] = 4
    checks: ChecksConfig = ChecksConfig()
    languages: dict[LangCode, LanguageConfig] = {}
    judge: JudgeConfig = JudgeConfig(enabled=False)
    redaction: RedactionConfig = RedactionConfig()
    compare: CompareConfig = CompareConfig()

    @field_validator("languages")
    @classmethod
    def _normalize_is_bangla_only(
        cls, languages: dict[str, LanguageConfig]
    ) -> dict[str, LanguageConfig]:
        for code, language in languages.items():
            if "normalize" in language.model_fields_set and code.lower().split("-")[0] != "bn":
                raise ValueError(f"'normalize' only applies to bn, not '{code}'")
        return languages

    @field_validator("redaction")
    @classmethod
    def _real_secrets_are_not_ignored(
        cls, redaction: RedactionConfig, info: ValidationInfo
    ) -> RedactionConfig:
        used = secret_settings(info.data.get("target"), info.data.get("judge"))
        for name in redaction.ignore_env:
            for variable, setting in used.items():
                if variable.lower() == name.lower():
                    raise ValueError(f"cannot ignore {name}, it is used in {setting}")
        return redaction


def secret_settings(
    target: HttpTarget | PythonTarget | None, judge: JudgeConfig | None
) -> dict[str, str]:
    """Return the variables used where a secret belongs, and the setting that uses each."""
    return {
        variable: setting
        for setting, template in _secret_templates(target, judge).items()
        for variable in referenced_variables(template)
    }


def typed_secret_warnings(config: "Config") -> list[str]:
    """Warn about secrets typed into the config file, where they can end up in git."""
    return [
        f"{setting} has a secret typed into the config file; "
        "use ${NAME} instead and set NAME in the environment"
        for setting, template in _secret_templates(config.target, config.judge).items()
        if template.strip() and not referenced_variables(template)
    ]


def _secret_templates(
    target: HttpTarget | PythonTarget | None, judge: JudgeConfig | None
) -> dict[str, str]:
    """Return the settings where a secret belongs, with their values as written."""
    templates = {}
    if isinstance(target, HttpTarget):
        for name, template in target.headers.items():
            if SECRET_HEADER.search(name):
                templates[f"target.headers.{name}"] = template
    if judge and judge.api_key:
        templates["judge.api_key"] = judge.api_key
    return templates


def load_config(path: Path) -> Config:
    """Read and validate a config file.

    Paths inside it are resolved against its folder. Raises `ConfigError` naming every
    invalid key. Environment variables are not read here.
    """
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except OSError as error:
        raise ConfigError(f"{path}: cannot read config: {error.strerror}") from error
    except UnicodeDecodeError as error:
        raise ConfigError(f"{path}: not valid UTF-8") from error
    except yaml.YAMLError as error:
        raise ConfigError(f"{path}: invalid YAML: {_describe_yaml(error)}") from error
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a mapping of settings")
    try:
        return Config.model_validate(data, context={"base": path.parent})
    except ValidationError as error:
        # `from None`: pydantic's own message would repeat the input values.
        raise ConfigError("\n".join(f"{path}: {line}" for line in _describe(error))) from None


def expand_secret(key: str, template: str, environ: Mapping[str, str]) -> SecretStr:
    """Fill in the `${NAME}` references in the setting called `key`.

    Raises `ConfigError` if a variable is unset. The value is wrapped so that printing or
    logging it doesn't reveal the secret.
    """
    for variable in _VARIABLE.findall(template):
        if variable not in environ:
            raise ConfigError(f"{key}: environment variable {variable} is not set")
    return SecretStr(_VARIABLE.sub(lambda match: environ[match[1]], template))


def expand_headers(headers: Mapping[str, str], environ: Mapping[str, str]) -> dict[str, SecretStr]:
    """Expand every header with `expand_secret`."""
    return {
        name: expand_secret(f"target.headers.{name}", template, environ)
        for name, template in headers.items()
    }


def referenced_variables(text: str) -> set[str]:
    """Return the names used as `${NAME}` in `text`."""
    return set(_VARIABLE.findall(text))


def _describe(error: ValidationError) -> list[str]:
    lines = []
    for item in error.errors(include_input=False, include_url=False):
        location = [str(part) for part in item["loc"]]
        # Pydantic puts the chosen target type in the path: target.http.url
        if location[0] == "target" and len(location) > 1:
            del location[1]
        unknown = item["type"] == "extra_forbidden"
        message = "unknown key" if unknown else item["msg"].removeprefix("Value error, ")
        lines.append(f"{'.'.join(location)}: {message}")
    return lines


def _describe_yaml(error: yaml.YAMLError) -> str:
    if isinstance(error, yaml.MarkedYAMLError) and error.problem_mark is not None:
        return f"{error.problem} (line {error.problem_mark.line + 1})"
    return "could not be parsed"
