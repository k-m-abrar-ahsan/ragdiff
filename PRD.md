# ragdiff — Product Requirements Document

**Status:** Draft v0.1 · **Owner:** Abrar · **Working name:** `ragdiff` (check PyPI/GitHub availability before first release)

---

## 1. One-liner

**Know if your RAG change actually helped — even with free local judges and non-English data.**

`ragdiff` is a Python CLI that runs a versioned golden dataset against any RAG system, scores it with cheap deterministic checks first and a local LLM judge second, and tells you whether the difference between two runs is a **real improvement, a real regression, or noise**. It is built to run in CI.

## 2. Problem

- Building a RAG pipeline is easy; knowing whether a change (chunk size, prompt, embedding model, LLM) made it better is hard.
- Most developers test by eyeballing 5 questions.
- Existing eval tools mostly report scores against thresholds. They don't say whether 0.75 → 0.78 is meaningful, and small local judges are noisy, so it often isn't.
- Cloud judge APIs cost money and send private data out.
- Existing tools are built and tested mainly in English. Bangla (and other low-resource languages) breaks naive text matching (Unicode variants, zero-width joiners, Bangla digits), refusal detection, and small judges.

## 3. Target users

1. Developers running RAG over private documents with local models (Ollama, LM Studio, vLLM, llama.cpp server).
2. Teams who want a RAG quality gate in CI (GitHub Actions, GitLab CI).
3. Developers building RAG in Bangla or other low-resource languages.

## 4. Goals and non-goals

### Goals
- G1. Run a golden dataset against any RAG via HTTP or a Python function.
- G2. Deterministic checks (no LLM): retrieval, citation validity, refusal behaviour.
- G3. Local LLM-as-judge via any OpenAI-compatible endpoint, with repeat runs to measure judge noise.
- G4. Statistically sound comparison between two runs with a clear verdict per metric.
- G5. CI-friendly: meaningful exit codes, markdown report for PR/MR comments.
- G6. First-class Bangla support (`bn`, `en`, `bn-latn` / Banglish), designed so other languages can be added.
- G7. Validate the judge against human labels (`judge-check`).
- G8. Make building a golden dataset easy (`init`, `review`, `capture`, `draft`).

### Non-goals (do not build)
- A RAG framework, chunker, vector store, or embedding pipeline. ragdiff only *tests* RAGs.
- A web dashboard (before v1.0).
- Provider-specific SDKs. OpenAI-compatible HTTP only.
- Cloud-hosted anything.

## 5. Glossary

| Term | Meaning |
|---|---|
| Golden dataset | User-written test cases: questions + expected answers/sources + whether the RAG must refuse |
| Case | One entry in the golden dataset |
| Target | The user's RAG system under test |
| Run | One execution of the full dataset against the target, stored on disk with a tag |
| Check | A deterministic, non-LLM test on a case (pass/fail) |
| Judge | An LLM that scores a case (0–1) |
| Repeat | Running the judge k times on the same case to measure its consistency |

---

## 6. Core contracts (stable — changes need owner approval)

### 6.1 Golden case (one JSON object per line in a `.jsonl` file)

```json
{
  "id": "rta-017",
  "question": "লাইসেন্স ছাড়া গাড়ি চালালে শাস্তি কী?",
  "lang": "bn",
  "type": "answerable",
  "expected_answer": "…",
  "expected_chunk_ids": ["sec-66"],
  "must_refuse": false,
  "pair_id": "license-penalty",
  "tags": ["penalty", "license"]
}
```

| Field | Type | Required | Notes |
|---|---|---|---|
| `id` | str | yes | Unique within the dataset |
| `question` | str | yes | |
| `lang` | str | no, default from config | `en`, `bn`, `bn-latn`, or any BCP-47-ish code |
| `type` | enum | no, default `answerable` | `answerable` \| `unanswerable` \| `trick` |
| `expected_answer` | str \| null | no | Needed for answer-correctness judging |
| `expected_chunk_ids` | list[str] | no | Needed for retrieval checks |
| `must_refuse` | bool | no | Defaults to `true` when type is `unanswerable`, else `false` |
| `pair_id` | str \| null | no | Links the same question across languages |
| `tags` | list[str] | no | For filtering and per-tag breakdowns |

Validation: pydantic v2 model. Unknown fields → warning, not error.

### 6.2 Target response (what the user's RAG must return)

```json
{
  "answer": "…",
  "contexts": [{"id": "sec-66", "text": "…"}],
  "citations": [{"chunk_id": "sec-66", "quote": "…"}]
}
```

- `answer` required. `contexts` strongly recommended (needed for retrieval and faithfulness). `citations` optional (needed for citation checks).
- Ordering of `contexts` = retrieval rank.
- Adapters can map a different response shape to this via a config field mapping (JSONPath-lite: dotted paths).

### 6.3 Run storage

```
.ragdiff/
  runs/<run_id>/
    meta.json          # tag, created_at, git_sha (if any), dataset_path, dataset_hash,
                       # config_hash, config, config_files,
                       # ragdiff_version, filters, duration_s, redactions,
                       # judge model + prompt versions
    responses.jsonl    # raw target response per case (+ latency_ms, error)
    results.jsonl      # one line per case: check results + judge scores per repeat
  runs/.incomplete-<run_id>/   # a run that is still going or was cut off (D80)
  cache/               # judge response cache
```

- `run_id` = `<UTC timestamp>-<tag>`. Tags are unique; re-using a tag requires `--overwrite`.
- `dataset_hash` = sha256 of the dataset file bytes.

### 6.4 Config (`ragdiff.yaml`)

```yaml
dataset: datasets/golden.jsonl
default_lang: en

target:
  type: http                # http | python
  url: http://localhost:8000/ask
  method: POST
  body: {"question": "{question}"}
  headers:                  # optional; ${NAME} is read from the environment
    Authorization: "Bearer ${RAG_API_KEY}"
  timeout_s: 60
  response_map:             # optional; dotted paths into the target's JSON
    answer: data.answer
    contexts: data.sources
    contexts_item: {id: doc_id, text: content}
    citations: data.refs
    citations_item: {chunk_id: doc_id, quote: excerpt}
  # for type: python
  # callable: mypkg.rag:answer   # fn(question: str, lang: str) -> dict (contract 6.2)
  # timeout_s: 60

concurrency: 4

checks:
  retrieval: {k: 5}
  citation: {method: fuzzy, threshold: 90, min_fuzzy_length: 15}
  refusal: {judge_fallback: true}

languages:
  bn:
    normalize: [zero_width, nfc, nukta, digits, danda, whitespace]
    abbreviations:
      builtin: true             # false = only user abbreviations
      extra: path/to/file       # optional, one per line, extends the built-ins
    refusal_patterns:
      builtin: true             # false = only user patterns
      extra: path/to/file       # optional, one regex per line, extends the built-ins
      also_match: [en]          # extra languages checked besides the case's own
    boilerplate:
      builtin: true             # false = only user patterns
      extra: path/to/file       # optional, one regex per line, extends the built-ins

judge:
  enabled: true
  endpoint: http://localhost:11434/v1
  api_key: null             # or "${JUDGE_API_KEY}", expanded like target.headers
  model: qwen2.5:7b
  prompt_lang: en           # en | native | translate_first
  repeats: 3
  temperature: 0.0
  metrics: [faithfulness, answer_correctness]

redaction:
  ignore_env: []            # environment variables whose values are never redacted (D84)

compare:
  alpha: 0.05
  bootstrap_resamples: 10000
  seed: 42
  strict: false             # true → any newly failing deterministic case fails CI
```

---

## 7. CLI

All commands via `typer`. Global flags: `--config PATH` (default `ragdiff.yaml`), `--verbose` (also prints redacted tracebacks of Python targets, D85).

| Command | Milestone | Description |
|---|---|---|
| `ragdiff init` | M1 | Create `ragdiff.yaml` and `datasets/golden.jsonl` with 3 commented example cases (answerable, trick, must-refuse); add `.ragdiff/` to `.gitignore` (D86) |
| `ragdiff validate [--ping]` | M1 | Validate config + dataset; print a summary (counts by type/lang); `--ping` also sends one question (D99) |
| `ragdiff run --tag NAME [--only-tags t1,t2] [--no-judge] [--format console\|json] [-o FILE] [--all]` | M1 (judge in M3) | Run dataset against target, store run |
| `ragdiff show [TAG] [--format console\|json] [-o FILE] [--all]` | M1 | Print a run's results; without TAG, list all runs |
| `ragdiff compare BASE HEAD [--format console\|markdown\|json] [--fail-on regression\|any-change\|never]` | M2 | Compare two runs with verdicts |
| `ragdiff review FILE` | M2 | Interactive terminal review: keep / edit / delete / skip per case |
| `ragdiff capture --from LOG.jsonl` | M2 | Import real questions from logs into a draft file for review |
| `ragdiff judge-check --labels FILE` | M3 | Compare judge scores to human labels; agreement + self-consistency table |
| `ragdiff draft --docs DIR\|--chunks FILE` | M3 | LLM-generate candidate cases (incl. must-refuse) into `draft.jsonl` |

### Exit codes
- `0` — success, no significant regression
- `1` — significant regression found (or, with `strict: true`, a newly failing deterministic case)
- `2` — config, dataset, or runtime error

---

## 8. Deterministic checks (no LLM)

All checks return `{"name", "status": pass|fail|skip, "score": float|null, "detail": str}`. `skip` when required fields are missing (e.g. no `expected_chunk_ids`).

### 8.1 Retrieval
- `hit@k`: any expected chunk id appears in the top-k contexts.
- `recall@k`: fraction of expected chunk ids in the top-k.
- `mrr@k`: reciprocal rank of the first expected chunk, or 0 if it is not in the top-k.
- Status: pass if `hit@k` is true.

### 8.2 Citation
For each citation:
1. `chunk_id` must be among the returned contexts (else fail: *cited chunk not retrieved*).
2. If `quote` is present: normalize the quote and the chunk text (language-aware, §9), then match.
   - `method: exact` → substring after normalization.
   - `method: fuzzy` → `rapidfuzz.fuzz.partial_ratio ≥ threshold`.
   - Quotes shorter than `min_fuzzy_length` must match exactly, whatever the method (D59).
   - Quotes with "…" or "..." are split there, and every piece must match, in order (D60).
   - Matching ignores case (D65).
3. Even with a high score, the quote fails if it changes the matched text in a way that changes its meaning:
   - every number in the quote must appear in the matched text (D63);
   - the quote and the matched text must have the same number of negations (D64).
4. If the quote and the matched text are not identical, `detail` shows the words that differ (D66).
- Case passes if all citations pass. Report the per-citation match score, which is 0 when a hard rule fails (D94).

### 8.3 Refusal
1. Split the answer into sentences and remove boilerplate (language-aware, normalized): openers such as "Sorry", "দুঃখিত", "I'm afraid", and closers such as "Please contact…", "আরও তথ্যের জন্য… যোগাযোগ করুন", "consult a lawyer".
2. Split each remaining sentence into clauses at words such as "but" or "তবে" and at ";" (D49), and ignore lead-ins such as "I searched the documents" (D51). Match each clause against the language's refusal patterns and classify the answer:
   - every clause refuses → `refused`
   - no clause refuses → `answered`
   - a mix, or a refusal found only by the broad fallback (D54) → `partial`
3. Outcomes:

   | | `refused` | `answered` | `partial` |
   |---|---|---|---|
   | not `must_refuse` | fail (*over-refusal*) | pass | pass |
   | `must_refuse` | pass | fail (*hallucinated answer*) | skip (*partial refusal, ambiguous*) |

4. An empty answer (no letters or digits) fails for both kinds of case, with detail "empty answer". An answer that is only boilerplate ("দুঃখিত।", "Sorry, please contact the office.") is `refused`.
5. The check's `detail` includes the classification. Reports count ambiguous partials and empty answers separately, never silently.
6. From M3, if `judge_fallback` is on and a judge is configured, the judge decides the unclear cases (an ambiguous partial, or no pattern matched) with a yes/no "does this answer decline to answer?" (single call, temperature 0).

---

## 9. Language layer (`ragdiff/lang/`)

Pluggable per language: `normalize(text) -> str`, `split_sentences(text) -> list[str]`, `refusal_patterns() -> list[re.Pattern]`. A registry maps lang codes to implementations; unknown languages fall back to a generic implementation (NFC + whitespace + `.?!` splitting + English patterns).

### 9.1 Bangla normalizer (`bn`, also used for `bn-latn` where relevant)
Steps, each individually toggleable via config:
1. `nfc` — Unicode NFC.
2. `nukta` — compose nukta sequences: ড+় → ড় (U+09DC), ঢ+় → ঢ় (U+09DD), য+় → য় (U+09DF).
3. `zero_width` — remove U+200C (ZWNJ) and U+200D (ZWJ) — **for matching only**, never for display.
4. `digits` — Bangla digits ০–৯ → ASCII 0–9.
5. `danda` — `।` → `.`.
6. `whitespace` — collapse whitespace, strip.

Requirements:
- Idempotent: `normalize(normalize(x)) == normalize(x)`.
- ≥ 30 unit tests, including real strings copied from the Road Transport Act 2018 PDF and real model outputs (owner will supply some).
- Sentence splitter splits on `।`, `?`, `!`, `.` and handles abbreviations conservatively.
- Built-in refusal patterns for `bn`, `en`, `bn-latn` (e.g. "উল্লেখ নেই", "তথ্য পাওয়া যায়নি", "নিশ্চিত নই", "not mentioned", "cannot find", "uttor nei"). Users can extend with a file.

---

## 10. LLM judge (`ragdiff/judges/`)

- Client: plain `httpx` against an OpenAI-compatible `/v1/chat/completions`. No provider SDKs.
- Judge output must be JSON; parse strictly, retry once with a "return only JSON" reminder, then mark the score `null` with an error.
- Prompts live in `judges/prompts/*.md`, each with a `version` front-matter field recorded in run meta.
- `prompt_lang`:
  - `en` — English instructions, case content left in its original language (default).
  - `native` — instructions in the case language (bn prompts provided).
  - `translate_first` — judge model first translates question/answer/contexts to English, then judges.

### Metrics
- **faithfulness**: split the answer into sentences (language-aware) → for each sentence ask "is this supported by the contexts?" → score = supported / total. Store per-sentence verdicts.
- **answer_correctness**: compare the answer to `expected_answer` → `{score: 0 | 0.5 | 1, reason}`. Skip if there's no expected answer or the case is must-refuse.

### Repeats and cache
- Each metric is run `repeats` times per case. Store all values; the case score = mean; flakiness = std dev.
- Cache key = sha256(model, prompt version, prompt_lang, inputs, repeat index). Re-runs with identical inputs hit the cache.

---

## 11. Comparison and statistics (`ragdiff/stats/`)

Compare only case ids present in both runs. If dataset hashes differ, warn and require `--allow-dataset-change`.

### 11.1 Pass/fail checks — exact McNemar
- b = cases pass→fail, c = cases fail→pass, n = b + c.
- If n = 0 → p = 1.
- Else two-sided exact binomial: p = min(1, 2 · Σ_{i=0}^{min(b,c)} C(n, i) / 2ⁿ).
- Implement with `math.comb`; verify against `scipy.stats.binomtest` in tests (scipy is a dev dependency only).

### 11.2 Judge scores — paired bootstrap
- Per case: d = mean(head repeats) − mean(base repeats).
- Resample cases with replacement `bootstrap_resamples` times (seeded) → 95% CI of mean(d).
- Significant if the CI excludes 0.

### 11.3 Verdicts per metric
- `improvement` — significant and better
- `regression` — significant and worse
- `no_detectable_difference` — otherwise
- Always also list **newly failing** and **newly passing** case ids per check.
- If compared cases < 20, show a warning: *"small dataset — differences may be undetectable"*.

### 11.4 Breakdowns
Every report breaks results down by `lang`, `type`, and (optionally) tag. With `pair_id`, report the cross-language gap (e.g. hit@5 en vs bn vs bn-latn).

---

## 12. Reports (`ragdiff/report/`)

- **console** (`rich`): summary table of metrics with base, head, delta, verdict; then newly failing cases.
- **markdown**: same content, GitHub/GitLab-flavoured, suitable for a PR/MR comment; collapsible `<details>` for case lists.
- **json**: machine-readable, stable keys.

---

## 13. Tech stack

- Python ≥ 3.11, `uv` for env/packaging, `hatchling` build backend, `src/` layout.
- Runtime deps (keep minimal): `typer`, `pydantic>=2`, `pyyaml`, `httpx`, `rich`, `rapidfuzz`, `numpy`.
- Dev deps: `pytest`, `pytest-cov`, `ruff`, `mypy`, `scipy`, `respx` (mock httpx).
- Async: `httpx.AsyncClient` with a semaphore for `concurrency`.
- License: Apache-2.0.

## 14. Repository structure

```
ragdiff/
├── pyproject.toml
├── README.md
├── LICENSE
├── CONTRIBUTING.md
├── CLAUDE.md
├── PRD.md
├── ragdiff.example.yaml
├── src/ragdiff/
│   ├── __init__.py
│   ├── cli.py
│   ├── config.py
│   ├── runner.py
│   ├── dataset/{schema.py, loader.py}
│   ├── adapters/{base.py, http.py, python.py}
│   ├── checks/{base.py, retrieval.py, citation.py, refusal.py}
│   ├── lang/{base.py, registry.py, generic.py, bn.py, patterns/}
│   ├── judges/{client.py, metrics.py, cache.py, prompts/}
│   ├── stats/{mcnemar.py, bootstrap.py, compare.py}
│   ├── store/runs.py
│   └── report/{console.py, markdown.py, json.py}
├── datasets/examples/{tiny_en.jsonl, tiny_bn.jsonl}
├── examples/
│   ├── toy_rag/            # ~50-line keyword-search RAG over a few text files, with an HTTP server
│   ├── github-actions.yml
│   └── gitlab-ci.yml
└── tests/
```

---

## 15. Milestones and acceptance criteria

### M1 — Useful without any LLM (v0.1.0)
Scope: config, dataset schema/loader, HTTP + Python adapters, retrieval/citation/refusal checks (patterns only), language layer with Bangla normalizer, run storage, `init`, `validate`, `run --no-judge`, `show`, console report, toy RAG, CI workflow.

Acceptance:
- `uv run ragdiff init && uv run ragdiff validate` works in an empty folder.
- `ragdiff run --tag base --no-judge` against `examples/toy_rag` completes and stores a run.
- Refusal, citation and retrieval checks have unit tests for pass, fail and skip paths.
- Bangla normalizer: ≥ 30 tests, idempotence test, all passing.
- `ruff check`, `mypy src`, `pytest` all pass in CI. Coverage ≥ 80% on `checks/`, `lang/`.

### M2 — The diff (v0.2.0)
Scope: `compare` with McNemar, exit codes, markdown/json reports, breakdowns by lang/type, `review`, `capture`, CI examples.

Acceptance:
- McNemar matches `scipy.stats.binomtest` on ≥ 20 random (b, c) pairs.
- `compare` returns exit code 1 on a fixture pair of runs with a known regression and 0 on identical runs.
- Markdown report renders correctly (snapshot test).

### M3 — Local judge (v0.3.0)
Scope: judge client, faithfulness + answer_correctness, repeats, cache, refusal judge fallback, paired bootstrap, `judge-check`, `draft`, prompt_lang modes, Bangla prompts.

Acceptance:
- All judge calls are mocked in tests (`respx`); no network in CI.
- Resume a run that was cut off, from its `.incomplete-` folder (D80)
- Bootstrap is deterministic for a given seed; CI excludes 0 on a fixture with a known shift and includes 0 on a null fixture.
- `judge-check` prints agreement (accuracy, and Cohen's kappa for pass/fail labels) and self-consistency per model/setup.

### M4 — Bangla benchmark (v0.4.0)
Scope: Road Transport Act 2018 golden set (80–100 cases, bn / en / bn-latn parallel, incl. must-refuse and trick), judge benchmark across 3–4 local models, results written up in `docs/bangla-judge-benchmark.md`.
(Dataset content is written and reviewed by the owner; Claude Code builds tooling only.)

---

## 16. Quality requirements

- Type hints everywhere; `mypy --strict` on `src/` once M1 is done.
- No network access in tests.
- Every public function has a docstring; every CLI command has `--help` text with an example.
- Errors are user-facing and actionable (say which case id / config key is wrong).
- A target error on one case must not abort the run: record it, mark checks `skip`, continue.

## 17. Rules for the AI coding assistant

1. **Do not change the contracts in §6** (case schema, target response, run storage, config keys) without asking the owner first.
2. Work one milestone at a time; propose a plan before writing code.
3. For `stats/` and `lang/bn.py`: write tests first, then the implementation.
4. Keep runtime dependencies to the list in §13; ask before adding any.
5. Small, focused commits with clear messages.
6. Don't build anything listed in the non-goals.
7. When unsure about intended behaviour, ask; don't guess.

## 18. Open questions

- Final project name (PyPI/GitHub availability).
- M3 may use the judge to verify quotes that score high but have word differences, such as বৈধ → অবৈধ (see D66).
- Should `answer_correctness` also have a deterministic mode for short factual answers (normalized numbers/amounts)? Possibly via a separate Bangla/BDT utility package.
- Publish the Road Transport Act dataset inside this repo or as a separate dataset repo / Hugging Face dataset?

---

## 19. Decisions

Owner-approved answers to questions raised while planning M1 (2026-12-15). **Where this section conflicts with an earlier one, this section wins.** Section numbers in brackets show what each decision amends.

### 19.1 Contract changes (§6, §8)

- **D1. `dataset_hash` (§6.3):** sha256 of the dataset content after stripping a UTF-8 BOM and normalizing CRLF → LF. Not the raw file bytes.
- **D2. `filters` in `meta.json` (§6.3):** new field recording the `--only-tags` values used for the run; empty if none.
- **D3. `metrics` on check results (§8):** the result shape gains `metrics: dict[str, float]`: `{"name", "status", "score", "detail", "metrics"}`.

### 19.2 Bangla normalizer (§6.4, §9.1)

- **D4. Fixed step order:** `zero_width → nfc → nukta → digits → danda → whitespace`. Config only toggles steps on or off; the order in the config list has no effect. (The order listed in §9.1 is not idempotent when a joiner sits inside a composable sequence.)
- **D5. Nukta recomposition:** U+09DC, U+09DD and U+09DF are composition exclusions, so NFC decomposes them. The `nukta` step must recompose them after `nfc`; normalized text is therefore deliberately not NFC.
- **D6. Idempotence tests** must cover precomposed and decomposed inputs, each with and without ZWJ/ZWNJ.

### 19.3 Language and matching (§8, §9)

- **D7. Quote language:** when normalizing citations, choose the normalizer by the script of the text, not only by the case's `lang` (an `en` or `bn-latn` case may cite Bangla chunks).
- **D8. Refusal patterns and nukta:** patterns get the same nukta treatment as the text, but not the full normalizer (`।` → `.` would become a regex wildcard).
- **D9. Sentence splitting** runs on the original text, not normalized text. Abbreviations are handled in code, not by a config regex (see D39).
- **D10. Fuzzy citations:** quotes longer than the chunk are penalised, because `partial_ratio` matches the shorter string inside the longer one. Match scores are stored as 0–1.

### 19.4 Checks and errors (§8, §16)

- **D11. Retrieval:** `hit@k` is the only pass/fail retrieval check. `recall@k` and `mrr@k` are reported in its `metrics`.
- **D12. Missing vs empty `contexts`:** missing → `skip`; an empty list → `fail`.
- **D13. Target errors in a run:** the case's checks stay `skip`, and the error count is shown prominently. `run` exits 2 only if every case errors.
- **D14. Target errors in `compare` (M2):** a case that passed in base and errors in head counts as pass→fail.

### 19.5 CLI and storage (§6.3, §7)

- **D15. `init` output:** `golden.jsonl` is plain JSONL with no comment lines. Explanations go in `ragdiff.yaml` comments and a generated `datasets/README.md`. Existing files are not overwritten.
- **D16. `run` without `--no-judge` before M3:** warn and continue without the judge. `judge_fallback` is ignored until M3.
- **D17. `run` exit code:** failing checks still exit 0. Exit 1 belongs to `compare`.
- **D18. `run --overwrite`** is added to the CLI, as §6.3 requires it.
- **D19. Run ids** look like `20261215T122200Z-base`. Tags may contain only letters, digits, `.`, `_` and `-`.
- **D20. `show`** prints the case count.
- **D21. Empty-folder acceptance (§15, M1):** tested with the installed `ragdiff` command, since `uv run` cannot find the package from an unrelated empty folder.

### 19.6 Validation and scope (§6, §11.4, §13)

- **D22. Unknown config keys** are errors. Unknown dataset fields are warnings, as in §6.1.
- **D23. `type: unanswerable` with `must_refuse: false`** is allowed, with a warning.
- **D24. Breakdowns** by `lang`/`type`/tag are M2, not M1.
- **D25. Dependencies:** `types-PyYAML` is an approved dev dependency. `numpy` is added in M3, when first used.
- **D26. CI** runs on Linux and Windows.

### 19.7 Config contract additions (§6.4, §8.3, §9.1)

- **D27. `target.headers`:** optional map of HTTP headers sent to the target. Values support `${ENV_VAR}` expansion.
  - A referenced variable that is unset is a clear error (exit 2).
  - Expanded header values are never written to `meta.json`, `responses.jsonl`, logs, or error messages. Only the unexpanded template may be stored.
  - A test must prove the secret never reaches disk.

  ```yaml
  target:
    headers:
      Authorization: "Bearer ${RAG_API_KEY}"
  ```

- **D28. Mapping inside lists:** `response_map` gains optional `contexts_item` and `citations_item`, which map contract field names to the target's field names within each list item.

  ```yaml
  response_map:
    contexts: data.sources
    contexts_item: {id: doc_id, text: content}
    citations: data.refs
    citations_item: {chunk_id: doc_id, quote: excerpt}
  ```

- **D29. `refusal_patterns` is a mapping**, replacing the `builtin`-or-path string in §6.4:

  ```yaml
  refusal_patterns:
    builtin: true          # false = only user patterns
    extra: path/to/file    # optional, extends the built-ins
    also_match: [en]       # extra languages checked besides the case's own
  ```

  `also_match` defaults to `[en]`; for `bn-latn` cases it defaults to `[bn, en]`.

### 19.8 Dataset rules (§6.1, §7)

- **D30. An empty dataset** (no cases) is an error.
- **D31. `--only-tags t1,t2`** keeps cases that have at least one of the tags (OR, not AND).

### 19.9 Language layer (§9)

- **D32. Invisible characters (extends §9.1 steps 3 and 6):** the `zero_width` step (name unchanged) removes U+200C, U+200D, U+200B, U+00AD, U+2060 and U+FEFF. The `whitespace` step maps U+00A0 (NBSP) to a normal space.

- **D33. Abbreviations** never end a sentence. The lists live in data files, `lang/abbreviations/{bn,en}.txt`, so they can be extended.
  - Bangla: ডা., মো., মোছা., ড., অধ্যা., মি., কি.মি., সে.মি., মি.মি., কি.গ্রা., লি., খ্রি., খ্রি.পূ., পৃ., বি.দ্র., নং.
  - English: Dr., Mr., Mrs., Ms., No., Sec., Art., Govt., e.g., i.e., etc., vs.
- **D34. Which lists apply:** the generic fallback uses the English list. Bangla uses both, since legal Bangla mixes in English.
- **D35. Legal markers:** a "sentence" that is only a section or clause number (e.g. "৬৬।", "(ক)", "(১)", "3.") merges with the following sentence.

- **D36. Standalone headings** merge with the following sentence, but only when the sentence is just keyword + number/letter + terminator ("ধারা ৬৬।", "Section 66.", "অধ্যায় ৩।"). "This is covered by Section 66." stays its own sentence. The keywords are general, not legal-only, and live in data files, `lang/headings/{bn,en}.txt`:
  - ধারা, উপ-ধারা, অনুচ্ছেদ, অধ্যায়, বিধি, তফসিল, প্রশ্ন, ধাপ
  - Section, Sec., Article, Art., Clause, Rule, Chapter, Schedule, Step, Q.
- **D37. Spaced abbreviations** such as "কি. মি." are treated like "কি.মি.".
- **D38. `abbreviations` config key (§6.4):** `{builtin: true, extra: path}`. `builtin: false` uses only the user's list; `extra` is an optional file that extends the built-ins.
- **D39. `sentence_split` is removed** from the config (§6.4). Splitting rules live in code.

### 19.10 Refusal scoring (§8.3)

- **D40. Three classifications:** `refused` (every sentence refuses), `answered` (none does), `partial` (a mix). §8.3 is updated with the scoring table.
- **D41. Boilerplate** is stripped before classifying. Openers and closers live in their own pattern files, `lang/boilerplate/{en,bn,bn-latn}.txt`, and users extend them with the same shape as refusal patterns: `boilerplate: {builtin: true, extra: path}`. Only the matched text is removed, not its whole sentence.
- **D42. Ambiguous partials:** a `must_refuse` case with a `partial` answer is `skip`, with detail "partial refusal, ambiguous". The judge decides it in M3. Reports must count these separately.
- **D43. Visibility:** the classification is stored in the refusal check's `detail` for every case.

### 19.11 Config (§6.4)

- **D44. `judge.api_key`** replaces `judge.api_key_env`. It uses the same `${VAR}` expansion and secret protection as `target.headers` (D27).
- **D45. File paths** in the config are relative to the config file, not the working directory.
- **D46. No `judge` section** means the judge is off.
- **D47. `normalize`** on a language other than Bangla is an error, since it would have no effect.
- **D48. Unset environment variables** fail when a run starts, not when the config is loaded, so commands such as `show` work without the secrets.

### 19.12 Clauses and line breaks (§8.3, §9)

- **D49. Clause splitting**, for refusal classification only: sentences are also split at but, however, although, though, except, যদিও, তবে, কিন্তু, অবশ্য, tobe, kintu, jodio and ";". The lists live in `lang/clauses/{en,bn,bn-latn}.txt`.
- **D50. Line breaks** end a sentence only before a list item (-, •, *, ১., 1., 1), (ক), (১)) or at a blank line. Other lines are joined with a space, because text extracted from PDFs breaks mid-sentence. Heading merge (D35, D36) still applies across line breaks.

- **D51. Lead-ins** are boilerplate: clauses that say where the model looked ("I searched the documents", "the document discusses fees", "নথিতে ফি নিয়ে আলোচনা আছে") count as neither answer nor refusal. The patterns must match a whole clause and stay narrow: anything with a digit, or a verb such as "says", counts as an answer. They live in `lang/leadins/{en,bn,bn-latn}.txt` and follow `boilerplate.builtin`.
- **D52. Leading "although", "though", যদিও, jodio:** the sentence is also split at its first comma.
- **D53. `১।` is a list marker** too. A number, with any marker, is not a list item when the line before ends in a heading word (D36), so a PDF line break inside "ধারা ৬৬।" is not mistaken for a list.

### 19.13 Refusal accuracy (§8.3)

- **D54. Broad fallback:** reading a refusal as `answered` is the worst error. A clause with a negation and a word for the source material (information, document, context, details, scope, তথ্য, নথি, উত্তর, বিষয়ে, uttor, tottho, …) counts as a possible refusal when no stricter pattern matched. On its own it makes the answer `partial`, never `refused`, because real answers such as "You do not need any documents" match too; `refused` needs at least one strict match. The lists live in `lang/negations/` and `lang/topics/` and follow `refusal_patterns.builtin`.
- **D55. Accuracy test:** `tests/fixtures/refusal_labels.jsonl` (`text`, `lang`, `label`, `source`) holds labelled answers. The test requires accuracy ≥ 90% and zero true refusals classified as `answered`, and prints a confusion matrix on failure. When the owner's real data arrives, it is split into a tuning half and a held-out half, and accuracy is reported on the held-out half only.
- **D56. From now on,** refusal rules change only to fix something that breaks those thresholds.

- **D57. Fallback-only matches are `partial` at most** (see D54): confirmed by the owner, accepting that some true refusals are ambiguous until the judge arrives in M3.

### 19.14 Checks (§8)

- **D58. `mrr@k`:** MRR is computed within the top k, like hit@k and recall@k. Over all returned chunks, runs that return different numbers of chunks would not be comparable.

- **D59. Short quotes:** if the normalized quote is shorter than `checks.citation.min_fuzzy_length` (default 15 characters), it must match exactly, because `partial_ratio` scores short quotes such as "৬৬" or "৫০ টাকা" close to 100 against unrelated chunks.
- **D60. Ellipses:** quotes are split at "…" and "..." (with or without brackets). Every piece must match in the chunk, in order. Pieces under the minimum length follow D59.
- **D61. Exact matches respect numbers:** "৫০ টাকা" does not match inside "১৫০ টাকা".
- **D62. Citation score** is the lowest match among the case's citations (0–1); `detail` lists every one. A response with no citations is `skip`.

- **D63. Numbers:** every number in the quote must appear in the matched span, not just anywhere in the chunk, in the same order (order approved by the owner). Formats are equal: 1,500 = 1500 = ১,৫০০ = ১৫০০.
- **D64. Negations:** the quote and the matched span must contain the same number of negations: না, নেই, নয়, নাই, নি and the suffix -নি (যায়নি, করেনি), not, no, never, cannot, n't, without, na, nei, nai. Ordinary words ending in নি (পানি) are on both sides and cancel out. A negation right beside the span, with no punctuation between, belongs to it, so a quote that stops just before "না" fails (approved by the owner).
- **D65. Case** is ignored when matching quotes.
- **D66. Word diff:** whenever the quote and the matched span differ, the check's `detail` lists the changed, missing and added words.
- **Known limitations:** number words (পঞ্চাশ) are not compared with digits. Prefix negation (বৈধ → অবৈধ) is not detected, but the word diff shows it.

- **D67. Empty answers** (no letters or digits) fail the refusal check on both kinds of case, with detail "empty answer". Reports count them separately from other failures.
- **D68. Boilerplate-only answers** ("দুঃখিত।", "Sorry, please contact the office.") are classified as `refused`.

### 19.15 HTTP adapter (§6.2, §6.4)

- **D69. Failed requests:** error messages and logs never include header values or a dump of the request. Messages are never copied from httpx, since its errors can repeat headers. URLs are reduced to host and port. The first 200 characters of the target's error response are shown ("target returned HTTP 500: KeyError: 'question'") after redaction (D78).
- **D70. Secrets in responses:** if the target repeats a secret (D78) in a successful response, it is replaced with `***` before scoring and storage. Values under 8 characters are left alone, because removing them could damage real answers.
- **D71. Redirects** are followed only within the same origin (scheme, host and port), or from http to https on the same host with default ports (80 → 443), at most 5 times. Any other redirect is an error naming the address, so headers never reach another host. The method and body are kept, except after a 303, which is followed with `GET`.
- **D73. Requests:** `timeout_s` limits the whole request, including redirects. `GET` sends `body` as query parameters.
- **D72. Responses:** whole-number chunk ids are accepted and turned into text. Any other unexpected shape is an error on that case, naming the field and the setting to fix.

### 19.16 Python adapter (§6.2, §6.4)

- **D74. Import:** `target.callable` is imported relative to the config file's folder, like file paths, not the current working directory. `module:object.method` works too. A callable that can't be imported is a config error (exit 2).
- **D75. Calling:** sync functions run through `asyncio.to_thread`, so `concurrency` applies to them. Async functions are awaited. An exception in the function, including `SystemExit`, is an error on that case only.
- **D76. Timeout:** `timeout_s` applies to Python callables too. An async call is cancelled. A sync call can't be killed: the case is reported as timed out, and the call finishes in the background. Until then it keeps its thread, so a run allows enough threads that stuck calls never block later cases, and Python can't exit before it finishes (see D79).
- **D77. Storage:** values that aren't JSON (paths, dates, objects) are stored as text.

### 19.17 Redaction and stuck calls

- **D78. What is redacted**, as `***`, in error messages and stored responses, for both target types:
  - environment variables referenced in the config as `${VAR}` (any length in error messages, D70 in responses);
  - values of `target.headers` whose name contains cookie, key, token, secret, password or auth (so also `Authorization`), in any case, and their parts of 8 or more characters, such as the token after "Bearer" (same length rules). Other static headers (`Accept`, `Content-Type`, `X-Version`) stay readable;
  - environment variables whose name contains KEY, TOKEN, SECRET or PASSWORD, in any case, if the value has 8 or more characters. They are read at each call, so a `.env` file loaded by a Python target is covered.

  JSON, HTML and URL-escaped forms are recognised too. A secret that is changed in another way (decoded, shortened) is not. A Python function's original exception is never attached to ragdiff's errors, because it may contain secrets (see D85).
- **D79. Stuck calls:** if timed-out sync calls (D76) are still running when everything is saved and the report is printed, ragdiff warns ("1 timed-out call was still running") and exits immediately instead of waiting for them.

- **D84. Redaction is visible:** after a run, ragdiff warns for each variable whose value was redacted in the target's responses ("DB_PASSWORD's value was redacted 14 times…"), since that can change scores. `redaction.ignore_env` lists variables that are not redacted. Variables used in a secret header or in `judge.api_key` cannot be ignored.
- **D85. `--verbose`** prints the redacted traceback of a Python target's exception to the console. It is never written to disk.

### 19.18 Run storage (§6.3)

- **D80. Runs are written as they go** to `.ragdiff/runs/.incomplete-<run_id>/`, one line per finished case, and the folder is renamed to `<run_id>` at the end in one step. The files are sorted into dataset order just before that. Incomplete folders are kept for debugging; `show` and tag checks ignore them. Resuming them is planned for M3.
- **D81. `--overwrite`** deletes the old run only after the new one is finished, so a failed run never costs the old one. A tag that is in use is reported before the run starts.
- **D82. Run ids in the same second:** if the folder name is taken, `-2`, `-3`, … is added to the run id (extends D19).
- **D83. `config_hash` and `config` in `meta.json`:** the hash covers the parsed config (defaults filled in, keys sorted), not the file bytes, so comments, formatting and key order don't change it. The same config is stored in `meta.json`, so M2 `compare` can show what changed between two runs.
  - `${VAR}` stays unexpanded. Secrets typed directly into the config (secret headers, `judge.api_key`, passwords and keys in URLs, body fields named like a secret) are stored as `***`, so changing only such a value doesn't change the hash.
  - Paths are relative to the config file, so the hash is the same on every machine.
  - The contents of every file the config refers to (extra abbreviations, refusal patterns, boilerplate) are part of the hash. `config_files` in `meta.json` holds each file's own hash (as in D1), so M2 `compare` can say which file changed.
- **D89. Typed secrets:** a secret header or `judge.api_key` without `${VAR}` gives a warning that recommends `${VAR}`.
- **D86. Location:** `.ragdiff/` is next to the config file. `ragdiff init` adds `.ragdiff/` to `.gitignore`, creating it if missing, because runs contain document text and answers.

### 19.19 Running (§8, §16)

- **D87. Mistakes first:** the tag, dataset, language files, environment variables and Python import are all checked before the first question is sent.
- **D88. A check that crashes** is `skip` with detail "check crashed: …"; the other checks and cases continue. Reports must count these separately, never silently.

### 19.20 Console report for one run (§12)

- **D90. Contents:** a header (tag, case count, duration, short dataset hash), a "PARTIAL RUN (--only-tags …)" banner when filtered, a table per check (passed, failed, skipped, average score, plus averages of recall@k and mrr@k), counts of target errors, ambiguous partials, empty answers and crashed checks (shown even when 0), latency, failing cases, errors and warnings. It uses stored data only, so `show` prints the same report. `duration_s` is added to `meta.json` for this.
- **D91. Latency:** p50 and p95 of the stored `latency_ms`, over the cases the target answered. Failed requests are left out, since a refused connection or a timeout says nothing about speed.
- **D92. Long lists:** at most 20 failures (sorted by check) and 20 errors are listed; `--all` lists everything. Details are cut to about 200 characters either way; `results.jsonl` has the full text.
- **D93. Consoles without Bangla:** ragdiff never crashes on text the console can't encode. It prints a one-line hint (use Windows Terminal or `--format json`) and replaces the characters with "?".
- **D94. Hard citation failures score 0** (extends D62): a citation whose chunk was not retrieved, or whose number or negation changed, scores 0, so the average agrees with the pass count. `detail` keeps the raw value as "similarity". This also applies to a quote below the threshold; one that is only dissimilar keeps its score.
- **D95. Redactions are stored:** `redactions` in `meta.json` holds the name of each redacted variable and a count, never values, and `show` displays them. A secret typed into a header is listed as `target.headers.NAME`.
- **D96. `--format json`** for `run` and `show` prints `run` (the contents of `meta.json`), `summary` and `cases` (every case with its checks; raw responses stay in `responses.jsonl`). It is written as UTF-8 bytes to stdout whatever the console's code page is, without `\u` escapes. Warnings and everything else go to stderr.

### 19.21 `init` and `validate` (§7)

- **D97. `init`** never changes an existing file: each is skipped and reported. `.gitignore` only gets the `.ragdiff/` line, once. With `--config PATH`, the files are created next to that path.
- **D98. `validate`** prints the number of cases, counts by type and by language, how many have `expected_chunk_ids`, and how many are `must_refuse`. It warns if either of the last two is zero. Warnings don't change the exit code; errors exit 2.
- **D99. `validate --ping`** sends the first case's question once and checks `answer`, `contexts` and `citations` separately, so every problem is reported at once with the `response_map` key to fix. A missing or malformed `answer`, or malformed `contexts` or `citations`, exits 2. Missing `contexts` or `citations` are only reported, with the checks that will be skipped, because the contract doesn't require them. Everything printed is redacted as strictly as error messages (D78), short secrets included. A stuck sync call is cut off as in D79.

### 19.22 `run` and `show` (§7)

- **D100. `show` without a tag** lists finished runs, newest first: tag, creation time (UTC), case count, and PARTIAL with the tags if filtered. `show` never reads the config, so it works when the config is broken or missing.
- **D101. `run`** ends with the run folder and "View again: ragdiff show TAG" (on stderr with `--format json`).
- **D102. A run stopped with Ctrl+C** exits 2 and says where the finished cases are. `--config` goes before the command; `--verbose` works before or after it.
- **D103. `--output FILE` (`-o`)** with `--format json` writes the JSON to a file as UTF-8, so the shell can't re-encode it (PowerShell 5.1 does when redirecting with `>`). The path is relative to the current folder and an existing file is replaced. Using it without `--format json`, or with a folder that doesn't exist, exits 2 before anything runs. If writing fails later, the run is still saved and the exit code is 2.
- **D104. Test speed:** coverage comes before speed. The whole suite should stay under 30 s; if needed, slow tests get `@pytest.mark.slow`, and CI always runs everything.

### 19.23 Still open

- Real Bangla test strings (Road Transport Act PDF, model outputs): the owner will add them to `tests/fixtures/bn_real.txt` and say when they are there. Normalizer work (M1 plan step 6) goes ahead without them; the tests are extended afterwards (§9.1).
