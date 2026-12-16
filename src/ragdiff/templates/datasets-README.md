# Golden dataset

`golden.jsonl` holds the questions ragdiff asks your RAG system, one JSON object per line. The
three cases in it are made-up examples. Replace them with real questions about your documents.

| Field | Required | Meaning |
|---|---|---|
| `id` | yes | A unique name for the case |
| `question` | yes | What to ask |
| `lang` | no | `en`, `bn`, `bn-latn` (Banglish) or another language code. Default: `default_lang` in `ragdiff.yaml` |
| `type` | no | `answerable` (default), `unanswerable`, or `trick` (the question has a false assumption) |
| `expected_answer` | no | A correct answer, for the LLM judge in a later version |
| `expected_chunk_ids` | no | Ids of the chunks that should be retrieved. Without them the retrieval check is skipped |
| `must_refuse` | no | `true` if the right response is "I don't know". Default: `true` for `unanswerable`, otherwise `false` |
| `pair_id` | no | The same value on cases that ask one question in different languages |
| `tags` | no | Labels, to run only some cases with `--only-tags` |

Include some questions your documents can't answer. They are the only way to catch a system that
makes things up. JSONL has no comments, so keep notes here.

Check the file with `ragdiff validate`.
