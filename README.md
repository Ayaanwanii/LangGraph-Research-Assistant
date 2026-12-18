# LangGraph Research Assistant

A terminal assistant for researching SQLite and PostgreSQL deployment and SQLite write-ahead logging (WAL). It accepts a free-text question, searches a small local catalog, opens relevant passages and answers with numbered citations. Follow-ups can reuse the passages after Python restarts.

## Run the live demo

Use **Python 3.11** and **llama.cpp**. The tested local model is Qwen3-4B-Instruct-2507, Q4_K_M. The first setup needs internet and about 2.5 GB for model weights, plus space for Python dependencies. The model and graph can run locally after installation. An Apple Silicon Mac with 8 GB of unified memory was used for rehearsal.

From the extracted project directory on macOS or Linux:

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

**Terminal 1.** Install llama.cpp if needed. On macOS with Homebrew, use `brew install llama.cpp`. On Linux, install a llama.cpp release that provides `llama-server` on PATH. In the activated environment, run:

```sh
sh start-model.sh
```

The launcher fetches the pinned GGUF file, verifies its SHA-256 digest, caches it under `~/.cache/langgraph-research-assistant/` (or `$XDG_CACHE_HOME`), and serves it on loopback port 18423. Leave this terminal open. Wait for the model server to report that it is listening. [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases) · [Model card and weights](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF)

**Terminal 2.** Open the same project directory and start the presenter-led demo:

```sh
. .venv/bin/activate
python demo.py
```

Press Enter before each question. All four answers are generated live. Each step launches the production CLI in a fresh Python process with the same temporary database and thread ID. The demo cleans up its own checkpoint file on exit. For an uninterrupted rehearsal, use `python demo.py --auto`. A [transcript from a clean installation](docs/live-demo.txt) shows one complete run.

| Step | What the reviewer can observe |
| --- | --- |
| Compare deployment | The planner chooses retrieval, the trace names both tools, and the answer cites the SQLite and PostgreSQL passages. |
| Resume and ask “which of those two?” | A new process loads the conversation and uses the earlier evidence to identify SQLite. |
| Request an exact laptop benchmark | The corpus lacks measurements. The assistant reports the gap. |
| Ask about WAL writers | The same session recovers and cites the separate concurrency passage. |

## Ask your own questions

```sh
python -m research_agent.cli --trace --thread study
```

Try “How do readers and writers interact in SQLite WAL mode?” and then “Summarize that in one sentence.” Type `/quit` and run the same command to resume. Omit `--thread` to create a fresh ID. The CLI prints the ID. Use `--ask` for a single question:

```sh
python -m research_agent.cli --thread study --trace --ask "Which source supports that answer?"
```

The default checkpoint file is `.research/checkpoints.sqlite`. Use `--db PATH` to choose another. Keep the same path and thread ID when resuming. Operate one active CLI per thread. The CLI reads the `.env` in the current directory. The default configuration works for the bundled launcher.

## Model configuration and troubleshooting

The adapter uses the OpenAI Python SDK's chat completions interface with a JSON Schema response format for both decisions and answers. To use an existing compatible endpoint, set `RESEARCH_BASE_URL` to its API base URL, `RESEARCH_MODEL` to its model ID and `RESEARCH_API_KEY` to its credential. The local server accepts the placeholder `local`. A remote provider receives the question, recent conversation and supplied source text. The shipped configuration uses the loopback endpoint.

If the CLI reports that the model could not complete a turn, check the server terminal and run `curl http://127.0.0.1:18423/v1/models`. Confirm that the alias matches `.env` and that the endpoint supports strict JSON Schema. Restart the server if necessary and enter the question again. An empty catalog search or a question outside the corpus can legitimately produce an evidence-gap message.

## Workflow and state

```text
START → Planner ── search / read ──→ Researcher
           ↑                             │
           └── result or tool error ─────┘
           │
           └── answer / clarify / report gap ──→ Responder → END
```

The planner is an LLM that chooses one typed action at a time. The researcher dispatches to two Python functions. Search ranks metadata by token overlap and returns passage IDs. Reading an ID loads the evidence snapshot. The responder selects from those snapshots, validates the model's citation IDs, and numbers the links from catalog metadata. A source ID establishes provenance. Verifying that the wording follows from the passage still requires reading the evidence.

LangGraph's SQLite checkpointer stores messages, passage snapshots and the last answer's source IDs under each thread. Each new input resets the search candidates, attempts and current selection. The researcher can run up to six times per turn. A repeated action ends retrieval. The assistant can answer with available material or report the remaining gap.

## Source catalog and scope

The catalog contains attributed, human-readable **summaries** of three official documentation sections. Search uses the local catalog. It performs no live web requests. Add a source to `data/sources.json` with a unique ID, title, publisher, section, canonical URL, retrieval date, descriptive keywords and a passage. Use a new ID when changing the meaning of a passage so previously checkpointed citations remain intelligible. To expand beyond databases, update the planner's domain description and CLI welcome text, then add coverage for the new questions.

## Verification and deliverables

```sh
python -m pytest -q
```

The automated tests run without model weights, a server or credentials. They drive the real graph with scripted structured decisions and temporary SQLite checkpoints, covering routing, citations, search, isolation, bounded loops and recovery. The live demo exercises model judgment separately. Exact wording and action order can vary across model builds.

| Location | Contents |
| --- | --- |
| `research_agent/graph.py`, `state.py` | Three graph nodes, conditional routing, evidence validation and state contract |
| `research_agent/model.py`, `tools.py` | Structured planning and synthesis, catalog search and passage retrieval |
| `research_agent/cli.py`, `demo.py` | Interactive CLI, one-shot questions and presenter-led demo |
| `data/sources.json`, `tests/` | Attributed passages and automated acceptance tests |
| `docs/architecture.pdf` | Architecture diagram, trade-offs, implementation challenge and proposed improvement |
