# Takumi

**Takumi** (Japanese: master craftsman) is Ekido's agent for your own machine: a single Go binary that works in your terminal, on your
code and files, with a model you choose. By default it talks to a model server on the same machine (llama.cpp, Ollama, vLLM), so
nothing leaves the computer unless you point it at a hosted API.

Takumi started as Piyush Garg's personal project on 15 October 2026 and moved to Ekido on 31 December 2026, which now owns it.

## Features

- **Local first:** an offline mode, and the default provider is a model server on `127.0.0.1`; Ollama, OpenAI-compatible APIs, Anthropic, OpenRouter
  and DeepSeek also work
- **Agent loop** with turn, tool-call and token budgets, streaming, and parallel-safe tool dispatch
- **Tools:** `read`, `write`, `edit`, `bash`, `grep`, `glob`, MCP servers, and tool search, so a small model sees few schemas at once
- **Approvals:** `auto`, `approve` and `plan` modes, dangerous-command screening, fail-closed headless mode
- **Path jail:** file tools stay inside the working folder; symlink escapes are blocked
- **Terminal UI** with sessions, skills and hooks; **headless mode** (`takumi run`) for scripts and CI
- **Evals:** `takumi eval` scores a model on tool-calling suites

## Install

Build from source with Go 1.25.3 or later.

```bash
git clone https://github.com/ekido-ai/takumi.git
cd takumi
go build -o takumi ./cmd/takumi
```

## Quick start

```bash
# 1. Start a local model server (any GGUF model with tool calling), e.g. llama.cpp:
llama-server -m model.gguf --jinja --port 8080

# 2. Interactive mode
./takumi

# 3. Headless mode
./takumi run "add input validation to the login handler" --workdir ./myproject

# Other providers
./takumi --provider ollama --model qwen3:8b
ANTHROPIC_API_KEY=... ./takumi --provider anthropic
```

`~/.takumi/config.yaml` is created on first run:

```yaml
default_provider: local
providers:
  - name: local
    base_url: http://127.0.0.1:8080/v1
  - name: ollama
    base_url: http://localhost:11434/v1
mode: auto        # auto | approve | plan
max_turns: 25
```

## Commands

| Command | Description |
|---|---|
| `takumi` | Interactive terminal UI |
| `takumi run "task"` | Headless single-task run |
| `takumi eval suite.yaml` | Score a model on a tool-calling suite |
| `takumi version` | Version |

Use `/help` for common commands and `/help all` for the full list, and `/plan` for read-only planning. Enter sends, Alt+Enter adds a
newline, Ctrl+C interrupts the turn or exits when idle. In approval prompts, Y allows, A/D remembers the choice for this session,
N or Esc denies.

## Offline mode

`takumi --offline` (also `takumi run --offline`, `takumi eval --offline`, or `offline: true` in the config) keeps Takumi's own
traffic on this machine:

- the provider must have a `base_url` on localhost, or Takumi will not start;
- its HTTP client ignores proxy settings and refuses any address that does not resolve to loopback, so a redirect or DNS answer
  cannot send a request elsewhere;
- bash commands that plainly reach the network (`curl`, `wget`, `ssh`, `git push`, `pip install`, `npm install` and similar) are
  denied, even if you allowed them earlier in the session.

What it does not do: programs Takumi starts (bash commands, MCP servers, hooks) are not sandboxed, and a program can still open a
connection by itself. For a hard guarantee, run Takumi in a container or VM without a network.

## Small-model mode

`takumi --small` (also `takumi run --small`, or `small_model: true` in the config) is for models of a few billion parameters:

- a short system prompt (a custom prompt is kept);
- the six core tools (`read`, `grep`, `glob`, `edit`, `write`, `bash`) are sent directly, without the tool-search step; MCP tools
  are not sent in this mode;
- one tool call per turn (`parallel_tool_calls: false`);
- when a call's arguments are wrong, the reply includes the tool's schema, and an unknown tool name gets the list of tools.

With llama.cpp, start the server with `--jinja` so that tool calls use the model's own template and grammar. Whether this mode
helps a given model is for `takumi eval --small` to show; we have not published numbers yet.

## Evals

`takumi eval` scores a model on a suite of tool-calling tasks. A suite (YAML) defines pretend tools, each with a JSON Schema and canned
replies, and tasks, each with a prompt and the rules a correct run must meet: which tools to call with which arguments, which tools
must not be called, and what the final answer must or must not contain. The agent sees only the suite's tools; no file, shell or
network tool is registered in an eval. Temperature and seed come from the suite, so a run can be repeated.

```
llama-server -m model.gguf --jinja --port 8080
takumi eval examples/eval/orders.yaml --base-url http://127.0.0.1:8080/v1 --repeat 3
```

Each run is written to `eval-results/<task>__r<n>.json` (calls, invalid calls and why, turns, tokens, time, failures), with a
`summary.json` holding the pass rate and the share of valid tool calls. Any OpenAI-compatible server works; `--api-key-env NAME`
reads a key for hosted ones.

## Architecture

```
cmd/takumi/          CLI entry
internal/
  core/              agent loop, events
  tools/             tool registry and built-in tools (jailed to the working folder)
  providers/         model backends (OpenAI-compatible, Anthropic)
  policy/            approvals and dangerous-command screening
  eval/              tool-calling evals
  mcp/ hooks/ skills/ session/ compact/ config/ tui/
examples/eval/       an example eval suite
```

`go vet ./...` and `go test ./...` run on every pull request. See [CREDITS.md](CREDITS.md) for the projects whose ideas Takumi uses.

## Licence

Copyright (c) 2026 Ekido. All rights reserved; see [LICENSE](LICENSE).
