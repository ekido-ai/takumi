# Credits

Takumi uses ideas from these agent harnesses. Thank you to their authors:

- **Claude Code** (Anthropic): hooks, the split between cached and per-session system prompt, dangerous-command and broad-allow
  guards, per-tool read-only and concurrency flags
- **Codex CLI** (OpenAI): the read/write-lock tool scheduler and canonical approval keys
- **opencode**: silent declines that end a turn cleanly, the retry cap, batch rejection
- **Pi**: context compaction at a turn boundary, skills, retry classification, the BM25 tool-search ranker, steering messages, the
  file mutation queue, session branches
- **Antigravity**: on-demand tool discovery and per-dimension budgets
- **Goose**: the permission store
