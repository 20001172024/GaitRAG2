# Latency

Generated 2026-12-22T08:00:32+00:00

| endpoint | requests | p50 ms | p95 ms |
|---|---|---|---|
| /analyze | 15 | 142.618 | 163.917 |
| /search | 250 | 1093.316 | 1370.314 |

- /ask skipped: the server has no LLM API key (HTTP 503).
- 5 rounds against http://localhost:8000; warm-up calls excluded.
- /analyze uses the synthetic sample recordings; /search and /ask use the question set with default retrieval settings.
- Numbers depend on the machine (CPU-only inference); record the hardware with them.
