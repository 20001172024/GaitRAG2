# Deploying GaitRAG (Render + Neon)

The app runs as one Docker container (API + dashboard, same origin) on a free Render
web service, with a free Neon Postgres database (pgvector) for the paper index.
`render.yaml` describes the service; Render redeploys `main` after GitHub Actions CI
passes.

Check current free-tier limits on both sites before relying on them; they change.

## One-time setup (about 15 minutes)

### 1. Database: Neon

1. Sign up at <https://neon.tech> and create a project in **AWS US East (N. Virginia)**,
   next to the Render region in `render.yaml`.
2. Copy the **connection string** from the dashboard. It looks like
   `postgresql://user:password@ep-xxx.us-east-1.aws.neon.tech/neondb?sslmode=require`.
3. Nothing else is needed: the app's migrations run `CREATE EXTENSION vector`.

### 2. Build the paper index (once)

In the GitHub repo, add the secret **Settings → Secrets and variables → Actions →
`DATABASE_URL`** (the Neon string), then run **Actions → Ingest papers → Run workflow**.
It downloads the 24 open-access papers and indexes them into Neon (10–15 minutes).

### 3. App host: Render

1. Sign up at <https://render.com> with GitHub.
2. **New → Blueprint**, pick this repository. Render reads `render.yaml`.
3. When asked, paste `DATABASE_URL` (the Neon string) and, optionally,
   `OPENAI_API_KEY`. Without a key the app works but `/ask` gives no explanations.
4. Apply. The first build takes about 10 minutes.
5. In the service's **Settings → Build & Deploy**, check that **Auto-Deploy** is
   *After CI Checks Pass*.

### 4. Check it

Open `https://<service>.onrender.com` and click **Normal walk**. `/health` should report
`"db":"ok"`, and `/papers` should list 24 papers.

## How it fits the free plan (512 MB, 0.1 CPU)

PyTorch alone needs about 500 MB, so the embedding model and reranker run with
**ONNX Runtime** instead: the same full-precision weights (each model repo's own
`onnx/model.onnx`), with outputs equal to the PyTorch ones to ~1e-6. On the 40-question
eval set, Recall@5, Recall@10 and MRR are identical to the PyTorch run in every
ablation row.

Two further settings keep memory down (`backend/app/rag/onnx_models.py`):

- At image build time, each model is graph-optimized once and saved with its weights in
  a separate file. At runtime that file is **memory-mapped**, so weights live in the page
  cache, which the kernel can reclaim, instead of the heap.
- Weight **prepacking is off**: ONNX Runtime would otherwise keep a second copy of the
  weights for faster matrix multiplication. The cost is about 5% speed.

The free plan's single small CPU share sets the speed: the reranker scores each
candidate passage with a full transformer pass. `render.yaml` therefore sets
`RERANK_CANDIDATES=10` (default 30) and `ONNX_THREADS=1`. On the eval set, reranking 10
instead of 30 candidates gave the same quality within one question: full configuration
Recall@5 0.892 vs 0.904, Recall@10 0.938 vs 0.917, MRR 0.859 vs 0.857.

Measured on the development sandbox under a simulated Render instance (a cgroup limited
to 512 MB of memory and 0.1 CPU), with `RERANK_CANDIDATES=10`:

| | Result |
|---|---|
| Heap at peak | ~340 MB (no out-of-memory kill; the kernel reclaimed page cache) |
| Start-up | ~35 s |
| `/analyze` | ~3 s |
| `/search` | 11–14 s (about 24 s for the first, which builds the BM25 index) |
| `/search` with 30 candidates | 35–49 s |

`/ask` adds the LLM call on top of a search. The real host may differ from this
simulation; check the service's **Metrics** tab after deploying.

## Later

- **After approving norms** in `data/papers/norms_review.csv`: commit, push to `main`,
  then run **Ingest papers** again. It only loads the approved rows; unchanged papers are
  skipped.
- **Cost control:** `/ask` is limited to 20 questions per visitor per hour and 300 per
  day overall (`ASK_LIMIT_PER_CLIENT_PER_HOUR`, `ASK_LIMIT_PER_DAY`). Visitors are told
  apart by `CLIENT_IP_HEADER` (Cloudflare's `CF-Connecting-IP` on Render), never by the
  first `X-Forwarded-For` entry, which a visitor can set. Also set a monthly spending
  limit in your OpenAI account.
- **Sleeping:** free Render services sleep after about 15 minutes without visitors; the
  first visit after that waits up to a minute while the container starts. The dashboard
  says so when a request takes longer than 8 seconds.
- **Rotating secrets:** change them in the Render dashboard (service → Environment); the
  service restarts with the new values.

## Run the production image elsewhere

The same image runs anywhere Docker runs:

```bash
docker build -t gaitrag .
docker run -p 8000:8000 -e DATABASE_URL=... -e OPENAI_API_KEY=... gaitrag          # serve
docker run --rm -e DATABASE_URL=... gaitrag ingest                                  # index papers
```

It needs about 512 MB of RAM. On a machine with more CPU, leave `ONNX_THREADS` unset
and `RERANK_CANDIDATES` at its default of 30.
