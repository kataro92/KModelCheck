"""
Local AI model dashboard: discover Ollama / LM Studio models and benchmark tokens/sec.
"""

import time
from typing import Any, Dict, List, Tuple

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

OLLAMA_BASE = "http://127.0.0.1:11434"
LMSTUDIO_BASE = "http://127.0.0.1:1234"

BENCHMARK_PROMPT = (
    "In 3–5 sentences, explain what a hash table is and give one use case. "
    "Be concise and technical."
)
# Keep generation short so large models finish in reasonable time.
OLLAMA_NUM_PREDICT = 128

app = FastAPI(title="KModelCheck", description="Local model list & tokens/sec")


async def fetch_ollama_models(client: httpx.AsyncClient) -> List[Dict[str, Any]]:
    try:
        r = await client.get(f"{OLLAMA_BASE}/api/tags", timeout=5.0)
        r.raise_for_status()
        data = r.json()
    except (httpx.RequestError, httpx.HTTPStatusError):
        return []
    out: List[Dict[str, Any]] = []
    for m in data.get("models") or []:
        name = m.get("name") or m.get("model")
        if not name:
            continue
        out.append(
            {
                "id": f"ollama:{name}",
                "provider": "ollama",
                "name": name,
                "size_bytes": m.get("size"),
                "modified_at": m.get("modified_at"),
            }
        )
    return out


async def fetch_lmstudio_models(client: httpx.AsyncClient) -> List[Dict[str, Any]]:
    try:
        r = await client.get(f"{LMSTUDIO_BASE}/v1/models", timeout=5.0)
        r.raise_for_status()
        data = r.json()
    except (httpx.RequestError, httpx.HTTPStatusError):
        return []
    out: List[Dict[str, Any]] = []
    for m in data.get("data") or []:
        mid = m.get("id")
        if not mid:
            continue
        out.append(
            {
                "id": f"lmstudio:{mid}",
                "provider": "lmstudio",
                "name": mid,
            }
        )
    return out


def parse_model_id(full_id: str) -> Tuple[str, str]:
    if ":" not in full_id:
        raise ValueError("Invalid model id")
    provider, name = full_id.split(":", 1)
    if provider not in ("ollama", "lmstudio") or not name:
        raise ValueError("Invalid model id")
    return provider, name


async def benchmark_ollama(client: httpx.AsyncClient, model: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    r = await client.post(
        f"{OLLAMA_BASE}/api/generate",
        json={
            "model": model,
            "prompt": BENCHMARK_PROMPT,
            "stream": False,
            "options": {"num_predict": OLLAMA_NUM_PREDICT},
        },
        timeout=600.0,
    )
    wall_s = time.perf_counter() - t0
    if r.status_code != 200:
        return {
            "ok": False,
            "error": r.text[:500] or f"HTTP {r.status_code}",
            "wall_seconds": wall_s,
        }
    body = r.json()
    eval_count = body.get("eval_count") or 0
    eval_ns = body.get("eval_duration") or 0
    load_ns = body.get("load_duration") or 0
    tps = None
    if eval_ns > 0 and eval_count > 0:
        tps = eval_count / (eval_ns / 1e9)
    return {
        "ok": True,
        "tokens_generated": eval_count,
        "eval_seconds": eval_ns / 1e9 if eval_ns else None,
        "load_seconds": load_ns / 1e9 if load_ns else None,
        "wall_seconds": wall_s,
        "tokens_per_second": round(tps, 2) if tps is not None else None,
        "response_preview": (body.get("response") or "")[:200],
    }


async def benchmark_lmstudio(client: httpx.AsyncClient, model: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    r = await client.post(
        f"{LMSTUDIO_BASE}/v1/chat/completions",
        json={
            "model": model,
            "messages": [{"role": "user", "content": BENCHMARK_PROMPT}],
            "max_tokens": OLLAMA_NUM_PREDICT,
            "temperature": 0.3,
        },
        timeout=600.0,
    )
    wall_s = time.perf_counter() - t0
    if r.status_code != 200:
        return {
            "ok": False,
            "error": r.text[:500] or f"HTTP {r.status_code}",
            "wall_seconds": wall_s,
        }
    body = r.json()
    usage = body.get("usage") or {}
    completion_tokens = usage.get("completion_tokens")
    text = ""
    try:
        text = body["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        pass
    tps = None
    if completion_tokens and wall_s > 0:
        # LM Studio often omits detailed eval timing; use wall clock as fallback.
        tps = completion_tokens / wall_s
    return {
        "ok": True,
        "tokens_generated": completion_tokens,
        "eval_seconds": None,
        "load_seconds": None,
        "wall_seconds": wall_s,
        "tokens_per_second": round(tps, 2) if tps is not None else None,
        "response_preview": text[:200],
        "note": "LM Studio: tokens/sec uses wall time × reported completion_tokens (approximate).",
    }


@app.get("/api/health")
async def health() -> Dict[str, Any]:
    async with httpx.AsyncClient() as client:
        ollama_ok = False
        lm_ok = False
        try:
            r = await client.get(f"{OLLAMA_BASE}/api/tags", timeout=3.0)
            ollama_ok = r.status_code == 200
        except httpx.RequestError:
            pass
        try:
            r = await client.get(f"{LMSTUDIO_BASE}/v1/models", timeout=3.0)
            lm_ok = r.status_code == 200
        except httpx.RequestError:
            pass
    return {"ollama_reachable": ollama_ok, "lmstudio_reachable": lm_ok}


@app.get("/api/models")
async def list_models() -> Dict[str, Any]:
    async with httpx.AsyncClient() as client:
        ollama = await fetch_ollama_models(client)
        lmstudio = await fetch_lmstudio_models(client)
    return {"models": ollama + lmstudio}


@app.post("/api/benchmark")
async def benchmark(body: Dict[str, Any]) -> Dict[str, Any]:
    mid = (body or {}).get("id")
    if not mid or not isinstance(mid, str):
        raise HTTPException(status_code=400, detail='Missing string field "id"')
    try:
        provider, name = parse_model_id(mid)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid id; use ollama:name or lmstudio:name")

    async with httpx.AsyncClient() as client:
        if provider == "ollama":
            result = await benchmark_ollama(client, name)
        else:
            result = await benchmark_lmstudio(client, name)
    return {"id": mid, **result}


INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Local model performance</title>
  <style>
    :root {
      --bg: #0f1219;
      --panel: #171b26;
      --border: #2a3142;
      --text: #e8ecf4;
      --muted: #8b95a8;
      --accent: #6c9eff;
      --good: #5bd39a;
      --warn: #e6b35c;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Segoe UI", system-ui, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
      min-height: 100vh;
    }
    header {
      padding: 1.5rem 1.75rem;
      border-bottom: 1px solid var(--border);
      background: linear-gradient(180deg, #141824 0%, var(--bg) 100%);
    }
    h1 { font-size: 1.35rem; font-weight: 600; margin: 0 0 0.35rem; }
    .sub { color: var(--muted); font-size: 0.9rem; max-width: 52rem; }
    main { padding: 1.25rem 1.75rem 2.5rem; max-width: 960px; margin: 0 auto; }
    .status {
      display: flex; flex-wrap: wrap; gap: 0.75rem 1.25rem;
      margin-bottom: 1.25rem; font-size: 0.875rem; color: var(--muted);
    }
    .pill {
      display: inline-flex; align-items: center; gap: 0.4rem;
      padding: 0.25rem 0.65rem; border-radius: 999px;
      background: var(--panel); border: 1px solid var(--border);
    }
    .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--warn); }
    .dot.on { background: var(--good); }
    .toolbar { display: flex; flex-wrap: wrap; gap: 0.5rem; margin-bottom: 1rem; }
    button {
      font: inherit; cursor: pointer;
      padding: 0.45rem 0.9rem; border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--panel); color: var(--text);
    }
    button:hover { border-color: var(--accent); color: var(--accent); }
    button:disabled { opacity: 0.45; cursor: not-allowed; }
    button.primary {
      background: #243456; border-color: #3d5a9e; color: #dbe8ff;
    }
    table {
      width: 100%; border-collapse: collapse; font-size: 0.875rem;
      background: var(--panel); border-radius: 10px; overflow: hidden;
      border: 1px solid var(--border);
    }
    th, td { text-align: left; padding: 0.65rem 0.85rem; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-weight: 500; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.04em; }
    tr:last-child td { border-bottom: none; }
    .provider { font-size: 0.75rem; color: var(--muted); text-transform: capitalize; }
    .tps { font-variant-numeric: tabular-nums; font-weight: 600; }
    .tps.na { color: var(--muted); font-weight: 400; }
    .err { color: #f08080; font-size: 0.8rem; max-width: 14rem; word-break: break-word; }
    .spin { display: inline-block; width: 0.9rem; height: 0.9rem;
      border: 2px solid var(--border); border-top-color: var(--accent);
      border-radius: 50%; animation: r 0.7s linear infinite; vertical-align: middle; margin-right: 0.35rem; }
    @keyframes r { to { transform: rotate(360deg); } }
  </style>
</head>
<body>
  <header>
    <h1>Local AI model performance</h1>
    <p class="sub">
      Lists models exposed by <strong>Ollama</strong> (port 11434) and <strong>LM Studio</strong> (port 1234).
      Ollama reports accurate tokens/s from engine timing; LM Studio uses completion token count ÷ wall time when available.
    </p>
  </header>
  <main>
    <div class="status" id="health"></div>
    <div class="toolbar">
      <button type="button" id="refresh">Refresh list</button>
      <button type="button" class="primary" id="benchAll">Benchmark all</button>
    </div>
    <table>
      <thead>
        <tr>
          <th>Model</th>
          <th>Provider</th>
          <th>Tokens/s</th>
          <th></th>
        </tr>
      </thead>
      <tbody id="rows"></tbody>
    </table>
  </main>
  <script>
    const rowsEl = document.getElementById("rows");
    const healthEl = document.getElementById("health");
    let models = [];

    function setHealth(h) {
      healthEl.innerHTML = `
        <span class="pill"><span class="dot ${h.ollama_reachable ? "on" : ""}"></span>Ollama</span>
        <span class="pill"><span class="dot ${h.lmstudio_reachable ? "on" : ""}"></span>LM Studio</span>
      `;
    }

    function rowState(id, html) {
      const tr = document.querySelector(`tr[data-id="${CSS.escape(id)}"]`);
      if (tr) tr.querySelector(".bench-cell").innerHTML = html;
    }

    function render() {
      rowsEl.innerHTML = models.map((m) => {
        const tps = m.tps;
        const tpsCell = tps == null
          ? '<span class="tps na">—</span>'
          : `<span class="tps">${tps}</span>`;
        return `<tr data-id="${m.id}">
          <td><code>${escapeHtml(m.name)}</code></td>
          <td class="provider">${escapeHtml(m.provider)}</td>
          <td>${tpsCell}</td>
          <td class="bench-cell"><button type="button" class="bench-one">Run</button></td>
        </tr>`;
      }).join("");

      rowsEl.querySelectorAll(".bench-one").forEach((btn, i) => {
        btn.addEventListener("click", () => runBench(models[i].id));
      });
    }

    function escapeHtml(s) {
      return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
    }

    async function loadHealth() {
      try {
        const r = await fetch("/api/health");
        setHealth(await r.json());
      } catch (_) {
        setHealth({ ollama_reachable: false, lmstudio_reachable: false });
      }
    }

    async function loadModels() {
      const r = await fetch("/api/models");
      const data = await r.json();
      models = (data.models || []).map((m) => ({ ...m, tps: null, error: null }));
      render();
    }

    async function runBench(id) {
      rowState(id, '<span class="spin"></span>Running…');
      try {
        const r = await fetch("/api/benchmark", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ id }),
        });
        const j = await r.json();
        const m = models.find((x) => x.id === id);
        if (m) {
          if (j.ok && j.tokens_per_second != null) m.tps = j.tokens_per_second;
          else if (j.ok) m.tps = "n/a";
          else m.error = j.error;
        }
        if (!j.ok) {
          rowState(id, `<span class="err">${escapeHtml(j.error || "Failed")}</span> <button type="button" class="retry">Retry</button>`);
          const trErr = document.querySelector(`tr[data-id="${CSS.escape(id)}"]`);
          const retry = trErr && trErr.querySelector(".retry");
          if (retry) retry.onclick = () => runBench(id);
          return;
        }
        const extra = j.note ? ` <span class="provider">${escapeHtml(j.note)}</span>` : "";
        rowState(id, `<button type="button" class="bench-one">Run again</button>${extra}`);
        const tr = document.querySelector(`tr[data-id="${CSS.escape(id)}"]`);
        if (tr) {
          const tps = j.tokens_per_second;
          tr.cells[2].innerHTML = tps == null
            ? '<span class="tps na">n/a</span>'
            : `<span class="tps">${tps}</span>`;
          const again = tr.querySelector(".bench-one");
          if (again) again.onclick = () => runBench(id);
        }
      } catch (e) {
        rowState(id, `<span class="err">${escapeHtml(String(e))}</span>`);
      }
    }

    let benchAllBusy = false;
    document.getElementById("refresh").onclick = async () => {
      await loadModels();
      await loadHealth();
    };
    document.getElementById("benchAll").onclick = async () => {
      if (benchAllBusy || !models.length) return;
      benchAllBusy = true;
      document.getElementById("benchAll").disabled = true;
      for (const m of models) await runBench(m.id);
      benchAllBusy = false;
      document.getElementById("benchAll").disabled = false;
    };

    (async () => {
      await loadHealth();
      await loadModels();
    })();
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    return INDEX_HTML


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8765, reload=False)
