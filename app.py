"""Tiny 100% local web UI for querying the hybrid search index and reading grounded answers."""

import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx

import config
from search import hybrid_search

HOST = os.getenv("APP_HOST", "127.0.0.1")
PORT = int(os.getenv("APP_PORT", "8000"))

HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Hybrid Search Lab</title>
  <style>
    :root {
      --bg: #fafafa;
      --card: #ffffff;
      --border: #e5e7eb;
      --text: #111827;
      --muted: #6b7280;
      --accent: #2563eb;
      --accent-soft: #eff6ff;
      --code-bg: #f3f4f6;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.6;
    }
    main {
      max-width: 780px;
      margin: 0 auto;
      padding: 40px 20px 80px;
    }
    h1 {
      margin: 0 0 6px;
      font-size: 1.5rem;
      letter-spacing: -0.02em;
    }
    .subtitle {
      margin: 0 0 24px;
      color: var(--muted);
      font-size: 0.92rem;
    }
    form {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 14px;
      box-shadow: 0 1px 2px rgba(0,0,0,0.03);
    }
    .query-row {
      display: flex;
      gap: 10px;
    }
    input[type="text"] {
      flex: 1;
      font-size: 1rem;
      padding: 10px 12px;
      border: 1px solid var(--border);
      border-radius: 8px;
      outline: none;
    }
    input[type="text"]:focus {
      border-color: var(--accent);
      box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12);
    }
    button[type="submit"] {
      background: var(--accent);
      color: white;
      border: none;
      border-radius: 8px;
      padding: 0 18px;
      font-size: 0.95rem;
      font-weight: 500;
      cursor: pointer;
    }
    button[type="submit"]:disabled {
      opacity: 0.6;
      cursor: wait;
    }
    .knobs {
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      align-items: center;
      margin-top: 12px;
      padding-top: 10px;
      border-top: 1px solid var(--border);
      font-size: 0.85rem;
      color: var(--muted);
    }
    .knobs label {
      display: inline-flex;
      align-items: center;
      gap: 6px;
    }
    .knobs select, .knobs input[type="number"] {
      font-size: 0.85rem;
      padding: 3px 6px;
      border: 1px solid var(--border);
      border-radius: 6px;
      background: white;
    }
    .samples {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 12px;
    }
    .chip {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 4px 11px;
      font-size: 0.8rem;
      color: var(--muted);
      cursor: pointer;
    }
    .chip:hover {
      border-color: var(--accent);
      color: var(--accent);
    }
    .card {
      margin-top: 22px;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 20px 22px;
    }
    .card-header {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      margin-bottom: 10px;
    }
    .card-title {
      font-size: 0.8rem;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--muted);
    }
    .meta {
      font-size: 0.8rem;
      color: var(--muted);
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    .answer p { margin: 0 0 12px; }
    .answer p:last-child { margin-bottom: 0; }
    .answer ul, .answer ol { margin: 6px 0 12px; padding-left: 22px; }
    .answer code {
      background: var(--code-bg);
      padding: 2px 5px;
      border-radius: 4px;
      font-size: 0.88em;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    .answer pre {
      background: var(--code-bg);
      padding: 12px;
      border-radius: 8px;
      overflow-x: auto;
      font-size: 0.85rem;
    }
    .answer pre code { background: none; padding: 0; }
    .cite {
      display: inline-block;
      background: var(--accent-soft);
      color: var(--accent);
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.82em;
      padding: 1px 6px;
      border-radius: 4px;
    }
    .error {
      color: #b91c1c;
      background: #fef2f2;
      border-color: #fecaca;
    }
    details.sources {
      margin-top: 16px;
    }
    details.sources summary {
      cursor: pointer;
      font-size: 0.88rem;
      color: var(--muted);
      user-select: none;
    }
    .chunk {
      margin-top: 10px;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px 16px;
    }
    .chunk-head {
      display: flex;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
      font-size: 0.85rem;
      margin-bottom: 8px;
    }
    .chunk-path {
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-weight: 600;
      color: var(--accent);
    }
    .chunk-section {
      color: var(--muted);
      font-size: 0.82rem;
    }
    .scores {
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.78rem;
      color: var(--muted);
    }
    .chunk-body {
      margin: 0;
      white-space: pre-wrap;
      font-size: 0.86rem;
      color: #374151;
      max-height: 220px;
      overflow-y: auto;
    }
    .hidden { display: none; }
  </style>
</head>
<body>
  <main>
    <h1>Hybrid Search Lab</h1>
    <p class="subtitle">Local pgvector + Postgres FTS + RRF + Cross-Encoder Rerank + Ollama</p>

    <form id="search-form">
      <div class="query-row">
        <input id="query" type="text" placeholder="Ask a FastAPI docs question..." autocomplete="off" autofocus required />
        <button id="submit-btn" type="submit">Ask</button>
      </div>
      <div class="knobs">
        <label>Mode
          <select id="mode">
            <option value="hybrid" selected>hybrid</option>
            <option value="vector">vector</option>
            <option value="keyword">keyword</option>
          </select>
        </label>
        <label>
          <input id="rerank" type="checkbox" checked /> Rerank (top 20 &rarr; top K)
        </label>
        <label>Top K
          <input id="top-k" type="number" min="1" max="20" value="5" style="width: 56px" />
        </label>
      </div>
    </form>

    <div class="samples">
      <button class="chip" type="button">How do lifespan dependencies work with scope="lifespan"?</button>
      <button class="chip" type="button">Why shouldn't I use "*" for CORS with credentials?</button>
      <button class="chip" type="button">How do I limit request body size with max_body_size?</button>
      <button class="chip" type="button">How do I stream Server-Sent Events (SSE)?</button>
    </div>

    <div id="status" class="card hidden"></div>
    <section id="answer-card" class="card hidden">
      <div class="card-header">
        <span class="card-title">Answer</span>
        <span id="timing" class="meta"></span>
      </div>
      <div id="answer-body" class="answer"></div>
    </section>

    <details id="sources-wrap" class="sources hidden">
      <summary id="sources-summary">Retrieved chunks</summary>
      <div id="sources-list"></div>
    </details>
  </main>

  <script>
    const form = document.getElementById("search-form");
    const queryEl = document.getElementById("query");
    const modeEl = document.getElementById("mode");
    const rerankEl = document.getElementById("rerank");
    const topKEl = document.getElementById("top-k");
    const submitBtn = document.getElementById("submit-btn");
    const statusEl = document.getElementById("status");
    const answerCard = document.getElementById("answer-card");
    const answerBody = document.getElementById("answer-body");
    const timingEl = document.getElementById("timing");
    const sourcesWrap = document.getElementById("sources-wrap");
    const sourcesSummary = document.getElementById("sources-summary");
    const sourcesList = document.getElementById("sources-list");

    function escapeHtml(str) {
      return str.replace(/[&<>"']/g, c => ({
        "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
      }[c]));
    }

    function renderMarkdown(md) {
      const codeBlocks = [];
      let text = escapeHtml(md).replace(/```[a-zA-Z]*\\n([\\s\\S]*?)```/g, (_, code) => {
        codeBlocks.push(`<pre><code>${code.trim()}</code></pre>`);
        return `@@CODEBLOCK_${codeBlocks.length - 1}@@`;
      });

      const inline = s => s
        .replace(/`([^`]+)`/g, "<code>$1</code>")
        .replace(/\\*\\*([^*]+)\\*\\*/g, "<strong>$1</strong>")
        .replace(/\\[([^\\]]+)\\]\\(([a-z0-9/_-]+\\.md[^)]*)\\)/gi, '<span class="cite">$1 ($2)</span>')
        .replace(/\\[([a-z0-9/_-]+\\.md)\\]/gi, '<span class="cite">$1</span>');

      const blocks = text.split(/\\n\\n+/).map(block => {
        const trimmed = block.trim();
        if (/^@@CODEBLOCK_\\d+@@$/.test(trimmed)) return trimmed;
        const lines = trimmed.split("\\n");
        if (lines.every(l => /^[-*]\\s+/.test(l.trim()))) {
          return "<ul>" + lines.map(l => `<li>${inline(l.trim().replace(/^[-*]\\s+/, ""))}</li>`).join("") + "</ul>";
        }
        if (lines.every(l => /^\\d+\\.\\s+/.test(l.trim()))) {
          return "<ol>" + lines.map(l => `<li>${inline(l.trim().replace(/^\\d+\\.\\s+/, ""))}</li>`).join("") + "</ol>";
        }
        return `<p>${inline(trimmed).replace(/\\n/g, "<br/>")}</p>`;
      });

      let html = blocks.join("");
      codeBlocks.forEach((b, i) => { html = html.replace(`@@CODEBLOCK_${i}@@`, b); });
      return html;
    }

    function formatScores(c) {
      const parts = [];
      if (c.rerank_score !== undefined) parts.push(`rerank=${c.rerank_score.toFixed(3)}`);
      if (c.rrf_score !== undefined) parts.push(`rrf=${c.rrf_score.toFixed(4)}`);
      if (c.vector_rank !== undefined) parts.push(`vec=#${c.vector_rank} (${c.vector_score.toFixed(2)})`);
      if (c.keyword_rank !== undefined) parts.push(`kw=#${c.keyword_rank} (${c.keyword_score.toFixed(2)})`);
      return parts.join(" · ");
    }

    async function runQuery(q) {
      statusEl.className = "card";
      statusEl.textContent = "Searching docs and generating answer...";
      answerCard.classList.add("hidden");
      sourcesWrap.classList.add("hidden");
      submitBtn.disabled = true;

      try {
        const res = await fetch("/api/ask", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            query: q,
            mode: modeEl.value,
            use_reranker: rerankEl.checked,
            top_k: parseInt(topKEl.value, 10) || 5,
          }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Request failed");

        statusEl.classList.add("hidden");
        answerCard.classList.remove("hidden");
        timingEl.textContent = `search ${data.search_ms}ms · llm ${data.llm_ms}ms · ${data.model}`;
        answerBody.innerHTML = data.llm_error
          ? `<p style="color:#b91c1c"><strong>Ollama error:</strong> ${escapeHtml(data.llm_error)}</p>`
          : renderMarkdown(data.answer);

        sourcesWrap.classList.remove("hidden");
        sourcesSummary.textContent = `Retrieved chunks (${data.chunks.length}) — click to inspect scores & text`;
        sourcesList.innerHTML = data.chunks.map((c, idx) => `
          <div class="chunk">
            <div class="chunk-head">
              <div>
                <span class="chunk-path">[${idx + 1}] ${escapeHtml(c.source_path)}</span>
                <div class="chunk-section">${escapeHtml(c.heading_path)}</div>
              </div>
              <div class="scores">${escapeHtml(formatScores(c))}</div>
            </div>
            <pre class="chunk-body">${escapeHtml(c.content)}</pre>
          </div>
        `).join("");
      } catch (err) {
        statusEl.className = "card error";
        statusEl.textContent = `Error: ${err.message}`;
      } finally {
        submitBtn.disabled = false;
      }
    }

    form.addEventListener("submit", e => {
      e.preventDefault();
      const q = queryEl.value.trim();
      if (q) runQuery(q);
    });

    document.querySelectorAll(".chip").forEach(btn => {
      btn.addEventListener("click", () => {
        queryEl.value = btn.textContent;
        runQuery(btn.textContent);
      });
    });
  </script>
</body>
</html>
"""


def generate_answer(question: str, chunks: list[dict]) -> str:
    context = "\n\n---\n\n".join(
        f"[{i}] source: {c['source_path']} | section: {c['heading_path']}\n{c['content']}"
        for i, c in enumerate(chunks, start=1)
    )
    payload = {
        "model": config.LLM_MODEL,
        "stream": False,
        "options": {"temperature": 0},
        "messages": [
            {
                "role": "system",
                "content": (
                    "You answer FastAPI questions using ONLY the provided documentation excerpts. "
                    "Be clear, concise, and readable. Cite exact source paths in square brackets, "
                    "for example [tutorial/background-tasks.md]. "
                    "If the excerpts do not contain the answer, say you do not know."
                ),
            },
            {"role": "user", "content": f"Documentation excerpts:\n\n{context}\n\nQuestion: {question}"},
        ],
    }
    resp = httpx.post(f"{config.OLLAMA_URL}/api/chat", json=payload, timeout=120.0)
    resp.raise_for_status()
    return resp.json()["message"]["content"].strip()


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, data: dict, status: int = 200) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path not in {"/", "/index.html"}:
            self.send_error(404)
            return
        body = HTML.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        if self.path != "/api/ask":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length))
            query = str(req.get("query", "")).strip()
            if not query:
                self._send_json({"error": "Query cannot be empty."}, status=400)
                return

            mode = req.get("mode", config.SEARCH_MODE)
            use_reranker = bool(req.get("use_reranker", config.USE_RERANKER))
            top_k = max(1, min(20, int(req.get("top_k", config.FINAL_TOP_K))))

            t0 = time.perf_counter()
            chunks = hybrid_search(query, top_k=top_k, mode=mode, use_reranker=use_reranker)
            search_ms = round((time.perf_counter() - t0) * 1000)

            t1 = time.perf_counter()
            answer = ""
            llm_error = None
            try:
                answer = generate_answer(query, chunks)
            except Exception as exc:
                llm_error = f"{exc} (is `ollama serve` running?)"
            llm_ms = round((time.perf_counter() - t1) * 1000)

            self._send_json(
                {
                    "query": query,
                    "answer": answer,
                    "llm_error": llm_error,
                    "model": config.LLM_MODEL,
                    "search_ms": search_ms,
                    "llm_ms": llm_ms,
                    "chunks": chunks,
                }
            )
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)


if __name__ == "__main__":
    print(f"Hybrid Search UI running at http://{HOST}:{PORT}  (Ctrl+C to stop)")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
