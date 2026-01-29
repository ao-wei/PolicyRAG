import { useState } from "react";

type Candidate = {
  id: string;
  doc_id?: string;
  page?: number;
  para_id?: number;
  rrf_rank?: number;
  bm25_score?: number;
  dense_score?: number;
  rerank_score?: number;
  rank?: number;
  text_preview?: string;
  content?: string;
  llm_text?: string;
  metadata?: Record<string, unknown>;
};

export default function DebugPage() {
  const [query, setQuery] = useState("");
  const [topK, setTopK] = useState(5);
  const [retrieveK, setRetrieveK] = useState(50);
  const [useRerank, setUseRerank] = useState(true);
  const [candidates, setCandidates] = useState<Candidate[]>([]);
  const [expanded, setExpanded] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const handleSearch = async () => {
    if (!query.trim()) return;
    setLoading(true);
    const res = await fetch("/api/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        top_k: topK,
        retrieve_k: retrieveK,
        use_rerank: useRerank,
        rrf_k: 60,
      }),
    });
    const data = await res.json();
    setCandidates(data.candidates || []);
    setExpanded(null);
    setLoading(false);
  };

  return (
    <div className="debug-layout">
      <section className="debug-controls">
        <div className="field">
          <label>Query</label>
          <input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="输入问题"
          />
        </div>
        <div className="control-row">
          <div className="field">
            <label>retrieve_k</label>
            <input
              type="number"
              min={1}
              max={100}
              value={retrieveK}
              onChange={(e) => setRetrieveK(Number(e.target.value))}
            />
          </div>
          <div className="field">
            <label>top_k</label>
            <input
              type="number"
              min={1}
              max={20}
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
            />
          </div>
          <label className="toggle">
            <input
              type="checkbox"
              checked={useRerank}
              onChange={(e) => setUseRerank(e.target.checked)}
            />
            <span>Use Rerank</span>
          </label>
        </div>
        <button type="button" onClick={handleSearch} disabled={loading}>
          {loading ? "检索中..." : "Search"}
        </button>
      </section>

      <section className="debug-table">
        <div className="table-head">
          <span>Rank</span>
          <span>Doc</span>
          <span>Page</span>
          <span>Para</span>
          <span>RRF Rank</span>
          <span>BM25</span>
          <span>Dense</span>
          <span>Rerank</span>
          <span>Preview</span>
        </div>
        {candidates.map((c) => (
          <div key={c.id} className="table-row">
            <button
              type="button"
              className="row-main"
              onClick={() => setExpanded(expanded === c.id ? null : c.id)}
            >
              <span>{c.rank ?? "-"}</span>
              <span>{c.doc_id || "-"}</span>
              <span>{c.page ?? "-"}</span>
              <span>{c.para_id ?? "-"}</span>
              <span>{c.rrf_rank ?? "-"}</span>
              <span>{c.bm25_score?.toFixed(4) ?? "-"}</span>
              <span>{c.dense_score?.toFixed(4) ?? "-"}</span>
              <span>{c.rerank_score?.toFixed(4) ?? "-"}</span>
              <span className="preview">{c.text_preview || ""}</span>
            </button>
            {expanded === c.id && (
              <div className="row-expanded">
                <div>
                  <strong>llm_text</strong>
                  <pre>{c.llm_text}</pre>
                </div>
                <div>
                  <strong>content</strong>
                  <pre>{c.content}</pre>
                </div>
                <div>
                  <strong>metadata</strong>
                  <pre>{JSON.stringify(c.metadata, null, 2)}</pre>
                </div>
              </div>
            )}
          </div>
        ))}
      </section>
    </div>
  );
}
