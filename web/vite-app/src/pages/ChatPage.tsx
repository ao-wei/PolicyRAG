import { useState } from "react";

type Evidence = {
  ref: number;
  doc_id: string;
  page: number;
  para_id: number;
  text: string;
};

type ChatMessage = {
  role: "user" | "assistant";
  content: string;
};

export default function ChatPage() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [evidences, setEvidences] = useState<Evidence[]>([]);
  const [activeRef, setActiveRef] = useState<number | null>(null);
  const [loading, setLoading] = useState(false);
  const [warnings, setWarnings] = useState<string[]>([]);

  const renderAnswer = (text: string) => {
    const parts: (string | { ref: number })[] = [];
    let lastIndex = 0;
    const regex = /\[(\d+)\]/g;
    let match: RegExpExecArray | null;

    while ((match = regex.exec(text)) !== null) {
      if (match.index > lastIndex) {
        parts.push(text.slice(lastIndex, match.index));
      }
      parts.push({ ref: Number(match[1]) });
      lastIndex = match.index + match[0].length;
    }
    if (lastIndex < text.length) {
      parts.push(text.slice(lastIndex));
    }

    return parts.map((part, idx) => {
      if (typeof part === "string") {
        const cleaned = part.replace(/(.)\1{3,}/g, "$1");
        if (!cleaned.trim()) {
          return null;
        }
        return <span key={`text-${idx}`}>{cleaned}</span>;
      }
        return (
          <button
            key={`ref-${part.ref}-${idx}`}
          type="button"
          className={`citation-chip ${activeRef === part.ref ? "active" : ""}`}
          onClick={() => setActiveRef(part.ref)}
        >
          [{part.ref}]
        </button>
      );
    });
  };

  const handleSend = async () => {
    const question = input.trim();
    if (!question || loading) return;

    setWarnings([]);
    setActiveRef(null);
    setEvidences([]);
    setLoading(true);

    const history = messages.map((m) => ({ role: m.role, content: m.content }));

    setMessages((prev) => [...prev, { role: "user", content: question }, { role: "assistant", content: "" }]);
    setInput("");

    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: question, history, top_k: 5, retrieve_k: 50, use_rerank: true, debug: false, rrf_k: 60 }),
    });

    if (!res.body) {
      setLoading(false);
      return;
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";
      for (const part of parts) {
        const lines = part.split("\n");
        let event = "message";
        let data = "";
        for (const line of lines) {
          if (line.startsWith("event:")) {
            event = line.replace("event:", "").trim();
          }
          if (line.startsWith("data:")) {
            data += line.replace("data:", "").trim();
          }
        }
        if (!data) continue;
        try {
          const payload = JSON.parse(data);
          if (event === "retrieval") {
            setEvidences(payload.evidences || []);
          }
          if (event === "delta") {
            setMessages((prev) => {
              const next = [...prev];
              const last = next[next.length - 1];
              if (last && last.role === "assistant") {
                const chunk = payload.text || "";
                if (chunk) {
                  if (last.content && chunk.startsWith(last.content)) {
                    last.content = chunk;
                  } else if (last.content.endsWith(chunk)) {
                    last.content = last.content;
                  } else {
                    last.content += chunk;
                  }
                }
              }
              return next;
            });
          }
          if (event === "final") {
            setWarnings(payload.warnings || []);
            if (payload.answer) {
              setMessages((prev) => {
                const next = [...prev];
                const last = next[next.length - 1];
                if (last && last.role === "assistant") {
                  last.content = payload.answer;
                }
                return next;
              });
            }
          }
          if (event === "error") {
            setWarnings([payload.message || "stream_error"]);
          }
        } catch {
          continue;
        }
      }
    }

    setLoading(false);
  };

  return (
    <div className="chat-layout">
      <section className="chat-panel">
        <div className="chat-feed">
          {messages.length === 0 && (
            <div className="chat-empty">
              <h2>开始提问</h2>
              <p>输入政策问题，右侧会展示可追溯证据。</p>
            </div>
          )}
          {messages.map((msg, idx) => (
            <div key={`${msg.role}-${idx}`} className={`chat-bubble ${msg.role}`}>
              <span className="chat-role">{msg.role === "user" ? "你" : "助理"}</span>
              <div className="chat-content">
                {msg.role === "assistant" ? renderAnswer(msg.content) : msg.content}
              </div>
            </div>
          ))}
        </div>
        <div className="chat-input">
          <textarea
            placeholder="输入问题，例如：推免保研的材料清单与时间节点？"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            rows={3}
          />
          <button type="button" onClick={handleSend} disabled={loading}>
            {loading ? "生成中..." : "发送"}
          </button>
        </div>
        {warnings.length > 0 && (
          <div className="chat-warnings">警告: {warnings.join(", ")}</div>
        )}
      </section>
      <aside className="evidence-panel">
        <div className="panel-title">Top 5 证据</div>
        <div className="evidence-list">
          {evidences.length === 0 && <p className="muted">等待检索...</p>}
          {evidences.map((ev) => (
            <div
              key={`ev-${ev.ref}`}
              className={`evidence-card ${activeRef === ev.ref ? "active" : ""}`}
            >
              <div className="evidence-head">
                <span>[{ev.ref}]</span>
                <span>
                  {ev.doc_id} · p{ev.page} ¶{ev.para_id}
                </span>
              </div>
              <div className="evidence-text">{ev.text}</div>
            </div>
          ))}
        </div>
      </aside>
    </div>
  );
}
