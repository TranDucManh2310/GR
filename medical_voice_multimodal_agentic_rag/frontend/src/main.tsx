import React, { useEffect, useMemo, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Bot,
  FileText,
  FolderSearch,
  HeartPulse,
  Languages,
  MessageSquare,
  ShieldAlert,
  ThumbsDown,
  ThumbsUp,
  Upload,
  User,
} from "lucide-react";
import "./styles.css";

const API_BASE_URL =
  import.meta.env.VITE_MEDICAL_API_BASE_URL ||
  import.meta.env.VITE_RAG_API_BASE_URL ||
  "http://localhost:8090/api/v1";

type Citation = {
  source: string;
  section?: string;
  page?: number;
  snippet?: string;
  source_type?: string;
  confidence?: number;
};

type ChatMessage = {
  role: "user" | "assistant";
  content: string;
  citations?: Citation[];
  safety?: any;
  grounding?: any;
  trace?: Record<string, unknown>;
  cacheId?: string | null;
};

type DocumentSource = {
  id: string;
  name: string;
  source_type: string;
  indexed: boolean;
};

type SttResponse = {
  text: string;
  english_text?: string;
  normalized_text?: string;
  normalized_english_text?: string;
  entities?: Record<string, unknown>;
};

function App() {
  const [documents, setDocuments] = useState<DocumentSource[]>([]);
  const [selectedSource, setSelectedSource] = useState("All");
  const [query, setQuery] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [selectedIndex, setSelectedIndex] = useState<number | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [adminToken, setAdminToken] = useState("");
  const [isUploading, setIsUploading] = useState(false);
  const [audioFile, setAudioFile] = useState<File | null>(null);
  const [sttResult, setSttResult] = useState<SttResponse | null>(null);
  const [isTranscribing, setIsTranscribing] = useState(false);

  const selectedMessage = selectedIndex !== null ? messages[selectedIndex] : messages[messages.length - 1];
  const citations = selectedMessage?.citations || [];

  useEffect(() => {
    void fetchDocuments();
  }, []);

  const sourceOptions = useMemo(() => ["All", ...documents.map((doc) => doc.name)], [documents]);

  async function fetchDocuments() {
    const response = await fetch(`${API_BASE_URL}/documents`);
    const data = await response.json();
    setDocuments(Array.isArray(data.documents) ? data.documents : []);
  }

  async function sendChat() {
    if (!query.trim() || isLoading) return;
    const userMessage: ChatMessage = { role: "user", content: query.trim() };
    const nextMessages = [...messages, userMessage];
    setMessages(nextMessages);
    setSelectedIndex(nextMessages.length - 1);
    setQuery("");
    setIsLoading(true);

    try {
      const response = await fetch(`${API_BASE_URL}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: userMessage.content,
          source_filter: selectedSource === "All" ? null : selectedSource,
          user_role: "clinician",
          locale: "vi-VN",
        }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Không gửi được câu hỏi.");
      const assistantMessage: ChatMessage = {
        role: "assistant",
        content: data.answer,
        citations: data.citations || [],
        safety: data.safety,
        grounding: data.grounding,
        trace: data.trace,
        cacheId: data.id,
      };
      setMessages([...nextMessages, assistantMessage]);
      setSelectedIndex(nextMessages.length);
    } catch (error) {
      setMessages([
        ...nextMessages,
        {
          role: "assistant",
          content: error instanceof Error ? error.message : "Không kết nối được backend RAG y tế.",
        },
      ]);
    } finally {
      setIsLoading(false);
    }
  }

  async function uploadDocument() {
    if (!uploadFile || !adminToken.trim()) return;
    setIsUploading(true);
    try {
      const formData = new FormData();
      formData.append("file", uploadFile);
      formData.append("admin_token", adminToken);
      const response = await fetch(`${API_BASE_URL}/upload_pdf`, {
        method: "POST",
        body: formData,
      });
      if (!response.ok) throw new Error("Tải tài liệu lên thất bại.");
      setUploadFile(null);
      await fetchDocuments();
    } finally {
      setIsUploading(false);
    }
  }

  async function submitFeedback(cacheId: string | null | undefined, isLike: boolean) {
    if (!cacheId) return;
    await fetch(`${API_BASE_URL}/cache/feedback`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ cache_id: cacheId, is_like: isLike }),
    });
  }

  async function transcribeAudio() {
    if (!audioFile || isTranscribing) return;
    setIsTranscribing(true);
    try {
      const formData = new FormData();
      formData.append("file", audioFile);
      formData.append("target_language", "en");
      const response = await fetch(`${API_BASE_URL}/stt/transcribe`, {
        method: "POST",
        body: formData,
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Nhận diện giọng nói thất bại.");
      setSttResult(data);
      setQuery(data.normalized_english_text || data.english_text || data.normalized_text || data.text);
    } finally {
      setIsTranscribing(false);
    }
  }

  return (
    <main className="app-shell">
      <aside className="source-panel">
        <div className="brand-row">
          <HeartPulse size={24} />
          <div>
            <h1>Medical Agentic RAG</h1>
            <p>Giọng nói, tài liệu, trích dẫn và phân luồng an toàn</p>
          </div>
        </div>

        <section>
          <h2><FolderSearch size={16} /> Nguồn dữ liệu</h2>
          <select value={selectedSource} onChange={(event) => setSelectedSource(event.target.value)}>
            {sourceOptions.map((source) => (
              <option key={source} value={source}>{source}</option>
            ))}
          </select>
          <div className="source-list">
            {documents.map((doc) => (
              <button key={doc.id} onClick={() => setSelectedSource(doc.name)} title={doc.source_type}>
                <FileText size={16} />
                <span>{doc.name}</span>
                <small>{doc.indexed ? "đã lập chỉ mục" : "dữ liệu thô"}</small>
              </button>
            ))}
          </div>
        </section>

        <section>
          <h2><Upload size={16} /> Tải tài liệu</h2>
          <input value={adminToken} onChange={(event) => setAdminToken(event.target.value)} placeholder="Mã quản trị" />
          <input type="file" accept=".pdf,.md,.txt,.json" onChange={(event) => setUploadFile(event.target.files?.[0] || null)} />
          <button disabled={!uploadFile || !adminToken || isUploading} onClick={uploadDocument}>
            {isUploading ? "Đang tải..." : "Tải tài liệu"}
          </button>
        </section>
      </aside>

      <section className="chat-panel">
        <header>
          <MessageSquare size={20} />
          <span>Hội thoại y tế</span>
        </header>
        <div className="messages">
          {messages.length === 0 && (
            <div className="empty-state">
              Hỏi về hướng dẫn điều trị, an toàn thuốc, giáo dục bệnh nhân, hoặc tài liệu bạn đã tải lên.
            </div>
          )}
          {messages.map((message, index) => (
            <button
              className={`message ${message.role} ${selectedIndex === index ? "selected" : ""}`}
              key={`${message.role}-${index}`}
              onClick={() => setSelectedIndex(index)}
            >
              {message.role === "assistant" ? <Bot size={18} /> : <User size={18} />}
              <span>{message.content}</span>
              {message.role === "assistant" && message.cacheId && (
                <span className="feedback">
                  <ThumbsUp size={14} onClick={(event) => { event.stopPropagation(); void submitFeedback(message.cacheId, true); }} />
                  <ThumbsDown size={14} onClick={(event) => { event.stopPropagation(); void submitFeedback(message.cacheId, false); }} />
                </span>
              )}
            </button>
          ))}
          {isLoading && <div className="loading">Đang phân luồng an toàn và chạy truy xuất agentic...</div>}
        </div>
        <footer>
          <div className="voice-row">
            <label title="Tải âm thanh y tế để nhận diện giọng nói và chuyển sang tiếng Anh">
              <Languages size={16} />
              <input
                type="file"
                accept="audio/*,.wav,.mp3,.m4a,.ogg"
                onChange={(event) => setAudioFile(event.target.files?.[0] || null)}
              />
            </label>
            <button type="button" onClick={transcribeAudio} disabled={!audioFile || isTranscribing}>
              {isTranscribing ? "Đang nhận diện..." : "STT sang tiếng Anh"}
            </button>
            {sttResult && (
              <span className="voice-result" title={sttResult.text}>
                {sttResult.normalized_english_text || sttResult.english_text || sttResult.text}
              </span>
            )}
          </div>
          <textarea
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) void sendChat();
            }}
            placeholder="Nhập câu hỏi y tế. Ctrl+Enter để gửi."
          />
          <button onClick={sendChat} disabled={!query.trim() || isLoading}>Gửi</button>
        </footer>
      </section>

      <aside className="evidence-panel">
        <section>
          <h2><ShieldAlert size={16} /> An toàn</h2>
          <dl>
            <dt>Phân loại</dt>
            <dd>{selectedMessage?.safety?.category || "n/a"}</dd>
            <dt>Bằng chứng</dt>
            <dd>{selectedMessage?.grounding?.status || "n/a"}</dd>
          </dl>
        </section>

        <section>
          <h2><FileText size={16} /> Trích dẫn</h2>
          {citations.length === 0 ? (
            <p className="muted">Chưa có trích dẫn được chọn.</p>
          ) : (
            citations.map((citation, index) => (
              <article className="citation" key={`${citation.source}-${index}`}>
                <strong>{citation.source}</strong>
                <span>{citation.section || "chưa rõ mục"} {citation.page ? `- trang ${citation.page}` : ""}</span>
                <p>{citation.snippet}</p>
              </article>
            ))
          )}
        </section>

        <section>
          <h2>Vết chạy agent</h2>
          <pre>{JSON.stringify(selectedMessage?.trace || {}, null, 2)}</pre>
        </section>
      </aside>
    </main>
  );
}

createRoot(document.getElementById("root")!).render(<App />);
