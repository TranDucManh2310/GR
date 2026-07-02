import { ChangeEvent, KeyboardEvent, ReactNode, useEffect, useMemo, useRef, useState } from "react";
import { NavLink, Navigate, Route, Routes, useNavigate } from "react-router-dom";
import {
  Activity,
  ArrowRight,
  Bot,
  Brain,
  CheckCircle2,
  ClipboardList,
  Copy,
  Database,
  FileText,
  HeartPulse,
  Home,
  Image,
  Languages,
  Loader2,
  Lock,
  MessageSquare,
  Mic,
  RefreshCw,
  Search,
  Send,
  Settings2,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  ThumbsDown,
  ThumbsUp,
  Trash2,
  Upload,
  User,
  X,
  Zap,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { cn } from "@/lib/utils";

const API_BASE_URL =
  import.meta.env.VITE_MEDICAL_API_BASE_URL ||
  import.meta.env.VITE_RAG_API_BASE_URL ||
  "http://localhost:8090/api/v1";

function createConversationId() {
  if (typeof crypto !== "undefined" && "randomUUID" in crypto) {
    return crypto.randomUUID();
  }
  return `session-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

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
  safety?: Record<string, unknown>;
  grounding?: Record<string, unknown>;
  trace?: Record<string, unknown>;
  cacheId?: string | null;
  attachmentName?: string;
};

type DocumentSource = {
  id: string;
  name: string;
  source_type: string;
  indexed: boolean;
  path?: string;
};

type DocumentDetail = {
  id: string;
  source: string;
  source_type: string;
  parent_count: number;
  child_count: number;
  metadata: Record<string, unknown>;
};

type DocumentChunk = {
  id: string;
  parent_id: string;
  document_id: string;
  source: string;
  source_type: string;
  section?: string;
  page?: number;
  section_type?: string;
  clinical_tags?: string[];
  has_table?: boolean;
  has_dosage?: boolean;
  chunk_role?: string;
  snippet?: string;
};

type SttResponse = {
  text: string;
  english_text?: string;
  normalized_text?: string;
  normalized_english_text?: string;
  clinical_entities?: unknown[];
  entities?: unknown[];
  warnings?: string[];
};

type WorkflowStatus = "ready" | "processing" | "complete";

const RAG_STEPS: Array<{ key: WorkflowStatus; label: string }> = [
  { key: "ready", label: "Question Ready" },
  { key: "processing", label: "Agent Processing" },
  { key: "complete", label: "Evidence Complete" },
];

const STT_STEPS: Array<{ key: WorkflowStatus; label: string }> = [
  { key: "ready", label: "Audio Ready" },
  { key: "processing", label: "Transcribing" },
  { key: "complete", label: "Text Complete" },
];

const EXAMPLE_QUESTIONS = [
  "What is the initial management for acute chest pain?",
  "Summarize drug contraindications from the uploaded document.",
  "When should a suspected stroke case be transferred?",
];

const RECORDING_MIME_TYPES = [
  "audio/webm;codecs=opus",
  "audio/webm",
  "audio/mp4",
];

function getRecordingMimeType() {
  if (typeof MediaRecorder === "undefined") return "";
  return RECORDING_MIME_TYPES.find((mimeType) => MediaRecorder.isTypeSupported(mimeType)) ?? "";
}

function getRecordingExtension(mimeType: string) {
  if (mimeType.includes("mp4")) return "mp4";
  return "webm";
}

function formatDuration(totalSeconds: number) {
  const seconds = Math.max(0, Math.floor(totalSeconds));
  const minutes = Math.floor(seconds / 60);
  const remainder = seconds % 60;
  return `${minutes.toString().padStart(2, "0")}:${remainder.toString().padStart(2, "0")}`;
}

function stringifyValue(value: unknown) {
  if (value === null || value === undefined || value === "") return "N/A";
  if (typeof value === "string" || typeof value === "number" || typeof value === "boolean") return String(value);
  return JSON.stringify(value);
}

function renderInlineMarkdown(text: string): ReactNode[] {
  const nodes: ReactNode[] = [];
  const pattern = /\*\*([^*]+)\*\*/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;

  while ((match = pattern.exec(text)) !== null) {
    if (match.index > lastIndex) {
      nodes.push(text.slice(lastIndex, match.index));
    }
    nodes.push(<strong key={`strong-${match.index}`} className="font-semibold">{match[1]}</strong>);
    lastIndex = pattern.lastIndex;
  }

  if (lastIndex < text.length) {
    nodes.push(text.slice(lastIndex));
  }

  return nodes;
}

function MarkdownText({ content }: { content: string }) {
  const blocks: ReactNode[] = [];
  const paragraphLines: string[] = [];
  const bulletLines: string[] = [];
  const orderedLines: string[] = [];
  let orderedStart = 1;
  let nextOrderedNumber = 1;

  const flushParagraph = () => {
    if (!paragraphLines.length) return;
    blocks.push(<p key={`p-${blocks.length}`}>{renderInlineMarkdown(paragraphLines.join(" "))}</p>);
    paragraphLines.length = 0;
  };

  const flushBullets = () => {
    if (!bulletLines.length) return;
    blocks.push(
      <ul key={`ul-${blocks.length}`} className="list-disc space-y-1 pl-5">
        {bulletLines.map((item, index) => (
          <li key={`${index}-${item.slice(0, 16)}`}>{renderInlineMarkdown(item)}</li>
        ))}
      </ul>
    );
    bulletLines.length = 0;
  };

  const flushOrdered = () => {
    if (!orderedLines.length) return;
    blocks.push(
      <ol key={`ol-${blocks.length}`} start={orderedStart} className="list-decimal space-y-1 pl-5">
        {orderedLines.map((item, index) => (
          <li key={`${index}-${item.slice(0, 16)}`}>{renderInlineMarkdown(item)}</li>
        ))}
      </ol>
    );
    orderedLines.length = 0;
  };

  const flushLists = () => {
    flushBullets();
    flushOrdered();
  };

  for (const rawLine of content.replace(/\r\n/g, "\n").split("\n")) {
    const line = rawLine.trim();
    if (!line) {
      flushParagraph();
      flushLists();
      continue;
    }

    const heading = line.match(/^(#{1,6})\s*(.+)$/);
    if (heading) {
      flushParagraph();
      flushLists();
      nextOrderedNumber = 1;
      const level = heading[1].length;
      blocks.push(
        <h3
          key={`h-${blocks.length}`}
          className={cn(
            "font-semibold leading-snug",
            level <= 2 ? "pt-1 text-[0.95rem]" : "text-sm",
          )}
        >
          {renderInlineMarkdown(heading[2])}
        </h3>
      );
      continue;
    }

    const bullet = line.match(/^[-*\u2022]\s+(.+)$/);
    if (bullet) {
      flushParagraph();
      flushOrdered();
      bulletLines.push(bullet[1]);
      continue;
    }

    const ordered = line.match(/^\d+[.)]\s+(.+)$/);
    if (ordered) {
      flushParagraph();
      flushBullets();
      if (!orderedLines.length) {
        orderedStart = nextOrderedNumber;
      }
      orderedLines.push(ordered[1]);
      nextOrderedNumber += 1;
      continue;
    }

    flushLists();
    paragraphLines.push(line);
  }

  flushParagraph();
  flushLists();

  return <div className="space-y-3 break-words leading-relaxed">{blocks}</div>;
}

function getSelectedMessage(messages: ChatMessage[], selectedIndex: number | null) {
  if (selectedIndex !== null) return messages[selectedIndex];
  return [...messages].reverse().find((message) => message.role === "assistant") || messages[messages.length - 1];
}

function Header() {
  const navClass = ({ isActive }: { isActive: boolean }) =>
    cn(
      "inline-flex shrink-0 items-center gap-2 rounded-md px-3 py-2 text-sm font-semibold text-foreground/75 transition-colors hover:bg-muted hover:text-primary",
      isActive && "bg-muted text-primary",
    );

  return (
    <header className="sticky top-0 z-50 border-b border-border/70 bg-surface/85 backdrop-blur-xl">
      <div className="container flex min-h-16 flex-col items-stretch gap-3 px-4 py-3 sm:h-16 sm:flex-row sm:items-center sm:justify-between sm:px-6 sm:py-0 lg:px-8">
        <NavLink to="/" className="flex min-w-0 items-center gap-2">
          <span className="flex h-9 w-9 items-center justify-center rounded-lg gradient-primary text-primary-foreground">
            <HeartPulse className="h-5 w-5" />
          </span>
          <span className="truncate font-heading text-lg font-bold text-foreground">
            Medical <span className="text-gradient">HUST</span>
          </span>
        </NavLink>
        <nav className="-mx-1 flex items-center gap-1 overflow-x-auto px-1 pb-1 sm:mx-0 sm:overflow-visible sm:px-0 sm:pb-0">
          <NavLink to="/" className={navClass}><Home className="h-4 w-4" /> Home</NavLink>
          <NavLink to="/speech" className={navClass}><Mic className="h-4 w-4" /> Speech</NavLink>
          <NavLink to="/rag" className={navClass}><Search className="h-4 w-4" /> Agentic RAG</NavLink>
          <NavLink to="/documents" className={navClass}><Database className="h-4 w-4" /> Documents</NavLink>
        </nav>
      </div>
    </header>
  );
}

function Footer() {
  return (
    <footer className="border-t border-border bg-surface py-10 sm:py-12">
      <div className="container px-4 sm:px-6 lg:px-8">
        <div className="grid gap-8 md:grid-cols-3">
          <div>
            <div className="mb-3 flex items-center gap-2">
              <span className="flex h-8 w-8 items-center justify-center rounded-lg gradient-primary text-xs font-bold text-primary-foreground">AI</span>
              <span className="font-heading font-bold text-foreground">Medical HUST</span>
            </div>
            <p className="text-sm leading-relaxed text-muted-foreground">
              Hệ thống y tế cho chuyển đổi giọng nói y tế, truy xuất tài liệu lâm sàng, rà soát bằng chứng và theo dõi agent.
            </p>
          </div>
          <div>
            <h4 className="mb-3 font-heading font-semibold text-foreground">Platform</h4>
            <div className="flex flex-col gap-2">
              <NavLink to="/" className="text-sm text-muted-foreground hover:text-primary">Home</NavLink>
              <NavLink to="/speech" className="text-sm text-muted-foreground hover:text-primary">Speech to Text</NavLink>
              <NavLink to="/rag" className="text-sm text-muted-foreground hover:text-primary">Agentic RAG</NavLink>
            </div>
          </div>
          <div>
            <h4 className="mb-3 font-heading font-semibold text-foreground">Contact</h4>
          </div>
        </div>
        <div className="mt-10 border-t border-border pt-6 text-center text-xs text-muted-foreground">
          © {new Date().getFullYear()} Medical HUST. All rights reserved.
        </div>
      </div>
    </footer>
  );
}

function PageHeading({ eyebrow, title, children }: { eyebrow: string; title: string; children: string }) {
  return (
    <section className="mx-auto mb-8 max-w-2xl text-center">
      <p className="mb-3 text-xs font-extrabold uppercase tracking-[0.08em] text-primary">{eyebrow}</p>
      <h1 className="mb-3 font-heading text-2xl font-bold text-foreground sm:text-3xl lg:text-4xl">{title}</h1>
      <p className="leading-relaxed text-muted-foreground">{children}</p>
    </section>
  );
}

function WorkflowStrip({ steps, status }: { steps: Array<{ key: WorkflowStatus; label: string }>; status: WorkflowStatus }) {
  return (
    <section className="mb-8 flex flex-wrap justify-center gap-2">
      {steps.map((step) => (
        <div
          className={cn(
            "inline-flex min-h-7 items-center gap-2 rounded-full bg-muted px-3 py-1.5 text-xs font-bold text-muted-foreground",
            status === step.key && "gradient-primary text-primary-foreground",
          )}
          key={step.key}
        >
          {status === step.key && status === "processing" ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <CheckCircle2 className="h-3.5 w-3.5" />}
          {step.label}
        </div>
      ))}
    </section>
  );
}

function HomePage() {
  return (
    <>
      <section className="relative min-h-[calc(100vh-4rem)] overflow-hidden gradient-hero">
        <img src="/hero-visual.jpg" alt="AI medical platform visualization" className="absolute inset-0 h-full w-full object-cover opacity-30" />
        <div className="absolute inset-0 bg-gradient-to-br from-slate-950/90 to-blue-900/70" />
        <div className="container relative z-10 flex min-h-[calc(100vh-4rem)] flex-col justify-center px-4 py-14 sm:px-6 sm:py-20 lg:px-8 xl:py-28">
          <div className="max-w-3xl">
            <h1 className="mb-6 font-heading text-3xl font-bold leading-tight text-primary-foreground sm:text-4xl lg:text-6xl">
              Hệ thống y tế <span className="text-gradient">Agentic RAG</span>
            </h1>
            <p className="mb-8 max-w-2xl text-base leading-relaxed text-primary-foreground/75 sm:text-lg">
              Hệ thống y tế cho chuyển đổi giọng nói y tế, truy xuất tài liệu lâm sàng, rà soát bằng chứng và theo dõi agent.
            </p>
            <div className="flex flex-wrap gap-3">
              <Button asChild size="lg" className="w-full sm:w-auto"><NavLink to="/speech"><Mic className="h-5 w-5" /> Open Speech to Text</NavLink></Button>
              <Button asChild size="lg" variant="outline" className="w-full border-primary-foreground/25 bg-transparent text-primary-foreground hover:bg-primary-foreground/10 sm:w-auto">
                <NavLink to="/rag"><Search className="h-5 w-5" /> Open Agentic RAG</NavLink>
              </Button>
            </div>
          </div>
        </div>
      </section>

      <main className="container px-4 py-10 sm:px-6 sm:py-16 lg:px-8">
        <div className="grid gap-6 sm:grid-cols-2 xl:grid-cols-3">
          {[
            { icon: Mic, title: "Speech to Text", desc: "Upload medical audio, transcribe speech, normalize text, and prepare a downstream query.", to: "/speech" },
            { icon: Brain, title: "Agentic RAG", desc: "Ask clinical questions over indexed documents with safety routing and citations.", to: "/rag" },
            { icon: Upload, title: "Documents", desc: "Upload source files and keep the retrieval corpus visible from the product shell.", to: "/documents" },
          ].map((item) => (
            <Card key={item.title} className="transition-all hover:-translate-y-0.5 hover:shadow-elevated">
              <CardContent className="flex h-full flex-col p-5 sm:p-6 lg:p-8">
                <span className="mb-5 flex h-12 w-12 items-center justify-center rounded-lg gradient-primary text-primary-foreground">
                  <item.icon className="h-6 w-6" />
                </span>
                <h2 className="mb-3 font-heading text-xl font-semibold">{item.title}</h2>
                <p className="mb-5 text-sm leading-relaxed text-muted-foreground">{item.desc}</p>
                <Button asChild variant="outline" size="sm" className="mt-auto w-fit">
                  <NavLink to={item.to}>Open <ArrowRight className="h-4 w-4" /></NavLink>
                </Button>
              </CardContent>
            </Card>
          ))}
        </div>

        <section className="mt-12 grid gap-5 bg-surface-secondary p-5 sm:grid-cols-2 sm:p-8 xl:grid-cols-3">
          {[
            { icon: Zap, title: "Fast pipeline", desc: "Separate STT and RAG routes keep each task focused and repeatable." },
            { icon: ShieldCheck, title: "Safety first", desc: "RAG responses preserve safety and grounding metadata from the backend." },
            { icon: Sparkles, title: "HUST UX", desc: "Shared header, product cards, tool pages, and evidence panels create a consistent HUST medical workflow." },
          ].map((item) => (
            <article className="text-center" key={item.title}>
              <item.icon className="mx-auto mb-3 h-6 w-6 text-primary" />
              <h3 className="mb-2 font-heading font-semibold">{item.title}</h3>
              <p className="text-sm leading-relaxed text-muted-foreground">{item.desc}</p>
            </article>
          ))}
        </section>
      </main>
    </>
  );
}

type AppState = ReturnType<typeof useMedicalAppState>;

function useMedicalAppState() {
  const navigate = useNavigate();
  const [conversationId, setConversationId] = useState(createConversationId);
  const [documents, setDocuments] = useState<DocumentSource[]>([]);
  const [selectedSource, setSelectedSource] = useState("All");
  const [query, setQuery] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [selectedIndex, setSelectedIndex] = useState<number | null>(null);
  const [ragStatus, setRagStatus] = useState<WorkflowStatus>("ready");
  const [ragStatusMessage, setRagStatusMessage] = useState("Choose a source and ask a clinical question.");
  const [isLoading, setIsLoading] = useState(false);
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [adminToken, setAdminToken] = useState("");
  const [isUploading, setIsUploading] = useState(false);
  const [isRefreshingDocuments, setIsRefreshingDocuments] = useState(false);
  const [selectedDocument, setSelectedDocument] = useState<DocumentDetail | null>(null);
  const [selectedDocumentChunks, setSelectedDocumentChunks] = useState<DocumentChunk[]>([]);
  const [isLoadingDocument, setIsLoadingDocument] = useState(false);
  const [deletingDocumentId, setDeletingDocumentId] = useState("");
  const [sessionUploadFile, setSessionUploadFile] = useState<File | null>(null);
  const [sessionDocuments, setSessionDocuments] = useState<DocumentSource[]>([]);
  const [isSessionUploading, setIsSessionUploading] = useState(false);
  const [isEndingSession, setIsEndingSession] = useState(false);
  const [imageFile, setImageFile] = useState<File | null>(null);
  const [imagePreviewUrl, setImagePreviewUrl] = useState("");
  const [audioFile, setAudioFile] = useState<File | null>(null);
  const [isRecording, setIsRecording] = useState(false);
  const [recordingSeconds, setRecordingSeconds] = useState(0);
  const [sttResult, setSttResult] = useState<SttResponse | null>(null);
  const [sttStatus, setSttStatus] = useState<WorkflowStatus>("ready");
  const [sttStatusMessage, setSttStatusMessage] = useState("Record directly or upload a medical audio file to begin.");
  const [isTranscribing, setIsTranscribing] = useState(false);
  const [copied, setCopied] = useState(false);
  const [error, setError] = useState("");
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const recordedChunksRef = useRef<Blob[]>([]);

  const selectedMessage = getSelectedMessage(messages, selectedIndex);
  const citations = selectedMessage?.citations || [];
  const sourceOptions = useMemo(() => ["All", ...documents.map((doc) => doc.name)], [documents]);
  const traceEntries = Object.entries(selectedMessage?.trace || {});
  const sttBestText = sttResult?.normalized_english_text || sttResult?.english_text || sttResult?.normalized_text || sttResult?.text || "";
  const sttEntities = sttResult?.clinical_entities || sttResult?.entities || [];

  async function fetchDocuments() {
    setIsRefreshingDocuments(true);
    try {
      const response = await fetch(`${API_BASE_URL}/documents`);
      const data = await response.json();
      setDocuments(Array.isArray(data.documents) ? data.documents : []);
    } catch {
      setDocuments([]);
    } finally {
      setIsRefreshingDocuments(false);
    }
  }

  function adminRequestHeaders(): HeadersInit {
    return adminToken.trim() ? { "X-Admin-Token": adminToken.trim() } : {};
  }

  useEffect(() => {
    void fetchDocuments();
  }, []);

  useEffect(() => {
    if (!imageFile) {
      setImagePreviewUrl("");
      return undefined;
    }

    const previewUrl = URL.createObjectURL(imageFile);
    setImagePreviewUrl(previewUrl);
    return () => URL.revokeObjectURL(previewUrl);
  }, [imageFile]);

  useEffect(() => {
    if (!isRecording) return undefined;
    const intervalId = window.setInterval(() => {
      setRecordingSeconds((current) => current + 1);
    }, 1000);
    return () => window.clearInterval(intervalId);
  }, [isRecording]);

  useEffect(() => {
    return () => {
      if (mediaRecorderRef.current?.state === "recording") {
        mediaRecorderRef.current.stop();
      }
      mediaStreamRef.current?.getTracks().forEach((track) => track.stop());
    };
  }, []);

  async function sendChat() {
    if (!query.trim() || isLoading) return;
    const questionText = query.trim();
    const userMessage: ChatMessage = {
      role: "user",
      content: questionText,
      attachmentName: imageFile?.name,
    };
    const nextMessages = [...messages, userMessage];
    setMessages(nextMessages);
    setSelectedIndex(nextMessages.length - 1);
    setQuery("");
    setError("");
    setIsLoading(true);
    setRagStatus("processing");
    setRagStatusMessage(
      imageFile
        ? "Running vision analysis, safety routing, retrieval, grounding, and answer generation."
        : "Running safety routing, retrieval, grounding, and answer generation.",
    );

    try {
      let response: Response;
      if (imageFile) {
        const formData = new FormData();
        formData.append("message", questionText);
        formData.append("file", imageFile);
        formData.append("conversation_id", conversationId);
        if (selectedSource !== "All") {
          formData.append("source_filter", selectedSource);
        }
        formData.append("user_role", "clinician");
        formData.append("locale", "vi-VN");
        response = await fetch(`${API_BASE_URL}/chat/multimodal/upload`, { method: "POST", body: formData });
      } else {
        response = await fetch(`${API_BASE_URL}/chat`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            message: questionText,
            conversation_id: conversationId,
            source_filter: selectedSource === "All" ? null : selectedSource,
            user_role: "clinician",
            locale: "vi-VN",
          }),
        });
      }
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Could not send the question.");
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
      setImageFile(null);
      setRagStatus("complete");
      setRagStatusMessage("Retrieval, grounding check, and response completed.");
    } catch (chatError) {
      const errorMessage = chatError instanceof Error ? chatError.message : "Could not connect to the medical RAG backend.";
      setMessages([...nextMessages, { role: "assistant", content: errorMessage }]);
      setError(errorMessage);
      setRagStatus("ready");
      setRagStatusMessage("The request did not complete. Check the backend or try again.");
    } finally {
      setIsLoading(false);
    }
  }

  async function uploadDocument() {
    if (!uploadFile || !adminToken.trim()) return;
    setIsUploading(true);
    setError("");
    setRagStatus("processing");
    setRagStatusMessage("Uploading document and refreshing the index.");
    try {
      const formData = new FormData();
      formData.append("file", uploadFile);
      const response = await fetch(`${API_BASE_URL}/documents/ingest`, {
        method: "POST",
        headers: adminRequestHeaders(),
        body: formData,
      });
      const data = await response.json().catch(() => null);
      if (!response.ok) throw new Error(data?.detail || "Document upload failed.");
      setUploadFile(null);
      await fetchDocuments();
      setRagStatus("complete");
      setRagStatusMessage("Document source list has been updated.");
    } catch (uploadError) {
      const errorMessage = uploadError instanceof Error ? uploadError.message : "Document upload failed.";
      setError(errorMessage);
      setRagStatus("ready");
      setRagStatusMessage("Could not update documents.");
    } finally {
      setIsUploading(false);
    }
  }

  async function loadDocumentDetail(documentId: string) {
    if (!documentId) return;
    setIsLoadingDocument(true);
    setError("");
    try {
      const [detailResponse, chunksResponse] = await Promise.all([
        fetch(`${API_BASE_URL}/documents/${encodeURIComponent(documentId)}`),
        fetch(`${API_BASE_URL}/documents/${encodeURIComponent(documentId)}/chunks`),
      ]);
      const detail = await detailResponse.json();
      const chunks = await chunksResponse.json();
      if (!detailResponse.ok) throw new Error(detail.detail || "Could not load document detail.");
      if (!chunksResponse.ok) throw new Error(chunks.detail || "Could not load document chunks.");
      setSelectedDocument(detail);
      setSelectedDocumentChunks(Array.isArray(chunks.chunks) ? chunks.chunks : []);
    } catch (detailError) {
      const errorMessage = detailError instanceof Error ? detailError.message : "Could not load document detail.";
      setSelectedDocument(null);
      setSelectedDocumentChunks([]);
      setError(errorMessage);
    } finally {
      setIsLoadingDocument(false);
    }
  }

  async function deleteDocument(documentId: string) {
    if (!documentId || !adminToken.trim() || deletingDocumentId) return;
    const shouldDelete = window.confirm("Delete this indexed document from the retrieval corpus?");
    if (!shouldDelete) return;
    setDeletingDocumentId(documentId);
    setError("");
    try {
      const response = await fetch(`${API_BASE_URL}/documents/${encodeURIComponent(documentId)}`, {
        method: "DELETE",
        headers: adminRequestHeaders(),
      });
      const data = await response.json().catch(() => null);
      if (!response.ok) throw new Error(data?.detail || "Could not delete document.");
      if (selectedDocument?.id === documentId) {
        setSelectedDocument(null);
        setSelectedDocumentChunks([]);
      }
      await fetchDocuments();
      setRagStatus("complete");
      setRagStatusMessage("Document was removed from the retrieval corpus.");
    } catch (deleteError) {
      const errorMessage = deleteError instanceof Error ? deleteError.message : "Could not delete document.";
      setError(errorMessage);
    } finally {
      setDeletingDocumentId("");
    }
  }

  async function uploadSessionDocument() {
    if (!sessionUploadFile || isSessionUploading) return;
    setIsSessionUploading(true);
    setError("");
    setRagStatus("processing");
    setRagStatusMessage("Uploading a temporary session document and updating retrieval.");
    try {
      const formData = new FormData();
      formData.append("file", sessionUploadFile);
      formData.append("conversation_id", conversationId);
      const response = await fetch(`${API_BASE_URL}/session/documents/ingest`, { method: "POST", body: formData });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Session document upload failed.");
      if (data.status !== "indexed") {
        throw new Error(data.warnings?.[0] || "The uploaded document did not contain extractable text.");
      }

      const sourceName = data.source_name || `Session: ${sessionUploadFile.name}`;
      setSessionDocuments((current) => {
        const nextDocument: DocumentSource = {
          id: data.document_id,
          name: sourceName,
          source_type: data.source_type || "unknown",
          indexed: true,
        };
        return [nextDocument, ...current.filter((item) => item.id !== nextDocument.id)];
      });
      setSelectedSource(sourceName);
      setSessionUploadFile(null);
      await fetchDocuments();
      setRagStatus("complete");
      setRagStatusMessage("Temporary document is indexed for this session and selected as the retrieval source.");
    } catch (uploadError) {
      const errorMessage = uploadError instanceof Error ? uploadError.message : "Session document upload failed.";
      setError(errorMessage);
      setRagStatus("ready");
      setRagStatusMessage("Could not index the temporary session document.");
    } finally {
      setIsSessionUploading(false);
    }
  }

  async function endSession() {
    if (isEndingSession) return;
    setIsEndingSession(true);
    setError("");
    try {
      await fetch(`${API_BASE_URL}/session/end`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ conversation_id: conversationId }),
      });
      setConversationId(createConversationId());
      setMessages([]);
      setSelectedIndex(null);
      setSelectedSource("All");
      setSessionUploadFile(null);
      setSessionDocuments([]);
      setQuery("");
      setImageFile(null);
      setRagStatus("ready");
      setRagStatusMessage("Session ended. Temporary documents were removed and a new session is ready.");
      await fetchDocuments();
    } catch (sessionError) {
      const errorMessage = sessionError instanceof Error ? sessionError.message : "Could not end the session.";
      setError(errorMessage);
    } finally {
      setIsEndingSession(false);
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
    setError("");
    setCopied(false);
    setSttStatus("processing");
    setSttStatusMessage("Running speech recognition and medical text normalization.");
    try {
      const formData = new FormData();
      formData.append("file", audioFile);
      formData.append("target_language", "en");
      const response = await fetch(`${API_BASE_URL}/stt/transcribe`, { method: "POST", body: formData });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Speech recognition failed.");
      setSttResult(data);
      setSttStatus("complete");
      setSttStatusMessage("Speech to text completed. Review or send the text to Agentic RAG.");
    } catch (sttError) {
      const errorMessage = sttError instanceof Error ? sttError.message : "Speech recognition failed.";
      setError(errorMessage);
      setSttStatus("ready");
      setSttStatusMessage("Could not process the audio file.");
    } finally {
      setIsTranscribing(false);
    }
  }

  async function copyTranscript() {
    if (!sttBestText.trim()) return;
    try {
      await navigator.clipboard.writeText(sttBestText);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      setError("Could not access the clipboard in this browser.");
    }
  }

  function sendTranscriptToRag() {
    if (!sttBestText.trim()) return;
    setQuery(sttBestText);
    setRagStatus("ready");
    setRagStatusMessage("Transcript is ready in the Agentic RAG question box.");
    navigate("/rag");
  }

  function handleImageChange(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0] || null;
    if (file && !file.type.startsWith("image/")) {
      setError("Please attach an image file for multimodal search.");
      event.target.value = "";
      return;
    }
    setImageFile(file);
  }

  function clearImage() {
    setImageFile(null);
  }

  function handleAudioChange(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0] || null;
    setAudioFile(file);
    setSttResult(null);
    setCopied(false);
    setSttStatus("ready");
    setSttStatusMessage(file ? "Audio is ready. Press Transcribe to start." : "Upload a medical audio file to begin.");
  }

  async function startRecording() {
    if (isRecording) return;
    if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
      setError("This browser does not support direct microphone recording.");
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mimeType = getRecordingMimeType();
      const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);

      mediaStreamRef.current = stream;
      mediaRecorderRef.current = recorder;
      recordedChunksRef.current = [];
      setAudioFile(null);
      setSttResult(null);
      setCopied(false);
      setRecordingSeconds(0);
      setSttStatus("processing");
      setSttStatusMessage("Recording from microphone...");

      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          recordedChunksRef.current.push(event.data);
        }
      };

      recorder.onstop = () => {
        const recordingMimeType = recorder.mimeType || mimeType || "audio/webm";
        const extension = getRecordingExtension(recordingMimeType);
        const blob = new Blob(recordedChunksRef.current, { type: recordingMimeType });

        if (blob.size > 0) {
          const recordedFile = new File([blob], `microphone-recording.${extension}`, {
            type: recordingMimeType,
            lastModified: Date.now(),
          });
          setAudioFile(recordedFile);
          setSttStatus("ready");
          setSttStatusMessage("Recording is ready. Press Transcribe to start.");
        } else {
          setSttStatus("ready");
          setSttStatusMessage("No audio was captured. Try recording again.");
        }

        stream.getTracks().forEach((track) => track.stop());
        mediaRecorderRef.current = null;
        mediaStreamRef.current = null;
        recordedChunksRef.current = [];
        setIsRecording(false);
      };

      recorder.onerror = () => {
        stream.getTracks().forEach((track) => track.stop());
        mediaRecorderRef.current = null;
        mediaStreamRef.current = null;
        recordedChunksRef.current = [];
        setIsRecording(false);
        setSttStatus("ready");
        setSttStatusMessage("Microphone recording failed. Please try again.");
      };

      recorder.start();
      setIsRecording(true);
    } catch (recordingError) {
      setError(recordingError instanceof Error ? recordingError.message : "Unable to access microphone.");
      setSttStatus("ready");
      setSttStatusMessage("Microphone permission is required for direct recording.");
    }
  }

  function stopRecording() {
    if (mediaRecorderRef.current?.state === "recording") {
      mediaRecorderRef.current.stop();
    }
  }

  function clearSpeech() {
    if (mediaRecorderRef.current?.state === "recording") {
      mediaRecorderRef.current.stop();
    }
    mediaStreamRef.current?.getTracks().forEach((track) => track.stop());
    mediaRecorderRef.current = null;
    mediaStreamRef.current = null;
    recordedChunksRef.current = [];
    setAudioFile(null);
    setIsRecording(false);
    setRecordingSeconds(0);
    setSttResult(null);
    setCopied(false);
    setSttStatus("ready");
    setSttStatusMessage("Record directly or upload a medical audio file to begin.");
  }

  return {
    conversationId, documents, selectedSource, setSelectedSource, sourceOptions, query, setQuery, messages, selectedIndex, setSelectedIndex,
    selectedMessage, citations, traceEntries, ragStatus, ragStatusMessage, isLoading, sendChat, submitFeedback,
    imageFile, imagePreviewUrl, handleImageChange, clearImage,
    uploadFile, setUploadFile, adminToken, setAdminToken, isUploading, uploadDocument,
    isRefreshingDocuments, selectedDocument, selectedDocumentChunks, isLoadingDocument, deletingDocumentId, fetchDocuments, loadDocumentDetail, deleteDocument,
    sessionUploadFile, setSessionUploadFile, sessionDocuments, isSessionUploading, uploadSessionDocument, isEndingSession, endSession,
    audioFile, isRecording, recordingSeconds, sttResult, sttStatus,
    sttStatusMessage, isTranscribing, copied, sttBestText, sttEntities, transcribeAudio, copyTranscript, sendTranscriptToRag,
    handleAudioChange, startRecording, stopRecording, clearSpeech, error, setError,
  };
}

function Shell() {
  const state = useMedicalAppState();
  return (
    <div className="min-h-screen bg-background">
      <Header />
      {state.error && (
        <div className="flex items-center justify-center gap-2 border-b border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800">
          <ShieldAlert className="h-4 w-4" />
          {state.error}
          <button className="font-bold underline" onClick={() => state.setError("")}>Dismiss</button>
        </div>
      )}
      <Routes>
        <Route path="/" element={<HomePage />} />
        <Route path="/speech" element={<SpeechPage state={state} />} />
        <Route path="/rag" element={<RagPage state={state} />} />
        <Route path="/documents" element={<DocumentsPage state={state} />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
      <Footer />
    </div>
  );
}

function SpeechPage({ state }: { state: AppState }) {
  return (
    <main className="container px-4 py-8 sm:px-6 sm:py-10 lg:px-8 lg:py-16">
      <PageHeading eyebrow="Medical audio pipeline" title="Speech to Text">
        Record directly or upload medical audio, transcribe it, review normalized text, then send it to Agentic RAG.
      </PageHeading>
      <WorkflowStrip steps={STT_STEPS} status={state.sttStatus} />
      <section className="mx-auto grid max-w-screen-2xl gap-6 lg:grid-cols-[0.85fr_1.15fr] xl:grid-cols-[0.75fr_1.25fr]">
        <Card>
          <CardHeader className="p-4 sm:p-6 lg:p-8 lg:pb-4"><CardTitle className="flex items-center gap-2"><Mic className="h-5 w-5 text-primary" /> Audio Input</CardTitle></CardHeader>
          <CardContent className="space-y-4 p-4 pt-0 sm:p-6 sm:pt-0 lg:p-8 lg:pt-0">
            <div className="rounded-lg border border-blue-200 bg-gradient-to-b from-white to-slate-50 p-4 sm:p-5">
              <div className="mb-4 flex items-start gap-3">
                <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg gradient-primary text-sm font-bold text-primary-foreground">1</span>
                <div>
                  <h3 className="font-heading text-base font-semibold text-foreground">Record directly</h3>
                  <p className="mt-1 text-sm text-muted-foreground">Use the microphone as the primary input for medical speech.</p>
                </div>
              </div>
              <div className="flex min-h-36 flex-col items-center justify-center rounded-lg border border-dashed border-blue-200 bg-white p-4 text-center sm:min-h-40 sm:p-6">
                <Mic className={cn("mb-3 h-9 w-9 text-primary", state.isRecording && "animate-pulse text-red-600")} />
                <strong className="max-w-full break-words font-heading text-base sm:text-lg">
                  {state.isRecording ? `Recording ${formatDuration(state.recordingSeconds)}` : state.audioFile?.name || "Ready to record"}
                </strong>
                <span className="mt-2 text-sm text-muted-foreground">
                  {state.isRecording ? "Speak clearly, then stop when finished." : "Press Start Recording to capture audio from your microphone."}
                </span>
              </div>
              <div className="mt-4 grid gap-3 sm:grid-cols-2">
                <Button onClick={state.startRecording} disabled={state.isRecording || state.isTranscribing}>
                  <Mic className="h-4 w-4" />
                  Start Recording
                </Button>
                <Button variant="outline" onClick={state.stopRecording} disabled={!state.isRecording}>
                  Stop Recording
                </Button>
              </div>
            </div>

            <label className="block cursor-pointer rounded-lg border border-dashed bg-background p-4">
              <div className="flex items-start gap-3">
                <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-muted text-sm font-bold text-muted-foreground">2</span>
                <div className="min-w-0 flex-1">
                  <h3 className="font-heading text-base font-semibold text-foreground">Upload audio</h3>
                  <p className="mt-1 text-sm text-muted-foreground">Fallback option for WAV, MP3, M4A, OGG, and browser audio formats.</p>
                  <p className="mt-2 break-all text-sm font-medium text-primary">{state.audioFile?.name || "Choose an audio file"}</p>
                </div>
                <Upload className="h-5 w-5 text-muted-foreground" />
              </div>
              <input className="hidden" type="file" accept="audio/*,.wav,.mp3,.m4a,.ogg" onChange={state.handleAudioChange} />
            </label>

            <div className="grid gap-3 sm:grid-cols-2">
              <Button onClick={state.transcribeAudio} disabled={!state.audioFile || state.isTranscribing || state.isRecording}>
                {state.isTranscribing ? <Loader2 className="h-4 w-4 animate-spin" /> : <Languages className="h-4 w-4" />}
                {state.isTranscribing ? "Transcribing" : "Transcribe"}
              </Button>
              <Button variant="outline" onClick={state.clearSpeech}>Clear</Button>
            </div>
          </CardContent>
        </Card>
        <Card>
          <CardHeader className="border-b bg-muted/30 p-4 sm:p-6 lg:p-8">
            <CardTitle className="flex items-center gap-2"><ClipboardList className="h-5 w-5 text-primary" /> Transcription Result</CardTitle>
            <p className="text-sm text-muted-foreground">{state.sttStatusMessage}</p>
          </CardHeader>
          <CardContent className="space-y-4 p-4 sm:p-6 lg:p-8">
            {!state.sttResult ? (
              <div className="flex min-h-72 flex-col items-center justify-center rounded-lg border border-dashed text-center text-muted-foreground">
                <Languages className="mb-3 h-6 w-6" />
                <p>Transcribed text will appear here after Speech to Text completes.</p>
              </div>
            ) : (
              <div className="grid gap-3">
                {[
                  ["Best text for downstream RAG", state.sttBestText, true],
                  ["Original transcript", state.sttResult.text || "N/A"],
                  ["Normalized text", state.sttResult.normalized_text || "N/A"],
                  ["English text", state.sttResult.english_text || "N/A"],
                  ["Entities", stringifyValue(state.sttEntities)],
                  ["Warnings", stringifyValue(state.sttResult.warnings)],
                ].map(([label, value, featured]) => (
                  <article className={cn("rounded-lg border p-4", featured ? "border-blue-200 bg-blue-50" : "bg-surface")} key={String(label)}>
                    <span className="mb-2 block text-xs font-extrabold uppercase text-muted-foreground">{label}</span>
                    <p className="whitespace-pre-wrap text-sm leading-relaxed">{value}</p>
                  </article>
                ))}
              </div>
            )}
            <div className="grid gap-3 border-t pt-4 sm:grid-cols-2">
              <Button variant="outline" onClick={state.copyTranscript} disabled={!state.sttBestText.trim()}><Copy className="h-4 w-4" /> {state.copied ? "Copied" : "Copy Text"}</Button>
              <Button onClick={state.sendTranscriptToRag} disabled={!state.sttBestText.trim()}><ArrowRight className="h-4 w-4" /> Send to Agentic RAG</Button>
            </div>
          </CardContent>
        </Card>
      </section>
    </main>
  );
}

function RagPage({ state }: { state: AppState }) {
  function handleQueryKeyDown(event: KeyboardEvent<HTMLInputElement>) {
    if (event.key === "Enter") void state.sendChat();
  }

<<<<<<< HEAD
  const queryComposer = (
    <>
      <Card>
        <CardContent className="p-4 sm:p-6">
          <div className="flex flex-col gap-3 sm:flex-row">
            <div className="relative flex-1">
              <Search className="absolute left-3 top-1/2 h-5 w-5 -translate-y-1/2 text-muted-foreground" />
              <input
                value={state.query}
                onChange={(event) => state.setQuery(event.target.value)}
                onKeyDown={handleQueryKeyDown}
                placeholder="Enter a clinical question..."
                className="w-full rounded-lg border border-input bg-background py-3 pl-11 pr-4 text-sm focus:outline-none focus:ring-2 focus:ring-primary"
              />
            </div>
            <Button onClick={state.sendChat} disabled={!state.query.trim() || state.isLoading} className="h-auto w-full px-6 sm:w-auto">
              {state.isLoading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
              {state.isLoading ? "Running" : "Search"}
            </Button>
          </div>
          <div className="mt-3 grid gap-3 sm:grid-cols-[1fr_auto]">
            <label className="flex min-h-12 cursor-pointer items-center gap-3 rounded-lg border border-dashed bg-background px-3 py-2 text-sm text-muted-foreground hover:border-primary/50 hover:text-primary">
              <Image className="h-4 w-4 shrink-0" />
              <span className="min-w-0 flex-1 truncate">{state.imageFile?.name || "Attach medical image or document screenshot"}</span>
              <input className="hidden" type="file" accept="image/*" onChange={state.handleImageChange} />
            </label>
            {state.imageFile && (
              <Button variant="outline" onClick={state.clearImage} className="h-12 sm:w-12">
                <X className="h-4 w-4" />
                <span className="sm:hidden">Remove image</span>
              </Button>
            )}
          </div>
          {state.imagePreviewUrl && (
            <div className="mt-3 overflow-hidden rounded-lg border bg-muted/30">
              <img src={state.imagePreviewUrl} alt="Attached medical input preview" className="max-h-56 w-full object-contain" />
            </div>
          )}
        </CardContent>
      </Card>
      <div className="flex flex-wrap justify-center gap-2">
        {EXAMPLE_QUESTIONS.map((question) => <Button key={question} variant="outline" size="sm" onClick={() => state.setQuery(question)}>{question}</Button>)}
      </div>
    </>
  );

=======
>>>>>>> 0f3d2b0 ( update agent loop)
  return (
    <main className="container px-4 py-8 sm:px-6 sm:py-10 lg:px-8 lg:py-16">
      <PageHeading eyebrow="Medical multimodal retrieval" title="Medical Agentic Search">
        Ask questions over medical documents with safety routing, citations, grounding, and an agent trace.
      </PageHeading>
      <WorkflowStrip steps={RAG_STEPS} status={state.ragStatus} />

      <section className="mx-auto grid max-w-screen-2xl gap-6 lg:grid-cols-12">
        <aside className="space-y-4 lg:col-span-3">
          <Card>
            <CardHeader className="p-4 sm:p-6"><CardTitle className="flex items-center gap-2 text-sm"><Settings2 className="h-4 w-4" /> Settings</CardTitle></CardHeader>
            <CardContent className="space-y-4 p-4 pt-0 sm:p-6 sm:pt-0">
              <div>
                <label className="mb-1.5 block text-xs font-semibold text-muted-foreground">Document Filter</label>
                <select value={state.selectedSource} onChange={(event) => state.setSelectedSource(event.target.value)} className="w-full rounded-lg border border-input bg-background px-3 py-2 text-sm">
                  {state.sourceOptions.map((source) => <option key={source} value={source}>{source}</option>)}
                </select>
              </div>
              <div className="grid max-h-60 gap-2 overflow-auto">
                {state.documents.length === 0 ? <p className="text-xs text-muted-foreground">No document list returned from backend.</p> : state.documents.map((doc) => (
                  <button className={cn("grid min-h-10 grid-cols-[16px_1fr_auto] items-center gap-2 rounded-lg border px-3 py-2 text-left text-sm hover:border-primary/40 hover:text-primary", state.selectedSource === doc.name && "border-primary/50 text-primary")} key={doc.id} onClick={() => state.setSelectedSource(doc.name)}>
                    <FileText className="h-4 w-4" />
                    <span className="truncate">{doc.name}</span>
                    <small className="text-xs text-muted-foreground">{doc.indexed ? "indexed" : "raw"}</small>
                  </button>
                ))}
              </div>
            </CardContent>
          </Card>
          <Card>
            <CardHeader className="p-4 sm:p-6"><CardTitle className="flex items-center gap-2 text-sm"><Upload className="h-4 w-4" /> Session Documents</CardTitle></CardHeader>
            <CardContent className="space-y-4 p-4 pt-0 sm:p-6 sm:pt-0">
              <label className="flex min-h-28 cursor-pointer flex-col items-center justify-center gap-2 rounded-lg border border-dashed p-3 text-center text-sm text-muted-foreground">
                <FileText className="h-5 w-5" />
                <span className="max-w-full break-all">{state.sessionUploadFile?.name || "Upload a temporary clinical document"}</span>
                <input className="hidden" type="file" accept=".pdf,.md,.txt,.json" onChange={(event) => state.setSessionUploadFile(event.target.files?.[0] || null)} />
              </label>
              <Button className="w-full" disabled={!state.sessionUploadFile || state.isSessionUploading} onClick={state.uploadSessionDocument}>
                {state.isSessionUploading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Upload className="h-4 w-4" />}
                {state.isSessionUploading ? "Indexing" : "Use in This Session"}
              </Button>
              {state.sessionDocuments.length > 0 && (
                <div className="grid gap-2">
                  {state.sessionDocuments.map((doc) => (
                    <button className={cn("grid min-h-10 grid-cols-[16px_1fr] items-center gap-2 rounded-lg border px-3 py-2 text-left text-xs hover:border-primary/40 hover:text-primary", state.selectedSource === doc.name && "border-primary/50 text-primary")} key={doc.id} onClick={() => state.setSelectedSource(doc.name)}>
                      <FileText className="h-4 w-4" />
                      <span className="truncate">{doc.name}</span>
                    </button>
                  ))}
                </div>
              )}
              <Button variant="outline" className="w-full" disabled={state.isEndingSession} onClick={state.endSession}>
                {state.isEndingSession ? <Loader2 className="h-4 w-4 animate-spin" /> : <Trash2 className="h-4 w-4" />}
                {state.isEndingSession ? "Ending" : "End Session"}
              </Button>
            </CardContent>
          </Card>
          <Button asChild variant="outline" className="w-full"><NavLink to="/documents"><Upload className="h-4 w-4" /> Manage documents</NavLink></Button>
        </aside>
        <section className="flex min-w-0 flex-col lg:col-span-6">
          <div className="mb-4 flex flex-col gap-2 sm:flex-row sm:items-start sm:justify-between sm:gap-3">
            <h2 className="flex items-center gap-2 font-heading text-lg font-semibold"><MessageSquare className="h-5 w-5" /> Conversation</h2>
            <span className="max-w-full text-left text-xs leading-relaxed text-muted-foreground sm:max-w-64 sm:text-right">{state.ragStatusMessage}</span>
          </div>
          <Card className="order-2 mt-4">
            <CardContent className="space-y-3 p-4">
              <div className="flex flex-col gap-3 sm:flex-row">
                <div className="relative flex-1">
                  <Search className="absolute left-3 top-1/2 h-5 w-5 -translate-y-1/2 text-muted-foreground" />
                  <input
                    value={state.query}
                    onChange={(event) => state.setQuery(event.target.value)}
                    onKeyDown={handleQueryKeyDown}
                    placeholder="Enter a clinical question..."
                    className="w-full rounded-lg border border-input bg-background py-3 pl-11 pr-4 text-sm focus:outline-none focus:ring-2 focus:ring-primary"
                  />
                </div>
                <Button onClick={state.sendChat} disabled={!state.query.trim() || state.isLoading} className="h-auto w-full px-6 sm:w-auto">
                  {state.isLoading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
                  {state.isLoading ? "Running" : "Search"}
                </Button>
              </div>
              <div className="grid gap-3 sm:grid-cols-[1fr_auto]">
                <label className="flex min-h-12 cursor-pointer items-center gap-3 rounded-lg border border-dashed bg-background px-3 py-2 text-sm text-muted-foreground hover:border-primary/50 hover:text-primary">
                  <Image className="h-4 w-4 shrink-0" />
                  <span className="min-w-0 flex-1 truncate">{state.imageFile?.name || "Attach medical image or document screenshot"}</span>
                  <input className="hidden" type="file" accept="image/*" onChange={state.handleImageChange} />
                </label>
                {state.imageFile && (
                  <Button variant="outline" onClick={state.clearImage} className="h-12 sm:w-12">
                    <X className="h-4 w-4" />
                    <span className="sm:hidden">Remove image</span>
                  </Button>
                )}
              </div>
              {state.imagePreviewUrl && (
                <div className="overflow-hidden rounded-lg border bg-muted/30">
                  <img src={state.imagePreviewUrl} alt="Attached medical input preview" className="max-h-56 w-full object-contain" />
                </div>
              )}
              <div className="flex flex-wrap gap-2">
                {EXAMPLE_QUESTIONS.map((question) => <Button key={question} variant="outline" size="sm" onClick={() => state.setQuery(question)}>{question}</Button>)}
              </div>
            </CardContent>
          </Card>
          <div className="order-1 space-y-4">
            {state.messages.length === 0 && !state.isLoading && <div className="rounded-xl border border-dashed py-14 text-center text-sm text-muted-foreground">Ask a question to start medical document retrieval.</div>}
            {state.messages.map((message, index) => (
              <div key={`${message.role}-${index}`} className={cn("flex flex-col gap-1", message.role === "user" ? "items-end" : "items-start")}>
                <div className={cn("flex w-full max-w-full gap-3 sm:max-w-[92%]", message.role === "user" && "flex-row-reverse")}>
                  <button className={cn("mt-1 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg", message.role === "user" ? "bg-muted text-muted-foreground" : "bg-primary/10 text-primary")} onClick={() => state.setSelectedIndex(index)}>
                    {message.role === "assistant" ? <Bot className="h-4 w-4" /> : <User className="h-4 w-4" />}
                  </button>
                  <div
                    role="button"
                    tabIndex={0}
                    className={cn("min-w-0 flex-1 cursor-pointer rounded-xl border bg-surface p-4 text-left text-sm shadow-sm", message.role === "user" && "border-primary bg-primary text-primary-foreground", state.selectedIndex === index && message.role === "assistant" && "border-primary shadow-card")}
                    onClick={() => state.setSelectedIndex(index)}
                    onKeyDown={(event) => {
                      if (event.key === "Enter" || event.key === " ") {
                        event.preventDefault();
                        state.setSelectedIndex(index);
                      }
                    }}
                  >
                    {message.role === "assistant" ? <MarkdownText content={message.content} /> : <span className="whitespace-pre-wrap break-words">{message.content}</span>}
                    {message.role === "user" && message.attachmentName && <small className="mt-2 flex items-center gap-1 opacity-80"><Image className="h-3 w-3" /> {message.attachmentName}</small>}
                    {message.role === "assistant" && (
                      <div className="mt-4 space-y-3 border-t pt-3">
                        <div className="flex flex-wrap gap-2 text-[11px] font-semibold uppercase tracking-normal text-muted-foreground">
                          {message.safety?.category && <span className="rounded-md bg-muted px-2 py-1">Safety: {stringifyValue(message.safety.category)}</span>}
                          {message.grounding?.status && <span className="rounded-md bg-muted px-2 py-1">Evidence: {stringifyValue(message.grounding.status)}</span>}
                        </div>
                        {(message.citations?.length || 0) > 0 && (
                          <details className="group rounded-lg border bg-muted/20 p-3" open={state.selectedIndex === index}>
                            <summary className="cursor-pointer text-xs font-semibold text-muted-foreground group-open:text-foreground">
                              {message.citations?.length} citation(s)
                            </summary>
                            <div className="mt-3 grid gap-2">
                              {message.citations?.slice(0, 3).map((citation, citationIndex) => (
                                <article className="rounded-md border bg-background p-3 text-xs" key={`${citation.source}-${citationIndex}`}>
                                  <strong className="block truncate">{citation.source}</strong>
                                  <span className="mt-1 block text-muted-foreground">{citation.section || "Unknown section"}{citation.page ? ` - page ${citation.page}` : ""}</span>
                                  <p className="mt-2 leading-relaxed text-muted-foreground">{citation.snippet || "No snippet."}</p>
                                </article>
                              ))}
                            </div>
                          </details>
                        )}
                      </div>
                    )}
                  </div>
                </div>
                {message.role === "assistant" && message.cacheId && (
                  <div className="ml-12 flex gap-3 text-xs text-muted-foreground">
                    <button className="flex items-center gap-1 hover:text-green-600" onClick={() => void state.submitFeedback(message.cacheId, true)}><ThumbsUp className="h-3 w-3" /> Helpful</button>
                    <button className="flex items-center gap-1 hover:text-red-600" onClick={() => void state.submitFeedback(message.cacheId, false)}><ThumbsDown className="h-3 w-3" /> Not helpful</button>
                  </div>
                )}
              </div>
            ))}
            {state.isLoading && <div className="rounded-xl border bg-surface p-4 text-sm text-muted-foreground"><Loader2 className="mr-2 inline h-4 w-4 animate-spin" />Agent is analyzing documents and checking safety...</div>}
          </div>
          <div className="mt-6 space-y-4">{queryComposer}</div>
        </section>
        <aside className="lg:col-span-3">
          <Card className="lg:sticky lg:top-20">
            <CardHeader className="border-b bg-muted/30 p-4 sm:p-6"><CardTitle className="flex items-center gap-2 text-sm"><ClipboardList className="h-4 w-4" /> Inspector</CardTitle></CardHeader>
            <CardContent className="space-y-6 p-4 sm:p-6">
              <section>
                <h3 className="mb-3 flex items-center gap-2 text-xs font-extrabold uppercase text-muted-foreground"><ShieldCheck className="h-4 w-4" /> Safety & Grounding</h3>
                <dl className="grid grid-cols-1 gap-1 text-sm sm:grid-cols-[90px_1fr] sm:gap-2"><dt className="text-muted-foreground">Category</dt><dd className="break-words">{stringifyValue(state.selectedMessage?.safety?.category)}</dd><dt className="text-muted-foreground">Evidence</dt><dd className="break-words">{stringifyValue(state.selectedMessage?.grounding?.status)}</dd></dl>
              </section>
              <section>
                <h3 className="mb-3 flex items-center gap-2 text-xs font-extrabold uppercase text-muted-foreground"><Database className="h-4 w-4" /> Citations</h3>
                {state.citations.length === 0 ? <p className="text-sm text-muted-foreground">No citation selected yet.</p> : <div className="grid max-h-80 gap-3 overflow-auto">{state.citations.map((citation, index) => <article className="rounded-lg border p-3 text-sm" key={`${citation.source}-${index}`}><strong>{citation.source}</strong><span className="mt-1 block text-xs text-muted-foreground">{citation.section || "Unknown section"}{citation.page ? ` - page ${citation.page}` : ""}</span><p className="mt-2 leading-relaxed">{citation.snippet || "No snippet."}</p></article>)}</div>}
              </section>
              <section>
                <h3 className="mb-3 flex items-center gap-2 text-xs font-extrabold uppercase text-muted-foreground"><Activity className="h-4 w-4" /> Agent Process</h3>
                {state.traceEntries.length === 0 ? <p className="text-sm text-muted-foreground">No agent trace yet.</p> : <div className="grid max-h-80 gap-3 overflow-auto">{state.traceEntries.map(([key, value]) => <div className="rounded-lg bg-slate-950 p-3 text-xs text-slate-200" key={key}><span className="mb-2 block font-bold uppercase text-blue-300">{key}</span><p className="break-words font-mono leading-relaxed">{stringifyValue(value)}</p></div>)}</div>}
              </section>
            </CardContent>
          </Card>
        </aside>
      </section>
    </main>
  );
}

function DocumentsPage({ state }: { state: AppState }) {
  return (
    <main className="container px-4 py-8 sm:px-6 sm:py-10 lg:px-8 lg:py-16">
      <PageHeading eyebrow="Knowledge source management" title="Documents">
        Upload source files and inspect the documents available to the Agentic RAG workflow.
      </PageHeading>
      <section className="mx-auto grid max-w-screen-xl gap-6 lg:grid-cols-[1.2fr_0.8fr] xl:max-w-screen-2xl xl:grid-cols-[1.35fr_0.65fr]">
        <Card>
          <CardHeader className="flex flex-row items-center justify-between gap-3 p-4 sm:p-6 lg:p-8 lg:pb-4">
            <CardTitle className="flex items-center gap-2"><Database className="h-5 w-5 text-primary" /> Indexed Sources</CardTitle>
            <Button variant="outline" size="sm" onClick={() => void state.fetchDocuments()} disabled={state.isRefreshingDocuments}>
              {state.isRefreshingDocuments ? <Loader2 className="h-4 w-4 animate-spin" /> : <RefreshCw className="h-4 w-4" />}
              Refresh
            </Button>
          </CardHeader>
          <CardContent className="space-y-5 p-4 pt-0 sm:p-6 sm:pt-0 lg:p-8 lg:pt-0">
            <div className="grid max-h-[360px] gap-3 overflow-auto">
              {state.documents.length === 0 ? <div className="rounded-xl border border-dashed py-14 text-center text-sm text-muted-foreground">No documents returned from backend.</div> : state.documents.map((doc) => (
                <article className="grid gap-3 rounded-lg border p-4 sm:grid-cols-[24px_minmax(0,1fr)_auto]" key={doc.id}>
                  <FileText className="h-5 w-5 text-primary" />
                  <button className="min-w-0 text-left" onClick={() => doc.indexed && void state.loadDocumentDetail(doc.id)} disabled={!doc.indexed}>
                    <strong className="block truncate">{doc.name}</strong>
                    <span className="text-xs text-muted-foreground">{doc.source_type} - {doc.indexed ? "indexed" : "raw"}</span>
                  </button>
                  <div className="flex gap-2 sm:justify-end">
                    <Button variant="outline" size="sm" onClick={() => void state.loadDocumentDetail(doc.id)} disabled={!doc.indexed || state.isLoadingDocument}>Inspect</Button>
                    <Button variant="destructive" size="sm" onClick={() => void state.deleteDocument(doc.id)} disabled={!doc.indexed || !state.adminToken || state.deletingDocumentId === doc.id}>
                      {state.deletingDocumentId === doc.id ? <Loader2 className="h-4 w-4 animate-spin" /> : <Trash2 className="h-4 w-4" />}
                    </Button>
                  </div>
                </article>
              ))}
            </div>

            <div className="rounded-lg border bg-muted/30 p-4">
              <h3 className="mb-3 flex items-center gap-2 font-heading text-sm font-semibold"><ClipboardList className="h-4 w-4 text-primary" /> Document Detail</h3>
              {state.isLoadingDocument ? (
                <p className="text-sm text-muted-foreground"><Loader2 className="mr-2 inline h-4 w-4 animate-spin" />Loading document metadata...</p>
              ) : !state.selectedDocument ? (
                <p className="text-sm text-muted-foreground">Select an indexed source to inspect metadata and chunking.</p>
              ) : (
                <div className="space-y-4">
                  <dl className="grid gap-2 text-sm sm:grid-cols-[110px_1fr]">
                    <dt className="text-muted-foreground">Document ID</dt><dd className="break-all font-mono text-xs">{state.selectedDocument.id}</dd>
                    <dt className="text-muted-foreground">Source</dt><dd className="break-words">{state.selectedDocument.source}</dd>
                    <dt className="text-muted-foreground">Type</dt><dd>{state.selectedDocument.source_type}</dd>
                    <dt className="text-muted-foreground">Parents</dt><dd>{state.selectedDocument.parent_count}</dd>
                    <dt className="text-muted-foreground">Children</dt><dd>{state.selectedDocument.child_count}</dd>
                  </dl>
                  <div className="grid max-h-48 gap-2 overflow-auto">
                    {state.selectedDocumentChunks.slice(0, 8).map((chunk) => (
                      <article className="rounded-md border bg-background p-3 text-xs" key={chunk.id}>
                        <strong className="block truncate">{chunk.section || chunk.source}</strong>
                        <span className="mt-1 block text-muted-foreground">
                          {[chunk.section_type, chunk.chunk_role, chunk.page ? `page ${chunk.page}` : "", chunk.has_dosage ? "dosage" : "", chunk.has_table ? "structured" : ""].filter(Boolean).join(" - ") || "clinical_context"}
                        </span>
                        {(chunk.clinical_tags?.length || 0) > 0 && <span className="mt-1 block text-primary">{chunk.clinical_tags?.join(", ")}</span>}
                        <p className="mt-1 leading-relaxed text-muted-foreground">{chunk.snippet || "No snippet."}</p>
                      </article>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </CardContent>
        </Card>
        <Card>
          <CardHeader className="p-4 sm:p-6 lg:p-8 lg:pb-4"><CardTitle className="flex items-center gap-2"><Lock className="h-5 w-5 text-primary" /> Admin Upload</CardTitle></CardHeader>
          <CardContent className="space-y-4 p-4 pt-0 sm:p-6 sm:pt-0 lg:p-8 lg:pt-0">
            <input value={state.adminToken} onChange={(event) => state.setAdminToken(event.target.value)} placeholder="Admin token" type="password" className="w-full rounded-lg border border-input bg-background px-3 py-2 text-sm" />
            <label className="flex min-h-36 cursor-pointer items-center justify-center gap-3 rounded-lg border border-dashed p-4 text-muted-foreground">
              <Upload className="h-6 w-6" />
              <span className="min-w-0 break-all">{state.uploadFile?.name || "Choose PDF, MD, TXT, or JSON"}</span>
              <input className="hidden" type="file" accept=".pdf,.md,.txt,.json" onChange={(event) => state.setUploadFile(event.target.files?.[0] || null)} />
            </label>
            <Button className="w-full" disabled={!state.uploadFile || !state.adminToken || state.isUploading} onClick={state.uploadDocument}>
              {state.isUploading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Upload className="h-4 w-4" />}
              {state.isUploading ? "Uploading" : "Upload Document"}
            </Button>
          </CardContent>
        </Card>
      </section>
    </main>
  );
}

export default function App() {
  return <Shell />;
}
