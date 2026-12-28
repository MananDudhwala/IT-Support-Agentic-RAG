import { useCallback, useEffect, useRef, useState } from "react";
import { ArrowUp, FileUp, ShieldCheck, Square, Sparkles } from "lucide-react";
import {
  deletePolicy,
  fetchDocuments,
  fetchHealth,
  loadSamplePolicy,
  streamChat,
  uploadPolicyPdf,
} from "./api/client";
import { ChatMessageCard } from "./components/ChatMessageCard";
import { Sidebar } from "./components/Sidebar";
import type { ChatMessage, IndexedPolicy } from "./types";

export default function App() {
  const [policies, setPolicies] = useState<IndexedPolicy[]>([]);
  const [selectedSource, setSelectedSource] = useState<string | null>(null);
  const [qdrantReady, setQdrantReady] = useState<boolean | null>(null);
  const [isUploading, setIsUploading] = useState(false);
  const [banner, setBanner] = useState<{
    type: "success" | "error";
    text: string;
  } | null>(null);

  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);

  const abortRef = useRef<AbortController | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);

  const refreshState = useCallback(async () => {
    try {
      const [health, docs] = await Promise.all([
        fetchHealth(),
        fetchDocuments(),
      ]);
      setQdrantReady(health.collection_ready);
      setPolicies(docs);
    } catch {
      setQdrantReady(false);
    }
  }, []);

  useEffect(() => {
    void refreshState();
  }, [refreshState]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const showToast = (type: "success" | "error", text: string) => {
    setBanner({ type, text });
    window.setTimeout(() => setBanner(null), 5000);
  };

  const handleUploadFile = async (file: File) => {
    setIsUploading(true);
    try {
      const res = await uploadPolicyPdf(file);
      await refreshState();
      setSelectedSource(res.filename);
      showToast(
        "success",
        res.skipped
          ? `${res.filename} is already indexed (unchanged).`
          : `Indexed ${res.filename} (${res.chunks_indexed} chunks).`
      );
    } catch (err) {
      showToast("error", err instanceof Error ? err.message : "Upload failed");
    } finally {
      setIsUploading(false);
    }
  };

  const handleLoadSample = async () => {
    setIsUploading(true);
    try {
      const res = await loadSamplePolicy();
      await refreshState();
      setSelectedSource(res.filename);
      showToast(
        "success",
        res.skipped
          ? `${res.filename} is already loaded.`
          : `Loaded ${res.filename} (${res.chunks_indexed} chunks).`
      );
    } catch (err) {
      showToast(
        "error",
        err instanceof Error ? err.message : "Failed to load sample policy"
      );
    } finally {
      setIsUploading(false);
    }
  };

  const handleDeleteSource = async (source: string) => {
    try {
      await deletePolicy(source);
      if (selectedSource === source) setSelectedSource(null);
      await refreshState();
      showToast("success", `Removed ${source} from Qdrant.`);
    } catch (err) {
      showToast("error", err instanceof Error ? err.message : "Delete failed");
    }
  };

  const sendQuery = async (rawQuery?: string) => {
    const query = (rawQuery ?? input).trim();
    if (!query || isStreaming) return;

    if (!rawQuery) setInput("");

    const userMsg: ChatMessage = {
      id: crypto.randomUUID(),
      role: "user",
      content: query,
    };
    const assistantId = crypto.randomUUID();
    const assistantMsg: ChatMessage = {
      id: assistantId,
      role: "assistant",
      content: "",
      isStreaming: true,
      stage: { stage: "retrieving", label: "Searching IT policy..." },
    };

    setMessages((prev) => [...prev, userMsg, assistantMsg]);
    setIsStreaming(true);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      await streamChat(
        { query, source: selectedSource },
        {
          onStage: (stage) => {
            setMessages((prev) =>
              prev.map((m) => (m.id === assistantId ? { ...m, stage } : m))
            );
          },
          onToken: (text) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? { ...m, content: m.content + text }
                  : m
              )
            );
          },
          onMetadata: (metadata) => {
            setMessages((prev) =>
              prev.map((m) => (m.id === assistantId ? { ...m, metadata } : m))
            );
          },
          onError: (detail) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId ? { ...m, error: detail } : m
              )
            );
          },
        },
        controller.signal
      );
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId
              ? {
                  ...m,
                  error:
                    err instanceof Error
                      ? err.message
                      : "Streaming connection failed",
                }
              : m
          )
        );
      }
    } finally {
      abortRef.current = null;
      setIsStreaming(false);
      setMessages((prev) =>
        prev.map((m) =>
          m.id === assistantId ? { ...m, isStreaming: false } : m
        )
      );
    }
  };

  return (
    <div className="app-shell">
      <Sidebar
        policies={policies}
        selectedSource={selectedSource}
        onSelectSource={setSelectedSource}
        onUploadFile={handleUploadFile}
        onLoadSample={handleLoadSample}
        onDeleteSource={handleDeleteSource}
        onPickPrompt={(prompt) => void sendQuery(prompt)}
        isUploading={isUploading}
        qdrantReady={qdrantReady}
      />

      <main className="chat-main">
        <header className="chat-topbar">
          <div>
            <h2>Agentic IT Support Assistant</h2>
            <p className="scope-subtitle">
              Scope:{" "}
              <strong>
                {selectedSource ?? "All Uploaded IT Policies"}
              </strong>{" "}
              · Auto-falls back to Tavily Web Search when policy relevance is low
            </p>
          </div>
          {banner && (
            <div className={`toast ${banner.type}`}>{banner.text}</div>
          )}
        </header>

        <div className="chat-scroll">
          {messages.length === 0 ? (
            <div className="empty-state">
              <div className="empty-icon">
                <ShieldCheck size={32} />
              </div>
              <h3>Upload your IT Policy & start asking</h3>
              <p>
                Drop a company IT policy PDF on the left (or load the sample
                policy), then ask security, VPN, MFA, or software questions.
                Out-of-scope questions automatically trigger Tavily web search.
              </p>
              <div className="empty-actions">
                <button
                  type="button"
                  className="primary-action"
                  onClick={() => void handleLoadSample()}
                  disabled={isUploading}
                >
                  <Sparkles size={16} />
                  Load Sample IT Policy
                </button>
                <button
                  type="button"
                  className="secondary-action"
                  onClick={() =>
                    void sendQuery("What is our MFA & password rotation policy?")
                  }
                >
                  <FileUp size={16} />
                  Try Policy Question
                </button>
              </div>
            </div>
          ) : (
            messages.map((msg) => (
              <ChatMessageCard key={msg.id} message={msg} />
            ))
          )}
          <div ref={bottomRef} />
        </div>

        <form
          className="composer-wrap"
          onSubmit={(e) => {
            e.preventDefault();
            void sendQuery();
          }}
        >
          <div className="composer">
            <textarea
              rows={1}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  void sendQuery();
                }
              }}
              placeholder={
                selectedSource
                  ? `Ask a question about ${selectedSource}...`
                  : "Ask a question about your IT policies..."
              }
            />
            {isStreaming ? (
              <button
                type="button"
                className="send-btn stop"
                onClick={() => abortRef.current?.abort()}
                title="Stop generating"
              >
                <Square size={15} />
              </button>
            ) : (
              <button
                type="submit"
                className="send-btn"
                disabled={!input.trim()}
                title="Send message"
              >
                <ArrowUp size={17} />
              </button>
            )}
          </div>
        </form>
      </main>
    </div>
  );
}
