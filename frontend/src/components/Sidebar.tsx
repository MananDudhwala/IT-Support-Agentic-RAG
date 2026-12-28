import { useRef, useState } from "react";
import {
  FileText,
  Globe,
  Layers,
  Loader2,
  ShieldCheck,
  Sparkles,
  Trash2,
  UploadCloud,
} from "lucide-react";
import type { IndexedPolicy } from "../types";

interface SidebarProps {
  policies: IndexedPolicy[];
  selectedSource: string | null;
  onSelectSource: (source: string | null) => void;
  onUploadFile: (file: File) => Promise<void>;
  onLoadSample: () => Promise<void>;
  onDeleteSource: (source: string) => Promise<void>;
  onPickPrompt: (prompt: string) => void;
  isUploading: boolean;
  qdrantReady: boolean | null;
}

const DEMO_PROMPTS = [
  {
    label: "What is our MFA & password rotation policy?",
    tag: "Policy",
  },
  {
    label: "How do I renew contractor VPN access or report a lost laptop?",
    tag: "Policy",
  },
  {
    label: "What is the latest stable version of Next.js?",
    tag: "Web Fallback",
  },
];

export function Sidebar({
  policies,
  selectedSource,
  onSelectSource,
  onUploadFile,
  onLoadSample,
  onDeleteSource,
  onPickPrompt,
  isUploading,
  qdrantReady,
}: SidebarProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [isDragging, setIsDragging] = useState(false);

  const handleFiles = async (files: FileList | null) => {
    const file = files?.[0];
    if (!file) return;
    await onUploadFile(file);
    if (inputRef.current) inputRef.current.value = "";
  };

  return (
    <aside className="sidebar">
      <div className="brand">
        <div className="brand-icon">
          <ShieldCheck size={20} />
        </div>
        <div>
          <h1>IT Policy Copilot</h1>
          <div className="status-row">
            <span
              className={`status-dot ${qdrantReady ? "online" : "offline"}`}
            />
            <span>
              {qdrantReady === null
                ? "Checking Qdrant..."
                : qdrantReady
                  ? "Qdrant Ready"
                  : "Collection Empty"}
            </span>
          </div>
        </div>
      </div>

      <div className="sidebar-section">
        <div className="section-label">Upload IT Policy (PDF)</div>
        <div
          className={`dropzone ${isDragging ? "dragging" : ""} ${
            isUploading ? "disabled" : ""
          }`}
          onClick={() => !isUploading && inputRef.current?.click()}
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setIsDragging(false);
            if (!isUploading) {
              void handleFiles(e.dataTransfer.files);
            }
          }}
        >
          <input
            ref={inputRef}
            type="file"
            accept=".pdf,application/pdf"
            hidden
            onChange={(e) => void handleFiles(e.target.files)}
          />
          {isUploading ? (
            <>
              <Loader2 size={22} className="spin" />
              <span className="dropzone-title">Chunking & indexing PDF...</span>
              <span className="dropzone-sub">Embedding vectors into Qdrant</span>
            </>
          ) : (
            <>
              <UploadCloud size={22} />
              <span className="dropzone-title">
                Drop IT policy PDF or click to browse
              </span>
              <span className="dropzone-sub">PDF up to 25 MB · Auto-chunked</span>
            </>
          )}
        </div>

        <button
          type="button"
          className="sample-btn"
          disabled={isUploading}
          onClick={() => void onLoadSample()}
        >
          <Sparkles size={15} />
          Load Sample Enterprise IT Policy
        </button>
      </div>

      <div className="sidebar-section policy-list-section">
        <div className="section-label">
          Indexed Knowledge Base ({policies.length})
        </div>

        <button
          type="button"
          className={`policy-item ${selectedSource === null ? "active" : ""}`}
          onClick={() => onSelectSource(null)}
        >
          <Layers size={15} />
          <span className="policy-name">All Uploaded Policies</span>
        </button>

        {policies.length === 0 ? (
          <p className="empty-hint">
            No PDFs indexed yet. Upload your IT policy or load the sample above.
          </p>
        ) : (
          <div className="policy-scroll">
            {policies.map((doc) => {
              const isSelected = selectedSource === doc.source;
              return (
                <div
                  key={`${doc.source}-${doc.namespace ?? ""}`}
                  className={`policy-item ${isSelected ? "active" : ""}`}
                  onClick={() => onSelectSource(doc.source)}
                >
                  <FileText size={15} />
                  <div className="policy-meta">
                    <span className="policy-name" title={doc.source}>
                      {doc.source}
                    </span>
                    <span className="policy-chunks">
                      {doc.chunk_count} chunks
                    </span>
                  </div>
                  <button
                    type="button"
                    className="icon-delete"
                    title="Delete policy from Qdrant"
                    onClick={(e) => {
                      e.stopPropagation();
                      void onDeleteSource(doc.source);
                    }}
                  >
                    <Trash2 size={14} />
                  </button>
                </div>
              );
            })}
          </div>
        )}
      </div>

      <div className="sidebar-section">
        <div className="section-label">Demo Prompts</div>
        <div className="prompt-chips">
          {DEMO_PROMPTS.map((item) => (
            <button
              key={item.label}
              type="button"
              className="prompt-chip"
              onClick={() => onPickPrompt(item.label)}
            >
              <span
                className={`chip-badge ${
                  item.tag === "Web Fallback" ? "web" : "policy"
                }`}
              >
                {item.tag === "Web Fallback" ? (
                  <Globe size={11} />
                ) : (
                  <ShieldCheck size={11} />
                )}
                {item.tag}
              </span>
              <span>{item.label}</span>
            </button>
          ))}
        </div>
      </div>
    </aside>
  );
}
