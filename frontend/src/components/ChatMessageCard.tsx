import { useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  AlertTriangle,
  Bot,
  ChevronDown,
  ChevronUp,
  Database,
  Globe,
  Loader2,
  User,
} from "lucide-react";
import type { ChatMessage } from "../types";

interface ChatMessageCardProps {
  message: ChatMessage;
}

export function ChatMessageCard({ message }: ChatMessageCardProps) {
  const [showCitations, setShowCitations] = useState(true);

  if (message.role === "user") {
    return (
      <div className="message-row user">
        <div className="bubble user-bubble">
          <div className="avatar user-avatar">
            <User size={15} />
          </div>
          <div className="user-text">{message.content}</div>
        </div>
      </div>
    );
  }

  const meta = message.metadata;

  return (
    <div className="message-row assistant">
      <div className="assistant-card">
        <div className="assistant-header">
          <div className="avatar bot-avatar">
            <Bot size={15} />
          </div>
          <span className="assistant-label">IT Support Agent</span>

          {message.isStreaming && message.stage && (
            <span className="stage-pill">
              <Loader2 size={12} className="spin" />
              {message.stage.label}
            </span>
          )}

          {!message.isStreaming && meta && (
            <div className="grounding-pills">
              <span
                className={`grounding-badge ${
                  meta.used_web_search ? "web" : "qdrant"
                }`}
              >
                {meta.used_web_search ? (
                  <>
                    <Globe size={12} /> Web Fallback (Tavily)
                  </>
                ) : (
                  <>
                    <Database size={12} /> Internal Policy (Qdrant)
                  </>
                )}
              </span>
              <span className="score-pill">
                Grader Score: {meta.max_score.toFixed(2)}
              </span>
            </div>
          )}
        </div>

        {message.error ? (
          <div className="error-banner">
            <AlertTriangle size={15} />
            <span>{message.error}</span>
          </div>
        ) : (
          <div className="markdown-body">
            {message.content ? (
              <ReactMarkdown remarkPlugins={[remarkGfm]}>
                {message.content}
              </ReactMarkdown>
            ) : message.isStreaming ? (
              <span className="typing-placeholder">Thinking...</span>
            ) : null}
          </div>
        )}

        {!message.isStreaming && meta && meta.citations.length > 0 && (
          <div className="citations-box">
            <button
              type="button"
              className="citations-toggle"
              onClick={() => setShowCitations((prev) => !prev)}
            >
              <span>Sources ({meta.citations.length})</span>
              {showCitations ? (
                <ChevronUp size={14} />
              ) : (
                <ChevronDown size={14} />
              )}
            </button>
            {showCitations && (
              <div className="citation-list">
                {meta.citations.map((cite) => {
                  const urlMatch = cite.match(/https?:\/\/\S+/);
                  return urlMatch ? (
                    <a
                      key={cite}
                      href={urlMatch[0]}
                      target="_blank"
                      rel="noreferrer"
                      className="citation-chip link"
                    >
                      {cite}
                    </a>
                  ) : (
                    <span key={cite} className="citation-chip">
                      {cite}
                    </span>
                  );
                })}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
