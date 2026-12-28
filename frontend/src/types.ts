export interface IndexedPolicy {
  source: string;
  namespace: string | null;
  chunk_count: number;
  ingested_at: string;
}

export interface StreamStage {
  stage: "retrieving" | "grading" | "web_search" | "generating";
  label: string;
}

export interface StreamMetadata {
  used_web_search: boolean;
  max_score: number;
  citations: string[];
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  stage?: StreamStage | null;
  isStreaming?: boolean;
  error?: string | null;
  metadata?: StreamMetadata | null;
}

export interface UploadResponse {
  filename: string;
  namespace: string | null;
  chunks_indexed: number;
  skipped: boolean;
}
