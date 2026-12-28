import type {
  IndexedPolicy,
  StreamMetadata,
  StreamStage,
  UploadResponse,
} from "../types";

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "/api";

export async function fetchHealth(): Promise<{
  status: string;
  collection: string;
  collection_ready: boolean;
}> {
  const res = await fetch(`${API_BASE}/health`);
  if (!res.ok) {
    throw new Error(`Health check failed (${res.status})`);
  }
  return res.json();
}

export async function fetchDocuments(
  namespace?: string | null
): Promise<IndexedPolicy[]> {
  const params = new URLSearchParams();
  if (namespace) params.set("namespace", namespace);
  const qs = params.toString();
  const res = await fetch(`${API_BASE}/documents${qs ? `?${qs}` : ""}`);
  if (!res.ok) {
    throw new Error(`Failed to fetch documents (${res.status})`);
  }
  const data = (await res.json()) as { documents: IndexedPolicy[] };
  return data.documents;
}

export async function uploadPolicyPdf(
  file: File,
  namespace?: string | null
): Promise<UploadResponse> {
  const form = new FormData();
  form.append("file", file);
  if (namespace) form.append("namespace", namespace);

  const res = await fetch(`${API_BASE}/ingest/upload`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || "Upload failed");
  }
  return res.json();
}

export async function loadSamplePolicy(
  namespace?: string | null
): Promise<UploadResponse> {
  const params = new URLSearchParams();
  if (namespace) params.set("namespace", namespace);
  const qs = params.toString();
  const res = await fetch(`${API_BASE}/ingest/sample${qs ? `?${qs}` : ""}`, {
    method: "POST",
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || "Failed to load sample policy");
  }
  return res.json();
}

export async function deletePolicy(
  source: string,
  namespace?: string | null
): Promise<void> {
  const params = new URLSearchParams({ source });
  if (namespace) params.set("namespace", namespace);
  const res = await fetch(`${API_BASE}/documents?${params.toString()}`, {
    method: "DELETE",
  });
  if (!res.ok) {
    throw new Error(`Failed to delete document (${res.status})`);
  }
}

interface StreamCallbacks {
  onStage: (stage: StreamStage) => void;
  onToken: (text: string) => void;
  onMetadata: (meta: StreamMetadata) => void;
  onError: (detail: string) => void;
}

export async function streamChat(
  payload: { query: string; namespace?: string | null; source?: string | null },
  callbacks: StreamCallbacks,
  signal?: AbortSignal
): Promise<void> {
  const res = await fetch(`${API_BASE}/chat/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });

  if (!res.ok || !res.body) {
    throw new Error(`Chat request failed (${res.status})`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const frames = buffer.split("\n\n");
    buffer = frames.pop() ?? "";

    for (const frame of frames) {
      if (!frame.trim()) continue;
      let eventName = "message";
      const dataLines: string[] = [];

      for (const line of frame.split("\n")) {
        if (line.startsWith("event:")) {
          eventName = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).trim());
        }
      }

      if (dataLines.length === 0) continue;
      const parsed = JSON.parse(dataLines.join("\n"));

      if (eventName === "stage") {
        callbacks.onStage(parsed as StreamStage);
      } else if (eventName === "token") {
        callbacks.onToken((parsed as { text: string }).text);
      } else if (eventName === "metadata") {
        callbacks.onMetadata(parsed as StreamMetadata);
      } else if (eventName === "error") {
        callbacks.onError((parsed as { detail: string }).detail);
      }
    }
  }
}
