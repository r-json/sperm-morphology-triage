import type { ModelsResponse, PredictionPayload, QueueItem } from "./types";

const API_BASE = process.env.NEXT_PUBLIC_API_BASE || "";

export async function fetchModels(): Promise<ModelsResponse> {
  const res = await fetch(`${API_BASE}/api/models`, { cache: "no-store" });
  if (!res.ok) {
    throw new Error(`Failed to load model registry (${res.status})`);
  }
  return res.json();
}

export interface BatchStreamCallbacks {
  onStart?: (total: number) => void;
  onItem: (payload: PredictionPayload, index: number, total: number) => void;
  onDone?: (summary: { total: number; auto: number; refer: number; errors: number }) => void;
}

export async function streamPredictBatch(
  files: File[],
  modelId: string,
  includeGradcam: boolean,
  callbacks: BatchStreamCallbacks,
  signal?: AbortSignal
): Promise<void> {
  const form = new FormData();
  form.append("model_id", modelId);
  form.append("include_gradcam", String(includeGradcam));
  for (const file of files) {
    form.append("files", file, file.name);
  }

  const res = await fetch(`${API_BASE}/api/predict/batch`, {
    method: "POST",
    body: form,
    signal,
  });
  if (!res.ok || !res.body) {
    const text = await res.text().catch(() => "");
    throw new Error(text || `Batch inference failed (${res.status})`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() ?? "";
    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line) continue;
      const evt = JSON.parse(line);
      if (evt.type === "start") {
        callbacks.onStart?.(evt.total);
      } else if (evt.type === "item") {
        callbacks.onItem(evt.payload as PredictionPayload, evt.index, evt.total);
      } else if (evt.type === "done") {
        callbacks.onDone?.(evt.summary);
      }
    }
  }
}

export async function fetchOnDemandGradcam(file: File, modelId: string): Promise<string> {
  const form = new FormData();
  form.append("file", file, file.name);
  form.append("model_id", modelId);
  const res = await fetch(`${API_BASE}/api/gradcam`, { method: "POST", body: form });
  if (!res.ok) {
    const detail = await res.text().catch(() => "");
    throw new Error(detail || `Grad-CAM computation failed (${res.status})`);
  }
  const data = (await res.json()) as { gradcam_png_b64: string };
  return data.gradcam_png_b64;
}

export async function runPhantomPreset(
  preset: "oval" | "tapered" | "debris",
  modelId: string
): Promise<PredictionPayload> {
  const form = new FormData();
  form.append("model_id", modelId);
  form.append("include_gradcam", "true");
  const res = await fetch(`${API_BASE}/api/phantom/${preset}`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    const detail = await res.text().catch(() => "");
    throw new Error(detail || `Synthetic phantom run failed (${res.status})`);
  }
  return res.json();
}

export async function downloadExport(
  kind: "csv" | "report",
  modelId: string,
  items: QueueItem[]
): Promise<void> {
  const reviewerNotes: Record<string, string> = {};
  const reviewedFlags: Record<string, boolean> = {};
  for (const it of items) {
    if (it.reviewerNote.trim()) reviewerNotes[it.filename] = it.reviewerNote.trim();
    if (it.reviewed) reviewedFlags[it.filename] = true;
  }

  const body = {
    model_id: modelId,
    rows: items.map((it) => ({
      filename: it.filename,
      model_id: it.model_id,
      model_version: it.model_version,
      label: it.label,
      probabilities: it.probabilities,
      calibrated_confidence: it.calibrated_confidence,
      prediction_set: it.prediction_set,
      defer: it.defer,
      reason: it.reason,
      error: it.error,
    })),
    reviewer_notes: reviewerNotes,
    reviewed_flags: reviewedFlags,
  };

  const res = await fetch(`${API_BASE}/api/export/${kind}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    throw new Error(`Export failed (${res.status})`);
  }
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download =
    kind === "csv" ? `spermtriage_${modelId}.csv` : `spermtriage_report_${modelId}.html`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

export function downloadJsonBundle(modelId: string, items: QueueItem[]): void {
  const payload = {
    exported_at_utc: new Date().toISOString(),
    model_id: modelId,
    privacy: "Generated client-side from in-memory session; no images stored on server.",
    count: items.length,
    results: items.map((it) => ({
      filename: it.filename,
      model_id: it.model_id,
      model_version: it.model_version,
      software_version: it.software_version,
      decision: it.decision,
      label: it.label,
      calibrated_confidence: it.calibrated_confidence,
      probabilities: it.probabilities,
      prediction_set: it.prediction_set,
      reason: it.reason,
      error: it.error,
      synthetic_phantom: it.synthetic_phantom,
      reviewer_reviewed: it.reviewed,
      reviewer_note: it.reviewerNote || null,
    })),
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `spermtriage_${modelId}.json`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}
