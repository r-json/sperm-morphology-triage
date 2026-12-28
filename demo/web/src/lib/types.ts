export interface SelectivePolicy {
  score: string;
  threshold: number | null;
  target_accuracy: number;
  delta: number;
  method: string;
  certified: boolean;
}

export interface ConformalPolicy {
  method: string;
  alpha: number;
  threshold: Array<number | null>;
}

export interface ModelSummary {
  id: string;
  display_name: string;
  version: string;
  dataset: string;
  classes: string[];
  backbone: string;
  timm_name: string;
  mode: string;
  image_size: number;
  preprocessing: string;
  temperature: number;
  selective: SelectivePolicy;
  conformal: ConformalPolicy;
  weights_sha256: string;
  weights_available: boolean;
  source_run: string;
  source_commit: string;
  metrics: Record<string, string | number | null>;
  intended_use: string;
}

export interface ModelsResponse {
  software_version: string;
  intended_use: string;
  privacy_notice: string;
  provenance_notice: string;
  models: ModelSummary[];
}

export interface PredictionPayload {
  id: string;
  filename: string;
  model_id: string;
  model_version: string;
  software_version: string;
  label: string | null;
  probabilities: Record<string, number>;
  calibrated_confidence: number | null;
  prediction_set: string[];
  defer: boolean;
  decision: "Auto-classified" | "Refer to expert" | "Error" | string;
  reason: string;
  error: string | null;
  latency_ms: number;
  image_width: number | null;
  image_height: number | null;
  preprocessed_png_b64: string | null;
  gradcam_png_b64: string | null;
  synthetic_phantom: boolean;
}

export interface QueueItem extends PredictionPayload {
  /** Original browser File kept strictly in memory for lazy on-demand Grad-CAM. */
  sourceFile?: File;
  /** Session-only human reviewer state (never stored server-side). */
  reviewed: boolean;
  reviewerNote: string;
  /** Original insertion order index for deterministic sorting. */
  seq: number;
}

export type FilterTab = "all" | "refer" | "auto" | "error";
export type SortMode = "order" | "conf_asc" | "name";
export type InspectorMode = "original" | "overlay" | "split";
