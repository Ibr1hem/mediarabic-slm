/** Simple wrappers for the local Phase 7/8 backend endpoints. */

import { API_BASE_URL } from "./config";
import type { FeedbackPayload } from "./types";

export type ApiResult<T> = { ok: true; data: T } | { ok: false; error: string };

async function getJSON<T>(path: string, fetchImpl: typeof fetch = fetch): Promise<ApiResult<T>> {
  try {
    const res = await fetchImpl(`${API_BASE_URL}${path}`, { cache: "no-store" });
    if (!res.ok) {
      return { ok: false, error: `HTTP ${res.status}` };
    }
    const data = (await res.json()) as T;
    return { ok: true, data };
  } catch (err) {
    return { ok: false, error: err instanceof Error ? err.message : String(err) };
  }
}

export interface HealthResponse {
  status: string;
  phase?: string;
  model_loaded: boolean;
  model_error?: string | null;
  checkpoint?: string;
  device?: string;
  model?: Record<string, unknown> | null;
  rag?: Record<string, unknown>;
}

export interface ModelCardResponse {
  markdown: string;
  runtime_config?: Record<string, unknown> | null;
}

export interface SafetyPolicyResponse {
  disclaimer: string;
  markdown: string;
}

export function getHealth(fetchImpl?: typeof fetch): Promise<ApiResult<HealthResponse>> {
  return getJSON<HealthResponse>("/health", fetchImpl);
}

export function getModelCard(fetchImpl?: typeof fetch): Promise<ApiResult<ModelCardResponse>> {
  return getJSON<ModelCardResponse>("/model-card", fetchImpl);
}

export function getSafetyPolicy(fetchImpl?: typeof fetch): Promise<ApiResult<SafetyPolicyResponse>> {
  return getJSON<SafetyPolicyResponse>("/safety-policy", fetchImpl);
}

export async function postFeedback(
  payload: FeedbackPayload,
  fetchImpl: typeof fetch = fetch,
): Promise<ApiResult<{ status: string; stored: boolean; anonymous: boolean }>> {
  try {
    const res = await fetchImpl(`${API_BASE_URL}/feedback`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      return { ok: false, error: `HTTP ${res.status}` };
    }
    return { ok: true, data: (await res.json()) as { status: string; stored: boolean; anonymous: boolean } };
  } catch (err) {
    return { ok: false, error: err instanceof Error ? err.message : String(err) };
  }
}
