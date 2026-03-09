/* ----------------------------------------------------------------
 * API client — centralised fetch wrapper with auth headers.
 * All API calls go through this module for consistency.
 * ------------------------------------------------------------- */

const BASE_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

class ApiError extends Error {
  constructor(
    public status: number,
    message: string
  ) {
    super(message);
    this.name = "ApiError";
  }
}

async function request<T>(
  endpoint: string,
  options: RequestInit = {}
): Promise<T> {
  const token =
    typeof window !== "undefined" ? localStorage.getItem("token") : null;

  const headers: HeadersInit = {
    "Content-Type": "application/json",
    ...(token ? { Authorization: `Bearer ${token}` } : {}),
    ...options.headers,
  };

  const res = await fetch(`${BASE_URL}${endpoint}`, {
    ...options,
    headers,
  });

  if (!res.ok) {
    const body = await res.json().catch(() => ({ detail: res.statusText }));
    throw new ApiError(res.status, body.detail || "Request failed");
  }

  return res.json();
}

/* ---- Auth ---- */
import type {
  LoginRequest,
  LoginResponse,
  HealthResponse,
  DatasetListResponse,
  QueryRequest,
  QueryResponse,
  IngestRequest,
  IngestResponse,
  JobStatus,
} from "@/types";

export async function login(data: LoginRequest): Promise<LoginResponse> {
  return request<LoginResponse>("/api/v1/auth/login", {
    method: "POST",
    body: JSON.stringify(data),
  });
}

/* ---- Health ---- */
export async function getHealth(): Promise<HealthResponse> {
  return request<HealthResponse>("/api/v1/health");
}

/* ---- Datasets ---- */
export async function getDatasets(params?: {
  task?: string;
  skip?: number;
  limit?: number;
}): Promise<DatasetListResponse> {
  const query = new URLSearchParams();
  if (params?.task) query.set("task", params.task);
  if (params?.skip !== undefined) query.set("skip", String(params.skip));
  if (params?.limit !== undefined) query.set("limit", String(params.limit));
  const qs = query.toString();
  return request<DatasetListResponse>(
    `/api/v1/datasets${qs ? `?${qs}` : ""}`
  );
}

export async function clearDatasets(): Promise<{ status: string; message: string }> {
  return request<{ status: string; message: string }>("/api/v1/datasets", {
    method: "DELETE",
  });
}

/* ---- Query ---- */
export async function queryDatasets(
  data: QueryRequest
): Promise<QueryResponse> {
  return request<QueryResponse>("/api/v1/query", {
    method: "POST",
    body: JSON.stringify(data),
  });
}

/* ---- Ingest ---- */
export async function triggerIngest(
  data: IngestRequest
): Promise<IngestResponse> {
  return request<IngestResponse>("/api/v1/ingest", {
    method: "POST",
    body: JSON.stringify(data),
  });
}

export async function getJobStatus(jobId: string): Promise<JobStatus> {
  return request<JobStatus>(`/api/v1/ingest/${jobId}`);
}

export { ApiError };
