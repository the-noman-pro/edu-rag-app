/* ----------------------------------------------------------------
 * TypeScript interfaces matching FastAPI API schemas.
 * Kept in sync with api/schemas.py on the backend.
 * ------------------------------------------------------------- */

// Auth
export interface LoginRequest {
  username: string;
  password: string;
}

export interface LoginResponse {
  access_token: string;
  token_type: string;
  expires_in: number;
}

// Datasets
export interface DatasetResult {
  hf_id: string;
  summary: string;
  // Flattened profile fields (LLM-extracted)
  homepage_url: string | null;
  repository_url: string | null;
  paper_url: string | null;
  data_splits: string[];
  data_fields: string[];
  token_count: string | null;
  number_of_instances: string | null;
  source_data: string[];
  processing_steps: string[];
  has_human_annotations: boolean | null;
  personal_and_sensitive_info: string | null;
  biases_and_limitations: string | null;
  citation: string | null;
  // API-sourced metadata
  task_categories: string[];
  languages: string[];
  license: string | null;
  downloads: number;
  likes: number;
  author: string;
  pretty_name: string;
  tags: string[];
  created_at: string | null;
  gated: boolean;
  models?: ModelResult[];
}

export interface DatasetListResponse {
  datasets: DatasetResult[];
  count: number;
  total: number;
}

// Models
export interface ModelResult {
  hf_id: string;
  model_id?: string; // Kept for backwards compatibility with relation lists
  name: string;
  summary: string;
  // Flattened profile fields (LLM-extracted)
  intended_uses: string[];
  limitations: string[];
  training_parameters: string | null;
  evaluation_results: string | null;
  // API-sourced metadata
  architecture: string;
  base_model: string | null;
  model_type: string;
  datasets: string[];
  license: string | null;
  languages: string[];
  downloads: number;
  likes: number;
  author: string;
  pipeline_tag: string;
  tags: string;
  created_at: string | null;
  gated: boolean;
  disk_size_bytes?: number | null;
  parameters?: number | null;
}

// Query
export interface QueryRequest {
  question: string;
  target?: "dataset" | "model";
}

export interface QueryResponse {
  query: string;
  target?: string;
  results: (DatasetResult | ModelResult)[];
  count: number;
}

// Ingest
export interface IngestRequest {
  dataset_ids: string[];
  limit?: number;
}

export interface IngestResponse {
  job_id: string;
  status: string;
  message: string;
}

export interface JobStatus {
  job_id: string;
  status: string;
  current_stage?: string;
  logs?: string[];
  datasets_ingested?: number;
  profiles_created?: number;
  model_links_found?: number;
  error?: string;
}

// Health
export interface HealthResponse {
  status: string;
  database: string;
  version: string;
}
