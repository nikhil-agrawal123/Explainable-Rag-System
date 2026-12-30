/** Where the API lives. Empty means the same address as the page, which the dev server proxies. */
const API_URL = (import.meta.env.VITE_API_URL ?? "").replace(/\/+$/, "");

export interface Relation {
  subject: string;
  predicate: string;
  object: string;
}

export interface Chunk {
  chunk_id: string;
  source: string;
  text: string;
  page_number: number;
  start_time: number | null;
  rerank_score: number | null;
  metadata: { relations: Relation[] };
}

export interface PipelineResult {
  original_query: string;
  final_answer: string;
  sub_queries: string[];
  retrieved_chunks: Chunk[];
  trust_report: { trust_metrics: { total_citations: number; hallucinations: number } };
}

export interface StoredDocument {
  document_id: string;
  source: string;
  chunks: number;
}

export interface UploadResult {
  status: "success" | "skipped" | "failed";
  reason?: string;
  error?: string;
  details?: { status: "success" | "skipped"; chunks?: number };
}

export interface Account {
  first_name: string;
  last_name: string;
  email: string;
  password: string;
}

export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

export const errorMessage = (error: unknown) => (error instanceof Error ? error.message : String(error));

interface RequestOptions {
  method?: "GET" | "POST";
  token?: string;
  json?: unknown;
  form?: FormData;
}

/** Call the API. Many routes report failure with HTTP 200 and an error in the body, so both are checked. */
async function request<T>(path: string, { method = "POST", token, json, form }: RequestOptions): Promise<T> {
  const headers: Record<string, string> = {};
  if (token) headers.Authorization = `Bearer ${token}`;
  if (json) headers["Content-Type"] = "application/json";

  let response: Response;
  try {
    response = await fetch(`${API_URL}/api/v3${path}`, { method, headers, body: json ? JSON.stringify(json) : form });
  } catch {
    throw new ApiError(0, "The connection to the server was lost.");
  }

  const body = await response.json().catch(() => null);
  if (!body) throw new ApiError(response.status, "The server did not answer. Check that the API is running.");

  if (!response.ok || body.error || body.status === "error") {
    const message = body.error ?? body.message ?? body.detail;
    throw new ApiError(response.status, typeof message === "string" ? message : "The server rejected the request.");
  }
  return body;
}

export async function logIn(email: string, password: string): Promise<string> {
  const body = await request<{ access_token: string }>("/login/", { json: { email, password } });
  return body.access_token;
}

export const signUp = (account: Account) => request("/signup", { json: account });

export type Client = ReturnType<typeof createClient>;

/** Calls that need a signed-in user. onExpired runs when the server no longer accepts the token. */
export function createClient(token: string, onExpired: () => void) {
  async function call<T>(path: string, options: RequestOptions = {}): Promise<T> {
    try {
      return await request<T>(path, { ...options, token });
    } catch (error) {
      if (error instanceof ApiError && error.status === 401) onExpired();
      throw error;
    }
  }

  return {
    ask: (question: string) => call<PipelineResult>(`/full_pipeline/?${new URLSearchParams({ query: question })}`),

    async listDocuments() {
      return (await call<{ documents: StoredDocument[] }>("/documents/", { method: "GET" })).documents;
    },

    async uploadPdf(file: File): Promise<UploadResult> {
      const form = new FormData();
      form.append("files", file, file.name.replace(/\.pdf$/i, ".pdf")); // the API only accepts lowercase .pdf
      const { job_summary } = await call<{ job_summary: UploadResult[] }>("/ingest_pdf/", { form });
      return job_summary[0] ?? { status: "failed", error: "The server returned no result for this file." };
    },
  };
}

/** Explain what stops questions and uploads from working, or return null if the server is ready. */
export async function findServerProblem(): Promise<string | null> {
  const response = await fetch(`${API_URL}/health/ready`).catch(() => null);
  const body = await response?.json().catch(() => null);
  if (!body?.checks) return "The API can't be reached. Start it, then check again.";
  if (body.status === "ready") return null;
  if (body.checks.ollama !== "ok") {
    return "Ollama can't be reached, so questions and uploads won't work. Start Ollama, then check again.";
  }
  const failed = Object.keys(body.checks).filter((name) => body.checks[name] !== "ok");
  return `The server is not ready. Failed checks: ${failed.join(", ")}.`;
}
