import type {
  DocumentInfo,
  QuestionResponse,
  HealthResponse,
  UploadResponse,
} from "./types";

const API_URL = (
  import.meta.env.VITE_API_URL ||
  "http://127.0.0.1:8000"
).replace(/\/$/, "");

async function request<T>(
  endpoint: string,
  options?: RequestInit
): Promise<T> {
  const response = await fetch(
    `${API_URL}${endpoint}`,
    options
  );

  if (!response.ok) {
    const error = await response
      .json()
      .catch(() => null);

    throw new Error(
      typeof error?.detail === "string"
        ? error.detail
        : `Request failed: HTTP ${response.status}`
    );
  }

  return response.json() as Promise<T>;
}

export function getHealth(): Promise<HealthResponse> {
  return request<HealthResponse>("/health");
}

export function getDocuments(): Promise<DocumentInfo[]> {
  return request<DocumentInfo[]>("/documents");
}

export function uploadDocument(
  file: File
): Promise<UploadResponse> {
  const formData = new FormData();

  formData.append("file", file);

  return request<UploadResponse>(
    "/documents/upload",
    {
      method: "POST",
      body: formData,
    }
  );
}

export function deleteDocument(
  documentId: string
): Promise<{
  status: string;
  document_id: string;
}> {
  return request(
    `/documents/${encodeURIComponent(documentId)}`,
    {
      method: "DELETE",
    }
  );
}

export function askQuestion(
  question: string,
  documentIds: string[] | null
): Promise<QuestionResponse> {
  return request<QuestionResponse>(
    "/ask",
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        question,
        document_ids: documentIds,
      }),
    }
  );
}