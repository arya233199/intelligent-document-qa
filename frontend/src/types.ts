export interface DocumentInfo {
  document_id: string;
  filename: string;
  sha256: string;
  size_bytes: number;
  uploaded_at: string;
}

export interface SupportingEvidence {
  claim: string;
  text: string;
  method: string;
}

export interface Citation {
  citation_id: number;
  document: string;
  page_number: number;
  chunk_id: string;
  supporting_evidence: SupportingEvidence[];
}

export interface QuestionResponse {
  question: string;
  answer: string;
  status: string;
  reason: string | null;
  llm_called: boolean;
  repaired: boolean;
  citations: Citation[];
  performance: Record<string, unknown>;
  security: Record<string, unknown>;
}

export interface HealthResponse {
  status: string;
  documents: number;
  indexed_chunks: number;
}

export interface UploadResponse {
  status: string;
  document: DocumentInfo;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  response?: QuestionResponse;
  error?: boolean;
  scope?: string;
}