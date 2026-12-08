import { useEffect, useRef, useState } from "react";

import type {
  ChangeEvent,
  FormEvent,
} from "react";

import {
  Brain,
  FileText,
  UploadCloud,
  Trash2,
  Send,
  ShieldCheck,
  ShieldAlert,
  Database,
  Clock,
  LoaderCircle,
  RefreshCw,
  MessageSquare,
  AlertCircle,
  Plus,
} from "lucide-react";

import {
  getHealth,
  getDocuments,
  uploadDocument,
  deleteDocument,
  askQuestion,
} from "./api";

import type {
  DocumentInfo,
  ChatMessage,
  HealthResponse,
} from "./types";

import "./App.css";

function App() {
  const [documents, setDocuments] =
    useState<DocumentInfo[]>([]);

  const [health, setHealth] =
    useState<HealthResponse | null>(null);

  const [connected, setConnected] =
    useState(false);

  const [selectedDocument, setSelectedDocument] =
    useState("all");

  const [messages, setMessages] =
    useState<ChatMessage[]>([]);

  const [question, setQuestion] =
    useState("");

  const [asking, setAsking] =
    useState(false);

  const [uploading, setUploading] =
    useState(false);

  const [deleting, setDeleting] =
    useState<string | null>(null);

  const [refreshing, setRefreshing] =
    useState(false);

  const [notice, setNotice] =
    useState("");

  const [error, setError] =
    useState("");

  const fileInput =
    useRef<HTMLInputElement>(null);

  const messagesEnd =
    useRef<HTMLDivElement>(null);

  const busy =
    asking ||
    uploading ||
    deleting !== null ||
    refreshing;

  async function refreshDocuments() {
    setRefreshing(true);
    setError("");

    try {
      const [documentList, healthResult] =
        await Promise.all([
          getDocuments(),
          getHealth(),
        ]);

      setDocuments(documentList);
      setHealth(healthResult);
      setConnected(true);

      setSelectedDocument((current) => {
        if (
          current !== "all" &&
          !documentList.some(
            (doc) => doc.document_id === current
          )
        ) {
          return "all";
        }

        return current;
      });
    } catch (err) {
      setConnected(false);

      setError(
        err instanceof Error
          ? err.message
          : "Unable to connect to the backend."
      );
    } finally {
      setRefreshing(false);
    }
  }

  useEffect(() => {
    void refreshDocuments();
  }, []);

  useEffect(() => {
    messagesEnd.current?.scrollIntoView({
      behavior: "smooth",
    });
  }, [messages, asking]);

  async function handleUpload(
    event: ChangeEvent<HTMLInputElement>
  ) {
    const file = event.target.files?.[0];

    if (!file) return;

    event.target.value = "";

    setError("");
    setNotice("");

    if (!file.name.toLowerCase().endsWith(".pdf")) {
      setError("Only PDF files are supported.");
      return;
    }

    if (file.size > 10 * 1024 * 1024) {
      setError("PDF exceeds the 10 MB limit.");
      return;
    }

    setUploading(true);

    try {
      const result = await uploadDocument(file);

      setNotice(
        result.status === "duplicate"
          ? "This document already exists."
          : `${result.document.filename} uploaded successfully.`
      );

      await refreshDocuments();
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Upload failed."
      );
    } finally {
      setUploading(false);
    }
  }

  async function handleDelete(
    document: DocumentInfo
  ) {
    const confirmed = window.confirm(
      `Delete ${document.filename} from the knowledge base?`
    );

    if (!confirmed) return;

    setDeleting(document.document_id);
    setError("");
    setNotice("");

    try {
      await deleteDocument(
        document.document_id
      );

      setNotice(
        `${document.filename} deleted.`
      );

      await refreshDocuments();
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Deletion failed."
      );
    } finally {
      setDeleting(null);
    }
  }

  async function handleAsk(
    event: FormEvent<HTMLFormElement>
  ) {
    event.preventDefault();

    const text = question.trim();

    if (
      !text ||
      busy ||
      !connected ||
      documents.length === 0
    ) {
      return;
    }

    const scope =
      selectedDocument === "all"
        ? "All documents"
        : documents.find(
            (doc) =>
              doc.document_id === selectedDocument
          )?.filename || "Selected document";

    const documentIds =
      selectedDocument === "all"
        ? null
        : [selectedDocument];

    const userMessage: ChatMessage = {
      id: crypto.randomUUID(),
      role: "user",
      content: text,
      scope,
    };

    setMessages((previous) => [
      ...previous,
      userMessage,
    ]);

    setQuestion("");
    setAsking(true);
    setError("");

    try {
      const response = await askQuestion(
        text,
        documentIds
      );

      const assistantMessage: ChatMessage = {
        id: crypto.randomUUID(),
        role: "assistant",
        content: response.answer,
        response,
      };

      setMessages((previous) => [
        ...previous,
        assistantMessage,
      ]);
    } catch (err) {
      setMessages((previous) => [
        ...previous,
        {
          id: crypto.randomUUID(),
          role: "assistant",
          content:
            err instanceof Error
              ? err.message
              : "Unable to process the question.",
          error: true,
        },
      ]);
    } finally {
      setAsking(false);
    }
  }

  function formatSize(bytes: number) {
    if (bytes >= 1024 * 1024) {
      return `${(
        bytes /
        (1024 * 1024)
      ).toFixed(2)} MB`;
    }

    return `${(bytes / 1024).toFixed(2)} KB`;
  }

  function formatStatus(status: string) {
    return status
      .replace(/_/g, " ")
      .replace(/^./, (letter) =>
        letter.toUpperCase()
      );
  }

  return (
    <div className="app">
      <header className="header">
        <div className="brand">
          <div className="brand-icon">
            <Brain size={26} />
          </div>

          <div>
            <h1>Intelligent Document QA</h1>
            <p>Enterprise RAG Assistant</p>
          </div>
        </div>

        <div className="connection">
          <span
            className={`connection-dot ${
              connected ? "online" : "offline"
            }`}
          />

          {connected
            ? "Backend connected"
            : "Backend disconnected"}
        </div>
      </header>

      <div className="workspace">
        <aside className="sidebar">
          <div className="section-heading">
            <h2>Knowledge base</h2>

            <button
              className="icon-button"
              title="Refresh documents"
              disabled={busy}
              onClick={() => {
                void refreshDocuments();
              }}
            >
              <RefreshCw
                size={17}
                className={
                  refreshing ? "spin" : ""
                }
              />
            </button>
          </div>

          <input
            ref={fileInput}
            type="file"
            accept=".pdf,application/pdf"
            hidden
            onChange={handleUpload}
          />

          <button
            className="upload-button"
            disabled={busy || !connected}
            onClick={() =>
              fileInput.current?.click()
            }
          >
            {uploading ? (
              <LoaderCircle
                size={25}
                className="spin"
              />
            ) : (
              <UploadCloud size={25} />
            )}

            <strong>
              {uploading
                ? "Indexing document..."
                : "Upload PDF"}
            </strong>

            <span>Maximum file size: 10 MB</span>
          </button>

          <div className="scope-section">
            <h3>Search scope</h3>

            <label className="scope-option">
              <input
                type="radio"
                name="scope"
                checked={
                  selectedDocument === "all"
                }
                disabled={busy}
                onChange={() =>
                  setSelectedDocument("all")
                }
              />

              All documents
            </label>
          </div>

          <div className="document-list">
            {documents.length === 0 && (
              <p className="muted">
                No documents uploaded.
              </p>
            )}

            {documents.map((document) => (
              <div
                key={document.document_id}
                className={`document-card ${
                  selectedDocument ===
                  document.document_id
                    ? "selected"
                    : ""
                }`}
              >
                <input
                  type="radio"
                  name="scope"
                  aria-label={
                    `Search ${document.filename}`
                  }
                  disabled={busy}
                  checked={
                    selectedDocument ===
                    document.document_id
                  }
                  onChange={() =>
                    setSelectedDocument(
                      document.document_id
                    )
                  }
                />

                <FileText
                  size={20}
                  className="document-icon"
                />

                <div className="document-info">
                  <strong title={document.filename}>
                    {document.filename}
                  </strong>

                  <span>
                    {formatSize(
                      document.size_bytes
                    )}
                  </span>
                </div>

                <button
                  className="icon-button delete-button"
                  title={`Delete ${document.filename}`}
                  disabled={busy || !connected}
                  onClick={() =>
                    void handleDelete(document)
                  }
                >
                  {deleting ===
                  document.document_id ? (
                    <LoaderCircle
                      size={16}
                      className="spin"
                    />
                  ) : (
                    <Trash2 size={16} />
                  )}
                </button>
              </div>
            ))}
          </div>

          <div className="sidebar-footer">
            <div className="stat">
              <FileText size={17} />
              <span>Documents</span>
              <strong>{documents.length}</strong>
            </div>

            <div className="stat">
              <Database size={17} />
              <span>Indexed chunks</span>
              <strong>
                {health?.indexed_chunks ?? 0}
              </strong>
            </div>

            <div className="security-note">
              <ShieldCheck size={18} />
              <span>
                Local AI · Verification enabled
              </span>
            </div>
          </div>
        </aside>

        <main className="chat-panel">
          <div className="chat-header">
            <div>
              <h2>Document assistant</h2>
              <p>
                Ask questions grounded in your PDFs
              </p>
            </div>

            <button
              className="secondary-button"
              disabled={busy}
              onClick={() => setMessages([])}
            >
              <Plus size={16} />
              New chat
            </button>
          </div>

          {error && (
            <div className="notification error">
              <AlertCircle size={18} />
              <span>{error}</span>

              <button
                onClick={() => setError("")}
              >
                ×
              </button>
            </div>
          )}

          {notice && (
            <div className="notification success">
              <ShieldCheck size={18} />
              <span>{notice}</span>

              <button
                onClick={() => setNotice("")}
              >
                ×
              </button>
            </div>
          )}

          <div className="messages">
            {messages.length === 0 && !asking && (
              <div className="welcome">
                <div className="welcome-icon">
                  <MessageSquare size={34} />
                </div>

                <h2>
                  Your documents, intelligently searched.
                </h2>

                <p>
                  Upload a PDF, select your search
                  scope and ask a question.
                </p>

                <div className="suggestions">
                  {[
                    "Summarise the main points.",
                    "What are the key requirements?",
                    "Which technologies are mentioned?",
                  ].map((suggestion) => (
                    <button
                      key={suggestion}
                      disabled={busy}
                      onClick={() =>
                        setQuestion(suggestion)
                      }
                    >
                      {suggestion}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {messages.map((message) => (
              <div
                key={message.id}
                className={`message ${message.role}`}
              >
                {message.role === "assistant" && (
                  <div className="assistant-avatar">
                    <Brain size={21} />
                  </div>
                )}

                <div className="message-body">
                  {message.scope && (
                    <div className="message-scope">
                      {message.scope}
                    </div>
                  )}

                  <div
                    className={`message-content ${
                      message.error
                        ? "message-error"
                        : ""
                    }`}
                  >
                    {message.content}
                  </div>

                  {message.response && (
                    <>
                      <div className="response-meta">
                        <span
                          className={`status-label ${
                            message.response.status
                          }`}
                        >
                          {[
                            "blocked",
                            "abstained",
                          ].includes(
                            message.response.status
                          ) ? (
                            <ShieldAlert size={14} />
                          ) : (
                            <ShieldCheck size={14} />
                          )}

                          {formatStatus(
                            message.response.status
                          )}
                        </span>

                        {typeof message.response
                          .performance
                          .total_seconds === "number" && (
                          <span>
                            <Clock size={14} />

                            {message.response.performance.total_seconds.toFixed(
                              2
                            )}s
                          </span>
                        )}

                        {message.response.repaired && (
                          <span>Answer repaired</span>
                        )}
                      </div>

                      {message.response.reason && (
                        <p className="response-reason">
                          {message.response.reason}
                        </p>
                      )}

                      {message.response.citations
                        .length > 0 && (
                        <div className="citations">
                          <h4>Supporting sources</h4>

                          {message.response.citations.map(
                            (citation) => (
                              <details
                                key={citation.citation_id}
                                className="citation"
                              >
                                <summary>
                                  <FileText size={17} />

                                  <strong>
                                    {citation.document}
                                  </strong>

                                  <span>
                                    Page{" "}
                                    {citation.page_number}
                                  </span>
                                </summary>

                                {citation.supporting_evidence.map(
                                  (evidence, index) => (
                                    <div
                                      className="evidence"
                                      key={index}
                                    >
                                      <p>
                                        {evidence.text}
                                      </p>

                                      <small>
                                        Verification:{" "}
                                        {evidence.method}
                                      </small>
                                    </div>
                                  )
                                )}
                              </details>
                            )
                          )}
                        </div>
                      )}

                      {![
                        "blocked",
                        "abstained",
                      ].includes(
                        message.response.status
                      ) &&
                        message.response.citations
                          .length === 0 && (
                          <p className="response-reason">
                            No supporting citation
                            established.
                          </p>
                        )}
                    </>
                  )}
                </div>
              </div>
            ))}

            {asking && (
              <div className="message assistant">
                <div className="assistant-avatar">
                  <Brain size={21} />
                </div>

                <div className="loading-message">
                  <LoaderCircle
                    size={19}
                    className="spin"
                  />

                  Searching and verifying evidence...
                </div>
              </div>
            )}

            <div ref={messagesEnd} />
          </div>

          <div className="composer">
            <form
              className="question-form"
              onSubmit={handleAsk}
            >
              <textarea
                value={question}
                placeholder="Ask a question about your documents..."
                maxLength={1000}
                rows={2}
                disabled={asking}
                onChange={(event) =>
                  setQuestion(event.target.value)
                }
                onKeyDown={(event) => {
                  if (
                    event.key === "Enter" &&
                    !event.shiftKey &&
                    !event.nativeEvent.isComposing
                  ) {
                    event.preventDefault();

                    event.currentTarget.form?.requestSubmit();
                  }
                }}
              />

              <button
                type="submit"
                className="send-button"
                title="Send question"
                disabled={
                  busy ||
                  !connected ||
                  !question.trim() ||
                  documents.length === 0
                }
              >
                {asking ? (
                  <LoaderCircle
                    size={20}
                    className="spin"
                  />
                ) : (
                  <Send size={20} />
                )}
              </button>
            </form>

            <div className="composer-footer">
              <span>
                AI-generated answers may be incorrect.
                Check supporting sources.
              </span>

              <span>{question.length}/1000</span>
            </div>
          </div>
        </main>
      </div>
    </div>
  );
}

export default App;