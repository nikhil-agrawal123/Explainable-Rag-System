import { useState, type ChangeEvent } from "react";

import { ApiError, errorMessage, type Client, type StoredDocument, type UploadResult } from "../utils/api";
import { plural } from "../utils/format";
import { Elapsed } from "./Elapsed";

interface Upload {
  name: string;
  state: "waiting" | "working" | "added" | "skipped" | "failed";
  message: string;
}

interface Props {
  client: Client;
  documents: StoredDocument[] | null;
  listError: string;
  onReload: () => Promise<void>;
}

function describe(result: UploadResult): Omit<Upload, "name"> {
  if (result.status === "failed") return { state: "failed", message: result.error ?? "Processing failed." };
  if (result.status === "skipped") return { state: "skipped", message: result.reason ?? "Skipped." };
  if (result.details?.status === "skipped") {
    return { state: "skipped", message: "A document with this name is already stored, so nothing was changed." };
  }
  return { state: "added", message: `Added, ${plural(result.details?.chunks ?? 0, "text section")}.` };
}

export function Documents({ client, documents, listError, onReload }: Props) {
  const [uploads, setUploads] = useState<Upload[]>([]);
  const busy = uploads.some((upload) => upload.state === "waiting" || upload.state === "working");

  const update = (index: number, change: Partial<Upload>) =>
    setUploads((current) => current.map((upload, i) => (i === index ? { ...upload, ...change } : upload)));

  /** Files are sent one at a time, so each gets its own result and the model handles one document at once. */
  async function uploadAll(event: ChangeEvent<HTMLInputElement>) {
    const files = [...(event.target.files ?? [])];
    event.target.value = ""; // lets the same file be chosen again
    setUploads(files.map((file) => ({ name: file.name, state: "waiting", message: "Waiting" })));

    for (const [index, file] of files.entries()) {
      update(index, { state: "working", message: "Reading and indexing" });
      try {
        update(index, describe(await client.uploadPdf(file)));
      } catch (error) {
        const lost = error instanceof ApiError && error.status === 0;
        const hint = lost ? " The server may still be processing this file. Refresh the list before uploading it again." : "";
        update(index, { state: "failed", message: errorMessage(error) + hint });
      }
      await onReload();
    }
  }

  return (
    <div className="page narrow">
      <h1>Documents</h1>
      <label className={busy ? "drop-area busy" : "drop-area"}>
        <strong>{busy ? "Uploading..." : "Choose PDFs or drop them here"}</strong>
        <span className="muted">Only you can search them. Long documents can take several minutes.</span>
        <input type="file" accept=".pdf,application/pdf" multiple disabled={busy} onChange={uploadAll} />
      </label>

      {uploads.length > 0 && (
        <ul className="rows" aria-label="Uploads" aria-live="polite">
          {uploads.map((upload, index) => (
            <li key={index}>
              <span className={`dot ${upload.state}`} aria-hidden="true" />
              <div>
                <strong>{upload.name}</strong>
                <p className="muted">
                  {upload.message} {upload.state === "working" && <Elapsed />}
                </p>
              </div>
            </li>
          ))}
        </ul>
      )}

      <div className="section-head">
        <h2>Stored documents</h2>
        <button className="link" onClick={onReload}>Refresh</button>
      </div>
      {listError && <p className="notice bad" role="alert">{listError}</p>}
      {!documents && !listError && <p className="muted">Loading...</p>}
      {documents?.length === 0 && <p className="empty">No documents yet. Upload a PDF to start.</p>}
      {documents && documents.length > 0 && (
        <ul className="rows">
          {documents.map((document) => (
            <li key={document.document_id}>
              <strong>{document.source}</strong>
              <span className="muted">{plural(document.chunks, "text section")}</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
