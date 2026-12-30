import { useState, type KeyboardEvent, type SubmitEvent } from "react";

import { errorMessage, type Client, type PipelineResult } from "../utils/api";
import { Elapsed } from "./Elapsed";
import { Result } from "./Result";

interface Props {
  client: Client;
  hasDocuments: boolean;
  onFailure: () => void;
  onOpenDocuments: () => void;
}

/** Show the state in the browser tab, for people who switch away while waiting. */
function setTabTitle(state?: string) {
  document.title = state ? `${state} · DataForge` : "DataForge";
}

export function Ask({ client, hasDocuments, onFailure, onOpenDocuments }: Props) {
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<PipelineResult | null>(null);

  async function ask() {
    if (busy || !question.trim()) return;
    setBusy(true);
    setError("");
    setResult(null);
    setTabTitle("Working");
    try {
      setResult(await client.ask(question.trim()));
      setTabTitle(document.hidden ? "Answer ready" : undefined);
    } catch (failure) {
      setError(errorMessage(failure));
      setTabTitle(document.hidden ? "Question failed" : undefined);
      onFailure();
    } finally {
      setBusy(false);
      document.addEventListener("visibilitychange", () => setTabTitle(), { once: true });
    }
  }

  function submit(event: SubmitEvent) {
    event.preventDefault();
    void ask();
  }

  function submitOnEnter(event: KeyboardEvent) {
    if (event.key !== "Enter" || event.shiftKey || event.nativeEvent.isComposing) return;
    event.preventDefault();
    void ask();
  }

  return (
    <div className="page">
      <form className="ask-form" onSubmit={submit}>
        <label htmlFor="question">Ask about your documents</label>
        <div className="ask-row">
          <textarea
            id="question"
            rows={2}
            value={question}
            placeholder="What does the report say about...?"
            onChange={(event) => setQuestion(event.target.value)}
            onKeyDown={submitOnEnter}
          />
          <button className="primary" disabled={busy || !question.trim()}>Ask</button>
        </div>
      </form>

      <div role="status">
        {busy && (
          <p className="ask-waiting">
            <span className="spinner" aria-hidden="true" />
            Searching your documents and writing an answer. This can take a minute, and you can switch tabs.
          </p>
        )}
        {result && <span className="visually-hidden">The answer is ready.</span>}
      </div>
      {busy && <p className="muted ask-time"><Elapsed /></p>}

      {error && (
        <div className="notice bad" role="alert">
          <p>Your question could not be answered.</p>
          <p className="detail">{error}</p>
          <button onClick={ask}>Try again</button>
        </div>
      )}
      {!busy && !result && !error && (
        <div className="empty">
          {hasDocuments ? (
            <p>Each answer shows its sources, so you can check every claim against the original text.</p>
          ) : (
            <>
              <p>There is nothing to search yet. Upload a PDF first.</p>
              <button onClick={onOpenDocuments}>Go to Documents</button>
            </>
          )}
        </div>
      )}
      {result && <Result result={result} />}
    </div>
  );
}
