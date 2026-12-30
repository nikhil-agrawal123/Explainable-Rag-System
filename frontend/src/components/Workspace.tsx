import { useCallback, useEffect, useMemo, useState } from "react";

import { createClient, errorMessage, findServerProblem, type StoredDocument } from "../utils/api";
import { Ask } from "./Ask";
import { Documents } from "./Documents";

interface Props {
  email: string;
  token: string | null;
  onExpired: () => void;
  onSignOut: () => void;
}

export function Workspace({ email, token, onExpired, onSignOut }: Props) {
  const [tab, setTab] = useState<"ask" | "documents">("ask");
  const [serverProblem, setServerProblem] = useState<string | null>(null);
  const [documents, setDocuments] = useState<StoredDocument[] | null>(null);
  const [listError, setListError] = useState("");
  const client = useMemo(() => createClient(token ?? "", onExpired), [token, onExpired]);

  const checkServer = useCallback(async () => setServerProblem(await findServerProblem()), []);

  const loadDocuments = useCallback(async () => {
    try {
      setDocuments(await client.listDocuments());
      setListError("");
    } catch (error) {
      setListError(errorMessage(error));
    }
  }, [client]);

  useEffect(() => {
    if (!token) return;
    void checkServer();
    void loadDocuments();
  }, [token, checkServer, loadDocuments]);

  const tabButton = (name: typeof tab, label: string) => (
    <button className="tab" aria-current={tab === name ? "page" : undefined} onClick={() => setTab(name)}>
      {label}
    </button>
  );

  return (
    <>
      <header className="top-bar">
        <span className="brand">DataForge</span>
        <nav aria-label="Main">
          {tabButton("ask", "Ask")}
          {tabButton("documents", "Documents")}
        </nav>
        <span className="account muted">{email}</span>
        <button className="link" onClick={onSignOut}>Sign out</button>
      </header>

      {serverProblem && (
        <div className="banner" role="alert">
          <span>{serverProblem}</span>
          <button onClick={checkServer}>Check again</button>
        </div>
      )}

      {/* Both stay mounted, so a running question or upload survives switching tabs. */}
      <main hidden={tab !== "ask"}>
        <Ask
          client={client}
          hasDocuments={documents === null || documents.length > 0}
          onFailure={checkServer}
          onOpenDocuments={() => setTab("documents")}
        />
      </main>
      <main hidden={tab !== "documents"}>
        <Documents client={client} documents={documents} listError={listError} onReload={loadDocuments} />
      </main>
    </>
  );
}
