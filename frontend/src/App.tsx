import { useCallback, useState } from "react";

import { SignIn } from "./components/SignIn";
import { Workspace } from "./components/Workspace";

interface Session {
  email: string;
  token: string | null; // null once it has expired
}

const STORAGE_KEY = "dataforge-session";

function loadSession(): Session | null {
  try {
    return JSON.parse(sessionStorage.getItem(STORAGE_KEY) ?? "null");
  } catch {
    return null;
  }
}

export function App() {
  const [session, setSession] = useState(loadSession);

  function signIn(email: string, token: string) {
    const next = { email, token };
    sessionStorage.setItem(STORAGE_KEY, JSON.stringify(next));
    setSession(next);
  }

  function signOut() {
    sessionStorage.removeItem(STORAGE_KEY);
    setSession(null);
  }

  const expire = useCallback(() => {
    sessionStorage.removeItem(STORAGE_KEY);
    setSession((current) => current && { ...current, token: null });
  }, []);

  const expired = session?.token === null;
  return (
    <>
      {(!session || expired) && <SignIn expiredEmail={session?.email} onSignedIn={signIn} />}
      {/* After an expired login the workspace stays mounted but hidden, so the question and answer are kept.
          The key discards them if someone else signs in. */}
      {session && (
        <div hidden={expired}>
          <Workspace key={session.email} email={session.email} token={session.token} onExpired={expire} onSignOut={signOut} />
        </div>
      )}
    </>
  );
}
