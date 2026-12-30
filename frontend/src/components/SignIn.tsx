import { useState, type SubmitEvent } from "react";

import { errorMessage, logIn, signUp } from "../utils/api";

interface Props {
  expiredEmail?: string;
  onSignedIn: (email: string, token: string) => void;
}

export function SignIn({ expiredEmail, onSignedIn }: Props) {
  const [creating, setCreating] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState(expiredEmail ? "Your sign-in expired. Please sign in again." : "");

  async function submit(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault();
    const field = (name: string) => String(new FormData(event.currentTarget).get(name) ?? "");
    const email = field("email").trim();
    const password = field("password");
    const names = { first_name: field("first_name").trim(), last_name: field("last_name").trim() };

    setBusy(true);
    setError("");
    setNotice("");
    try {
      if (creating) {
        await signUp({ ...names, email, password });
        setCreating(false);
        setNotice("Account created. Confirm your email if you are asked to, then sign in.");
      } else {
        onSignedIn(email, await logIn(email, password));
      }
    } catch (failure) {
      setError(errorMessage(failure));
    } finally {
      setBusy(false);
    }
  }

  function switchMode() {
    setCreating(!creating);
    setError("");
    setNotice("");
  }

  return (
    <main className="sign-in">
      <h1 className="brand">DataForge</h1>
      <p className="muted">Ask questions about your documents and see the evidence behind every answer.</p>

      <form className="card" onSubmit={submit}>
        <h2>{creating ? "Create account" : "Sign in"}</h2>
        {notice && <p className="notice" role="status">{notice}</p>}
        {creating && (
          <div className="name-fields">
            <label>First name<input name="first_name" autoComplete="given-name" required /></label>
            <label>Last name<input name="last_name" autoComplete="family-name" required /></label>
          </div>
        )}
        <label>Email<input name="email" type="email" autoComplete="email" defaultValue={expiredEmail} required /></label>
        <label>
          Password
          <input name="password" type="password" autoComplete={creating ? "new-password" : "current-password"} required />
        </label>
        {error && <p className="notice bad" role="alert">{error}</p>}
        <button className="primary" disabled={busy}>
          {busy ? "Please wait..." : creating ? "Create account" : "Sign in"}
        </button>
      </form>

      <button className="link" onClick={switchMode} disabled={busy}>
        {creating ? "I already have an account" : "Create an account"}
      </button>
    </main>
  );
}
