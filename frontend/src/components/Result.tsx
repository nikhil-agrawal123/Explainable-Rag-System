import { lazy, Suspense, useMemo, useRef, useState } from "react";

import type { PipelineResult } from "../utils/api";
import { citedIds, parseAnswer } from "../utils/citations";
import { plural } from "../utils/format";
import { Answer } from "./Answer";
import { Sources, type Source } from "./Sources";

const Graph = lazy(() => import("./Graph")); // the graph library is large, so load it only with a result

function citationCheck({ total_citations: valid, hallucinations: invalid }: PipelineResult["trust_report"]["trust_metrics"]) {
  if (invalid > 0) {
    return { ok: false, text: `${invalid} of ${plural(valid + invalid, "citation")} did not match any retrieved text. Treat those claims as unsupported.` };
  }
  if (valid === 0) return { ok: false, text: "This answer cites no sources, so there is nothing to check it against." };
  return { ok: true, text: `${valid === 1 ? "The citation points" : `All ${valid} citations point`} to retrieved text. This does not prove that the text supports the claims.` };
}

/** One selected chunk ID connects the citations, the sources and the graph. */
export function Result({ result }: { result: PipelineResult }) {
  const [selected, setSelected] = useState<string | null>(null);
  const cameFrom = useRef<HTMLElement | null>(null);

  const blocks = useMemo(() => parseAnswer(result.final_answer), [result]);
  const sources = useMemo<Source[]>(() => {
    const cited = citedIds(blocks);
    const rank = (id: string) => (cited.includes(id) ? cited.indexOf(id) : cited.length);
    return [...result.retrieved_chunks]
      .sort((a, b) => rank(a.chunk_id) - rank(b.chunk_id))
      .map((chunk, index) => ({ chunk, number: index + 1, cited: cited.includes(chunk.chunk_id) }));
  }, [result, blocks]);

  function select(chunkId: string) {
    cameFrom.current = document.activeElement as HTMLElement | null;
    setSelected(chunkId);
    // The source opens on the next render; then bring it into view and move keyboard focus to it.
    requestAnimationFrame(() => document.getElementById(`source-${chunkId}`)?.focus());
  }

  const check = citationCheck(result.trust_report.trust_metrics);
  return (
    <div className="result">
      <div className="result-main">
        <section className="card" aria-labelledby="answer-title">
          <h2 id="answer-title">Answer</h2>
          <Answer blocks={blocks} sources={sources} selected={selected} onSelect={select} />
          <p className={check.ok ? "check" : "check bad"}>
            <strong>Citation check</strong> {check.text}
          </p>
        </section>

        <section className="card" aria-labelledby="searches-title">
          <h2 id="searches-title">Searches made</h2>
          <p className="muted">Your question was split into these searches.</p>
          <ol>{result.sub_queries.map((query, index) => <li key={index}>{query}</li>)}</ol>
        </section>

        <section className="card" aria-labelledby="graph-title">
          <h2 id="graph-title">Relations in the sources</h2>
          <Suspense fallback={<p className="muted">Loading the graph...</p>}>
            <Graph sources={sources} selected={selected} onSelect={select} />
          </Suspense>
        </section>
      </div>

      <Sources
        sources={sources}
        selected={selected}
        onToggle={(chunkId) => setSelected(chunkId === selected ? null : chunkId)}
        onBack={() => cameFrom.current?.focus()}
      />
    </div>
  );
}
