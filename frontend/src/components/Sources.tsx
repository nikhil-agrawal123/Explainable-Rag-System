import type { Chunk } from "../utils/api";
import { locationLabel } from "../utils/format";

export interface Source {
  chunk: Chunk;
  number: number;
  cited: boolean;
}

interface Props {
  sources: Source[];
  selected: string | null;
  onToggle: (chunkId: string) => void;
  onBack: () => void;
}

export function Sources({ sources, selected, onToggle, onBack }: Props) {
  const citedCount = sources.filter((source) => source.cited).length;
  return (
    <section className="card sources" aria-labelledby="sources-title">
      <h2 id="sources-title">Sources</h2>
      <p className="muted">{sources.length} found, {citedCount} cited</p>
      <ul>
        {sources.map(({ chunk, number, cited }) => {
          const open = chunk.chunk_id === selected;
          return (
            <li key={chunk.chunk_id} className={open ? "source open" : "source"}>
              <button id={`source-${chunk.chunk_id}`} aria-expanded={open} onClick={() => onToggle(chunk.chunk_id)}>
                <span className={cited ? "number cited" : "number"}>{number}</span>
                <span className="source-name">
                  {chunk.source}
                  <span className="muted">{locationLabel(chunk)}{cited ? "" : ", not cited"}</span>
                </span>
              </button>
              {open && (
                <div className="source-body">
                  <blockquote>{chunk.text}</blockquote>
                  <p className="muted">
                    <code>{chunk.chunk_id}</code>
                    {chunk.rerank_score !== null && <> · match score {chunk.rerank_score.toFixed(1)}</>}
                  </p>
                  <button className="link back" onClick={onBack}>Back to where I was</button>
                </div>
              )}
            </li>
          );
        })}
      </ul>
    </section>
  );
}
