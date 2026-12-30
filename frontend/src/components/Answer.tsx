import type { AnswerBlock } from "../utils/citations";
import { locationLabel } from "../utils/format";
import type { Source } from "./Sources";

interface Props {
  blocks: AnswerBlock[];
  sources: Source[];
  selected: string | null;
  onSelect: (chunkId: string) => void;
}

export function Answer({ blocks, sources, selected, onSelect }: Props) {
  function citation(id: string) {
    const source = sources.find(({ chunk }) => chunk.chunk_id === id);
    if (!source) {
      return <span key={id} className="cite-invalid" title="This is not one of the retrieved sources">{id}: not in the sources</span>;
    }
    const place = `${source.chunk.source}, ${locationLabel(source.chunk)}`;
    return (
      <button key={id} className="cite" aria-label={`Source ${source.number}: ${place}`} title={place}
        aria-pressed={selected === id} onClick={() => onSelect(id)}>
        {source.number}
      </button>
    );
  }

  if (!blocks.length) return <p className="muted">The model returned an empty answer. Try asking again.</p>;
  return (
    <div className="answer">
      {blocks.map((block, index) => (
        <p key={index} className={block.bullet ? "bullet" : undefined}>
          {block.parts.map((part, i) =>
            "ids" in part ? <span key={i}>{part.ids.map(citation)}</span> : part.bold ? <strong key={i}>{part.text}</strong> : part.text,
          )}
        </p>
      ))}
    </div>
  );
}
