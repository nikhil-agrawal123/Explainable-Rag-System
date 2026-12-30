export type AnswerPart = { text: string; bold: boolean } | { ids: string[] };

export interface AnswerBlock {
  bullet: boolean;
  parts: AnswerPart[];
}

/** The IDs in one pair of brackets. Must match extract_citations in app/pipeline/stage_6_scoring.py. */
const readIds = (bracket: string) =>
  bracket
    .split(/[,;]/)
    .map((id) => id.replace(/^\s*ref:/i, "").trim())
    .filter(Boolean);

function parseLine(line: string): AnswerPart[] {
  const boldIsPaired = (line.match(/\*\*/g) ?? []).length % 2 === 0;
  const parts: AnswerPart[] = [];
  let bold = false;

  for (const token of line.split(/(\[.*?\]|\*\*)/)) {
    if (token === "**" && boldIsPaired) {
      bold = !bold;
    } else if (/^\[.*\]$/.test(token)) {
      const ids = readIds(token.slice(1, -1));
      if (ids.length) parts.push({ ids });
    } else if (token) {
      parts.push({ text: token, bold });
    }
  }
  return parts;
}

/** Split an answer into paragraphs and bullets, with bold text and citations marked. All other text stays as it is. */
export function parseAnswer(answer: string): AnswerBlock[] {
  return answer
    .split("\n")
    .filter((line) => line.trim())
    .map((line) => {
      const bullet = /^\s*[*•-]\s+/.exec(line);
      return { bullet: Boolean(bullet), parts: parseLine(line.slice(bullet?.[0].length ?? 0)) };
    });
}

/** Every cited ID once, in the order the answer mentions them. */
export const citedIds = (blocks: AnswerBlock[]) => [
  ...new Set(blocks.flatMap((block) => block.parts).flatMap((part) => ("ids" in part ? part.ids : []))),
];
