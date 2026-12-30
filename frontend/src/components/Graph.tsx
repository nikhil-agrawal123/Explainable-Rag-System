import { useEffect, useMemo, useRef, useState } from "react";
import { Network } from "vis-network/standalone";

import { plural } from "../utils/format";
import type { Source } from "./Sources";

interface Edge {
  id: string;
  chunkId: string;
  from: string;
  label: string;
  to: string;
}

interface Props {
  sources: Source[];
  selected: string | null;
  onSelect: (chunkId: string) => void;
}

const darkMode = matchMedia("(prefers-color-scheme: dark)");

function useDarkMode() {
  const [dark, setDark] = useState(darkMode.matches);
  useEffect(() => {
    const update = () => setDark(darkMode.matches);
    darkMode.addEventListener("change", update);
    return () => darkMode.removeEventListener("change", update);
  }, []);
  return dark;
}

// fit() measures only the dots, so long names at the edge would be cut off.
function fitWithMargin(network: Network) {
  network.fit();
  network.moveTo({ scale: network.getScale() * 0.9 });
}

function drawNetwork(container: HTMLElement, edges: Edge[]) {
  const css = getComputedStyle(container);
  const color = (name: string) => css.getPropertyValue(name).trim();
  const names = [...new Set(edges.flatMap((edge) => [edge.from, edge.to]))];

  const network = new Network(
    container,
    { nodes: names.map((name) => ({ id: name, label: name })), edges },
    {
      nodes: {
        shape: "dot",
        size: 9,
        color: { background: color("--accent"), border: color("--card"), highlight: color("--accent") },
        font: { color: color("--fg"), size: 17, face: css.fontFamily },
        widthConstraint: { maximum: 160 },
      },
      edges: {
        arrows: { to: { enabled: true, scaleFactor: 0.6 } },
        color: { color: color("--line"), hover: color("--muted"), highlight: color("--mark-line") },
        font: { color: color("--muted"), size: 14, face: css.fontFamily, strokeColor: color("--card"), strokeWidth: 4 },
        width: 1.5,
        selectionWidth: 2,
        smooth: { enabled: true, type: "dynamic", roundness: 0.5 },
      },
      // Scrolling must move the page, not the graph; the buttons zoom instead.
      interaction: { hover: true, zoomView: false, selectConnectedEdges: false },
      physics: { solver: "forceAtlas2Based", forceAtlas2Based: { springLength: 110, avoidOverlap: 0.6 }, stabilization: { iterations: 300 } },
      layout: { randomSeed: 1 },
    },
  );
  network.once("stabilizationIterationsDone", () => {
    network.setOptions({ physics: false });
    fitWithMargin(network);
  });
  return network;
}

export default function Graph({ sources, selected, onSelect }: Props) {
  const container = useRef<HTMLDivElement>(null);
  const network = useRef<Network | null>(null);
  const [showAll, setShowAll] = useState(false);
  const dark = useDarkMode();

  const { edges, citedCount, total } = useMemo(() => {
    const toEdges = (list: Source[]) =>
      list.flatMap(({ chunk }) =>
        chunk.metadata.relations.map<Edge>((relation, index) => ({
          id: `${chunk.chunk_id}#${index}`,
          chunkId: chunk.chunk_id,
          from: relation.subject,
          label: relation.predicate,
          to: relation.object,
        })),
      );
    const all = toEdges(sources);
    const cited = toEdges(sources.filter((source) => source.cited));
    return { edges: showAll || !cited.length ? all : cited, citedCount: cited.length, total: all.length };
  }, [sources, showAll]);

  const latest = useRef({ edges, onSelect });
  latest.current = { edges, onSelect };

  useEffect(() => {
    if (!container.current || !edges.length) return;
    const drawn = drawNetwork(container.current, edges);
    drawn.on("click", ({ nodes, edges: clicked }: { nodes: string[]; edges: string[] }) => {
      const edge = nodes.length ? undefined : latest.current.edges.find(({ id }) => id === clicked[0]);
      if (edge) latest.current.onSelect(edge.chunkId);
    });
    network.current = drawn;
    return () => {
      network.current = null;
      drawn.destroy();
    };
  }, [edges, dark]);

  useEffect(() => {
    network.current?.setSelection(
      { nodes: [], edges: edges.filter((edge) => edge.chunkId === selected).map((edge) => edge.id) },
      { highlightEdges: false },
    );
  }, [edges, dark, selected]);

  if (!total) return <p className="muted">No relations were stored for these sources.</p>;

  const zoom = (factor: number) => network.current?.moveTo({ scale: network.current.getScale() * factor });
  const numberOf = (chunkId: string) => sources.find(({ chunk }) => chunk.chunk_id === chunkId)?.number;
  return (
    <>
      <p className="muted">
        {plural(edges.length, "relation")} found when the documents were indexed. Click a line to see its source.
      </p>
      <div className="graph-tools">
        {citedCount > 0 && citedCount < total && (
          <label className="inline">
            <input type="checkbox" checked={showAll} onChange={(event) => setShowAll(event.target.checked)} />
            Include sources that were not cited
          </label>
        )}
        <span className="graph-zoom">
          <button onClick={() => zoom(0.8)} aria-label="Zoom out">−</button>
          <button onClick={() => zoom(1.25)} aria-label="Zoom in">+</button>
          <button onClick={() => network.current && fitWithMargin(network.current)}>Fit</button>
        </span>
      </div>
      <div ref={container} className="graph" role="img" aria-label="Graph of the relations. The same relations are listed below." />
      <details>
        <summary>Show as a list</summary>
        <ul className="relations">
          {edges.map((edge) => (
            <li key={edge.id}>
              <button aria-pressed={edge.chunkId === selected} onClick={() => onSelect(edge.chunkId)}>
                <strong>{edge.from}</strong> {edge.label} <strong>{edge.to}</strong>
                <span className="muted"> source {numberOf(edge.chunkId)}</span>
              </button>
            </li>
          ))}
        </ul>
      </details>
    </>
  );
}
