"""File helpers and paths for the benchmark. Everything lives under data/eval/."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "data" / "eval"
QUESTIONS = ROOT / "questions.jsonl"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict], append: bool = False) -> None:
    with path.open("a" if append else "w", encoding="utf-8") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def load_questions(n: int) -> list[dict]:
    questions = read_jsonl(QUESTIONS)[:n]
    if len(questions) < n:
        raise SystemExit(f"Only {len(questions)} questions are prepared, but {n} were requested. Run 'prepare' first.")
    return questions


def results_path(n: int, kind: str = "results") -> Path:
    # One file per size: a bigger n means a bigger corpus, so answers aren't interchangeable.
    return ROOT / f"{kind}_{n}.jsonl"
