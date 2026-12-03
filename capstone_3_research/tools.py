"""Capstone 3 (Research): Six sandboxed paper benchmark and BibTeX tools."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any
import chromadb

MAX_LATENCY_MS = 50.0
MIN_F1_SCORE = 0.85


def _resolve_safe_path(workdir: Path, rel_path: str) -> Path:
    """Resolve `rel_path` strictly inside `workdir`, raising PermissionError on escape."""
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ValueError("Path must be a non-empty string.")
    base = workdir.resolve()
    target = (base / rel_path).resolve()
    if target != base and base not in target.parents:
        raise PermissionError("Path escapes workspace.")
    return target


def _is_valid_metric(value: Any) -> bool:
    """Return True only for finite int/float values (excluding bools, None, NaN, inf)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def _partition_paper_rows(rows: list[Any]) -> tuple[list[dict], list[dict]]:
    """Separate valid paper records from malformed or non-finite-metric rows."""
    valid: list[dict] = []
    quarantined: list[dict] = []

    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            quarantined.append({"index": idx, "reason": "malformed_row"})
            continue

        paper_id = row.get("paper_id")
        if not isinstance(paper_id, str) or not paper_id.strip():
            quarantined.append({"index": idx, "paper_id": paper_id, "reason": "invalid_paper_id"})
            continue

        if "latency_ms" not in row or "f1_score" not in row:
            quarantined.append({"index": idx, "paper_id": paper_id, "reason": "missing_metric"})
            continue

        if not _is_valid_metric(row["latency_ms"]) or not _is_valid_metric(row["f1_score"]):
            quarantined.append({"index": idx, "paper_id": paper_id, "reason": "NaN_or_non_numeric"})
            continue

        valid.append(row)

    return valid, quarantined


def list_dir(workdir: Path, directory: str = ".") -> dict:
    """List files and folders inside `workdir` safely."""
    try:
        target = _resolve_safe_path(workdir, directory)
        if not target.is_dir():
            return {"ok": False, "error": "FileNotFoundError", "detail": f"Missing directory '{directory}'."}
        entries = sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())
        return {"ok": True, "entries": entries}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def read_papers(workdir: Path, filepath: str) -> dict:
    """Read a paper abstracts JSON array safely, quarantining invalid rows."""
    try:
        target = _resolve_safe_path(workdir, filepath)
        if not target.is_file():
            data_dir = workdir / "data"
            hints = sorted(f"data/{p.name}" for p in data_dir.iterdir()) if data_dir.is_dir() else []
            return {"ok": False, "error": "FileNotFoundError", "detail": f"Missing '{filepath}'.", "hints": hints}

        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            return {"ok": False, "error": "JSONDecodeError", "detail": str(exc)}

        if not isinstance(raw, list):
            return {"ok": False, "error": "SchemaError", "detail": "Expected JSON array of paper abstracts."}

        valid, quarantined = _partition_paper_rows(raw)
        return {"ok": True, "filepath": filepath, "records": valid, "quarantined": quarantined}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def query_standards(workdir: Path, query_text: str) -> dict:
    """Retrieve matching benchmark specification lines from ChromaDB."""
    try:
        client = chromadb.PersistentClient(path=str(workdir / "capstone_memory"))
        col = client.get_or_create_collection("research_specs")
        if col.count() == 0:
            return {"ok": True, "hits": []}
        res = col.query(
            query_texts=[query_text],
            n_results=min(4, col.count()),
            include=["documents", "distances"],
        )
        return {
            "ok": True,
            "hits": [
                {"text": d, "distance": round(float(dist), 4)}
                for d, dist in zip(res["documents"][0], res["distances"][0])
            ],
        }
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def write_report(workdir: Path, filepath: str, content: str) -> dict:
    """Write a UTF-8 report strictly inside `workdir`."""
    try:
        target = _resolve_safe_path(workdir, filepath)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {"ok": True, "filepath": filepath, "bytes_written": len(content.encode("utf-8"))}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def find_pareto_frontier(
    workdir: Path,
    records: list[dict] | None = None,
    filepath: str | None = None,
) -> dict:
    """Screen papers by benchmark thresholds and partition into Pareto frontier vs dominated."""
    try:
        loaded_quarantined: list[dict] = []
        if records is None and filepath is not None:
            loaded = read_papers(workdir, filepath)
            if not loaded.get("ok"):
                return loaded
            records = loaded["records"]
            loaded_quarantined = list(loaded.get("quarantined", []))

        if not isinstance(records, list):
            return {"ok": False, "error": "SchemaError", "detail": "records must be a list of dicts."}

        valid, row_quarantined = _partition_paper_rows(records)
        quarantined = [*loaded_quarantined, *row_quarantined]

        qualified = [
            row
            for row in valid
            if float(row["latency_ms"]) <= MAX_LATENCY_MS and float(row["f1_score"]) >= MIN_F1_SCORE
        ]

        frontier: list[dict] = []
        dominated: list[dict] = []
        for idx, candidate in enumerate(qualified):
            c_lat = float(candidate["latency_ms"])
            c_f1 = float(candidate["f1_score"])
            is_dominated = any(
                j != idx
                and float(other["latency_ms"]) <= c_lat
                and float(other["f1_score"]) >= c_f1
                and (float(other["latency_ms"]) < c_lat or float(other["f1_score"]) > c_f1)
                for j, other in enumerate(qualified)
            )
            if is_dominated:
                dominated.append(candidate)
            else:
                frontier.append(candidate)

        frontier.sort(key=lambda r: (float(r["latency_ms"]), -float(r["f1_score"])))

        return {
            "ok": True,
            "qualified_ids": [r["paper_id"] for r in qualified],
            "frontier": frontier,
            "frontier_ids": [r["paper_id"] for r in frontier],
            "dominated_ids": [r["paper_id"] for r in dominated],
            "quarantined": quarantined,
        }
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def export_bibtex_summary(
    workdir: Path,
    qualified_records: list[dict] | None = None,
    filepath: str = "out/references.bib",
    source_filepath: str | None = None,
) -> dict:
    """Export clean BibTeX entries for qualified papers strictly inside `workdir/out/`."""
    try:
        target = _resolve_safe_path(workdir, filepath)
        out_dir = (workdir / "out").resolve()
        if out_dir not in target.parents:
            return {
                "ok": False,
                "error": "PermissionError",
                "detail": "BibTeX export must remain inside out/.",
            }

        if qualified_records is None:
            if source_filepath is None:
                return {
                    "ok": False,
                    "error": "SchemaError",
                    "detail": "Provide qualified_records or source_filepath.",
                }
            loaded = read_papers(workdir, source_filepath)
            if not loaded.get("ok"):
                return loaded
            qualified_records = [
                row
                for row in loaded["records"]
                if float(row["latency_ms"]) <= MAX_LATENCY_MS
                and float(row["f1_score"]) >= MIN_F1_SCORE
            ]

        if not isinstance(qualified_records, list):
            return {
                "ok": False,
                "error": "SchemaError",
                "detail": "qualified_records must be a list of dicts with string paper_id.",
            }

        entries: list[str] = []
        for row in qualified_records:
            if not isinstance(row, dict):
                return {
                    "ok": False,
                    "error": "SchemaError",
                    "detail": "qualified_records must be a list of dicts with string paper_id.",
                }
            paper_id = row.get("paper_id")
            if not isinstance(paper_id, str) or not paper_id.strip():
                return {
                    "ok": False,
                    "error": "SchemaError",
                    "detail": "qualified_records must be a list of dicts with string paper_id.",
                }
            title = str(row.get("title") or "Untitled").strip()
            author = str(row.get("authors") or row.get("author") or "Unknown").strip()
            year = row.get("year") if row.get("year") is not None else 2025
            latency = row.get("latency_ms", "N/A")
            f1 = row.get("f1_score", "N/A")
            entries.append(
                f"@article{{{paper_id},\n"
                f"  title={{{title}}},\n"
                f"  author={{{author}}},\n"
                f"  year={{{year}}},\n"
                f"  note={{latency_ms={latency}, f1_score={f1}}}\n"
                f"}}"
            )

        target.parent.mkdir(parents=True, exist_ok=True)
        content = "\n\n".join(entries) + ("\n" if entries else "")
        target.write_text(content, encoding="utf-8")
        return {"ok": True, "filepath": filepath, "entries_written": len(entries)}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


TOOL_REGISTRY = {
    "list_dir": list_dir,
    "read_papers": read_papers,
    "query_standards": query_standards,
    "write_report": write_report,
    "find_pareto_frontier": find_pareto_frontier,
    "export_bibtex_summary": export_bibtex_summary,
}
