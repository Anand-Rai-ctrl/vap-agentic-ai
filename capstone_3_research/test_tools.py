"""Capstone 3 (Research): Test path recovery, null quarantine, and memory speedup."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from capstone_3_research.agent import _llm_decide, run_agent
from capstone_3_research.ingest import ingest_domain_kb
from capstone_3_research.tools import (
    TOOL_REGISTRY,
    export_bibtex_summary,
    find_pareto_frontier,
    list_dir,
    query_standards,
    read_papers,
    write_report,
)


def test_research_synthesis_self_heal_and_recall(tmp_path: Path):
    shutil.copytree(Path(__file__).resolve().parent / "data", tmp_path / "data")
    goal = "Synthesize edge ECE literature benchmarks and flag production studies."
    r1 = run_agent(goal, workdir=tmp_path, mock_llm=True)
    trace1 = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(row["status"] == "error" for row in trace1)
    assert any(row["status"] == "recovered" for row in trace1)
    assert (tmp_path / "out" / "research_report.md").exists()

    r2 = run_agent(goal, workdir=tmp_path, mock_llm=True)
    assert r2["recalled"] >= 1
    assert r2["steps"] < r1["steps"]

    (tmp_path / "data" / "nan_paper.json").write_text('[{"paper_id": "P1", "latency_ms": null, "f1_score": 0.9}]', encoding="utf-8")
    res = read_papers(tmp_path, "data/nan_paper.json")
    assert res["ok"] is True and len(res["quarantined"]) == 1


def test_tool_registry_has_six_plus_tools():
    assert len(TOOL_REGISTRY) >= 6
    assert "find_pareto_frontier" in TOOL_REGISTRY
    assert "export_bibtex_summary" in TOOL_REGISTRY


def test_idempotent_ingest_includes_custom_spec(tmp_path: Path):
    shutil.copytree(Path(__file__).resolve().parent / "data", tmp_path / "data")
    db_dir = tmp_path / "capstone_memory"

    count_1 = ingest_domain_kb(tmp_path / "data", db_dir)
    count_2 = ingest_domain_kb(tmp_path / "data", db_dir)
    assert count_1 == count_2
    assert count_1 > 3

    res = query_standards(tmp_path, "TinyML SRAM 256 KB and power_mw 150 mW limits")
    assert res["ok"] is True
    assert len(res["hits"]) >= 1
    assert any(
        "256 KB" in h["text"] or "150.0 mW" in h["text"] or "Pareto" in h["text"]
        for h in res["hits"]
    )


def test_fault_class_missing_file_hints(tmp_path: Path):
    (tmp_path / "data").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "paper_abstracts.json").write_text("[]", encoding="utf-8")

    res = read_papers(tmp_path, "data/does_not_exist.json")
    assert res["ok"] is False
    assert res["error"] == "FileNotFoundError"
    assert res["hints"] == ["data/paper_abstracts.json"]


def test_fault_class_nan_null_bool_and_missing_metric_quarantine(tmp_path: Path):
    (tmp_path / "data").mkdir(parents=True, exist_ok=True)
    payload = [
        {"paper_id": "BAD-NULL", "latency_ms": 12.0, "f1_score": None},
        {"paper_id": "BAD-NAN", "latency_ms": "NaN", "f1_score": 0.90},
        {"paper_id": "BAD-BOOL", "latency_ms": True, "f1_score": 0.90},
        {"paper_id": "BAD-MISSING", "f1_score": 0.91},
        {"latency_ms": 15.0, "f1_score": 0.92},
        {"paper_id": "VALID-BOUNDARY", "latency_ms": 50.0, "f1_score": 0.85},
    ]
    (tmp_path / "data" / "mixed.json").write_text(json.dumps(payload), encoding="utf-8")

    res = read_papers(tmp_path, "data/mixed.json")
    assert res["ok"] is True
    assert [r["paper_id"] for r in res["records"]] == ["VALID-BOUNDARY"]
    assert len(res["quarantined"]) == 5

    inf_check = find_pareto_frontier(
        tmp_path,
        [
            {"paper_id": "BAD-INF", "latency_ms": float("inf"), "f1_score": 0.92},
            {"paper_id": "VALID-BOUNDARY", "latency_ms": 50.0, "f1_score": 0.85},
        ],
    )
    assert inf_check["ok"] is True
    assert inf_check["qualified_ids"] == ["VALID-BOUNDARY"]
    assert len(inf_check["quarantined"]) == 1


def test_fault_class_malformed_and_non_list_json(tmp_path: Path):
    (tmp_path / "data").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "broken.json").write_text("{broken", encoding="utf-8")
    (tmp_path / "data" / "dict.json").write_text('{"paper_id": "P1"}', encoding="utf-8")

    broken = read_papers(tmp_path, "data/broken.json")
    assert broken["ok"] is False
    assert broken["error"] == "JSONDecodeError"

    non_list = read_papers(tmp_path, "data/dict.json")
    assert non_list["ok"] is False
    assert non_list["error"] == "SchemaError"


def test_fault_class_path_traversal_blocked(tmp_path: Path):
    for res in (
        list_dir(tmp_path, "../../.env"),
        read_papers(tmp_path, "../../.env"),
        write_report(tmp_path, "../../.env", "leak"),
        export_bibtex_summary(tmp_path, [{"paper_id": "P1", "title": "T"}], "../../.env"),
        export_bibtex_summary(tmp_path, [{"paper_id": "P1", "title": "T"}], "data/evil.bib"),
    ):
        assert res["ok"] is False
        assert res["error"] == "PermissionError"


def test_fault_class_groq_429_and_400_retry(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "dummy-test-key")
    sleeps: list[float] = []
    monkeypatch.setattr("capstone_3_research.agent.time.sleep", lambda s: sleeps.append(s))

    class FakeResp:
        def __init__(self, status_code: int, payload: dict | None = None, headers: dict | None = None):
            self.status_code = status_code
            self._payload = payload or {}
            self.headers = headers or {}

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def json(self) -> dict:
            return self._payload

    responses = [
        FakeResp(429, headers={"Retry-After": "1"}),
        FakeResp(400),
        FakeResp(
            200,
            payload={
                "choices": [
                    {
                        "message": {
                            "content": '{"thought": "Done after retries", "tool": "FINAL_ANSWER", "args": {}}'
                        }
                    }
                ]
            },
        ),
    ]
    calls = 0

    def fake_post(*_args, **_kwargs):
        nonlocal calls
        resp = responses[calls]
        calls += 1
        return resp

    monkeypatch.setattr("capstone_3_research.agent.requests.post", fake_post)

    decision = _llm_decide("Verify retry recovery", [], [])
    assert calls == 3
    assert len(sleeps) == 2
    assert decision["tool"] == "FINAL_ANSWER"


def test_pareto_frontier_and_bibtex_export(tmp_path: Path):
    sample = [
        {"paper_id": "P-FAST", "title": "Fast TinyML", "authors": "A. Author", "year": 2026, "latency_ms": 6.5, "f1_score": 0.88},
        {"paper_id": "P-BALANCED", "title": "Balanced Net", "authors": "B. Author", "year": 2026, "latency_ms": 18.0, "f1_score": 0.95},
        {"paper_id": "P-DOMINATED", "title": "Slow Net", "latency_ms": 35.0, "f1_score": 0.89},
        {"paper_id": "P-BOUNDARY", "title": "Edge Boundary", "latency_ms": 50.0, "f1_score": 0.85},
        {"paper_id": "P-LATE-MISS", "title": "Too Slow", "latency_ms": 50.1, "f1_score": 0.93},
        {"paper_id": "P-F1-MISS", "title": "Low F1", "latency_ms": 14.5, "f1_score": 0.84},
        {"paper_id": "P-NAN", "title": "Corrupt", "latency_ms": "NaN", "f1_score": 0.90},
    ]

    pareto = find_pareto_frontier(tmp_path, sample)
    assert pareto["ok"] is True
    assert pareto["qualified_ids"] == ["P-FAST", "P-BALANCED", "P-DOMINATED", "P-BOUNDARY"]
    assert pareto["frontier_ids"] == ["P-FAST", "P-BALANCED"]
    assert set(pareto["dominated_ids"]) == {"P-DOMINATED", "P-BOUNDARY"}
    assert len(pareto["quarantined"]) == 1

    bib = export_bibtex_summary(tmp_path, pareto["frontier"], "out/references.bib")
    assert bib["ok"] is True
    assert bib["entries_written"] == 2
    bib_text = (tmp_path / "out" / "references.bib").read_text(encoding="utf-8")
    assert "@article{P-FAST," in bib_text
    assert "@article{P-BALANCED," in bib_text

    shutil.copytree(Path(__file__).resolve().parent / "data", tmp_path / "data")
    bib_from_source = export_bibtex_summary(
        tmp_path,
        source_filepath="data/paper_abstracts.json",
        filepath="out/references.bib",
    )
    assert bib_from_source["ok"] is True
    assert bib_from_source["entries_written"] == 9
    full_bib_text = (tmp_path / "out" / "references.bib").read_text(encoding="utf-8")
    assert "@article{ECE-2025-101," in full_bib_text
    assert "@article{ECE-2026-209," in full_bib_text

    missing_args = export_bibtex_summary(tmp_path)
    assert missing_args["ok"] is False
    assert missing_args["error"] == "SchemaError"

    escape_src = export_bibtex_summary(
        tmp_path,
        source_filepath="../../.env",
        filepath="out/references.bib",
    )
    assert escape_src["ok"] is False
    assert escape_src["error"] == "PermissionError"

