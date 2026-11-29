import csv
import json
import sqlite3
from collections import Counter
from pathlib import Path
from uuid import uuid4

from typer.testing import CliRunner

from evidencialocal.cli import app
from evidencialocal.cli import evaluate as evaluation
from evidencialocal.config.settings import Settings, SQLiteSettings
from evidencialocal.core.models import AskResponse, CritiqueResult, Mode, RetrievalResult
from evidencialocal.metadata.sqlite_store import DDL, SQLiteStore


def test_benchmark_resumes_and_reports_320_runs(tmp_path, monkeypatch):
    dataset = Path(__file__).resolve().parents[2] / "datasets/evaluacion_160.jsonl"
    samples = evaluation.load_dataset(dataset)
    assert Counter(sample.task_family for sample in samples) == {
        "factual": 40,
        "conceptual": 40,
        "comparative": 40,
        "no_answer": 40,
    }
    assert all(
        (sample.gold_answer is None) == (sample.task_family == "no_answer") for sample in samples
    )
    config = tmp_path / "config.yaml"
    database = tmp_path / "benchmark.db"
    config.write_text(f"sqlite:\n  database_path: {database}\n", encoding="utf-8")
    results = tmp_path / "results"
    chunk = RetrievalResult(
        chunk_id=uuid4(),
        document_id=uuid4(),
        document_filename="fuente.pdf",
        page_number=3,
        text="Texto para la anotación.",
        score=0.8,
        rank=1,
    )

    class Pipeline:
        def __init__(self):
            self.completed = []
            self.interrupt = True

        def ask(self, request):
            if self.interrupt and len(self.completed) == 11:
                raise RuntimeError("Interrupción de prueba")
            self.completed.append((request.question, request.mode))
            corrective = request.mode == Mode.CORRECTIVE
            critiques = (
                [
                    CritiqueResult(
                        sufficient=True,
                        reason="Suficiente",
                        latency_ms=2,
                        model="test",
                        prompt_hash="",
                    )
                ]
                if corrective
                else []
            )
            return AskResponse(
                question=request.question,
                mode=request.mode,
                answer="Respuesta",
                citations=[chunk.chunk_id],
                abstained=False,
                retrievals=[[chunk]],
                retrieval_retry_count=int(corrective),
                context_chunks=[chunk],
                critiques=critiques,
                total_latency_ms=20 if corrective else 10,
                total_tokens=120 if corrective else 100,
                model="test",
            )

    pipeline = Pipeline()
    monkeypatch.setattr(evaluation, "get_rag_pipeline", lambda settings: pipeline)
    cli = CliRunner()
    command = [
        "evaluate",
        "--dataset",
        str(dataset),
        "--output",
        str(results),
        "--config",
        str(config),
    ]
    assert cli.invoke(app, command).exit_code == 1
    checkpoint = json.loads((results / "experiment.json").read_text())
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT completed_samples FROM experiment_manifest").fetchone() == (11,)

    pipeline.interrupt = False
    resumed = cli.invoke(app, command)
    assert resumed.exit_code == 0, resumed.output
    assert pipeline.completed == [
        (sample.question, mode) for sample in samples for mode in (Mode.BASELINE, Mode.CORRECTIVE)
    ]
    assert cli.invoke(app, command).exit_code == 0
    assert len(pipeline.completed) == 320
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT completed_samples FROM experiment_manifest").fetchone() == (320,)
        assert dict(db.execute("SELECT mode, COUNT(*) FROM evaluation_results GROUP BY mode")) == {
            "baseline": 160,
            "corrective": 160,
        }
    assert json.loads((results / "experiment.json").read_text()) == checkpoint

    csv_path = results / "annotations.csv"
    assert (
        cli.invoke(
            app, ["export-annotations", "--results", str(results), "--output", str(csv_path)]
        ).exit_code
        == 0
    )
    with csv_path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len({row["annotation_id"] for row in rows}) == 320
    assert {"mode", "latency_ms", "critique_count", "retry_count"}.isdisjoint(rows[0])
    assert json.loads(rows[0]["evidence"])[0]["chunk_id"] == str(chunk.chunk_id)

    for row in rows:
        row.update(correctness="0.75", faithfulness="0.5", citation_precision="1")
    rows[-1]["correctness"] = "2"

    def write_csv():
        with csv_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write_csv()
    import_command = [
        "import-annotations",
        "--results",
        str(results),
        "--annotations",
        str(csv_path),
    ]
    assert cli.invoke(app, import_command).exit_code == 1
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT COUNT(correctness) FROM evaluation_results").fetchone() == (0,)
    rows[-1]["correctness"] = "0.75"
    write_csv()
    imported = cli.invoke(app, import_command)
    assert imported.exit_code == 0, imported.output
    with sqlite3.connect(database) as db:
        assert db.execute(
            "SELECT COUNT(correctness), COUNT(citation_recall) FROM evaluation_results"
        ).fetchone() == (320, 0)

    reported = cli.invoke(app, ["report", "--results", str(results)])
    assert reported.exit_code == 0, reported.output
    report = (results / "report.md").read_text(encoding="utf-8")
    assert "1000 remuestreos" in report
    assert "IC95%" in report
    assert "| Latencia (ms) | 10.000 | [10.000, 10.000] | 160 |" in report
    assert "| correctness | 0.000 | [0.000, 0.000] | 160 |" in report
    assert "| citation_recall |" not in report


def test_evaluation_schema_keeps_previous_results(tmp_path):
    database = tmp_path / "previous.db"
    experiment_id = uuid4()
    with sqlite3.connect(database) as db:
        db.executescript(DDL.split("CREATE TRIGGER")[0])
        db.execute("INSERT INTO schema_version VALUES (1)")
        db.execute(
            """
            INSERT INTO evaluation_results
                (id, experiment_id, sample_id, mode, question, predicted_answer, abstained,
                 latency_ms, tokens_used, retrieval_count, correctness, created_at)
            VALUES (?, ?, 'q1', 'baseline', 'Pregunta', 'Respuesta', 0, 25, 10, 1, 0.5, '2026-01-01')
            """,
            (str(uuid4()), str(experiment_id)),
        )

    store = SQLiteStore(Settings(sqlite=SQLiteSettings(database_path=str(database))))
    try:
        [result] = store.get_evaluation_results(experiment_id)
        assert result.correctness == 0.5
        assert result.tokens_used == 10
        assert result.retry_count is None
        assert result.context_chunks == []
        assert store.conn.execute("SELECT version FROM schema_version").fetchone()[0] == 2
    finally:
        store.close()
