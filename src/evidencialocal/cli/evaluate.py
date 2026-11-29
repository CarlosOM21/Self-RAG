"""Evaluación comparativa, anotación humana ciega y reportes Markdown."""

import csv
import hashlib
import json
import logging
import random
import statistics
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import UUID, uuid4

from ..config.settings import EvaluationSettings, Settings, SQLiteSettings, get_settings
from ..core.exceptions import EvaluationError
from ..core.models import (
    AskRequest,
    EvaluationContext,
    EvaluationResult,
    EvaluationSample,
    ExperimentManifest,
    Mode,
)
from ..metadata.sqlite_store import SQLiteStore, get_sqlite_store
from ..pipeline.rag_pipeline import get_rag_pipeline

logger = logging.getLogger(__name__)
ANNOTATION_FIELDS = ("correctness", "faithfulness", "citation_precision", "citation_recall")
EXPERIMENT_FILE = "experiment.json"
RESULTS_FILE = "results_raw.json"
MAPPING_FILE = "annotations_mapping.json"
AUTOMATIC_METRICS = {
    "latency_ms": "Latencia (ms)",
    "tokens_used": "Tokens",
    "retry_count": "Reintentos de recuperación",
    "critique_count": "Críticas",
    "abstained": "Abstención (proporción)",
}


def _write_json(path: Path, data: list | dict) -> None:
    """Publica el JSON completo mediante un reemplazo atómico."""
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temporary_path = Path(file.name)
        try:
            json.dump(data, file, ensure_ascii=False, indent=2)
            file.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise EvaluationError(f"No se pudo leer {path}: {exc}") from exc


def load_dataset(dataset_path: Path) -> list[EvaluationSample]:
    """Carga un JSONL y valida cada muestra con Pydantic."""
    samples = []
    ids = set()
    try:
        with dataset_path.open(encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                try:
                    sample = EvaluationSample.model_validate_json(line)
                    if not sample.id.strip() or sample.id in ids:
                        raise ValueError(f"ID vacío o repetido: {sample.id!r}")
                    if not sample.question.strip():
                        raise ValueError("Pregunta vacía")
                    if sample.task_family == "no_answer" and sample.gold_answer is not None:
                        raise ValueError("no_answer requiere gold_answer nulo")
                    ids.add(sample.id)
                    samples.append(sample)
                except (json.JSONDecodeError, TypeError, ValueError) as exc:
                    raise EvaluationError(
                        f"Muestra inválida en {dataset_path}:{line_number}: {exc}"
                    ) from exc
    except OSError as exc:
        raise EvaluationError(f"No se pudo leer el dataset {dataset_path}: {exc}") from exc
    return samples


def _open_experiment(
    sqlite: SQLiteStore,
    dataset_path: Path,
    samples: list[EvaluationSample],
    modes: list[Mode],
    settings: Settings,
    output_dir: Path,
) -> ExperimentManifest:
    """Asocia un directorio al experimento persistido en SQLite."""
    path = output_dir / EXPERIMENT_FILE
    settings_snapshot = settings.model_dump(mode="json")
    config_str = json.dumps(settings_snapshot, sort_keys=True)
    config_hash = hashlib.sha256(config_str.encode()).hexdigest()[:16]
    dataset_json = json.dumps(
        [sample.model_dump(mode="json") for sample in samples], sort_keys=True
    )
    dataset_hash = hashlib.sha256(dataset_json.encode()).hexdigest()
    index = sqlite.load_manifest()
    index_hash = hashlib.sha256(index.model_dump_json().encode()).hexdigest() if index else None
    sqlite_path = str(sqlite.db_path.resolve())
    if path.exists():
        checkpoint = _read_json(path)
        if checkpoint["sqlite_path"] != sqlite_path:
            raise EvaluationError("El directorio ya está asociado a otra base SQLite")
        manifest = sqlite.get_experiment_manifest(UUID(checkpoint["experiment_id"]))
        if (
            manifest is None
            or manifest.config_hash != config_hash
            or checkpoint["dataset_hash"] != dataset_hash
            or checkpoint["index_hash"] != index_hash
            or manifest.modes_evaluated != modes
        ):
            raise EvaluationError(
                "El directorio corresponde a otra evaluación. "
                "Usa el mismo dataset, índice, modos y configuración o indica otra salida."
            )
        return manifest
    if (output_dir / RESULTS_FILE).exists():
        raise EvaluationError("El directorio contiene una evaluación anterior. Indica otra salida.")

    manifest = ExperimentManifest(
        name=f"eval_{datetime.now():%Y%m%d_%H%M%S}",
        config_hash=config_hash,
        settings_snapshot=settings_snapshot,
        random_seed=settings.evaluation.random_seed,
        modes_evaluated=modes,
        dataset_path=str(dataset_path.resolve()),
        total_samples=len(samples) * len(modes),
    )
    sqlite.save_experiment_manifest(manifest)
    _write_json(
        path,
        {
            "experiment_id": str(manifest.id),
            "sqlite_path": sqlite_path,
            "dataset_hash": dataset_hash,
            "index_hash": index_hash,
            "planned_runs": manifest.total_samples,
            "evaluation": settings_snapshot["evaluation"],
        },
    )
    return manifest


def run_evaluation(
    dataset_path: Path,
    modes: list[Mode],
    output_dir: Path,
    settings: Settings,
    limit: int | None = None,
) -> None:
    """Ejecuta cada par muestra-modo y conserva resultados en SQLite y JSON."""
    if not modes or len(set(modes)) != len(modes):
        raise EvaluationError("Debe seleccionar uno o más modos distintos")
    samples = load_dataset(dataset_path)
    if limit is not None:
        samples = samples[: max(0, limit)]
    if not samples:
        raise EvaluationError("El dataset no contiene muestras")

    output_dir.mkdir(parents=True, exist_ok=True)
    sqlite = get_sqlite_store(settings)
    manifest = _open_experiment(sqlite, dataset_path, samples, modes, settings, output_dir)
    completed = {
        (result.sample_id, result.mode) for result in sqlite.get_evaluation_results(manifest.id)
    }
    logger.info(
        "Experimento %s: %d/%d corridas guardadas",
        manifest.id,
        len(completed),
        manifest.total_samples,
    )
    try:
        if len(completed) < manifest.total_samples:
            pipeline = get_rag_pipeline(settings)
            for sample in samples:
                for mode in modes:
                    key = (sample.id, mode)
                    if key in completed:
                        continue
                    response = pipeline.ask(AskRequest(question=sample.question, mode=mode))
                    result = EvaluationResult(
                        sample_id=sample.id,
                        mode=mode,
                        question=sample.question,
                        predicted_answer=response.answer,
                        predicted_citations=response.citations,
                        abstained=response.abstained,
                        latency_ms=response.total_latency_ms,
                        tokens_used=response.total_tokens,
                        retrieval_count=1 + response.retrieval_retry_count,
                        critique_count=len(response.critiques),
                        retry_count=response.retrieval_retry_count,
                        gold_answer=sample.gold_answer,
                        gold_citations=sample.gold_citations,
                        task_family=sample.task_family,
                        context_chunks=[
                            EvaluationContext.model_validate(chunk, from_attributes=True)
                            for chunk in response.context_chunks
                        ],
                    )
                    sqlite.save_evaluation_result(result, manifest.id)
                    completed.add(key)
                    if len(completed) % 10 == 0:
                        logger.info("Progreso: %d/%d", len(completed), manifest.total_samples)
    except Exception as exc:
        raise EvaluationError(
            f"Evaluación detenida con {len(completed)}/{manifest.total_samples} corridas guardadas. "
            f"Repite el comando para continuar. Error: {exc}"
        ) from exc
    finally:
        export_results_json(sqlite, manifest.id, output_dir / RESULTS_FILE)
    logger.info("Evaluación completada: %d/%d resultados", len(completed), manifest.total_samples)


def export_results_json(sqlite: SQLiteStore, experiment_id: UUID, output_path: Path) -> None:
    """Exporta resultados y añade el experimento para poder reimportar anotaciones."""
    data = []
    for result in sqlite.get_evaluation_results(experiment_id):
        item = result.model_dump(mode="json")
        item["experiment_id"] = str(experiment_id)
        data.append(item)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(output_path, data)


def _read_results(results_dir: Path) -> tuple[Path, list[dict]]:
    path = results_dir / RESULTS_FILE
    results = _read_json(path)
    if not isinstance(results, list):
        raise EvaluationError("results_raw.json debe contener una lista")
    return path, results


def export_annotations_template(results_dir: Path, output_path: Path) -> None:
    """Crea un CSV sin el modo y un mapeo privado para reimportarlo sin ambigüedad."""
    _, results = _read_results(results_dir)
    if not results:
        raise EvaluationError("La evaluación aún no contiene corridas para anotar")
    mapping_path = results_dir / MAPPING_FILE
    mapping = _read_json(mapping_path) if mapping_path.exists() else {}
    existing_ids = {
        (identity["sample_id"], identity["mode"]): annotation_id
        for annotation_id, identity in mapping.items()
    }
    rows = []
    for result in results:
        key = (result["sample_id"], result["mode"])
        annotation_id = existing_ids.get(key) or uuid4().hex
        mapping[annotation_id] = {"sample_id": key[0], "mode": key[1]}
        rows.append(
            {
                "annotation_id": annotation_id,
                "sample_id": result["sample_id"],
                "question": result["question"],
                "task_family": result.get("task_family"),
                "gold_answer": result.get("gold_answer"),
                "gold_citations": ";".join(result.get("gold_citations", [])),
                "predicted_answer": result["predicted_answer"],
                "predicted_citations": ";".join(result["predicted_citations"]),
                "abstained": result["abstained"],
                "evidence": json.dumps(
                    sorted(result.get("context_chunks", []), key=lambda chunk: chunk["chunk_id"]),
                    ensure_ascii=False,
                ),
                **{field: result.get(field) for field in ANNOTATION_FIELDS},
                "annotator_notes": result.get("annotator_notes"),
            }
        )

    random.SystemRandom().shuffle(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _write_json(mapping_path, mapping)


def import_annotations(results_dir: Path, annotations_path: Path) -> None:
    """Reincorpora métricas humanas al JSON y a SQLite mediante el mapeo ciego."""
    results_path, results = _read_results(results_dir)
    mapping_path = results_dir / MAPPING_FILE
    if not mapping_path.is_file():
        raise EvaluationError("Falta annotations_mapping.json; exporte primero la plantilla")
    mapping = _read_json(mapping_path)
    results_index = {(item["sample_id"], item["mode"]): item for item in results}

    with annotations_path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required_columns = {"annotation_id", *ANNOTATION_FIELDS}
        if not required_columns.issubset(reader.fieldnames or []):
            raise EvaluationError("El CSV debe conservar annotation_id y las cuatro puntuaciones")
        annotations = list(reader)
    seen = set()
    updates = []
    for annotation in annotations:
        annotation_id = (annotation.get("annotation_id") or "").strip()
        if annotation_id not in mapping:
            raise EvaluationError(f"annotation_id desconocido: {annotation_id!r}")
        if annotation_id in seen:
            raise EvaluationError(f"annotation_id repetido: {annotation_id!r}")
        seen.add(annotation_id)
        identity = mapping[annotation_id]
        key = (identity["sample_id"], identity["mode"])
        if key not in results_index:
            raise EvaluationError(f"No existe el resultado asociado a {annotation_id}")
        result = results_index[key]

        values = {}
        for field in ANNOTATION_FIELDS:
            raw_value = (annotation.get(field) or "").strip()
            if not raw_value:
                values[field] = None
                continue
            try:
                value = float(raw_value.replace(",", "."))
            except ValueError as exc:
                raise EvaluationError(f"{field} debe ser numérico: {raw_value!r}") from exc
            if not 0.0 <= value <= 1.0:
                raise EvaluationError(f"{field} debe estar entre 0 y 1")
            values[field] = value

        result.update(values)
        result["annotated"] = all(value is not None for value in values.values())
        result["annotator_notes"] = annotation.get("annotator_notes", "")
        experiment_id = result.get("experiment_id")
        if experiment_id:
            updates.append((UUID(experiment_id), EvaluationResult.model_validate(result)))

    if updates:
        checkpoint_path = results_dir / EXPERIMENT_FILE
        if checkpoint_path.exists():
            checkpoint = _read_json(checkpoint_path)
            db_path = Path(checkpoint["sqlite_path"])
            if not db_path.is_file():
                raise EvaluationError(f"No se encontró la base SQLite del experimento: {db_path}")
            settings = Settings(sqlite=SQLiteSettings(database_path=str(db_path)))
            sqlite = SQLiteStore(settings)
            try:
                sqlite.update_evaluation_annotations(updates)
            finally:
                sqlite.close()
        else:
            get_sqlite_store().update_evaluation_annotations(updates)
    _write_json(results_path, results)
    logger.info("Filas de anotación importadas: %d", len(annotations))


def generate_report(results_dir: Path, output_path: Path) -> None:
    """Genera un reporte Markdown con métricas automáticas y humanas disponibles."""
    _, results = _read_results(results_dir)
    if not results:
        raise EvaluationError("La evaluación aún no contiene corridas para reportar")
    by_mode: dict[str, list[dict]] = {}
    for result in results:
        by_mode.setdefault(result["mode"], []).append(result)

    checkpoint_path = results_dir / EXPERIMENT_FILE
    checkpoint = _read_json(checkpoint_path) if checkpoint_path.exists() else {}
    planned = checkpoint.get("planned_runs", len(results))
    tokens_label = "Tokens de entrada y salida" if checkpoint else "Tokens registrados"
    lines = [
        "# Reporte de evaluación comparativa",
        "",
        f"Generado el {datetime.now():%Y-%m-%d %H:%M:%S}.",
        f"Corridas guardadas **{len(results)}/{planned}**.",
        "",
        "## Métricas por modo",
        "",
    ]
    for mode, mode_results in by_mode.items():
        lines.extend([f"### {mode}", "", f"- {len(mode_results)} corridas"])
        latencies = [item["latency_ms"] for item in mode_results]
        lines.extend(
            [
                f"- Latencia media de {statistics.fmean(latencies):.1f} ms",
                f"- Latencia p50 de {statistics.median(latencies):.1f} ms",
                f"- Latencia p95 de {percentile(latencies, 95):.1f} ms",
            ]
        )
        tokens = [
            item["tokens_used"] for item in mode_results if item.get("tokens_used") is not None
        ]
        if tokens:
            lines.append(
                f"- {tokens_label} con media de {statistics.fmean(tokens):.1f} "
                f"y total de {sum(tokens)} (n={len(tokens)})"
            )
        for key, label in (
            ("retrieval_count", "Recuperaciones"),
            ("retry_count", "Reintentos de recuperación"),
            ("critique_count", "Críticas"),
        ):
            counts = [item[key] for item in mode_results if item.get(key) is not None]
            if counts:
                lines.append(
                    f"- {label} con media de {statistics.fmean(counts):.2f} y total de {sum(counts)}"
                )
        groups = [
            ("Abstención total", mode_results),
            (
                "Abstención en preguntas sin respuesta",
                [item for item in mode_results if item.get("task_family") == "no_answer"],
            ),
            (
                "Abstención en preguntas con respuesta",
                [item for item in mode_results if item.get("gold_answer") is not None],
            ),
        ]
        for label, group in groups:
            if group:
                count = sum(bool(item["abstained"]) for item in group)
                lines.append(f"- {label} del {count / len(group):.1%} ({count}/{len(group)})")
        for metric in ANNOTATION_FIELDS:
            values = [item[metric] for item in mode_results if item.get(metric) is not None]
            if values:
                lines.append(
                    f"- {metric} con media de {statistics.fmean(values):.3f} (n={len(values)})"
                )
        lines.append("")

    if Mode.BASELINE.value in by_mode and Mode.CORRECTIVE.value in by_mode:
        evaluation = (
            EvaluationSettings.model_validate(checkpoint["evaluation"])
            if checkpoint
            else get_settings().evaluation
        )
        lines.extend(
            _paired_bootstrap_section(
                by_mode,
                evaluation.bootstrap_samples,
                evaluation.confidence_level,
                evaluation.random_seed,
            )
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def _paired_bootstrap_section(
    by_mode: dict[str, list[dict]], bootstrap_samples: int, confidence_level: float, seed: int
) -> list[str]:
    """Calcula intervalos bootstrap de diferencias corrective-baseline."""
    baseline = {item["sample_id"]: item for item in by_mode[Mode.BASELINE.value]}
    corrective = {item["sample_id"]: item for item in by_mode[Mode.CORRECTIVE.value]}
    confidence_label = f"IC{confidence_level * 100:g}%"
    pairs = sorted(baseline.keys() & corrective.keys())
    lines = [
        "## Bootstrap pareado de Corrective − Baseline",
        "",
        f"{bootstrap_samples} remuestreos de preguntas con reemplazo y {confidence_label} percentil.",
        f"Hay {len(pairs)} preguntas con ambos modos. Cada métrica usa los pares con dos valores disponibles.",
        "",
        f"| Métrica | Diferencia media | {confidence_label} | Pares |",
        "| --- | ---: | ---: | ---: |",
    ]
    rng = random.Random(seed)
    metrics = {**AUTOMATIC_METRICS, **{field: field for field in ANNOTATION_FIELDS}}
    tail_probability = (1 - confidence_level) * 50
    human_pairs = False
    for metric, label in metrics.items():
        differences = [
            corrective[sample_id][metric] - baseline[sample_id][metric]
            for sample_id in pairs
            if baseline[sample_id].get(metric) is not None
            and corrective[sample_id].get(metric) is not None
        ]
        if not differences:
            continue
        human_pairs = human_pairs or metric in ANNOTATION_FIELDS
        observed = statistics.fmean(differences)
        resampled = [
            statistics.fmean(rng.choices(differences, k=len(differences)))
            for _ in range(bootstrap_samples)
        ]
        low = percentile(resampled, tail_probability)
        high = percentile(resampled, 100 - tail_probability)
        lines.append(f"| {label} | {observed:.3f} | [{low:.3f}, {high:.3f}] | {len(differences)} |")
    if not human_pairs:
        lines.extend(["", "Faltan pares anotados para comparar las métricas humanas."])
    lines.append("")
    return lines


def percentile(data: list[float], p: float) -> float:
    """Calcula un percentil mediante interpolación lineal."""
    if not data:
        raise ValueError("No se puede calcular un percentil de una lista vacía")
    sorted_data = sorted(data)
    position = (len(sorted_data) - 1) * p / 100
    lower = int(position)
    upper = min(lower + 1, len(sorted_data) - 1)
    if lower == upper:
        return sorted_data[lower]
    fraction = position - lower
    return sorted_data[lower] + fraction * (sorted_data[upper] - sorted_data[lower])
