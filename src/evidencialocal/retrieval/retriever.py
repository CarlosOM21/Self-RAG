"""Recuperación vectorial para los modos baseline y correctivo."""

import logging
import re
import unicodedata
from collections import Counter
from math import log1p
from uuid import UUID

from ..config.settings import get_settings
from ..core.models import RetrievalResult
from ..embeddings.embedder import get_embedder
from ..vectorstore.chroma_store import get_chroma_store

logger = logging.getLogger(__name__)


def _terms(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFD", text.casefold())
    unaccented = "".join(char for char in normalized if not unicodedata.combining(char))
    return re.findall(r"[^\W_]+", unaccented)


def complementary_links(candidates: list[RetrievalResult]) -> dict[UUID, set[UUID]]:
    """Enlaza fuentes distintas cuando un pasaje menciona el título de otra."""
    texts = {result.chunk_id: f" {' '.join(_terms(result.text))} " for result in candidates}
    links: dict[UUID, set[UUID]] = {}
    for result in candidates:
        name = re.sub(r"\.(pdf|txt|md)$", "", result.document_filename, flags=re.IGNORECASE)
        title_terms = _terms(re.sub(r"\([^)]*\)", "", name))
        if len(title_terms) < 2 or not any(term.isalpha() for term in title_terms):
            continue
        aliases = [" ".join(title_terms)]
        if re.fullmatch(r"\d{4} \d{2,4}", " ".join(title_terms[:2])):
            # Una temporada puede mencionarse sin repetir el nombre de la liga.
            aliases.append(" ".join(title_terms[:2]))
        for other in candidates:
            if result.document_id != other.document_id and any(
                f" {alias} " in texts[other.chunk_id] for alias in aliases
            ):
                links.setdefault(result.chunk_id, set()).add(other.chunk_id)
                links.setdefault(other.chunk_id, set()).add(result.chunk_id)
    return links


class Retriever:
    """Recupera chunks relevantes usando embeddings E5 y ChromaDB."""

    def __init__(self, settings=None):
        self.settings = settings or get_settings()
        self.retrieval_settings = self.settings.retrieval
        self.chroma = get_chroma_store(settings)
        self.embedder = get_embedder(settings)

    def retrieve(
        self, query: str, top_k: int | None = None, where: dict | None = None
    ) -> list[RetrievalResult]:
        """Recupera los chunks más similares a una consulta."""
        top_k = self.retrieval_settings.top_k if top_k is None else top_k
        query_embedding = self.embedder.encode_single_query(query)
        results = self.chroma.query(query_embedding, top_k=top_k, where=where)

        threshold = self.retrieval_settings.score_threshold
        if threshold > 0:
            results = [result for result in results if result.score >= threshold]

        logger.debug("Recuperados %d chunks para: %s", len(results), query[:80])
        return results

    def retrieve_for_baseline(
        self, question: str, top_k: int | None = None
    ) -> list[RetrievalResult]:
        """Ejecuta la única recuperación del modo baseline."""
        return self.retrieve(question, top_k)

    def rerank_context(
        self,
        question: str,
        rounds: list[list[RetrievalResult]],
        limit: int,
        retry_queries: list[str] | None = None,
    ) -> list[RetrievalResult]:
        """Conserva el ancla inicial y combina evidencia complementaria entre rondas."""
        if not rounds or limit < 1:
            return []
        seen: set[UUID] = set()
        unique_rounds = []
        for results in rounds:
            unique = []
            for result in results:
                if result.chunk_id not in seen:
                    unique.append(result)
                    seen.add(result.chunk_id)
            unique_rounds.append(unique)

        candidates = [result for results in unique_rounds for result in results]
        if not candidates:
            return []
        counts = {result.chunk_id: Counter(_terms(result.text)) for result in candidates}
        mean_length = max(1, sum(words.total() for words in counts.values()) / len(counts))
        question_terms = dict.fromkeys(_terms(question))
        query_terms = [dict.fromkeys(_terms(query)) for query in retry_queries or []]
        weights = {}
        for term in dict.fromkeys(
            term for terms in [question_terms, *query_terms] for term in terms
        ):
            frequency = sum(term in words for words in counts.values())
            weights[term] = log1p((len(counts) - frequency + 0.5) / (frequency + 0.5))

        def score(result: RetrievalResult, terms=question_terms) -> float:
            words = counts[result.chunk_id]
            length_factor = 1.2 * (0.25 + 0.75 * words.total() / mean_length)
            return sum(
                weights[term] * frequency * 2.2 / (frequency + length_factor)
                for term in terms
                if (frequency := words[term])
            )

        initial, *retries = unique_rounds
        links = complementary_links(candidates)
        if initial and links and limit > 1:
            # Una reformulación puede nombrar una entidad encontrada en una ronda anterior.
            # Por eso se puntúa cada consulta sobre todos los candidatos acumulados.
            def normalized(terms):
                values = {r.chunk_id: score(r, terms) for r in candidates}
                ceiling = max(max(values.values()), 0.0001)
                return {chunk_id: value / ceiling for chunk_id, value in values.items()}

            original = normalized(question_terms)
            reformulations = [
                normalized(terms) for terms in query_terms if terms and terms != question_terms
            ]
            reciprocal_rank = {
                r.chunk_id: 1 / rank
                for results in unique_rounds
                for rank, r in enumerate(results, 1)
            }
            chosen = [initial[0]]
            chosen_ids = {initial[0].chunk_id}

            def marginal(result: RetrievalResult) -> float:
                chunk_id = result.chunk_id
                followup = max((r[chunk_id] for r in reformulations), default=original[chunk_id])
                linked = not chosen_ids.isdisjoint(links.get(chunk_id, ()))
                redundant = any(r.document_id == result.document_id for r in chosen)
                return (
                    0.8 * original[chunk_id]
                    + followup
                    + 0.7 * linked
                    - 0.15 * redundant
                    + 0.2 * reciprocal_rank[chunk_id]
                )

            while len(chosen) < min(limit, len(candidates)):
                next_result = max(
                    (r for r in candidates if r.chunk_id not in chosen_ids), key=marginal
                )
                chosen.append(next_result)
                chosen_ids.add(next_result.chunk_id)
            return chosen

        ranked_retries = [
            sorted(results, key=score, reverse=True) for results in retries if results
        ]
        anchors = [results[0] for results in ranked_retries]
        leftovers = initial[1:] + [result for results in ranked_retries for result in results[1:]]
        return (initial[:1] + anchors + sorted(leftovers, key=score, reverse=True))[:limit]

    def retrieve_for_corrective(
        self,
        question: str,
        previous_queries: list[str],
        previous_results: list[list[RetrievalResult]],
        top_k: int | None = None,
    ) -> list[RetrievalResult]:
        """
        Recupera evidencia nueva usando la última consulta propuesta por el crítico.

        Se solicitan más candidatos que `top_k` porque los primeros pueden ser los
        mismos chunks de rondas anteriores. Si la reformulación no aporta nada, se
        hace un último intento con la pregunta original y ese mismo ranking amplio.
        """
        top_k = self.retrieval_settings.top_k if top_k is None else top_k
        seen_chunk_ids = {
            result.chunk_id for round_results in previous_results for result in round_results
        }
        query = next(
            (candidate.strip() for candidate in reversed(previous_queries) if candidate.strip()),
            question,
        )
        candidate_k = max(top_k * 3, top_k + len(seen_chunk_ids))

        new_results = self._retrieve_new(query, candidate_k, top_k, seen_chunk_ids)
        if not new_results and query != question:
            logger.info("La reformulación no aportó chunks; se reintenta con la pregunta original")
            new_results = self._retrieve_new(question, candidate_k, top_k, seen_chunk_ids)

        logger.debug("Recuperación correctiva con %r: %d chunks nuevos", query, len(new_results))
        return new_results

    def _retrieve_new(
        self, query: str, candidate_k: int, top_k: int, seen_chunk_ids: set
    ) -> list[RetrievalResult]:
        """Filtra IDs conocidos y reconstruye el ranking de los nuevos resultados."""
        candidates = self.retrieve(query, candidate_k)
        filtered = [result for result in candidates if result.chunk_id not in seen_chunk_ids]
        filtered = filtered[:top_k]
        for rank, result in enumerate(filtered, start=1):
            result.rank = rank
        return filtered


_retriever_instance = None


def get_retriever(settings=None):
    """Obtiene la instancia singleton del recuperador."""
    global _retriever_instance
    if _retriever_instance is None or settings is not None:
        _retriever_instance = Retriever(settings)
    return _retriever_instance


def reset_retriever():
    """Resetea el recuperador (útil para tests)."""
    global _retriever_instance
    _retriever_instance = None
