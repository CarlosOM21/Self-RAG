"""Procesador de documentos: extracción PDF y chunking con tokenizer E5."""

import hashlib
import logging
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from transformers import AutoTokenizer

from ..config.settings import get_settings
from ..core.exceptions import IndexingError
from ..core.models import Chunk, ChunkMetadata, Document, IndexStatus
from ..embeddings.embedder import get_embedder

if TYPE_CHECKING:
    from docling.document_converter import DocumentConverter

logger = logging.getLogger(__name__)


class DocumentProcessor:
    """Procesa documentos PDF: extrae texto por páginas, hace chunking con tokenizer E5, genera embeddings."""

    def __init__(self, settings=None):
        self.settings = settings or get_settings()
        self.indexing_settings = self.settings.indexing
        self.embedding_settings = self.settings.embedding
        self._tokenizer: AutoTokenizer | None = None
        self._pdf_converter: DocumentConverter | None = None
        self._embedder = get_embedder(settings)

    @property
    def tokenizer(self) -> AutoTokenizer:
        """Tokenizer del modelo E5 (lazy)."""
        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.indexing_settings.tokenizer_model, use_fast=True
            )
        return self._tokenizer

    def compute_content_hash(self, content: str) -> str:
        """SHA256 del contenido para idempotencia."""
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    def extract_pdf_pages(self, pdf_path: Path) -> list[tuple[int, str]]:
        """Convierte un PDF a Markdown por página, con numeración física desde 1."""
        try:
            from docling.datamodel.base_models import ConversionStatus, InputFormat
            from docling.datamodel.pipeline_options import PdfPipelineOptions
            from docling.document_converter import DocumentConverter, PdfFormatOption

            if self._pdf_converter is None:
                self._pdf_converter = DocumentConverter(
                    allowed_formats=[InputFormat.PDF],
                    format_options={
                        InputFormat.PDF: PdfFormatOption(
                            pipeline_options=PdfPipelineOptions(
                                do_ocr=False, do_table_structure=True
                            )
                        )
                    },
                )
            result = self._pdf_converter.convert(pdf_path)
            if result.status != ConversionStatus.SUCCESS:
                errors = "; ".join(error.error_message for error in result.errors)
                raise IndexingError(f"Conversión {result.status.value} de {pdf_path}: {errors}")

            document = result.document
            pages = []
            for page_no in sorted(document.pages):
                markdown = document.export_to_markdown(page_no=page_no, image_placeholder="")
                if markdown.strip():
                    pages.append((page_no, markdown))
        except IndexingError:
            raise
        except Exception as exc:
            raise IndexingError(f"Error convirtiendo PDF {pdf_path} con Docling: {exc}") from exc
        logger.info("Extraídas %d páginas de %s con Docling", len(pages), pdf_path.name)
        return pages

    def chunk_text_by_tokens(
        self, text: str, chunk_size: int | None = None, chunk_overlap: int | None = None
    ) -> list[tuple[str, int, int]]:
        """
        Divide texto en chunks por tokens (tokenizer E5).
        Returns: [(chunk_text, char_start, char_end), ...]
        """
        chunk_size = self.indexing_settings.chunk_size if chunk_size is None else chunk_size
        chunk_overlap = (
            self.indexing_settings.chunk_overlap if chunk_overlap is None else chunk_overlap
        )
        if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise IndexingError("Se requiere chunk_size > 0 y 0 <= chunk_overlap < chunk_size")
        min_chunk_size = self.indexing_settings.min_chunk_size

        # Los offsets permiten conservar los saltos de línea y las tablas Markdown.
        offsets = self.tokenizer(
            text, add_special_tokens=False, return_offsets_mapping=True, verbose=False
        )["offset_mapping"]
        chunks = []
        for start_token in range(0, len(offsets), chunk_size - chunk_overlap):
            end_token = min(start_token + chunk_size, len(offsets))
            char_start = offsets[start_token][0]
            char_end = offsets[end_token - 1][1]
            if end_token - start_token >= min_chunk_size or end_token == len(offsets):
                chunks.append((text[char_start:char_end], char_start, char_end))
            if end_token == len(offsets):
                break

        return chunks

    def process_document(self, pdf_path: Path) -> tuple[Document, list[Chunk]]:
        """Extrae y segmenta un PDF; genera todos sus embeddings en un solo lote."""
        pages = self.extract_pdf_pages(pdf_path)
        if not pages:
            raise IndexingError(f"PDF sin texto extraíble: {pdf_path}")

        # El mismo hash de bytes usa Indexer para decidir si el archivo ya existe.
        content_hash = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
        doc = Document(
            source_path=pdf_path,
            filename=pdf_path.name,
            content_hash=content_hash,
            page_count=len(pages),
            status=IndexStatus.PENDING,
        )

        pending_chunks: list[tuple[str, int, int, int]] = []
        for page_num, page_text in pages:
            for chunk_text, char_start, char_end in self.chunk_text_by_tokens(page_text):
                if chunk_text:
                    pending_chunks.append((chunk_text, page_num, char_start, char_end))
        if not pending_chunks:
            raise IndexingError(f"No se pudieron generar chunks para: {pdf_path}")

        # Una llamada por documento evita el overhead de inferir chunk por chunk.
        embeddings = self._embedder.encode_passages(
            [chunk_text for chunk_text, _, _, _ in pending_chunks]
        )
        all_chunks = []
        for chunk_index, ((chunk_text, page_num, char_start, char_end), embedding) in enumerate(
            zip(pending_chunks, embeddings, strict=True)
        ):
            chunk_meta = ChunkMetadata(
                chunk_id=uuid4(),
                document_id=doc.id,
                document_filename=doc.filename,
                page_number=page_num,
                chunk_index=chunk_index,
                token_count=len(self.tokenizer.encode(chunk_text, add_special_tokens=False)),
                char_start=char_start,
                char_end=char_end,
                content_hash=self.compute_content_hash(chunk_text),
            )
            all_chunks.append(
                Chunk(
                    id=chunk_meta.chunk_id,
                    document_id=doc.id,
                    text=chunk_text,
                    embedding=embedding,
                    metadata=chunk_meta,
                )
            )

        doc.status = IndexStatus.READY
        logger.info("Documento %s procesado: %d chunks", pdf_path.name, len(all_chunks))
        return doc, all_chunks

    def process_documents_batch(self, pdf_paths: list[Path]) -> list[tuple[Document, list[Chunk]]]:
        """Procesa múltiples documentos."""
        results = []
        for pdf_path in pdf_paths:
            try:
                doc, chunks = self.process_document(pdf_path)
                results.append((doc, chunks))
            except Exception as e:
                logger.error(f"Error procesando {pdf_path}: {e}")
                # Crear documento fallido
                doc = Document(
                    source_path=pdf_path,
                    filename=pdf_path.name,
                    content_hash="",
                    page_count=0,
                    status=IndexStatus.FAILED,
                    error_message=str(e),
                )
                results.append((doc, []))
        return results


_document_processor_instance: DocumentProcessor | None = None


def get_document_processor(settings=None) -> DocumentProcessor:
    """Obtiene la instancia singleton del procesador de documentos."""
    global _document_processor_instance
    if _document_processor_instance is None or settings is not None:
        _document_processor_instance = DocumentProcessor(settings)
    return _document_processor_instance


def reset_document_processor() -> None:
    """Resetea el procesador (útil para tests)."""
    global _document_processor_instance
    _document_processor_instance = None
