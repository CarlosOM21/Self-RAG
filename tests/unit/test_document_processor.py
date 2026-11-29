import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from docling.datamodel.base_models import ConversionStatus
from docling_core.types.doc import (
    BoundingBox,
    DocItemLabel,
    DoclingDocument,
    ProvenanceItem,
    Size,
    TableCell,
    TableData,
)

from evidencialocal.core.exceptions import IndexingError
from evidencialocal.retrieval.document_processor import DocumentProcessor


def test_docling_markdown_keeps_physical_pages_and_table_format():
    document = DoclingDocument(name="informe")
    for page_no in (1, 2, 3):
        document.add_page(page_no=page_no, size=Size(width=500, height=600))
    bbox = BoundingBox(l=20, t=20, r=200, b=40)
    document.add_text(
        label=DocItemLabel.SECTION_HEADER,
        text="Primera página",
        prov=ProvenanceItem(page_no=1, bbox=bbox, charspan=(0, 14)),
    )
    cells = [
        TableCell(
            start_row_offset_idx=row,
            end_row_offset_idx=row + 1,
            start_col_offset_idx=column,
            end_col_offset_idx=column + 1,
            column_header=row == 0,
            text=text,
        )
        for row, values in enumerate((("Fruta", "Cantidad"), ("Manzana", "4")))
        for column, text in enumerate(values)
    ]
    document.add_table(
        data=TableData(num_rows=2, num_cols=2, table_cells=cells),
        prov=ProvenanceItem(page_no=3, bbox=bbox, charspan=(0, 0)),
    )
    converter = SimpleNamespace(
        convert=lambda path: SimpleNamespace(status=ConversionStatus.SUCCESS, document=document)
    )
    processor = DocumentProcessor()
    processor._pdf_converter = converter
    pages = processor.extract_pdf_pages(Path("informe.pdf"))
    assert [number for number, _ in pages] == [1, 3]
    assert "Primera página" in pages[0][1]
    markdown = pages[1][1]
    assert "Primera página" not in markdown
    assert "Fruta" in markdown and "Manzana" in markdown and markdown.count("\n|") == 2

    processor._tokenizer = lambda text, **kwargs: {
        "offset_mapping": [match.span() for match in re.finditer(r"\S+", text)]
    }
    chunks = processor.chunk_text_by_tokens(markdown)
    assert len(chunks) == 1
    chunk, start, end = chunks[0]
    assert chunk == markdown[start:end] == markdown.strip()


def test_docling_partial_conversion_reports_the_pdf_and_error():
    converter = SimpleNamespace(
        convert=lambda path: SimpleNamespace(
            status=ConversionStatus.PARTIAL_SUCCESS,
            errors=[SimpleNamespace(error_message="Página dañada")],
        )
    )
    processor = DocumentProcessor()
    processor._pdf_converter = converter
    with pytest.raises(IndexingError, match=r"informe\.pdf.*Página dañada"):
        processor.extract_pdf_pages(Path("informe.pdf"))
