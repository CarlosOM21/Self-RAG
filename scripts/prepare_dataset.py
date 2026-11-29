"""Prepara una muestra estratificada de la validación de SQuAD v2 en español."""

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from urllib.request import urlopen
from xml.sax.saxutils import escape

SOURCE = (
    "https://huggingface.co/datasets/TheTung/squad_es_v2/resolve/"
    "c9a3b59be01a1e11493e9830e2d7920f72d6dc77/dev-v2.0-es.json"
)
ROOT = Path(__file__).resolve().parents[1]
PER_FAMILY = 40
FAMILIES = ("factual", "conceptual", "comparative", "no_answer")
# SQuAD no etiqueta estas familias. Los IDs se revisaron sobre la traducción fijada.
CONCEPTUAL_IDS = frozenset(
    """
    57060a6e52bb8914006897f9 5711488ab654c5140001fc3d 5711669550c2381900b54ae1
    571cd703dd7acb1400e4c184 5725b76389a1e219009abd4b 5725b7f389a1e219009abd5d
    5725c41eec44d21400f3d50b 5725c0f289a1e219009abdf2 57263eaa38643c19005ad374
    572655e5f1498d1400e8dc62 572658daf1498d1400e8dcad 57265aaf5951b619008f706c
    57263ea0271a42140099d7c3 57264228ec44d21400f3dcf5 5726431aec44d21400f3dd13
    57264586f1498d1400e8dac6 5726472bdd62a815002e8042 572648d1708984140094c15d
    572647935951b619008f6ec9 57264f18f1498d1400e8dbae 5726534d708984140094c270
    572677e7708984140094c723 572677e7708984140094c724 572677e7708984140094c725
    5728fc9e1d04691400778f11 57273e50dd62a815002e9a02 57273f27dd62a815002e9a0d
    57274f67708984140094dbf6 572750e8dd62a815002e9af3 5727526cdd62a815002e9b0f
    572757bef1498d1400e8f691 5728683b3acd2414000df9b1 57286192ff5b5019007da1df
    57286bb84b864d19001649c9 57286fa83acd2414000df9e8 572881d34b864d1900164a5a
    57293d116aef051400154bca 572989846aef051400154fc3 572991943f37b319004784a2
    572f58d9a23a5019007fc57f 572f58d9a23a5019007fc580 572f64ccb2c2fd14005680bb
    572ff626947a6a140053ce8e 5730285a04bcaa1900d7726d 573085ea8ab72b1400f9c550
    573093598ab72b1400f9c5af 57339c16d058e614000b5ec5 5737aafd1c456719005744fd
""".split()
)
COMPARATIVE_IDS = frozenset(
    """
    570d2af0fed7b91900d45c95 570d2af0fed7b91900d45c97 571142b3a58dae1900cd6d5c
    5711607f2419e314009555cd 5711619950c2381900b54ab1 5711628a2419e314009555e1
    571c3a685efbb31900334db5 571ce7f25efbb31900334e41 571c96095efbb31900334dbc
    571c96095efbb31900334dc0 571cac5d5efbb31900334dd1 57265526708984140094c2bf
    572659535951b619008f7040 572656e4dd62a815002e81fc 572a005f1d046914007796ba
    572a0bebaf94a219006aa76f 5725cb33271a42140099d1dd 5725cb33271a42140099d1de
    5725fe63ec44d21400f3d7dd 57265285708984140094c25e 572665ff708984140094c4c4
    572667e2f1498d1400e8de90 572667e2f1498d1400e8de93 5726eb4b5951b619008f826f
    57275409708984140094dc36 5727cd0f4b864d1900163d72 572826634b864d19001645c0
    5727e8424b864d1900163fc0 5729d44b1d04691400779611 5729d44b1d04691400779612
    5727e9523acd2414000def98 5727f6723acd2414000df0e8 5729e38daf94a219006aa6a1
    5727f7523acd2414000df110 5727fc37ff5b5019007d9a1a 5729f1283f37b319004785da
    572a070c6aef0514001551cb 572a0bafaf94a219006aa766 572a0c541d046914007796f5
    572a1dbb3f37b319004786f7 572853e8ff5b5019007da18a 572883153acd2414000dfa73
    572f5533a23a5019007fc55e 572ffd75b2c2fd14005686e8 572fc6f204bcaa1900d76cf6
    572ffbaa947a6a140053cee8 57308f6b8ab72b1400f9c584 5737aafd1c456719005744fb
""".split()
)
FACTUAL = re.compile(
    r"^(?:(?:cu[aá]ndo|cu[aá]nt[oa]s?|d[oó]nde|qui[eé]n(?:es)?)\b|"
    r"(?:en|de|desde|hasta|durante|para) qu[eé] (?:año|mes|fecha|pa[ií]s|ciudad|siglo)\b)"
)
CJK = re.compile(r"[\u3400-\u9fff]+")
DEFAULT_CORPUS_FONTS = (
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    Path("/usr/share/fonts/TTF/DejaVuSans.ttf"),
)


def prepare(data: dict, seed: int) -> list[tuple[dict, str]]:
    """Conserva las preguntas originales y selecciona 40 ejemplos por familia."""
    pools: dict[str, list[tuple[dict, str]]] = {family: [] for family in FAMILIES}
    seen = set()
    for article in data["data"]:
        for paragraph in article["paragraphs"]:
            context = paragraph["context"].strip()
            if not context:
                continue
            for row in paragraph["qas"]:
                question = " ".join(row["question"].split())
                normalized = question.casefold().lstrip("¿")
                if not normalized or normalized in seen:
                    continue

                answer = None
                if row["is_impossible"]:
                    family = "no_answer"
                else:
                    candidates = [item["text"].strip() for item in row["answers"]]
                    candidates = [text for text in candidates if len(text) > 1 and text in context]
                    if not candidates:
                        continue
                    counts = Counter(candidates)
                    answer = max(counts, key=lambda text: (counts[text], len(text)))
                    if row["id"] in COMPARATIVE_IDS:
                        family = "comparative"
                    elif row["id"] in CONCEPTUAL_IDS:
                        family = "conceptual"
                    elif FACTUAL.search(normalized):
                        family = "factual"
                    else:
                        continue

                seen.add(normalized)
                pools[family].append(
                    (
                        {
                            "question": question,
                            "gold_answer": answer,
                            "gold_citations": [],
                            "task_family": family,
                        },
                        context,
                    )
                )

    rng = random.Random(seed)
    selected = []
    for family, candidates in pools.items():
        if len(candidates) < PER_FAMILY:
            raise ValueError(
                f"{family}: hay {len(candidates)} preguntas y se necesitan {PER_FAMILY}"
            )
        selected.extend(rng.sample(candidates, PER_FAMILY))
    rng.shuffle(selected)
    return selected


def write_corpus(path: Path, selected: list[tuple[dict, str]], font_path: Path | None) -> None:
    """Crea un PDF de texto con los pasajes originales y sin etiquetas de evaluación."""
    try:
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.cidfonts import UnicodeCIDFont
        from reportlab.pdfbase.ttfonts import TTFont
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
    except ImportError as exc:
        raise ValueError('Para generar el PDF instala pip install -e ".[benchmark]"') from exc

    if font_path is None:
        font_path = next((font for font in DEFAULT_CORPUS_FONTS if font.is_file()), None)
    if font_path is None:
        raise ValueError("Instala DejaVu Sans o indica una fuente TrueType con --corpus-font")
    pdfmetrics.registerFont(TTFont("RagCorpus", str(font_path)))
    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
    style = getSampleStyleSheet()["BodyText"]
    style.fontName = "RagCorpus"
    story = []
    for context in sorted({context for _, context in selected}):
        markup = CJK.sub(r'<font name="STSong-Light">\g<0></font>', escape(context))
        story.extend((Paragraph(markup, style), Spacer(1, 12)))
    path.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(str(path), title="Pasajes de SQuAD v2 en español", invariant=True).build(
        story
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="JSON de validación ya descargado")
    parser.add_argument("--output", type=Path, default=ROOT / "datasets/evaluacion_160.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--corpus-pdf", type=Path, help="Exportar los pasajes originales a un PDF")
    parser.add_argument("--corpus-font", type=Path, help="Fuente TrueType para el PDF")
    args = parser.parse_args()

    try:
        if args.input:
            with args.input.open(encoding="utf-8") as file:
                data = json.load(file)
        else:
            with urlopen(SOURCE, timeout=60) as response:
                data = json.load(response)
        selected = prepare(data, args.seed)
        if args.corpus_pdf:
            write_corpus(args.corpus_pdf, selected, args.corpus_font)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as file:
            for number, (sample, _) in enumerate(selected, start=1):
                file.write(json.dumps({"id": f"q_{number:03d}", **sample}, ensure_ascii=False))
                file.write("\n")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(1, f"No se pudo preparar el dataset: {exc}\n")

    parser.exit(0, f"{len(selected)} preguntas ({PER_FAMILY} por familia) en {args.output}\n")


if __name__ == "__main__":
    main()
