"""Interfaz de consulta local para EvidenciaLocal."""

import logging
from threading import Lock

import streamlit as st

from evidencialocal.core.exceptions import EvidenciaLocalError
from evidencialocal.core.models import AskRequest, AskResponse, Mode

logger = logging.getLogger(__name__)
MODE_LABELS = {Mode.BASELINE: "Baseline", Mode.CORRECTIVE: "Corrective"}

PAGE_STYLE = """
<style>
    .stApp {
        background: radial-gradient(ellipse at 50% 0%, #e5eee8 0%, #f7f8f4 62%);
        color: #172c26;
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stMainBlockContainer"] {
        max-width: 53rem;
        padding: 2rem 2rem 3.5rem;
    }
    .el-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        padding-bottom: 1.1rem;
        border-bottom: 1px solid #d0dbd3;
    }
    .el-brand {
        display: flex;
        align-items: center;
        gap: .68rem;
        font-size: 1.06rem;
        font-weight: 700;
        color: #172c26;
    }
    .el-mark {
        display: grid;
        place-items: center;
        width: 2rem;
        height: 2rem;
        border-radius: .61rem;
        background: #214b3d;
        color: #fff;
        font-size: 1.09rem;
        line-height: 1;
    }
    .el-local {
        display: flex;
        align-items: center;
        gap: .42rem;
        color: #39574b;
        font-size: .79rem;
        white-space: nowrap;
    }
    .el-local::before {
        content: "";
        width: .42rem;
        height: .42rem;
        border-radius: 50%;
        background: #47765d;
    }
    .el-intro {
        padding: clamp(3rem, 12vh, 7rem) 0 1.45rem;
    }
    .el-intro h1 {
        color: #172c26;
        font-family: Georgia, serif;
        font-size: clamp(2.25rem, 6vw, 3.8rem);
        letter-spacing: -.045em;
        line-height: 1.05;
        font-weight: 400;
        padding: 0;
        margin: 0 0 .85rem;
    }
    .el-intro p {
        color: #39574b;
        font-size: 1rem;
        margin: 0;
    }
    .st-key-composer [data-testid="stChatInput"] {
        background: #fff;
        border: 1px solid #afbfb5;
        border-radius: 1.15rem;
        box-shadow: 0 .4rem 1.35rem #172c2610;
        padding: .35rem;
    }
    .st-key-composer [data-testid="stChatInput"]:focus-within {
        border-color: #386953;
        box-shadow: 0 0 0 2px #38695330, 0 .4rem 1.35rem #172c2610;
    }
    .st-key-composer [data-testid="stChatInput"] div[data-baseweb="textarea"],
    .st-key-composer [data-testid="stChatInput"] textarea {
        border: 0;
        background: #fff;
        color: #172c26;
        box-shadow: none;
    }
    .st-key-composer [data-testid="stChatInput"] textarea::placeholder { color: #54645b; }
    .st-key-composer [data-testid="stChatInputSubmitButton"]:not(:disabled) {
        background: #214b3d;
        color: #fff;
        border-radius: .7rem;
    }
    .st-key-composer [data-testid="stChatInputSubmitButton"]:not(:disabled):hover {
        background: #32634f;
    }
    .st-key-composer [data-testid="stMarkdownContainer"] p { color: #39574b; }
    .st-key-consultas [data-testid="stChatMessage"] {
        background: #fff;
        color: #172c26;
        border: 1px solid #dbe4dd;
        border-radius: 1rem;
        margin: .25rem 0;
    }
    .st-key-consultas [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        background: #e8f0e9;
        border-color: #d8e6da;
    }
    .st-key-consultas [data-testid="stMarkdownContainer"] p { overflow-wrap: anywhere; }
    @media (max-width: 600px) {
        [data-testid="stMainBlockContainer"] { padding: 1.15rem 1rem 2.5rem; }
        .el-intro { padding-top: 3rem; }
    }
    @media (prefers-color-scheme: dark) {
        .stApp { background: radial-gradient(ellipse at 50% 0%, #233b33 0%, #18251f 65%); color: #edf5ef; }
        .el-brand, .el-intro h1 { color: #edf5ef; }
        .el-local, .el-intro p, .st-key-composer [data-testid="stMarkdownContainer"] p { color: #bfd2c4; }
        .el-header { border-color: #40584a; }
        .st-key-consultas [data-testid="stChatMessage"] {
            background: #213229;
            color: #edf5ef;
            border-color: #40584a;
        }
        .st-key-consultas [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
            background: #2c4135;
            border-color: #40584a;
        }
    }
</style>
"""

HEADER = """
<div class="el-header">
    <div class="el-brand"><span class="el-mark" aria-hidden="true">E</span>EvidenciaLocal</div>
    <span class="el-local">En este equipo</span>
</div>
"""

INTRO = """
<div class="el-intro">
    <h1>Consulta tus documentos</h1>
    <p>Haz una pregunta y revisa los pasajes que respaldan la respuesta.</p>
</div>
"""


@st.cache_resource
def get_cached_runtime():
    """Comparte el modelo local y serializa el acceso desde distintas sesiones."""
    from evidencialocal.pipeline.rag_pipeline import get_rag_pipeline

    return get_rag_pipeline(), Lock()


def main() -> None:
    """Abre la consulta con el modo y el historial de la sesión actual."""
    st.set_page_config(page_title="EvidenciaLocal", layout="centered")
    st.html(PAGE_STYLE)
    st.html(HEADER)

    history = st.session_state.setdefault("consultas", [])
    conversation = st.container(key="consultas")
    with conversation:
        if not history:
            st.html(INTRO)
        for request, response, error in history:
            render_turn(request, response, error)

    with st.container(key="composer"):
        mode = (
            st.segmented_control(
                "Modo de consulta",
                list(MODES),
                default=Mode.BASELINE,
                format_func=MODE_LABELS.__getitem__,
                key="modo",
                help="Baseline hace una búsqueda. Corrective puede buscar más evidencia.",
            )
            or Mode.BASELINE
        )
        question = st.chat_input("Escribe una pregunta sobre tus documentos…", key="pregunta")

    if question and question.strip():
        request = AskRequest(question=question, mode=mode)
        response = None
        error = None
        with conversation, st.spinner("Buscando pasajes y preparando la respuesta…"):
            try:
                pipeline, lock = get_cached_runtime()
                with lock:
                    response = pipeline.ask(request)
            except EvidenciaLocalError as exc:
                error = str(exc)
            except Exception:
                logger.exception("Error al responder una consulta desde Streamlit")
                error = "No pude completar esta consulta. Revisa la salida en la terminal."
        history.append((request, response, error))
        st.rerun()


MODES = (Mode.BASELINE, Mode.CORRECTIVE)


def render_turn(request: AskRequest, response: AskResponse | None, error: str | None) -> None:
    """Presenta una consulta y muestra sus fuentes sin volver a ejecutar el modelo."""
    with st.chat_message("user"):
        st.text(request.question)
    with st.chat_message("assistant", avatar=":material/description:"):
        if response is None:
            st.caption(MODE_LABELS[request.mode])
            st.error(error or "No pude obtener una respuesta.")
            return

        st.caption(f"{MODE_LABELS[response.mode]} · {response.total_latency_ms / 1000:.1f} s")
        st.markdown(response.answer)
        if response.abstained and response.abstention_reason:
            st.caption(response.abstention_reason)

        chunks_by_id = {chunk.chunk_id: chunk for group in response.retrievals for chunk in group}
        chunks_by_id.update((chunk.chunk_id, chunk) for chunk in response.context_chunks)
        if response.citations:
            st.markdown("**Fuentes citadas**")
            for citation in response.citations:
                chunk = chunks_by_id.get(citation)
                if chunk is None:
                    st.caption(str(citation))
                    continue
                page = f" · p. {chunk.page_number}" if chunk.page_number else ""
                with st.expander(f"{chunk.document_filename}{page}"):
                    st.markdown(chunk.text)
                    st.caption(str(citation))

        with st.expander("Detalles de la consulta"):
            details = [
                f"{len(response.retrievals)} rondas con resultados",
                f"{response.retrieval_retry_count} reintentos",
            ]
            if response.total_tokens is not None:
                details.append(f"{response.total_tokens:,} tokens")
            st.caption(" · ".join(details))
            for index, critique in enumerate(response.critiques, start=1):
                status = "evidencia suficiente" if critique.sufficient else "evidencia insuficiente"
                st.markdown(f"**Ronda {index} · {status}**")
                st.write(critique.reason)
                if critique.retry_query:
                    st.caption(f"Consulta propuesta · {critique.retry_query}")


if __name__ == "__main__":
    main()
