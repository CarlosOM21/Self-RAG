# EvidenciaLocal

Creé EvidenciaLocal para consultar documentos desde mi propio equipo y poder revisar de dónde sale cada respuesta. El sistema busca pasajes en un corpus local, le pasa la evidencia a un modelo de lenguaje y devuelve una respuesta con citas. Puedo usarlo desde el navegador con Streamlit o desde la terminal.

## Qué puedo hacer

- Indexar una carpeta de PDFs. Docling extrae el texto y las tablas, y el índice conserva la página de cada fragmento.
- Consultar esos documentos desde Streamlit. La interfaz muestra la pregunta, la respuesta y los pasajes citados en la misma vista.
- Comparar dos modos sobre la misma pregunta. **Baseline** hace una búsqueda. **Corrective** comprueba si los pasajes bastan, puede buscar evidencia adicional y conserva una respuesta inicial cuando había una respuesta utilizable antes de volver a buscar.
- Revisar por qué el sistema se abstuvo y consultar detalles como los reintentos, el tiempo de respuesta y los tokens consumidos.

Una cita me permite inspeccionar el pasaje que usó el modelo. Si la respuesta depende de una cifra, una versión o un procedimiento, reviso también si el texto citado respalda ese dato concreto.

## Inicio rápido

Necesito Git, Python 3.11 o superior de 64 bits, mis propios PDFs y un peso GGUF. La configuración predeterminada busca **Qwen 2.5 7B Instruct Q4_K_M** en la raíz del repositorio. Para cargarlo en CPU, tomo como referencia unos **6 GB de RAM disponible**. La guía también explica cómo usar Qwen 2.5 3B en un equipo con menos memoria.

### Linux

```bash
git clone https://github.com/CarlosOM21/Self-RAG.git
cd Self-RAG
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

### Windows con PowerShell

```powershell
git clone https://github.com/CarlosOM21/Self-RAG.git
Set-Location Self-RAG
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

Después de [descargar el GGUF](docs/usage.md#2-descargar-el-modelo) y colocar los PDFs en `data/raw`, ejecuto estos comandos desde la raíz del proyecto. Los mismos comandos funcionan en Bash y PowerShell con el entorno virtual activado.

```text
evidencialocal doctor
evidencialocal index --input data/raw
python -m streamlit run src/evidencialocal/ui/streamlit_app.py --server.address 127.0.0.1
```

Abro `http://127.0.0.1:8501`, elijo **Baseline** o **Corrective** y escribo una pregunta que mis documentos puedan responder. Si prefiero la terminal, puedo consultar el mismo índice:

```text
evidencialocal ask -m baseline "¿Qué diferencia hay entre búsqueda y generación?"
evidencialocal ask -m corrective "¿Qué diferencia hay entre búsqueda y generación?" --show-context
```

El primer uso necesita acceso a Internet para obtener los pesos que falten, incluidos los de embeddings y los de Docling. Después, las búsquedas y las respuestas se procesan en el equipo con los archivos locales.

## Documentación

- [Arquitectura](docs/architecture.md) explica la indexación, los dos modos y la decisión de conservar o sustituir la respuesta candidata.
- [Guía de uso](docs/usage.md) cubre la instalación, la descarga del modelo, la indexación y la resolución de problemas en Windows y Linux.
