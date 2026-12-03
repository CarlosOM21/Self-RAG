# Arquitectura de EvidenciaLocal

Organicé el proyecto en tres etapas: indexar documentos, recuperar evidencia y generar la respuesta. La CLI y Streamlit llegan al mismo pipeline. Así puedo hacer una consulta desde el navegador y revisar el mismo comportamiento desde la terminal.

```mermaid
flowchart TD
    PDF[Documentos PDF] --> Docling[Docling a Markdown por página]
    Docling --> Fragmentos[Fragmentos con UUID y página]
    Fragmentos --> E5[Modelo de embeddings E5]
    E5 --> Chroma[(ChromaDB)]
    Fragmentos --> SQLite[(SQLite)]
    UI[Streamlit o CLI] --> Pregunta[Pregunta y modo]
    Pregunta --> Buscar[Búsqueda vectorial inicial]
    Chroma --> Buscar
    Buscar --> Baseline[Baseline genera con el contexto inicial]
    Buscar --> Corrective[Corrective critica y puede volver a buscar]
    Corrective --> Decidir[Conservar la candidata o aceptar la revisión]
    Baseline --> Respuesta[Respuesta y citas o abstención]
    Decidir --> Respuesta
    Respuesta --> SQLite
```

## 1. Cómo preparo el índice

El indexador calcula un hash del PDF para identificar contenido que ya procesó. Docling convierte el documento y exporta Markdown por página. Guardo la numeración física desde 1 y activo el reconocimiento de estructura de tablas. El OCR está desactivado, así que los escaneos requieren texto reconocible antes de la indexación.

Divido cada página con el tokenizador del modelo de embeddings. El tamaño y el solapamiento se pueden configurar. Mantengo los offsets de texto del fragmento para conservar elementos como saltos de línea y tablas Markdown. A cada fragmento le asigno un UUID y lo relaciono con el nombre del documento y la página.

[El procesador de documentos](../src/evidencialocal/retrieval/document_processor.py) prepara el texto y los fragmentos. [El indexador](../src/evidencialocal/pipeline/indexer.py) coordina su registro y comprueba la compatibilidad del manifiesto con la configuración.

| Almacén | Qué guardo | Para qué lo uso |
|---|---|---|
| **ChromaDB** | Texto, vector y metadatos de cada fragmento | Buscar pasajes similares a la pregunta y recuperar su texto. |
| **SQLite** | Documentos, páginas, metadatos, manifiesto, trazas y resultados registrados | Ubicar una cita, revisar una corrida o consultar el estado de la indexación. |

Uso `intfloat/multilingual-e5-small` para representar documentos y preguntas. El modelo distingue los prefijos de pasaje y consulta. ChromaDB ordena los candidatos por similitud del vector. Cambiar el modelo de embeddings o el esquema de segmentación supone reconstruir el índice asociado.

## 2. Qué comparten Baseline y Corrective

Ambos empiezan con la pregunta original y la misma búsqueda vectorial. `top_k` fija cuántos resultados solicita el recuperador. El límite de contexto decide cuántos fragmentos de esa recuperación entran al pipeline de generación. Por ejemplo, con una recuperación de cinco y un límite de cuatro, cuatro fragmentos llegan a la etapa de selección de evidencia.

Antes de redactar, el cliente numera extractos de los fragmentos y pide al modelo que elija evidencia útil. Combina esa selección con una prioridad léxica de fuentes. Después suministra al generador el texto de los pasajes seleccionados, con los extractos pertinentes resaltados cuando están disponibles. Qwen 2.5 se ejecuta localmente mediante `llama-cpp-python`. El mismo GGUF participa en la crítica y en la comparación de respuestas.

### Baseline

Una vez obtenido el contexto inicial, genero una respuesta, valido sus citas y guardo la corrida. Si la búsqueda está vacía o el modelo no entrega una respuesta con cita válida, devuelvo una abstención. Este modo permite ver cuánto puede responder el sistema con una sola recuperación.

### Corrective

Este modo examina primero si los fragmentos alcanzan para responder. La crítica indica si el contexto es suficiente, qué aspecto falta y qué consulta podría encontrarlo. Si dice que la evidencia basta pero a la vez propone una búsqueda o enumera aspectos faltantes, trato el contexto como insuficiente.

El cambio principal fue **conservar una candidata antes de repetir la búsqueda**. Si la primera crítica considera que falta evidencia y quedan reintentos, el sistema genera una respuesta con el contexto inicial. Si esa generación produce una respuesta sin abstención, guarda temporalmente su texto, citas y contexto.

El recuperador usa la consulta reformulada para traer resultados nuevos. Pide una lista más amplia y descarta los UUID de rondas anteriores. Si la reformulación no aporta fragmentos nuevos, puede volver a intentar con la pregunta original. El selector combina las rondas respetando el límite de contexto. Con el reordenamiento opcional activado, el sistema puede priorizar fuentes complementarias, por ejemplo cuando un pasaje menciona el título de otro. Cuando detecta ese vínculo en el contexto seleccionado, la generación final puede conservar todos esos fragmentos.

El bucle termina cuando la crítica acepta el contexto, cuando se agotan los reintentos o cuando dejan de aparecer fragmentos nuevos. Entonces el sistema genera una respuesta final a la **pregunta original**. Las reformulaciones se usan durante la recuperación.

| Situación al decidir | Qué devuelve el pipeline |
|---|---|
| La crítica inicial acepta el contexto | La generación hecha con ese contexto. |
| Hay candidata y la revisión es distinta, válida y aprobada | La respuesta revisada y su contexto. |
| Hay candidata y la revisión se abstiene, repite el texto o el comparador no la aprueba | La candidata con las citas y el contexto que tenía originalmente. |
| Hubo reintentos y no se obtuvo una candidata | El resultado de la generación final, que puede ser una abstención. |

Para aceptar una revisión, el comparador recibe los dos textos y los pasajes que cita cada uno. Su instrucción es aprobar cuando la revisión corrige un dato erróneo o completa un aspecto necesario con respaldo. El código requiere `improved: true` y un motivo no vacío. La decisión sigue siendo una estimación del modelo. Puedo comprobarla al leer los pasajes citados y los motivos que quedaron en el registro.

[Pipeline RAG](../src/evidencialocal/pipeline/rag_pipeline.py) · [Recuperador](../src/evidencialocal/retrieval/retriever.py) · [Cliente llama.cpp](../src/evidencialocal/llm/llama_client.py)

## 3. Cómo valido respuestas y guardo trazas

El cliente espera un objeto JSON con estos campos:

```json
{
  "answer": "La respuesta a la pregunta.",
  "citations": ["c931e3c1-b7fb-4cf1-9ff7-56057fd15537"],
  "abstained": false,
  "abstention_reason": null
}
```

Valido el formato y acepto citas que correspondan a los pasajes que recibió el generador. Si se agotan los reintentos de formato o la respuesta no conserva citas válidas, registro el motivo de la abstención. La comprobación de un UUID verifica su procedencia. El respaldo de una afirmación se comprueba leyendo el texto del pasaje.

La respuesta conserva el modo, la pregunta y sus citas. La traza de SQLite registra las rondas de recuperación, críticas, latencia y tokens. Los resultados de evaluación también guardan el contexto asociado a la respuesta elegida. Si queda la candidata inicial, se conserva la asociación con su contexto. Las rondas adicionales se pueden inspeccionar en la traza.

## 4. Cómo se conectan la CLI y Streamlit

La CLI indexa PDFs, revisa el entorno y consulta el pipeline. Streamlit ofrece un selector de modo, una caja de preguntas y un historial de sesión con las fuentes debajo de cada respuesta. Cada consulta crea una petición nueva con la pregunta y el modo. La recuperación usa la configuración efectiva del proyecto.

En la instalación por defecto, ChromaDB utiliza `data/chroma` y SQLite `data/sqlite/metadata.db`. El GGUF predeterminado es Qwen 2.5 7B Instruct Q4_K_M. Puedo elegir otro peso y otras rutas en `.env`. Así la CLI y Streamlit pueden compartirlos cuando se ejecutan desde la misma carpeta. Los índices, los documentos locales y los pesos se guardan fuera del control de versiones. [Configuración y puesta en marcha en Windows y Linux](usage.md)
