# EvidenciaLocal

EvidenciaLocal es un sistema **RAG local** para consultar documentos y revisar los pasajes que respaldan cada respuesta. Combina búsqueda semántica en un corpus propio con un modelo de lenguaje ejecutado en el equipo. Se puede utilizar desde una interfaz web en Streamlit o desde la terminal.

El proyecto implementa dos modos sobre el mismo índice. **Baseline** responde con la primera búsqueda. **Corrective** revisa si la evidencia alcanza, puede buscar información adicional y decide si conserva una respuesta candidata o acepta una revisión. El bucle correctivo está inspirado en Self-RAG y se implementa con instrucciones al modelo local.

## Por qué usar EvidenciaLocal

- **Control del corpus.** La búsqueda se hace sobre los documentos que se incorporan al índice local.
- **Respuestas verificables.** Cada cita remite a un fragmento identificable. La interfaz permite abrir el pasaje y ver el documento y la página cuando están disponibles.
- **Abstención explícita.** Si faltan pasajes o la generación queda sin citas válidas, el sistema puede indicar que la evidencia es insuficiente.
- **Comparación de estrategias.** Los dos modos comparten el índice y la búsqueda inicial. Las trazas permiten revisar los reintentos, las críticas, la latencia y los tokens de cada consulta.
- **Ejecución local.** La indexación, las búsquedas y la inferencia se ejecutan en el equipo. La instalación y la primera carga de los modelos pueden requerir conexión para descargar las dependencias y los pesos.

Una cita identifica el pasaje que usó el modelo. Si una respuesta depende de una cifra, una versión o un paso de un procedimiento, el pasaje permite comprobar si respalda ese dato concreto.

## Cómo funciona

### Del PDF al índice

1. **Docling** convierte cada PDF a Markdown por página y conserva la estructura de las tablas que reconoce. El OCR está desactivado, de modo que los documentos escaneados necesitan una versión con texto reconocible.
2. El texto se divide en fragmentos por tokens, con solapamiento para dar continuidad a los pasajes que cruzan el límite entre dos fragmentos. Cada uno recibe un UUID y mantiene su vínculo con el documento y la página.
3. **Multilingual E5 Small** genera un vector de 384 dimensiones por fragmento. **ChromaDB** guarda el texto y los vectores para comparar cada pregunta con el corpus. **SQLite** guarda los metadatos del índice, las trazas y los resultados registrados.

### De la pregunta a la respuesta

| Modo | Recuperación | Respuesta |
|---|---|---|
| **Baseline** | Busca los fragmentos más similares a la pregunta una vez. | Selecciona evidencia dentro del contexto inicial y genera una respuesta con citas o una abstención. |
| **Corrective** | Examina si el contexto inicial cubre lo pedido. Si falta algo, puede reformular la consulta y ampliar la búsqueda hasta el límite de reintentos. | Puede conservar una candidata inicial mientras busca más evidencia. Acepta una revisión si el comparador identifica una corrección o un dato necesario respaldado por sus citas. |

Cuando se activa el reordenamiento de contexto, el recuperador correctivo intenta conservar fuentes iniciales útiles y pasajes complementarios de distintas rondas. Los fragmentos ya recuperados se deduplican por UUID. La generación responde siempre a la pregunta original, incluso cuando la búsqueda usa una reformulación.

El modelo devuelve una salida estructurada con el texto, los identificadores de las citas y el estado de abstención. El programa valida el formato y comprueba que los identificadores correspondan a los pasajes suministrados. Los juicios de suficiencia y de mejora siguen dependiendo del modelo. Una búsqueda adicional puede aportar evidencia y también elevar la latencia y el consumo de tokens.

## Instalación y puesta en marcha

Se necesita **Git**, **Python 3.11 o superior de 64 bits**, una carpeta de PDFs y un peso GGUF compatible. El perfil predeterminado busca **Qwen 2.5 7B Instruct Q4_K_M** en la raíz del repositorio. Para ejecutarlo en CPU, el diagnóstico usa como referencia unos **6 GB de RAM disponible**. La guía de uso incluye un perfil de **Qwen 2.5 3B** para equipos con menos memoria.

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

### Indexar y consultar

Después de [descargar el GGUF](docs/usage.md#2-descargar-el-modelo), se colocan los PDFs en `data/raw` o se proporciona la ruta del corpus a `index`. Los siguientes comandos se ejecutan desde la raíz del repositorio y funcionan en ambos sistemas con el entorno virtual activo.

```text
evidencialocal doctor
evidencialocal index --input data/raw
python -m streamlit run src/evidencialocal/ui/streamlit_app.py --server.address 127.0.0.1
```

En el navegador, la interfaz queda disponible en `http://127.0.0.1:8501`. El selector permite cambiar entre **Baseline** y **Corrective**. Las fuentes citadas se despliegan debajo de cada respuesta. El historial visible dura lo que dura la sesión y cada pregunta se procesa de forma independiente.

La terminal permite consultar el mismo índice y ver los fragmentos recuperados en cada ronda.

```text
evidencialocal ask -m baseline "¿Cuál es la idea principal del documento?"
evidencialocal ask -m corrective "¿Cuál es la idea principal del documento?" --show-context
```

## Configuración

La aplicación toma los valores predeterminados y los ajustes de `.env` y del entorno. La CLI también acepta `--config` para usar un YAML como base. El orden de prioridad es **valores predeterminados → YAML si se proporciona → `.env` → variables del proceso**. Ejecutar la terminal y Streamlit desde la misma carpeta facilita que compartan el modelo y el índice.

| Parámetro | Valor predeterminado | Para qué sirve |
|---|---|---|
| Modelo generador | Qwen 2.5 7B Instruct Q4_K_M | Genera respuestas, evalúa el contexto y compara revisiones. |
| Embeddings | `intfloat/multilingual-e5-small`, 384 dimensiones | Representa las preguntas y los fragmentos para la búsqueda por similitud. |
| Ventana del modelo (`n_ctx`) | 8.192 tokens | Capacidad configurada para procesar el prompt y la generación. |
| Tamaño y solapamiento | 512 y 50 tokens | Controlan cómo se divide el texto durante la indexación. |
| Recuperación inicial (`top_k`) | 5 candidatos | Determina cuántos resultados pide la primera búsqueda. |
| Límite de contexto | 8 fragmentos | Limita los pasajes seleccionados por el pipeline, incluidas las rondas adicionales. |
| Reintentos correctivos | 2 | Acota el número de búsquedas después de revisar el contexto. |
| Máximo de salida | 512 tokens | Acota la longitud de la generación del modelo. |
| Semilla base | 42 | Fija la semilla inicial de inferencia para comparar corridas. |

En la implementación actual, la selección de evidencia, la generación de respuestas y el comparador usan **temperatura 0,0**. La crítica tiene su propio ajuste, que también empieza en **0,0**. El YAML conserva una temperatura general de `0.1` para las llamadas que usan el valor de configuración.

Los valores se pueden consultar en [`configs/default.yaml`](configs/default.yaml). [`.env.example`](.env.example) reúne los nombres de las variables de entorno. Por ejemplo, el reordenamiento correctivo de fuentes complementarias se activa con `CORRECTIVE__RERANK_CONTEXT=true`. Si se cambia el modelo de embeddings o la segmentación, se debe usar un índice nuevo o reconstruir la colección.

El índice vectorial se guarda por defecto en `data/chroma` y la base de metadatos y trazas en `data/sqlite/metadata.db`. Las variables `CHROMA__PERSIST_DIRECTORY` y `SQLITE__DATABASE_PATH` permiten usar otro índice desde la web y la terminal.

### Perfil usado en la evaluación local

Las tandas locales utilizaron **Qwen 2.5 3B Instruct Q4_K_M**, una ventana de **4.096 tokens**, hasta **4 fragmentos** en el contexto inicial y un máximo habitual de **256 tokens de salida**. SQuAD v2 en español utilizó fragmentos de **512 tokens** con **50 de solapamiento**. HotpotQA y TechQA-RAG-Eval utilizaron **256 tokens** con **40 de solapamiento**.

El diseño evaluó los dos modos sobre las mismas preguntas. En las preguntas de recuperación difícil, la selección comprobó antes de generar que parte o toda la evidencia de referencia quedaba fuera del contexto inicial. Esto permite estudiar por separado si la búsqueda adicional recupera evidencia y si la respuesta la aprovecha. El índice histórico de SQuAD se preparó con PDFium. Los dos bancos externos aportaron los textos directamente. La comparación mide el comportamiento de los modos de consulta en esos índices.

## Estructura del repositorio

```text
Self-RAG/
├── configs/default.yaml          # Configuración de referencia
├── docs/
│   ├── architecture.md          # Diseño, contratos y persistencia
│   └── usage.md                 # Instalación y uso en Linux y Windows
└── src/evidencialocal/
    ├── cli/                     # Indexación, consultas y evaluación
    ├── config/                  # Carga y validación de la configuración
    ├── core/                    # Modelos de datos y excepciones
    ├── embeddings/              # Representaciones de preguntas y pasajes
    ├── llm/                     # Generación, crítica y comparación
    ├── metadata/                # Persistencia en SQLite
    ├── pipeline/                # Indexador y flujo Baseline/Corrective
    ├── retrieval/               # Procesamiento de PDFs y recuperación
    ├── ui/                      # Aplicación Streamlit
    └── vectorstore/             # Índice local en ChromaDB
```

Los pesos, los documentos locales, los índices, las bases SQLite y los resultados experimentales se guardan fuera del control de versiones.

## Documentación

- [Arquitectura](docs/architecture.md) explica cómo se indexan los documentos, cómo se validan las citas y cuándo se conserva la respuesta candidata.
- [Guía de uso](docs/usage.md) cubre la instalación en Windows y Linux, la descarga del modelo, la indexación, las consultas y la resolución de problemas.
