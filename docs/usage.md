# Guía de uso de EvidenciaLocal

Uso EvidenciaLocal desde la raíz de `Self-RAG`. Así, la terminal y Streamlit comparten el archivo `.env` y las rutas relativas del índice. El flujo es crear el entorno, descargar un modelo, indexar mis documentos y consultar.

## 1. Instalar el proyecto

### Linux

Compruebo que `python3` sea la versión 3.11 o superior. Si mi distribución separa el entorno virtual del paquete principal de Python, instalo también su paquete de `venv`.

```bash
git clone https://github.com/CarlosOM21/Self-RAG.git
cd Self-RAG
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Si `pip` compila `llama-cpp-python` desde código fuente, necesito un compilador de C y C++. En Debian o Ubuntu, el paquete `build-essential` proporciona las herramientas básicas. Para otras distribuciones, consulto las instrucciones de compilación de llama.cpp para Python. [Instalación de llama-cpp-python](https://github.com/abetlen/llama-cpp-python#installation)

### Windows con PowerShell

En este ejemplo uso Python 3.11 de 64 bits. Si tengo otra versión compatible, sustituyo `py -3.11` por esa versión. Si Windows impide ejecutar el script de activación, puedo invocar directamente el Python del entorno.

```powershell
git clone https://github.com/CarlosOM21/Self-RAG.git
Set-Location Self-RAG
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

Sin activar el entorno:

```powershell
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\evidencialocal.exe doctor
```

Si la instalación indica que faltan `nmake` o un compilador C/C++, reviso las instrucciones de Windows de `llama-cpp-python` e instalo las herramientas de compilación correspondientes. [Notas de instalación para Windows](https://github.com/abetlen/llama-cpp-python#windows-notes)

La opción `-e` instala el proyecto en modo editable. Si ya tengo un entorno con los paquetes instalados, volver a ejecutar el comando reutiliza las dependencias que satisfacen los requisitos. Los pesos del modelo se descargan por separado.

## 2. Descargar el modelo

Uso el peso **Qwen 2.5 7B Instruct Q4_K_M** como configuración predeterminada. El archivo de esta distribución GGUF ocupa aproximadamente 4,68 GB. Lo guardo con el nombre que espera el proyecto, `qwen2.5-7b-instruct-q4_k_m.gguf`. [Archivo GGUF](https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/blob/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf)

**Linux**

```bash
curl --fail --location --output qwen2.5-7b-instruct-q4_k_m.gguf https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf
ls -lh qwen2.5-7b-instruct-q4_k_m.gguf
```

**Windows con PowerShell**

```powershell
curl.exe --fail --location --output qwen2.5-7b-instruct-q4_k_m.gguf https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf
Get-Item .\qwen2.5-7b-instruct-q4_k_m.gguf
```

### Usar un GGUF que ya tengo

Puedo usar un archivo en otra carpeta o un **Qwen 2.5 3B Instruct Q4_K_M**. Con el peso 3B, una configuración que utilicé en CPU fue la siguiente. Creo un archivo `.env` en la raíz si aún no existe y adapto la ruta al peso que guardé. [Qwen 2.5 3B Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF)

```dotenv
LLAMA_CPP__MODEL_PATH=qwen2.5-3b-instruct-q4_k_m.gguf
LLAMA_CPP__N_CTX=4096
LLAMA_CPP__N_THREADS=4
LLAMA_CPP__N_BATCH=96
LLAMA_CPP__MAX_TOKENS=256
```

En Windows puedo usar una ruta absoluta con barras normales, por ejemplo `LLAMA_CPP__MODEL_PATH=D:/modelos/qwen2.5-3b-instruct-q4_k_m.gguf`. Las rutas relativas del GGUF se resuelven desde la raíz del proyecto cuando uso la instalación editable.

## 3. Diagnosticar e indexar mis documentos

Creo `data/raw` y copio allí los PDFs con los que quiero trabajar. También puedo apuntar `--input` a una carpeta que ya existe.

**Linux**

```bash
mkdir -p data/raw
evidencialocal doctor
evidencialocal index --input data/raw
```

**Windows con PowerShell**

```powershell
New-Item -ItemType Directory -Force -Path data/raw | Out-Null
evidencialocal doctor
evidencialocal index --input data/raw
```

`doctor` comprueba la presencia del GGUF, el entorno y los almacenes. También carga el modelo de embeddings. Una alerta de memoria indica que conviene comprobar los recursos disponibles, especialmente con 7B. El diagnóstico confirma que el GGUF existe. La primera pregunta comprueba además que la biblioteca nativa puede cargarlo.

Docling procesa el PDF y convierte las páginas a Markdown para conservar la estructura útil, incluidas las tablas. El OCR está desactivado. Si un PDF es solo imagen, primero necesito una versión con texto reconocible. Durante el primer uso, los modelos de embeddings y Docling pueden descargar recursos a sus cachés locales.

Puedo repetir `index` al agregar documentos. Los archivos idénticos se reconocen por su contenido. Si necesito sustituir la colección por una versión reconstruida, uso `evidencialocal index --input data/raw --force-reindex`. Ese comando borra el índice anterior y lo crea de nuevo a partir de la carpeta indicada. Antes de usarlo compruebo que esa carpeta contenga todos los PDFs que quiero conservar en la colección.

## 4. Preguntar desde el navegador

Con el entorno virtual activo, ejecuto este comando en Bash o PowerShell:

```text
python -m streamlit run src/evidencialocal/ui/streamlit_app.py --server.address 127.0.0.1
```

1. Abro `http://127.0.0.1:8501`.
2. Elijo **Baseline** para una búsqueda o **Corrective** para permitir una revisión con evidencia adicional.
3. Escribo la pregunta y la envío con **Enter** o con el botón del campo.
4. Abro **Fuentes citadas** en la respuesta para leer el pasaje y ver la página. En **Detalles de la consulta** puedo inspeccionar los reintentos y el motivo de las críticas.

La vista conserva las consultas durante la sesión. Cada pregunta se resuelve de forma independiente con el índice, así que escribo explícitamente las referencias que necesito, como el nombre del documento, una entidad o una fecha. Para incorporar PDFs uso el comando `index` de la sección anterior.

Si el puerto 8501 está ocupado, agrego `--server.port 8502` y abro `http://127.0.0.1:8502`. Pulso **Ctrl+C** en la terminal para cerrar Streamlit.

## 5. Consultar desde la terminal

Estos comandos funcionan en Linux y en PowerShell con el entorno activado.

```text
evidencialocal ask -m baseline "¿Cuál es la idea principal del documento?"
evidencialocal ask -m corrective "¿Cuál es la idea principal del documento?" --show-context
```

Cuando comparo modos, hago exactamente la misma pregunta con el mismo índice. `--show-context` permite revisar lo recuperado en cada ronda. Una abstención puede indicar que el corpus no contiene la evidencia, que la búsqueda no la encontró o que la respuesta no produjo una cita válida.

## 6. Compartir configuración entre la web y la terminal

Uso `.env` para los ajustes que deben coincidir entre ambos. Las variables de entorno del proceso tienen prioridad sobre el archivo `.env`. La CLI también acepta `--config` para usar un YAML como base, con las variables de entorno y `.env` por encima. Streamlit lee los valores predeterminados y el entorno, incluido `.env`.

Por ejemplo, para consultar un índice en otras rutas y activar el reordenamiento de pasajes complementarios, agrego:

```dotenv
CHROMA__PERSIST_DIRECTORY=data/chroma
SQLITE__DATABASE_PATH=data/sqlite/metadata.db
CORRECTIVE__RERANK_CONTEXT=true
```

Reinicio Streamlit después de cambiar el modelo, las rutas o los ajustes de recuperación. Si cambio el modelo de embeddings o la forma de dividir documentos, uso una colección nueva o reconstruyo el índice correspondiente.

## 7. Si algo falla

| Síntoma | Qué reviso |
|---|---|
| `doctor` no encuentra el GGUF | Compruebo el nombre, la ubicación y el tamaño del archivo. Si está fuera del repositorio, defino la ruta absoluta en `.env`. |
| En Windows, llama.cpp falla con `0xc000001d` al iniciar el backend | Compruebo que la compilación de `llama-cpp-python` sea compatible con el procesador. Cambiar de 7B a 3B reduce memoria, pero un backend incompatible puede fallar antes de leer cualquiera de los dos pesos. |
| La interfaz se abre pero no recupera pasajes | Ejecuto `index` y compruebo que Streamlit y la CLI se iniciaron desde la raíz y usan las mismas rutas de ChromaDB y SQLite. |
| Un PDF se indexa sin texto útil | Verifico que tenga una capa de texto. En documentos escaneados, preparo una versión con OCR y vuelvo a indexar. |
| Corrective tarda más que Baseline | Reviso las rondas y los tokens en **Detalles de la consulta**. Corrective puede hacer crítica, más búsquedas y una comparación de respuestas. |
| El primer uso no puede cargar embeddings o Docling | Compruebo la conexión mientras se descargan los recursos iniciales y que mi usuario pueda escribir en las cachés. |
