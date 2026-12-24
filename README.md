# OCR IR

A web application that turns scanned medical documents into text, tables and patient data.
The pages are read only by your own multimodal LLM: no Tesseract, no PDF text layer and no
cloud services.

**Version 1.1.0**

## Features

- **Text and tables** from PDFs and images, including handwriting. Tables are split into cells.
- **Custom fields.** The system knows no fields in advance: an administrator creates the ones to
  extract.
- **Several clinics and patients** in one document. Every patient is assigned to their clinic.
- **Matching** against the records already in PostgreSQL. Doubtful cases are decided by a person.
- **Review at every step.** Everything can be corrected, and a document is stored in the database
  only after the last approval.
- **Nothing is lost.** Unfinished documents survive a page reload and a restart of the application.
- **Queue.** Documents are processed in the background, two at a time by default; the rest wait.
- **Export** to `.txt` and `.json`.

The user interface is in Ukrainian.

## How it works

```mermaid
flowchart LR
    A[File] --> B[1. IR extraction]
    B --> C[2. Clinic extraction]
    C --> D[3. Patient extraction]
    D --> E[4. Clinic matching]
    E --> F[5. Patient matching]
    F --> G[(PostgreSQL)]
```

IR stands for intermediate representation: the full text and tables of a document.

| Step | What happens | Uses the model |
|---|---|---|
| 1. IR extraction | Reads the text and tables of every page | yes |
| 2. Clinic extraction | Finds the clinic fields in the approved text | yes |
| 3. Patient extraction | Finds the patient fields, each patient's clinic and the fields of the document itself | yes |
| 4. Clinic matching | Compares the clinics with the database | no |
| 5. Patient matching | Compares the patients with the database; the document is stored after approval | no |

Every step has a status:

| Status | Color | Meaning |
|---|---|---|
| Pending | grey | not started yet |
| In progress | blue | running |
| Waiting for review | yellow | waiting for Approve |
| Completed | green | approved |

**Approve** starts the next step. If you correct a step that was already approved, it waits for
Approve again and the following steps go back to Pending.

All five steps are one LangGraph graph. It stops at every review with `interrupt()` and continues
from the same place after Approve. Its state is kept in PostgreSQL, one thread per document.

### Background processing

```mermaid
flowchart LR
    P[Page] <--> A[app: FastAPI]
    A -- task --> R[(Redis)]
    R --> W[worker: Celery]
    W -- events --> R
    W <--> M[Model]
    W <--> D[(PostgreSQL)]
```

- Every start or Approve puts a Celery task into the queue in Redis. The worker runs the graph up to
  the next review and sends its progress back through Redis.
- The pipeline code is synchronous. A worker process handles one document at a time and reads up to
  two of its pages in parallel threads.
- Stop ends the process that works on the document. The pages read so far are kept.
- If the worker dies, the document continues by itself within about a minute, at most three times.

## Tech stack

Python, FastAPI, Celery, Redis, LangGraph, Pydantic, OpenCV, pypdfium2, PostgreSQL, and plain HTML and JavaScript
without a framework. The model is connected through an OpenAI-compatible API.

## Run with Docker

Docker runs the application, the Celery worker and scheduler, Redis and PostgreSQL. The model stays on its own server.

1. Copy `.env.example` to `.env` and fill in `LLM_API_KEY`, `LLM_MODEL` and `POSTGRES_PASSWORD`.
2. Start everything:

```bash
docker compose up -d --build
```

3. Open http://localhost:8765.

| Task | Command |
|---|---|
| Stop, the data stays | `docker compose down` |
| Apply changes in the code or `.env` | `docker compose up -d --build` |
| Logs | `docker compose logs -f app worker` |
| Back up the database | `docker compose exec db pg_dump -U ocr_ir -Fc -f /tmp/ocr_ir.dump ocr_ir`, then `docker compose cp db:/tmp/ocr_ir.dump .` |

- By default the container looks for the model on port 8080 of the host, for example behind an SSH
  tunnel. For another address set `DOCKER_LLM_BASE_URL` in `.env`. `LLM_BASE_URL`, `DATABASE_URL`
  and `REDIS_URL` are used only without Docker.
- On Linux an SSH tunnel must also listen on the Docker network, not only on `127.0.0.1`.
- The data lives in the volumes `ocr-ir_database`, `ocr-ir_files` and `ocr-ir_queue`. `docker compose down -v`
  deletes them.
- `POSTGRES_PASSWORD` is applied only when the database is created for the first time.

## Installation without Docker

On Linux and macOS only: Celery cannot stop a running task on Windows, so use Docker there.

Requirements:

- Python 3.13
- PostgreSQL (developed with version 18)
- Redis (developed with version 8)
- a server with an OpenAI-compatible API and a model that can read images

```bash
git clone git@github.com:Marrowski/ocr-ir.git
cd ocr-ir
python -m venv .venv
```

```bash
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
```

Create an empty database:

```bash
createdb -U postgres ocr_ir
```

Fill in `.env` and start the three parts, each in its own terminal. The tables are created
automatically.

```bash
.venv/bin/python app.py
.venv/bin/celery -A tasks worker --concurrency=2
.venv/bin/celery -A tasks beat
```

Open http://localhost:8765.

## Configuration

| Variable | Required | Description |
|---|---|---|
| `LLM_BASE_URL` | yes | API address, for example `http://localhost:8080/v1` |
| `LLM_MODEL` | no | Name of the model on the server. Defaults to `strata` |
| `LLM_API_KEY` | if the server needs one | Access key |
| `LLM_CA_CERT` | no | CA file, if the server uses HTTPS with its own certificate |
| `DATABASE_URL` | yes | PostgreSQL connection string. Docker sets it itself |
| `REDIS_URL` | no | Redis with the queue. Defaults to `redis://127.0.0.1:6379/0` |
| `ADMIN_PASSWORD` | no | Password for changing fields. Without it the fields page is open |
| `WORK_DIR` | no | Folder for uploaded files. Defaults to `work/` |
| `HOST` | no | Address the server listens on. Defaults to `127.0.0.1` |
| `POSTGRES_PASSWORD` | with Docker | Password of the database in Docker |
| `DOCKER_LLM_BASE_URL` | no | API address as seen from the container. Defaults to `http://host.docker.internal:8080/v1` |
| `DOCUMENTS_AT_ONCE` | no | How many documents are processed at the same time with Docker. Defaults to `2` |
| `APP_PORT` | no | Port of the application with Docker. Defaults to `8765` |

`.env` holds secrets and is not part of the repository.

## Usage

### 1. Create the fields

On http://localhost:8765/admin the administrator describes what to look for in documents:

| Setting | Description |
|---|---|
| Name | What the field is called in the system |
| Hint | What documents call it. The model sees this text |
| Owner | The document, the clinic or the patient |
| Type | `varchar`, `integer`, `decimal`, `date`, `phone` or `email` |
| Recognize by this field | Whether the field is used for matching |
| Several values | A new value is added to the earlier ones instead of replacing them |

These fields are enough to start:

| Name | Owner | Type | Recognize by it |
|---|---|---|---|
| Clinic name | clinic | `varchar` | yes |
| First name | patient | `varchar` | yes |
| Last name | patient | `varchar` | yes |
| Date of birth | patient | `date` | yes |

Without clinic fields, steps 2 and 4 pass by themselves and patients cannot be assigned to a clinic.

### 2. Upload a document

PDF, PNG, JPG, WebP, TIFF, BMP and GIF are supported. Press «Почати» (Start) and review the result
of every step. The text, table cells and extracted values can be edited in place.

The start page lists the documents in progress, so you can return to any of them later.

### 3. Browse the patients

http://localhost:8765/patients lists the patients with their clinics, documents and earlier values.
You can search by any patient data or by clinic.

## Matching rules

A `varchar` field without digits that is marked for recognition is treated as a name. The other
marked fields (date, number, phone, email) are treated as proof.

- **Found:** the name and at least one proof agree, and nothing contradicts them.
- **A person decides:** only the name agrees, only part of the data agrees, or something contradicts.
- **New patient:** nobody similar is in the database.

A different phone or email is not a contradiction; a different date of birth is. For a clinic, an
equal name is enough.

## Project structure

| File | Purpose |
|---|---|
| `app.py` | Web server and API |
| `pipeline.py` | Reading and extraction graphs, prompts and validation of the model's answers |
| `workflow.py` | One LangGraph graph for all five steps, with a pause for every review |
| `tasks.py` | Celery application: tasks and schedule |
| `jobs.py` | Running a document: queue state, progress events, stop and recovery |
| `engine.py` | Database connections and the stored state of the graph |
| `storage.py` | Uploaded files on disk |
| `ruling.py` | Finds lines, cells and arrows in tables |
| `matching.py` | Matching rules |
| `db.py` | PostgreSQL access |
| `schema.sql` | Database tables, applied at every start |
| `static/` | Application pages |
| `Dockerfile`, `compose.yaml` | Application image and its start together with the worker, Redis and PostgreSQL |

The database has no columns for particular fields. Every value is a row in `facts`, together with
its field and the document it came from. The state of the graph is kept in a separate schema, `workflow`. The `mentions` table links a document to its clinics and
patients, and a patient to a clinic.

## JSON format

```json
{
  "name": "document.pdf",
  "documents": [
    {
      "title": "...",
      "fields": [{ "name": "...", "value": "...", "page": 1 }],
      "clinics": [{ "fields": [] }],
      "patients": [{ "clinic": 0, "fields": [] }],
      "pages": [{ "page": 1, "complete": true, "blocks": [] }]
    }
  ]
}
```

- `clinic` is the index of the clinic in `clinics`, starting at 0, or `null`.
- A page block is either `{"type": "text", "text"}` or
  `{"type": "table", "title", "columns", "rows", "inherited"}`.
- `inherited` lists the cells whose values were filled in from a drawn line or arrow.
- `[x]` marks a chosen option, `[illegible]` marks text that could not be read.

## Privacy and limitations

- Document pages are sent only to the server in `LLM_BASE_URL`.
- An uploaded file is kept in `work/` and the state of its graph in the database. Both are deleted
  an hour after the document is stored, or after 7 days without changes. The text and the extracted
  data of stored documents stay in the database.
- Progress events with the recognized text stay in Redis for 10 minutes after a step ends.
- The application is reachable only from the same computer, also with Docker, and has no user accounts, so do not expose it to a
  network without a secured proxy.
- A value that does not appear in the document's text is rejected, but the model can still misread
  handwriting. Check important data against the original.
- One file is treated as one document. To split a file into several documents, set
  `SPLIT_FILES = True` in `pipeline.py`.
