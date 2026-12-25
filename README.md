# OCR IR

A web application that turns scanned medical documents into text, tables and patient data.
The pages are read only by your own multimodal LLM: no Tesseract, no PDF text layer and no
cloud services.

**Version 1.4.0**

## Features

- **Text and tables** from PDFs and images, including handwriting. Tables are split into cells.
- **Custom fields.** The system knows no fields in advance: an administrator creates the ones to
  extract.
- **Several clinics and patients** in one document. Every patient is assigned to their clinic.
- **Specimens.** Finds oocytes, embryos, sperm and fetuses, and assigns each one to its patient.
- **Anything else.** An administrator describes other data, such as a cycle, lab results or medication,
  as groups of fields, and they are extracted too.
- **Matching** against the records already in PostgreSQL. Doubtful cases are decided by a person.
- **Review at every step.** Everything can be corrected, and a document is stored in the database
  only after the last approval.
- **Nothing is lost.** Unfinished documents survive a page reload and a restart of the application.
- **Queue.** Documents are processed in the background, two at a time by default; the rest wait. The queue survives a
  crash of any part and of the whole machine.
- **Export** to `.txt` and `.json`.

The user interface is in Ukrainian.

## How it works

```mermaid
flowchart LR
    A[File] --> B[1. IR extraction]
    B --> C[2. Clinic extraction]
    C --> D[3. Patient extraction]
    D --> E[4. Specimen extraction]
    E --> F[5. Extraction of other data]
    F --> G[6. Clinic matching]
    G --> H[7. Patient matching]
    H --> I[(PostgreSQL)]
```

IR stands for intermediate representation: the full text and tables of a document.

| Step | What happens | Uses the model |
|---|---|---|
| 1. IR extraction | Reads the text and tables of every page. A page with two dense columns of text is cut into pieces, column by column, and every piece is read enlarged. If a piece came back with fewer lines than are printed, it is read again by halves | yes |
| 2. Clinic extraction | Finds the clinic fields in the approved text | yes |
| 3. Patient extraction | Finds the patient fields, each patient's clinic and the fields of the document itself | yes |
| 4. Specimen extraction | Lists every oocyte, embryo, sperm sample and fetus page by page, then finds the patient and the fields of each one | yes |
| 5. Extraction of other data | Finds the groups of fields created by the administrator, one group at a time; passes by itself if there are none | yes |
| 6. Clinic matching | Compares the clinics with the database | no |
| 7. Patient matching | Compares the patients with the database; the document is stored after approval | no |

Every step has a status:

| Status | Color | Meaning |
|---|---|---|
| Pending | grey | not started yet |
| In progress | blue | running |
| Waiting for review | yellow | waiting for Approve |
| У черзі | grey | another document of the same patient goes first |
| Completed | green | approved |

**Approve** starts the next step. If you correct a step that was already approved, it waits for
Approve again and the following steps go back to Pending.

All seven steps are one LangGraph graph. It stops at every review with `interrupt()` and continues
from the same place after Approve. Its state is kept in PostgreSQL, one thread per document.

### Background processing

```mermaid
flowchart LR
    P[Page] <--> A[app: FastAPI]
    A -- task --> R[(RabbitMQ)]
    R --> W[worker: Celery]
    W <--> M[Model]
    W -- state, progress --> D[(PostgreSQL)]
    D --> A
```

- Every start or Approve puts a Celery task into the queue in RabbitMQ. The worker runs the
  graph up to the next review and writes its progress to PostgreSQL, where the page reads it.
- The pipeline code is synchronous. A worker process handles one document at a time and reads up to
  two of its pages in parallel threads.
- There are two queues. `documents` holds the steps that ask the model and is served by `worker`.
  `quick` holds matching and saving and is served by the `quick` container, so an approval of the last
  steps never waits for a long reading of another document.
- Stop ends the process that works on the document. The pages read so far are kept.
- The queue is durable: it is a quorum queue on disk with persistent messages, and RabbitMQ confirms
  every task before the page is told that it has started. A task leaves the queue only after its work
  is done, so when a worker dies, RabbitMQ hands the task to another one.
- PostgreSQL also remembers every task. If the queue itself is lost, the scheduler fills it again.
- After a crash a document continues from the last page read, at most three times.

## Tech stack

Python, FastAPI, Celery, RabbitMQ, LangGraph, Pydantic, OpenCV, pypdfium2, PostgreSQL, and plain HTML and JavaScript
without a framework. The model is connected through an OpenAI-compatible API.

## Run with Docker

Docker runs the application, the Celery worker and scheduler, RabbitMQ and PostgreSQL. The model stays on its own server.

1. Copy `.env.example` to `.env` and fill in `LLM_API_KEY`, `LLM_MODEL`, `POSTGRES_PASSWORD` and
   `RABBITMQ_PASSWORD`.
2. Start everything:

```bash
docker compose up -d --build
```

3. Open http://localhost:8765.

| Task | Command |
|---|---|
| Stop, the data stays | `docker compose down` |
| Apply changes in the code or `.env` | `docker compose up -d --build` |
| Logs | `docker compose logs -f app worker quick` |
| Back up the database | `docker compose exec db pg_dump -U ocr_ir -Fc -f /tmp/ocr_ir.dump ocr_ir`, then `docker compose cp db:/tmp/ocr_ir.dump .` |

- By default the container looks for the model on port 8080 of the host, for example behind an SSH
  tunnel. For another address set `DOCKER_LLM_BASE_URL` in `.env`. `LLM_BASE_URL`, `DATABASE_URL`
  and `BROKER_URL` are used only without Docker.
- If the model is reachable only over SSH, Docker can open the tunnel itself and reopen it after a
  break. Uncomment the `TUNNEL_*` block in `.env`, including `COMPOSE_PROFILES` and
  `DOCKER_LLM_BASE_URL`. The key must have no passphrase and be allowed on the server, and
  `known_hosts` must already contain the server. `docker compose logs tunnel` tells why a tunnel
  does not open.
- On Linux an SSH tunnel opened by hand must also listen on the Docker network, not only on `127.0.0.1`.
- The data lives in the volumes `ocr-ir_database`, `ocr-ir_files` and `ocr-ir_broker`. `docker compose down -v`
  deletes them.
- `POSTGRES_PASSWORD` and `RABBITMQ_PASSWORD` are applied only when their volumes are created for the
  first time.

## Installation without Docker

On Linux and macOS only: Celery cannot stop a running task on Windows, so use Docker there.

Requirements:

- Python 3.13
- PostgreSQL (developed with version 18)
- RabbitMQ (developed with version 4), with `consumer_timeout` longer than your longest document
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
| `BROKER_URL` | no | RabbitMQ with the queue. Defaults to `amqp://guest:guest@127.0.0.1:5672//` |
| `ADMIN_PASSWORD` | no | Password for changing fields. Without it the fields page is open |
| `WORK_DIR` | no | Folder for uploaded files. Defaults to `work/` |
| `HOST` | no | Address the server listens on. Defaults to `127.0.0.1` |
| `POSTGRES_PASSWORD` | with Docker | Password of the database in Docker |
| `RABBITMQ_PASSWORD` | with Docker | Password of the queue in Docker, letters and digits only |
| `COMPOSE_PROFILES` | no | `tunnel` turns on the SSH tunnel in Docker |
| `TUNNEL_SSH` | with the tunnel | SSH server, `user@host` |
| `TUNNEL_TARGET` | no | Address of the model as seen on that server. Defaults to `127.0.0.1:8080` |
| `TUNNEL_KEY`, `TUNNEL_KNOWN_HOSTS` | with the tunnel | Paths to the private key and to `known_hosts` |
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
| Owner | The document, the clinic, the patient, the specimen or a group |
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

The kind of a specimen, its patient and its page are found without any fields. Add fields such as a
number, a grade or a day of development with the owner *specimen* to extract more.

Without clinic fields, steps 2 and 6 pass by themselves and patients cannot be assigned to a clinic.

#### Groups for all other data

Data that belong to neither the clinic, the patient nor a specimen go into groups. Create a group on the
same page, then add fields to it:

| Setting | Description |
|---|---|
| Name | What the group is called in the system |
| Hint | What kind of data it is and what documents call it. The model sees this text |
| Many records | Off: one record per patient, such as a cycle. On: every row of a table or list is a record, such as lab results |

The model looks for each group separately, so every group adds at least one request per document. If a table
is too long for one answer, the document is divided and the parts are joined. Data that no field describes
are not extracted; they stay only in the text of the document.

A field that already has stored values cannot be moved to another group: disable it and create a new one.

In a group with many records per document the system looks for lines of the text that look like the found
records but gave none, and asks the model about those lines once more.

#### Reference list of a group

A group with many records can have a list of correct values, for example every gene of a panel with its disease.
Press "Додати довідник" next to the group on `/admin` and paste the list or choose a CSV file. The first line
holds names of the group's fields, the field to check comes first:

```csv
Gene;Disease
CFTR;Cystic fibrosis
HBB;Beta-hemoglobinopathies
```

Semicolons, commas and tabs are accepted as separators. In step 5 every record is compared with the list by all its columns. A record that
does not match is marked, with the most similar line of the list if one stands out and a button that takes it.
Lines of the list that were not found in the document are shown too, if at least half of the list was found.
The system never replaces a value by itself, and the list is not sent to the model.

### 2. Upload a document

PDF, PNG, JPG, WebP, TIFF, BMP and GIF are supported. Press «Почати» (Start) and review the result
of every step. The text, table cells and extracted values can be edited in place.

Several files can be added at once. The start page lists all documents with their patient, step and
state, updates itself, filters them (waiting for you, in progress, in the queue of a patient, stored) and starts all new ones
with one button. Click a document to open it.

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

### Several documents of one patient at the same time

Documents of one patient are processed in turn. Reading and the extraction of the clinic and the patient
(steps 1–3) run in parallel, because the patient is not known before that. When step 3 is approved, the
document joins the queue of its patient, and only the first one in the queue goes on to step 4.

- The others wait and show which documents are ahead of them. When the first one is stored or deleted, or
  returned to steps 1–3, the next one goes on by itself.
- The order is the order in which step 3 was approved.
- Patients are compared by the matching rules above, so a misread name or a missing date of birth also puts
  a document in the queue. A document with several patients waits for each of them. The same file waits too.
- A document whose patient is unknown does not wait.

As a safeguard the comparison is repeated at the moment of saving, for example when a stored document is
corrected at the last step. If a similar patient has appeared, nothing is stored and a person confirms the choice again.

### The same file twice

A file is recognised by its content, whatever its name, and is one document in the database. When it is
uploaded again, the page offers to open the existing one or to process it once more. If it is processed
again, the last step shows what differs from the stored data, and nothing is replaced until a person
confirms it.

### The same specimen in several documents

Specimens of one patient are one record in `specimens` when their kind and all their data are equal.
If any value differs, or is missing in one of the documents, they stay separate. The patient page lists
them next to each other with their documents. A specimen without any data is never joined.

### The same record of a group in several documents

The patient page shows equal records of a group once, with all their documents. Records that differ in any
value are separate rows; nothing is overwritten.

## Project structure

| File | Purpose |
|---|---|
| `app.py` | Web server and API |
| `pipeline.py` | Reading and extraction graphs, prompts and validation of the model's answers |
| `core/` | Reusable building blocks that know nothing about documents, see below |
| `steps.py` | The seven steps: what each one does, accepts and checks |
| `workflow.py` | The steps joined into one flow, and its state for the page |
| `tasks.py` | Celery application: tasks and schedule |
| `jobs.py` | Running a document: queue state, progress events, stop and recovery |
| `turns.py` | The queue of documents of one patient |
| `engine.py` | Database connections and the stored state of the graph |
| `storage.py` | Uploaded files on disk |
| `ruling.py` | Finds lines, cells and arrows in tables |
| `columns.py` | Finds dense columns of text on a page and divides them into pieces to read |
| `matching.py` | Matching rules |
| `db.py` | PostgreSQL access |
| `schema.sql` | Database tables, applied at every start |
| `static/` | Application pages |
| `Dockerfile`, `compose.yaml` | Application image and its start together with the worker, RabbitMQ and PostgreSQL |

The database has no columns for particular fields. Every value is a row in `facts`, together with
its field and the document it came from. The state of the graph is kept in a separate schema, `workflow`. The `mentions` table links a document to its clinics,
patients and specimens, a patient to a clinic, and a specimen or a record of a group to a patient. Groups are rows of `field_groups`. Rows of `mentions` that mean
the same specimen share one `specimen_id`.

### Steps with a review

`core/` holds what every step has in common:

| File | Purpose |
|---|---|
| `core/step.py` | `Step`, the base class of a step |
| `core/flow.py` | `Flow` joins steps into one LangGraph graph: work, pause for a person, corrections, approval, repeat, errors, return to an earlier step |
| `core/llm.py` | `ask` sends a question to the model, checks the answer with a Pydantic schema and asks again if it is wrong |
| `core/state.py`, `core/errors.py` | Shared state and exceptions |

A step defines only what is special about it:

| Member | Purpose |
|---|---|
| `run` | The work itself; required. Raise `Failed` to show an error instead of a result |
| `accepts`, `check` | Which corrections a person may send, and their validation |
| `confirm` | Raise `Refused` if the step cannot be approved yet |
| `nothing_to_review` | Skip the pause when there is nothing to look at |
| `restart` | What to drop before the step runs again |
| `commit_node`, `commit` | Work after the approval, such as saving to the database. Raise `Outdated` to send a person back to a review with fresh data |
| `in_turn`, `may_start` | The step starts only when `may_start` allows it; until then the document waits |
| `slow` | `True` if the step asks the model, so that it goes to the queue for long work |

To add a step, write a subclass of `DocumentStep` in `steps.py`, or reuse `ExtractStep` or
`MatchStep`, and put it into `ALL`. New results also need a key in `State` and in `RESULTS`, and the
page needs a panel for the step in `static/index.html`. Do not rename the steps or their nodes while
documents are in progress: the stored state refers to them.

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
      "specimens": [{ "kind": "embryo", "patient": 0, "page": 1, "fields": [] }],
      "groups": [{ "name": "...", "entries": [{ "patient": 0, "page": 1, "fields": [] }] }],
      "pages": [{ "page": 1, "complete": true, "blocks": [] }]
    }
  ]
}
```

- `clinic` is the index of the clinic in `clinics`, starting at 0, or `null`.
- `kind` is `oocyte`, `embryo`, `sperm` or `fetus`; `patient` is the index in `patients`, or `null`.
- A page block is either `{"type": "text", "text"}` or
  `{"type": "table", "title", "columns", "rows", "inherited"}`.
- `inherited` lists the cells whose values were filled in from a drawn line or arrow. A horizontal line
  with nothing written after it to the end of the row means that nothing more was done: its cells stay
  empty.
- `[x]` marks a chosen option, `[illegible]` marks text that could not be read.

## Privacy and limitations

- Document pages are sent only to the server in `LLM_BASE_URL`.
- An uploaded file is kept in `work/` and the state of its graph in the database. Both are deleted
  an hour after the document is stored, or after 7 days without changes. The text and the extracted
  data of stored documents stay in the database.
- Progress events with the recognized text stay in the database for 10 to 20 minutes after a step
  ends.
- The application is reachable only from the same computer, also with Docker, and has no user accounts, so do not expose it to a
  network without a secured proxy.
- A value that does not appear in the document's text is rejected, but the model can still misread
  handwriting. Check important data against the original.
- One file is treated as one document. To split a file into several documents, set
  `SPLIT_FILES = True` in `pipeline.py`.
