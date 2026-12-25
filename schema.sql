CREATE SCHEMA IF NOT EXISTS workflow;

CREATE TABLE IF NOT EXISTS workflow.jobs (
    upload    text PRIMARY KEY,
    run       text NOT NULL,
    state     text NOT NULL CHECK (state IN ('queued', 'running', 'correcting')),
    step      text,
    timed     boolean NOT NULL DEFAULT false,
    moved     boolean NOT NULL DEFAULT false,
    attempts  integer NOT NULL DEFAULT 0,
    started   double precision,
    sent      double precision NOT NULL,
    tokens    jsonb,
    times     jsonb,
    body      jsonb
);

CREATE TABLE IF NOT EXISTS workflow.events (
    id      bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    upload  text NOT NULL,
    run     text NOT NULL,
    kind    text NOT NULL,
    line    text NOT NULL,
    at      timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS events_run ON workflow.events (run, id);

CREATE TABLE IF NOT EXISTS workflow.turns (
    place      bigint GENERATED ALWAYS AS IDENTITY,
    upload     text PRIMARY KEY,
    file_hash  text NOT NULL,
    step       text NOT NULL,
    people     jsonb NOT NULL,
    waiting    boolean NOT NULL DEFAULT false
);

CREATE TABLE IF NOT EXISTS fields (
    id          integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name        text NOT NULL,
    hint        text NOT NULL DEFAULT '',
    owner       text NOT NULL CHECK (owner IN ('document', 'clinic', 'patient', 'specimen')),
    type        text NOT NULL CHECK (type IN ('varchar', 'integer', 'decimal', 'date', 'phone', 'email')),
    role        text NOT NULL DEFAULT '' CHECK (role IN ('', 'identify', 'newest')),
    multiple    boolean NOT NULL DEFAULT false,
    active      boolean NOT NULL DEFAULT true,
    created_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS patients (
    id          integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    created_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS clinics (
    id          integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    created_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS documents (
    id           integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    file_hash    text NOT NULL,
    file_name    text NOT NULL,
    first_sheet  integer NOT NULL,
    last_sheet   integer NOT NULL,
    title        text NOT NULL,
    content      jsonb NOT NULL,
    created_at   timestamptz NOT NULL DEFAULT now(),
    UNIQUE (file_hash, first_sheet, last_sheet)
);

ALTER TABLE documents ADD COLUMN IF NOT EXISTS upload text;
ALTER TABLE documents ADD COLUMN IF NOT EXISTS saved_at timestamptz NOT NULL DEFAULT now();

CREATE TABLE IF NOT EXISTS mentions (
    id           integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id  integer NOT NULL REFERENCES documents ON DELETE CASCADE,
    owner        text NOT NULL CHECK (owner IN ('clinic', 'patient')),
    clinic_id    integer REFERENCES clinics,
    patient_id   integer REFERENCES patients,
    status       text CHECK (status IN ('matched', 'created', 'review', 'unidentified', 'confirmed')),
    CHECK (owner = 'patient' AND status IS NOT NULL OR owner = 'clinic' AND patient_id IS NULL AND status IS NULL)
);
ALTER TABLE mentions ADD COLUMN IF NOT EXISTS parent_id integer REFERENCES mentions ON DELETE CASCADE;
ALTER TABLE mentions ADD COLUMN IF NOT EXISTS kind text;
ALTER TABLE mentions ADD COLUMN IF NOT EXISTS page integer;

CREATE TABLE IF NOT EXISTS specimens (
    id          integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    created_at  timestamptz NOT NULL DEFAULT now()
);
ALTER TABLE mentions ADD COLUMN IF NOT EXISTS specimen_id integer REFERENCES specimens;
CREATE INDEX IF NOT EXISTS mentions_specimen ON mentions (specimen_id);
CREATE INDEX IF NOT EXISTS mentions_parent ON mentions (parent_id);

DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_constraint WHERE conname = 'mentions_kind_check' AND conrelid = 'mentions'::regclass) THEN
        ALTER TABLE fields DROP CONSTRAINT fields_owner_check;
        ALTER TABLE fields ADD CONSTRAINT fields_owner_check CHECK (owner IN ('document', 'clinic', 'patient', 'specimen'));
        ALTER TABLE mentions DROP CONSTRAINT mentions_owner_check, DROP CONSTRAINT mentions_check;
        ALTER TABLE mentions ADD CONSTRAINT mentions_owner_check CHECK (owner IN ('clinic', 'patient', 'specimen'));
        ALTER TABLE mentions ADD CONSTRAINT mentions_check CHECK ((owner = 'patient') = (status IS NOT NULL) AND (owner = 'patient' OR patient_id IS NULL));
        ALTER TABLE mentions ADD CONSTRAINT mentions_kind_check CHECK (
            (owner = 'specimen') = (kind IS NOT NULL) AND (kind IS NULL OR kind IN ('oocyte', 'embryo', 'sperm', 'fetus')) AND (owner = 'specimen' OR parent_id IS NULL)
        );
    END IF;
END $$;

CREATE TABLE IF NOT EXISTS field_groups (
    id          integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name        text NOT NULL,
    hint        text NOT NULL DEFAULT '',
    multiple    boolean NOT NULL DEFAULT false,
    created_at  timestamptz NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX IF NOT EXISTS field_groups_name ON field_groups (lower(name));
ALTER TABLE fields ADD COLUMN IF NOT EXISTS group_id integer REFERENCES field_groups;
ALTER TABLE mentions ADD COLUMN IF NOT EXISTS group_id integer REFERENCES field_groups ON DELETE CASCADE;
ALTER TABLE field_groups ADD COLUMN IF NOT EXISTS reference jsonb;
DROP INDEX IF EXISTS fields_name;
CREATE UNIQUE INDEX IF NOT EXISTS fields_name_in_group ON fields (owner, coalesce(group_id, 0), lower(name));

DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_constraint WHERE conname = 'mentions_group_check' AND conrelid = 'mentions'::regclass) THEN
        ALTER TABLE fields DROP CONSTRAINT fields_owner_check;
        ALTER TABLE fields ADD CONSTRAINT fields_owner_check CHECK (owner IN ('document', 'clinic', 'patient', 'specimen', 'group'));
        ALTER TABLE fields ADD CONSTRAINT fields_group_check CHECK ((owner = 'group') = (group_id IS NOT NULL));
        ALTER TABLE mentions DROP CONSTRAINT mentions_owner_check, DROP CONSTRAINT mentions_kind_check;
        ALTER TABLE mentions ADD CONSTRAINT mentions_owner_check CHECK (owner IN ('clinic', 'patient', 'specimen', 'group'));
        ALTER TABLE mentions ADD CONSTRAINT mentions_kind_check CHECK (
            (owner = 'specimen') = (kind IS NOT NULL) AND (kind IS NULL OR kind IN ('oocyte', 'embryo', 'sperm', 'fetus')) AND (owner IN ('specimen', 'group') OR parent_id IS NULL)
        );
        ALTER TABLE mentions ADD CONSTRAINT mentions_group_check CHECK ((owner = 'group') = (group_id IS NOT NULL));
    END IF;
END $$;
CREATE INDEX IF NOT EXISTS mentions_document ON mentions (document_id);
CREATE INDEX IF NOT EXISTS mentions_patient ON mentions (patient_id);
CREATE INDEX IF NOT EXISTS mentions_clinic ON mentions (clinic_id);

CREATE TABLE IF NOT EXISTS facts (
    id           integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id  integer NOT NULL REFERENCES documents ON DELETE CASCADE,
    field_id     integer NOT NULL REFERENCES fields ON DELETE CASCADE,
    value        text NOT NULL,
    page         integer,
    key          text NOT NULL
);
ALTER TABLE facts ADD COLUMN IF NOT EXISTS mention_id integer REFERENCES mentions ON DELETE CASCADE;
CREATE INDEX IF NOT EXISTS facts_mention ON facts (mention_id);
CREATE INDEX IF NOT EXISTS facts_document ON facts (document_id);
CREATE INDEX IF NOT EXISTS facts_key ON facts (field_id, key);

DO $$
BEGIN
    IF EXISTS (SELECT FROM information_schema.columns WHERE table_schema = current_schema() AND table_name = 'documents' AND column_name = 'patient_id') THEN
        INSERT INTO mentions (document_id, owner, clinic_id)
            SELECT id, 'clinic', clinic_id FROM documents d WHERE clinic_id IS NOT NULL
            OR EXISTS (SELECT FROM facts f JOIN fields g ON g.id = f.field_id WHERE f.document_id = d.id AND g.owner = 'clinic');
        INSERT INTO mentions (document_id, owner, clinic_id, patient_id, status) SELECT id, 'patient', clinic_id, patient_id, status FROM documents;
        UPDATE facts f SET mention_id = m.id FROM mentions m, fields g
            WHERE m.document_id = f.document_id AND g.id = f.field_id AND m.owner = g.owner;
        ALTER TABLE documents DROP COLUMN patient_id, DROP COLUMN clinic_id, DROP COLUMN status;
    END IF;
END $$;
