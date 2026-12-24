CREATE SCHEMA IF NOT EXISTS workflow;

CREATE TABLE IF NOT EXISTS fields (
    id          integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name        text NOT NULL,
    hint        text NOT NULL DEFAULT '',
    owner       text NOT NULL CHECK (owner IN ('document', 'clinic', 'patient')),
    type        text NOT NULL CHECK (type IN ('varchar', 'integer', 'decimal', 'date', 'phone', 'email')),
    role        text NOT NULL DEFAULT '' CHECK (role IN ('', 'identify', 'newest')),
    multiple    boolean NOT NULL DEFAULT false,
    active      boolean NOT NULL DEFAULT true,
    created_at  timestamptz NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX IF NOT EXISTS fields_name ON fields (owner, lower(name));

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

CREATE TABLE IF NOT EXISTS mentions (
    id           integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id  integer NOT NULL REFERENCES documents ON DELETE CASCADE,
    owner        text NOT NULL CHECK (owner IN ('clinic', 'patient')),
    clinic_id    integer REFERENCES clinics,
    patient_id   integer REFERENCES patients,
    status       text CHECK (status IN ('matched', 'created', 'review', 'unidentified', 'confirmed')),
    CHECK (owner = 'patient' AND status IS NOT NULL OR owner = 'clinic' AND patient_id IS NULL AND status IS NULL)
);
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
