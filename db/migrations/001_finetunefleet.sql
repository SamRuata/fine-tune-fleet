-- 001_finetunefleet.sql
-- Data layer for FineTuneFleet, variant A: SMS spam classification,
-- distilbert-base-uncased fine-tuned against a zero-shot baseline.
--
-- The template's schema was not applied. It models a product that pretrains a
-- character Transformer on synthetic strings and stores the weights as base64
-- in Postgres; this product fine-tunes a real checkpoint on a public corpus
-- and keeps weights on disk. Three tables replace it, named as the brief
-- names them.

-- ---------------------------------------------------------------------------
-- documents: the training corpus, with its split label.
--
-- This is the published SMS Spam Collection, so the text lives here in full --
-- without it the fine-tune is not reproducible. A message a USER submits to
-- the deployed service is a different thing entirely and is only ever hashed.
-- ---------------------------------------------------------------------------
create table if not exists documents (
    id               bigint generated always as identity primary key,
    text             text    not null,
    label_or_summary text    not null,          -- 'ham' | 'spam' for variant A
    label            integer not null check (label in (0, 1)),
    split            text    not null check (split in ('train', 'validation', 'test')),
    n_chars          integer not null,
    n_words          integer not null,
    created_at       timestamptz not null default now()
);

create index if not exists idx_documents_split on documents (split);
create index if not exists idx_documents_label on documents (label);

-- ---------------------------------------------------------------------------
-- experiments: one row per Trainer run, plus one for the zero-shot baseline.
--
-- `headline_metric` is macro-F1, not accuracy: the corpus is about 13% spam,
-- so a model that answers "ham" every time scores 87% accurate and is
-- worthless. The columns the brief names are here; the rest exist so the
-- leaderboard can be read without re-running anything.
-- ---------------------------------------------------------------------------
create table if not exists experiments (
    id               bigint generated always as identity primary key,
    name             text    not null,
    base_model       text    not null,          -- 'zero_shot' for the baseline
    lr               double precision,
    batch_size       integer,
    epochs           integer,
    headline_metric  double precision not null, -- macro F1 on the test split
    duration_seconds double precision not null,

    -- Enough to defend the number without re-running the experiment.
    seed             integer,
    max_length       integer,
    accuracy         double precision,
    macro_f1         double precision,
    spam_precision   double precision,
    spam_recall      double precision,
    ci_low           double precision,          -- 95% bootstrap on the headline
    ci_high          double precision,
    n_train          integer,
    n_test           integer,
    confusion        jsonb,
    checkpoint_path  text,
    quantized        boolean not null default false,
    notes            text,
    created_at       timestamptz not null default now()
);

create index if not exists idx_experiments_metric
    on experiments (headline_metric desc);

-- ---------------------------------------------------------------------------
-- predictions: one row per served request.
--
-- `request_hash`, never the message. A user's SMS is the most private thing
-- this product touches -- it is somebody's text message -- and the only
-- reason to keep it would be convenience. Both model outputs are stored,
-- because a label plus a confidence reveals nothing about the words.
-- ---------------------------------------------------------------------------
create table if not exists predictions (
    id                     bigint generated always as identity primary key,
    request_hash           text    not null,
    fine_tuned_output      text    not null,
    fine_tuned_confidence  double precision,
    zero_shot_output       text,
    zero_shot_confidence   double precision,
    agree                  boolean,
    latency_ms             integer not null,
    served_by_experiment_id bigint not null
                            references experiments (id) on delete cascade,
    n_chars                integer,
    environment            text    not null default 'local',
    created_at             timestamptz not null default now()
);

create index if not exists idx_predictions_exp on predictions (served_by_experiment_id);
create index if not exists idx_predictions_time on predictions (created_at desc);

-- ---------------------------------------------------------------------------
-- RLS. The API writes with the service-role key, which bypasses it. The 6B
-- dashboard reads the leaderboard with the anon key and nothing else: a
-- prediction row carries no text, but it does carry a hash, and there is no
-- reason for a browser to enumerate them.
-- ---------------------------------------------------------------------------
alter table documents   enable row level security;
alter table experiments enable row level security;
alter table predictions enable row level security;

drop policy if exists "anon can read experiments" on experiments;
create policy "anon can read experiments"
    on experiments for select to anon using (true); 