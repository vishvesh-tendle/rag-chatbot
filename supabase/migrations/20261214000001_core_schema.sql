-- Core schema: tables, indexes, retrieval function, job queue.
-- Embeddings are 1536-dimensional (OpenAI text-embedding-3-small).
create extension if not exists vector with schema extensions;
create extension if not exists pgcrypto with schema extensions;

create type public.document_status as enum ('queued', 'processing', 'ready', 'failed');

create table public.profiles (
  id         uuid primary key references auth.users (id) on delete cascade,
  role       text not null default 'member' check (role in ('member', 'admin')),
  created_at timestamptz not null default now()
);

create table public.documents (
  id              uuid primary key default gen_random_uuid(),
  owner_id        uuid not null references auth.users (id) on delete cascade,
  filename        text not null check (char_length(filename) between 1 and 255),
  storage_path    text not null unique,
  file_type       text not null check (file_type in ('pdf', 'txt', 'md', 'csv', 'docx')),
  status          public.document_status not null default 'queued',
  error           text,
  chunk_count     integer not null default 0 check (chunk_count >= 0),
  chunk_size      integer check (chunk_size > 0),
  chunk_overlap   integer check (chunk_overlap >= 0),
  embedding_model text not null,
  created_at      timestamptz not null default now(),
  updated_at      timestamptz not null default now(),
  check (chunk_size is null or chunk_overlap is null or chunk_overlap < chunk_size),
  unique (id, owner_id)
);
create index documents_owner_created_idx on public.documents (owner_id, created_at desc);

create table public.chunks (
  id           uuid primary key default gen_random_uuid(),
  document_id  uuid not null,
  owner_id     uuid not null references auth.users (id) on delete cascade,
  chunk_index  integer not null check (chunk_index >= 0),
  content      text not null,
  metadata     jsonb not null default '{}'::jsonb,
  embedding    extensions.vector(1536) not null,
  created_at   timestamptz not null default now(),
  unique (document_id, chunk_index),
  -- the chunk's owner must be the document's owner; the database enforces it, not the app
  foreign key (document_id, owner_id) references public.documents (id, owner_id) on delete cascade
);
create index chunks_embedding_hnsw on public.chunks
  using hnsw (embedding extensions.vector_cosine_ops);
create index chunks_owner_idx on public.chunks (owner_id);
create index chunks_metadata_gin on public.chunks using gin (metadata jsonb_path_ops);

create table public.ingest_jobs (
  id           bigint generated always as identity primary key,
  document_id  uuid not null unique references public.documents (id) on delete cascade,
  state        text not null default 'queued' check (state in ('queued', 'running', 'done', 'failed')),
  attempts     integer not null default 0,
  locked_until timestamptz,
  last_error   text,
  created_at   timestamptz not null default now(),
  updated_at   timestamptz not null default now()
);
create index ingest_jobs_open_idx on public.ingest_jobs (state, locked_until)
  where state in ('queued', 'running');

create function public.touch_updated_at() returns trigger language plpgsql as $$
begin new.updated_at = now(); return new; end $$;
create trigger documents_touch before update on public.documents
  for each row execute function public.touch_updated_at();
create trigger ingest_jobs_touch before update on public.ingest_jobs
  for each row execute function public.touch_updated_at();

-- New sign-ups get a member profile.
create function public.handle_new_user() returns trigger
language plpgsql security definer set search_path = '' as $$
begin
  insert into public.profiles (id) values (new.id) on conflict do nothing;
  return new;
end $$;
create trigger on_auth_user_created after insert on auth.users
  for each row execute function public.handle_new_user();

-- Same semantics as the Chroma search: similarity = 1 - cosine distance, Top-K, threshold,
-- equality metadata filter. The filter is a bound jsonb parameter, never interpolated SQL.
create function public.match_chunks(
  p_owner     uuid,
  p_query     extensions.vector(1536),
  p_k         integer default 3,
  p_threshold double precision default -1.0,
  p_filter    jsonb default '{}'::jsonb
) returns table (
  id uuid, document_id uuid, content text, metadata jsonb, similarity double precision
)
language sql stable set search_path = public, extensions as $$
  select c.id, c.document_id, c.content, c.metadata,
         1 - (c.embedding <=> p_query) as similarity
  from public.chunks c
  where c.owner_id = p_owner
    and c.metadata @> p_filter
    and 1 - (c.embedding <=> p_query) >= p_threshold
  order by c.embedding <=> p_query
  limit least(greatest(p_k, 1), 50)
$$;

-- Lease-based queue claim: safe with several workers, recovers jobs whose worker died.
create function public.claim_ingest_job(p_lease interval default interval '10 minutes')
returns setof public.ingest_jobs language sql set search_path = public as $$
  update public.ingest_jobs j
     set state = 'running', attempts = j.attempts + 1, locked_until = now() + p_lease
   where j.id = (
     select id from public.ingest_jobs
      where (state = 'queued' or (state = 'running' and locked_until < now())) and attempts < 5
      order by id for update skip locked limit 1)
  returning j.*
$$;
