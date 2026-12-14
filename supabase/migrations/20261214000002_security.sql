-- Roles, grants and row level security.
-- The API connects as rag_api. The password is set outside migrations:
--   alter role rag_api with login password '<from your secret manager>';
do $$ begin
  if not exists (select 1 from pg_roles where rolname = 'rag_api') then
    create role rag_api nologin noinherit;
  end if;
end $$;

create function public.is_admin() returns boolean
language sql stable security definer set search_path = '' as $$
  select exists (select 1 from public.profiles p where p.id = (select auth.uid()) and p.role = 'admin')
$$;

alter table public.profiles    enable row level security;
alter table public.documents   enable row level security;
alter table public.chunks      enable row level security;
alter table public.ingest_jobs enable row level security;

revoke all on public.profiles, public.documents, public.chunks, public.ingest_jobs from public, anon, authenticated;
revoke execute on function public.match_chunks, public.claim_ingest_job from public, anon, authenticated;

-- Browser sessions (Supabase client) may only read their own rows, read-only.
grant select on public.documents, public.profiles to authenticated;
create policy documents_select_own on public.documents for select to authenticated
  using (owner_id = (select auth.uid()) or public.is_admin());
create policy profiles_select_own on public.profiles for select to authenticated
  using (id = (select auth.uid()));

-- The API role: RLS applies to it too. Each request runs
--   select set_config('app.user_id', '<verified jwt sub>', true)
-- inside its transaction, so even a query bug cannot cross users.
grant usage on schema public, extensions to rag_api;  -- extensions: pgvector operators
alter role rag_api set search_path = public, extensions;
grant select, insert, update, delete on public.documents, public.chunks, public.ingest_jobs to rag_api;
grant select on public.profiles to rag_api;
grant execute on function public.match_chunks, public.claim_ingest_job to rag_api;

create function public.app_user() returns uuid language sql stable as $$
  select nullif(current_setting('app.user_id', true), '')::uuid $$;
grant execute on function public.app_user() to rag_api;

create policy documents_api on public.documents for all to rag_api
  using (owner_id = public.app_user()) with check (owner_id = public.app_user());
create policy chunks_api on public.chunks for all to rag_api
  using (owner_id = public.app_user()) with check (owner_id = public.app_user());
-- Ingest workers act on behalf of the system, not one user: they set app.user_id to
-- the document owner after claiming a job, and read the job row through the claim function.
create policy ingest_jobs_api on public.ingest_jobs for all to rag_api using (true) with check (true);
create policy profiles_api on public.profiles for select to rag_api using (id = public.app_user());
