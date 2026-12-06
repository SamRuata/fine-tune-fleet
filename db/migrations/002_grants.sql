-- 002_grants.sql
--
-- Table privileges, stated explicitly.
--
-- 001 created the tables and their RLS policies but left privileges to
-- Supabase's default-privilege settings for new tables in `public`. Those
-- did not apply on this project, so every role was refused at the grant
-- check -- which happens BEFORE Postgres evaluates any row-level policy.
-- That is why even service_role, whose whole purpose is to bypass RLS, was
-- denied: it never got far enough for RLS to matter.
--
-- Grants and policies are two independent gates and both must pass:
--   grant without policy  -> query succeeds, returns zero rows
--   policy without grant  -> 42501 permission denied   <- what we hit
-- Writing both down keeps the schema reproducible rather than inherited.

-- ---------------------------------------------------------------------
-- service_role: the trusted server-side identity. Used by db/load.py,
-- the training scripts and the FastAPI service. Bypasses RLS, so this key
-- lives only in the local .env and in Render's environment variables --
-- never in Streamlit secrets, never in the browser.
-- ---------------------------------------------------------------------
grant usage on schema public to service_role;

grant select, insert, update, delete on public.documents   to service_role;
grant select, insert, update, delete on public.experiments to service_role;
grant select, insert, update, delete on public.predictions to service_role;

-- Needed if the id columns are serial rather than identity; harmless either way.
grant usage, select on all sequences in schema public to service_role;

-- ---------------------------------------------------------------------
-- anon: the public key the Streamlit tier carries. Read-only, and only
-- the leaderboard. The RLS policy from 001 still applies on top of this
-- grant, so the two together are what restrict it to `experiments`.
--
-- Deliberately NOT granted: `documents` (the corpus is not public) and
-- `predictions` (even hashed, the request log is not public).
-- ---------------------------------------------------------------------
grant usage on schema public to anon;
grant select on public.experiments to anon;

-- ---------------------------------------------------------------------
-- authenticated: nothing. This product has no end-user accounts, so the
-- role exists but is never used. Leaving it ungranted means a future
-- mistake that authenticates a user still grants them no data access.
-- ---------------------------------------------------------------------