-- 003_latency_numeric.sql
--
-- latency_ms was declared integer in 001. The service measures with
-- time.time() and reports fractions of a millisecond, so every insert was
-- rejected with 22P02 and counted as a log_failure -- silently, because
-- logging is deliberately best-effort and must never fail a prediction.
--
-- Rounding in the application would have been the cheaper fix and the
-- wrong one: warm inference on a laptop is 17.9 ms, so whole milliseconds
-- discard about 6% of the quantity being measured, in precisely the
-- local-versus-Render comparison this project reports.

alter table public.predictions
  alter column latency_ms type numeric(10, 2)
  using latency_ms::numeric;