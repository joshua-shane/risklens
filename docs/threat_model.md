# Threat model (summary)

**Asset:** payment decisions + their audit trail; feature store integrity;
analyst workflow availability.

**Trust boundaries**

1. *API callers* — authenticated by `X-API-Key` (env-provisioned, never
   committed), rate-limited by per-key token buckets. Input fully validated by
   Pydantic (types, ranges, enums).
2. *Redis* — assumed internal. Feature keys carry an `rl:` prefix and TTLs, so
   an attacker able to write Redis can skew features but not forge audit rows
   (leaf hashes cover the decision payload only, and roots are re-verifiable
   from Postgres).
3. *PostgreSQL* — audit log is append-only *by convention* at the app layer.
   The Merkle chain makes direct DB tampering detectable: payload edits break
   the leaf hash, consistent forgeries break the checkpoint root, deletions
   break sequence contiguity and the size commitment. Store checkpoint roots
   off-box (WORM/S3-object-lock) for stronger guarantees.
4. *Model supply chain* — model artifacts are loaded from a pinned path;
   metadata (thresholds, feature names) ships with the model. In production,
   sign artifacts and verify hashes at boot.

**Attacker goals & mitigations**

- *Fraudster evading detection:* velocity caps + hard amount rules block even
  when the model misses; new-device and odd-hour features are always computed.
- *Insider rewriting a decision:* audit leaf covers decision, score, reasons;
  verifier CLI detects edits/deletions; decisions table and audit_log are
  separate rows so a DBA edit breaks the root.
- *Replay/abuse of the API:* idempotency keys make replays cheap and
  detectable; rate limiting stops brute enumeration.
- *Prompt/data poisoning of retraining:* only authenticated analyst actions
  enter the feedback loop; labels are auditable per actor.

**Out of scope (demo):** network policy, secrets rotation, SSO, multi-tenant
isolation, PII handling (system uses synthetic identities only).
