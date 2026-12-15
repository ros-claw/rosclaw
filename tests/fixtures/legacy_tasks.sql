-- Minimal snapshot for reading pre-1.5 tasks contracts in tests.
CREATE TABLE IF NOT EXISTS action_txns (
    txn_id TEXT PRIMARY KEY,
    idempotency_key TEXT NOT NULL UNIQUE,
    request_hash TEXT NOT NULL,
    pi_session_id TEXT NOT NULL,
    mission_id TEXT NOT NULL,
    context_lease_id TEXT NOT NULL,
    context_revision INTEGER NOT NULL,
    body_hash TEXT NOT NULL,
    mode TEXT NOT NULL,
    capability_id TEXT NOT NULL,
    arguments_hash TEXT NOT NULL,
    risk_tier TEXT NOT NULL,
    approval_id TEXT NOT NULL DEFAULT '',
    display_hash TEXT NOT NULL DEFAULT '',
    grant_id TEXT NOT NULL DEFAULT '',
    action_id TEXT NOT NULL DEFAULT '',
    receipt_id TEXT NOT NULL DEFAULT '',
    state TEXT NOT NULL,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    completed_at TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_action_txns_mission
    ON action_txns (mission_id, state);
CREATE INDEX IF NOT EXISTS idx_action_txns_approval
    ON action_txns (approval_id);
CREATE TABLE IF NOT EXISTS artifacts (
  artifact_id TEXT PRIMARY KEY,
  task_id TEXT NOT NULL,
  path TEXT NOT NULL,
  media_type TEXT NOT NULL,
  sha256 TEXT NOT NULL,
  size_bytes INTEGER NOT NULL,
  producer_operation_id TEXT,
  metadata_json TEXT NOT NULL DEFAULT '{}',
  created_at TEXT NOT NULL
, producer TEXT NOT NULL DEFAULT 'model:tool', revision INTEGER NOT NULL DEFAULT 1);
CREATE TABLE IF NOT EXISTS operations (
  operation_id TEXT PRIMARY KEY,
  task_id TEXT NOT NULL,
  attempt_id TEXT NOT NULL,
  kind TEXT NOT NULL,
  state TEXT NOT NULL,
  resumable INTEGER NOT NULL DEFAULT 0,
  checkpoint_json TEXT,
  started_at TEXT NOT NULL,
  heartbeat_at TEXT,
  ended_at TEXT,
  failure_code TEXT
, revision INTEGER, goal_id TEXT NOT NULL DEFAULT '', provider TEXT NOT NULL DEFAULT 'process', pid INTEGER NOT NULL DEFAULT 0, progress_json TEXT NOT NULL DEFAULT '', result_ref TEXT NOT NULL DEFAULT '', cancel_reason TEXT NOT NULL DEFAULT '', exitcode_path TEXT NOT NULL DEFAULT '');
CREATE TABLE IF NOT EXISTS task_events (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  task_id TEXT NOT NULL,
  session_ref TEXT,
  attempt_id TEXT,
  operation_id TEXT,
  event_type TEXT NOT NULL,
  payload_json TEXT NOT NULL,
  created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS task_outcomes (
    outcome_id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    revision INTEGER NOT NULL,
    outcome_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(task_id, revision)
);
CREATE TABLE IF NOT EXISTS task_repairs (
    repair_id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    revision INTEGER NOT NULL,
    fingerprint TEXT NOT NULL,
    directive_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_task_repairs_task
    ON task_repairs(task_id, fingerprint);
CREATE TABLE IF NOT EXISTS task_revisions (
  task_id TEXT NOT NULL,
  revision INTEGER NOT NULL,
  user_message_id TEXT NOT NULL UNIQUE,
  goal_delta TEXT NOT NULL,
  acceptance_json TEXT NOT NULL DEFAULT '{}',
  created_at TEXT NOT NULL, acceptance_spec_json TEXT, task_spec_json TEXT NOT NULL DEFAULT '',
  PRIMARY KEY(task_id, revision)
);
CREATE TABLE IF NOT EXISTS task_session_bindings (
  task_id TEXT NOT NULL,
  session_ref TEXT NOT NULL,
  role TEXT NOT NULL,
  active INTEGER NOT NULL,
  supersedes_session_ref TEXT,
  created_at TEXT NOT NULL,
  PRIMARY KEY(task_id, session_ref)
);
CREATE UNIQUE INDEX IF NOT EXISTS one_active_primary_session
ON task_session_bindings(task_id)
WHERE role = 'primary' AND active = 1;
CREATE TABLE IF NOT EXISTS tasks (
  task_id TEXT PRIMARY KEY,
  mission_id TEXT,
  root_goal TEXT NOT NULL,
  mode TEXT NOT NULL,
  body_id TEXT,
  workspace_path TEXT NOT NULL,
  state TEXT NOT NULL,
  active_revision INTEGER NOT NULL DEFAULT 1,
  locale TEXT NOT NULL DEFAULT 'auto',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  accepted_at TEXT,
  terminal_reason TEXT
, user_accepted_at TEXT);
CREATE TABLE IF NOT EXISTS user_inputs (
    input_id TEXT PRIMARY KEY,
    mission_id TEXT NOT NULL,
    session_ref TEXT NOT NULL,
    message_id TEXT NOT NULL UNIQUE,
    text TEXT NOT NULL,
    text_digest TEXT NOT NULL,
    task_id TEXT,
    delivery_state TEXT NOT NULL DEFAULT 'PERSISTED',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_user_inputs_session
    ON user_inputs(mission_id, session_ref, created_at);
CREATE TABLE IF NOT EXISTS verifications (
  verification_id TEXT PRIMARY KEY,
  task_id TEXT NOT NULL,
  revision INTEGER NOT NULL,
  status TEXT NOT NULL,
  checks_json TEXT NOT NULL,
  evidence_json TEXT NOT NULL,
  created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS harness_sessions (
  session_ref TEXT PRIMARY KEY,
  backend_id TEXT NOT NULL,
  backend_native_id TEXT NOT NULL,
  cwd TEXT NOT NULL,
  model_profile_revision TEXT,
  state TEXT NOT NULL,
  created_at TEXT NOT NULL,
  closed_at TEXT,
  metadata_json TEXT NOT NULL DEFAULT '{}',
  UNIQUE(backend_id, backend_native_id)
);
CREATE TABLE IF NOT EXISTS task_attempts (
  attempt_id TEXT PRIMARY KEY,
  task_id TEXT NOT NULL,
  revision INTEGER NOT NULL,
  actor_type TEXT NOT NULL,
  actor_ref TEXT NOT NULL,
  state TEXT NOT NULL,
  started_at TEXT NOT NULL,
  ended_at TEXT,
  failure_code TEXT
);
