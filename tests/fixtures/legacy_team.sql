-- Minimal snapshot for reading pre-1.5 team contracts in tests.
CREATE TABLE IF NOT EXISTS role_leases (
    lease_id TEXT PRIMARY KEY,
    team_id TEXT NOT NULL,
    team_epoch INTEGER NOT NULL,
    conflict_key TEXT NOT NULL,
    holder TEXT NOT NULL,
    lease_json TEXT NOT NULL,            state TEXT NOT NULL,                 expires_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_role_leases_active
    ON role_leases (team_id, team_epoch, conflict_key) WHERE state = 'ACTIVE';
CREATE TABLE IF NOT EXISTS team_epochs (
    team_id TEXT NOT NULL,
    epoch INTEGER NOT NULL,
    reason TEXT NOT NULL,
    actor_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (team_id, epoch)
);
CREATE TABLE IF NOT EXISTS team_members (
    team_id TEXT NOT NULL,
    member_id TEXT NOT NULL,
    card_json TEXT NOT NULL,             state TEXT NOT NULL,                 team_epoch INTEGER NOT NULL DEFAULT 0,
    last_seen_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (team_id, member_id)
);
CREATE TABLE IF NOT EXISTS team_tasks (
    team_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    team_epoch INTEGER NOT NULL,
    announcement_json TEXT NOT NULL,
    status TEXT NOT NULL,                awardee TEXT,
    award_lease_id TEXT,
    bids_json TEXT NOT NULL DEFAULT '[]',
    evidence_json TEXT,
    idempotency_key TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL, side_effect_class TEXT NOT NULL DEFAULT 'none',
    PRIMARY KEY (team_id, task_id),
    UNIQUE (team_id, idempotency_key)
);
CREATE TABLE IF NOT EXISTS team_events (
    event_id TEXT PRIMARY KEY,
    team_id TEXT NOT NULL,
    event_type TEXT NOT NULL,            team_epoch INTEGER,
    actor_id TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    idempotency_key TEXT,
    occurred_at TEXT NOT NULL,
    UNIQUE (team_id, idempotency_key)
);
