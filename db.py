import os
import shutil
import sqlite3
import time
import numpy as np

_data_dir = "data"
SQLITE_TIMEOUT_SECONDS = 10.0

def set_data_dir(data_dir):
    """Set the active data directory used by all database helpers."""
    global _data_dir
    _data_dir = data_dir

def get_data_dir():
    """Return the currently configured active data directory."""
    return _data_dir

def get_db_path(db_path=None):
    """Return db_path if given, otherwise the SQLite path in the active data directory."""
    return db_path or os.path.join(_data_dir, "app.db")

def open_connection(db_path=None):
    """Open a fresh SQLite connection with busy timeout so threads stay safe."""
    resolved_path = get_db_path(db_path)
    folder = os.path.dirname(resolved_path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    conn = sqlite3.connect(resolved_path, timeout=SQLITE_TIMEOUT_SECONDS)
    conn.execute("PRAGMA busy_timeout = 10000")
    return conn

def create_tables(cursor):
    """Create the SQLite tables and indexes, adding new columns when upgrading."""
    cursor.execute("CREATE TABLE IF NOT EXISTS people (id INTEGER PRIMARY KEY, name TEXT, kind TEXT, crop_path TEXT, clothes_crop_path TEXT DEFAULT '')")
    if "clothes_crop_path" not in [row[1] for row in cursor.execute("PRAGMA table_info(people)").fetchall()]:
        cursor.execute("ALTER TABLE people ADD COLUMN clothes_crop_path TEXT DEFAULT ''")
    # Enforce one row per Known folder name so restarts can never create duplicates.
    cursor.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_people_known_name ON people(name) WHERE kind = 'known'")
    # Store source ('face' or 'clothes') because face and clothes vectors have different lengths.
    cursor.execute("CREATE TABLE IF NOT EXISTS fingerprints (person_id INTEGER, source TEXT DEFAULT 'face', vector BLOB)")
    cursor.execute("CREATE TABLE IF NOT EXISTS appearances (id INTEGER PRIMARY KEY, person_id INTEGER, clip_seconds REAL, frame_path TEXT, created_at REAL DEFAULT 0)")
    if "created_at" not in [row[1] for row in cursor.execute("PRAGMA table_info(appearances)").fetchall()]:
        cursor.execute("ALTER TABLE appearances ADD COLUMN created_at REAL DEFAULT 0")
    cursor.execute("CREATE TABLE IF NOT EXISTS seen_together (person_a INTEGER, person_b INTEGER, PRIMARY KEY (person_a, person_b))")

def init_db(db_path=None):
    """Initialize SQLite tables and enable WAL mode for concurrent reads and writes."""
    conn = open_connection(db_path)
    create_tables(conn.cursor())
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.commit()
    conn.close()

def checkpoint_wal(db_path=None):
    """Flush and truncate the SQLite WAL file cleanly before shutdown."""
    resolved = get_db_path(db_path)
    if not os.path.exists(resolved):
        return
    conn = open_connection(resolved)
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.commit()
    conn.close()

def get_person_by_name(db_path, person_name):
    """Return (id, name, kind, crop_path) for an existing person, or None."""
    conn = open_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT id, name, kind, crop_path FROM people WHERE name = ?", (person_name,))
    row = cursor.fetchone()
    conn.close()
    return row

def get_person_by_id(db_path, person_id):
    """Return (id, name, kind, crop_path, clothes_crop_path) for person_id, or None."""
    conn = open_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT id, name, kind, crop_path, COALESCE(clothes_crop_path, '') FROM people WHERE id = ?", (person_id,))
    row = cursor.fetchone()
    conn.close()
    return row

def get_known_by_name(db_path, person_name):
    """Return (id, name, kind, crop_path) for an existing Known person, or None."""
    conn = open_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT id, name, kind, crop_path FROM people WHERE name = ? AND kind = 'known'", (person_name,))
    row = cursor.fetchone()
    conn.close()
    return row

def load_person_fingerprints(db_path, person_id, source="face"):
    """Return list of float32 vectors stored for one person_id and source."""
    conn = open_connection(db_path)
    rows = conn.cursor().execute("SELECT vector FROM fingerprints WHERE person_id = ? AND source = ?", (person_id, source)).fetchall()
    conn.close()
    return [np.frombuffer(vec, dtype=np.float32).copy() for (vec,) in rows]

def promote_unknown_to_known(db_path, person_id, new_name):
    """Promote an Unknown row in SQLite to Known with new_name."""
    conn = open_connection(db_path)
    cur = conn.cursor()
    cur.execute("UPDATE people SET name = ?, kind = 'known' WHERE id = ? AND kind = 'unknown'", (new_name, person_id))
    cur.execute("DELETE FROM fingerprints WHERE person_id = ? AND source != 'face'", (person_id,))
    conn.commit()
    conn.close()

def delete_person(db_path, person_id):
    """Remove a person and all of their fingerprints, appearances, and pairs."""
    conn = open_connection(db_path)
    cur = conn.cursor()
    cur.execute("DELETE FROM fingerprints WHERE person_id = ?", (person_id,))
    cur.execute("DELETE FROM appearances WHERE person_id = ?", (person_id,))
    cur.execute("DELETE FROM seen_together WHERE person_a = ? OR person_b = ?", (person_id, person_id))
    cur.execute("DELETE FROM people WHERE id = ?", (person_id,))
    conn.commit()
    conn.close()

def add_person(db_path, person_name, kind, crop_path, clothes_crop_path=""):
    """Insert a new person row and return its new integer id."""
    conn = open_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("INSERT INTO people (name, kind, crop_path, clothes_crop_path) VALUES (?, ?, ?, ?)", (person_name, kind, crop_path, clothes_crop_path))
    person_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return person_id

def update_person_crop(db_path, person_id, crop_path):
    """Save the face crop path for an existing person."""
    conn = open_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("UPDATE people SET crop_path = ? WHERE id = ?", (crop_path, person_id))
    conn.commit()
    conn.close()

def update_person_clothes_crop(db_path, person_id, clothes_crop_path):
    """Save the torso clothes crop path for an existing person."""
    conn = open_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("UPDATE people SET clothes_crop_path = ? WHERE id = ?", (clothes_crop_path, person_id))
    conn.commit()
    conn.close()

def add_fingerprint(db_path, person_id, fingerprint, source="face"):
    """Store a float32 face or clothes fingerprint as raw bytes in SQLite."""
    vector_bytes = fingerprint.astype(np.float32).tobytes()
    conn = open_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("INSERT INTO fingerprints (person_id, source, vector) VALUES (?, ?, ?)", (person_id, source, vector_bytes))
    conn.commit()
    conn.close()

def add_appearance(db_path, person_id, clip_seconds, frame_path):
    """Record one appearance of a person at clip_seconds and return its id."""
    conn = open_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("INSERT INTO appearances (person_id, clip_seconds, frame_path, created_at) VALUES (?, ?, ?, ?)", (person_id, clip_seconds, frame_path, time.time()))
    appearance_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return appearance_id

def load_fingerprints_by_kind(db_path, kind, source="face"):
    """Return [(person_id, name, float32_vector), ...] for kind and vector source."""
    conn = open_connection(db_path)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT people.id, people.name, fingerprints.vector FROM people "
        "JOIN fingerprints ON people.id = fingerprints.person_id "
        "WHERE people.kind = ? AND fingerprints.source = ?",
        (kind, source),
    )
    rows = cursor.fetchall()
    conn.close()
    return [(pid, name, np.frombuffer(vec, dtype=np.float32).copy()) for pid, name, vec in rows]

def next_unknown_number(db_path):
    """Return the next number to use for a brand-new Unknown person."""
    conn = open_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT COALESCE(MAX(CAST(SUBSTR(name, 9) AS INTEGER)), 0) FROM people WHERE kind = 'unknown'")
    count = cursor.fetchone()[0]
    conn.close()
    return count + 1

def list_people(db_path=None, include_empty=False):
    """Return saved people with crops and appearance counts, most recently seen first."""
    conn = open_connection(db_path)
    cursor = conn.cursor()
    join_type = "LEFT JOIN" if include_empty else "JOIN"
    order_by = "people.id ASC" if include_empty else "MAX(appearances.id) DESC"
    cursor.execute(
        f"SELECT people.id, people.name, people.kind, people.crop_path, "
        f"COALESCE(people.clothes_crop_path, ''), COUNT(appearances.id) AS appearance_count "
        f"FROM people {join_type} appearances ON people.id = appearances.person_id "
        f"GROUP BY people.id ORDER BY {order_by}"
    )
    rows = cursor.fetchall()
    conn.close()
    return rows

def list_appearances(db_path, person_id):
    """Return all recorded appearances for one person ordered by clip time."""
    conn = open_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT id, clip_seconds, frame_path FROM appearances WHERE person_id = ? ORDER BY clip_seconds ASC", (person_id,))
    rows = cursor.fetchall()
    conn.close()
    return rows

def reset_all(db_path=None, data_folder=None):
    """Delete the database and data pictures without touching known/."""
    target_folder = data_folder or _data_dir
    target_db = get_db_path(db_path)
    if os.path.exists(target_folder):
        shutil.rmtree(target_folder)
    if os.path.exists(target_db):
        os.remove(target_db)
    init_db(target_db)

def clear_runtime_data(db_path=None):
    """Clear Unknown people, appearances, and seen_together while keeping Known people."""
    conn = open_connection(db_path)
    cur = conn.cursor()
    cur.execute("DELETE FROM appearances")
    cur.execute("DELETE FROM seen_together")
    cur.execute("DELETE FROM fingerprints WHERE person_id IN (SELECT id FROM people WHERE kind != 'known')")
    cur.execute("DELETE FROM people WHERE kind != 'known'")
    conn.commit()
    conn.close()

def clear_all_tables(db_path=None):
    """Delete all rows in SQLite tables without unlinking open DB files."""
    conn = open_connection(db_path)
    cur = conn.cursor()
    for table in ("appearances", "seen_together", "fingerprints", "people"):
        cur.execute(f"DELETE FROM {table}")
    conn.commit()
    conn.close()

def add_seen_together(db_path, person_a, person_b):
    """Record two distinct person IDs seen in the same analysed frame."""
    low, high = (person_a, person_b) if person_a < person_b else (person_b, person_a)
    if low == high:
        return
    conn = open_connection(db_path)
    conn.cursor().execute("INSERT OR IGNORE INTO seen_together (person_a, person_b) VALUES (?, ?)", (low, high))
    conn.commit()
    conn.close()

def list_seen_together(db_path):
    """Return a set of (person_a, person_b) tuples ever seen together."""
    conn = open_connection(db_path)
    rows = conn.cursor().execute("SELECT person_a, person_b FROM seen_together").fetchall()
    conn.close()
    return {(row[0], row[1]) for row in rows}

def prune_seen_together(db_path, max_rows):
    """Keep only the newest max_rows rows in seen_together so the table stays bounded."""
    conn = open_connection(db_path)
    conn.cursor().execute(
        "DELETE FROM seen_together WHERE rowid NOT IN (SELECT rowid FROM seen_together ORDER BY rowid DESC LIMIT ?)",
        (max_rows,),
    )
    conn.commit()
    conn.close()

def merge_people(db_path, keep_id, drop_id):
    """Move fingerprints and visits from drop_id to keep_id, then delete drop_id."""
    conn = open_connection(db_path)
    cur = conn.cursor()
    cur.execute("UPDATE people SET clothes_crop_path = COALESCE((SELECT clothes_crop_path FROM people WHERE id = ?), '') WHERE id = ? AND COALESCE(clothes_crop_path, '') = ''", (drop_id, keep_id))
    cur.execute("UPDATE fingerprints SET person_id = ? WHERE person_id = ?", (keep_id, drop_id))
    cur.execute("UPDATE appearances SET person_id = ? WHERE person_id = ?", (keep_id, drop_id))
    cur.execute("DELETE FROM seen_together WHERE person_a = ? OR person_b = ?", (drop_id, drop_id))
    cur.execute("DELETE FROM people WHERE id = ?", (drop_id,))
    conn.commit()
    conn.close()

def count_people_by_kind(db_path):
    """Return (known_count, unknown_count) from SQLite people table."""
    conn = open_connection(db_path)
    rows = conn.cursor().execute("SELECT kind, COUNT(*) FROM people GROUP BY kind").fetchall()
    conn.close()
    counts = dict(rows)
    return int(counts.get("known", 0)), int(counts.get("unknown", 0))

def delete_old_appearances(db_path, cutoff_ts):
    """Delete appearances older than cutoff_ts and return their saved frame paths."""
    conn = open_connection(db_path)
    cur = conn.cursor()
    rows = cur.execute("SELECT frame_path FROM appearances WHERE created_at > 0 AND created_at < ?", (cutoff_ts,)).fetchall()
    cur.execute("DELETE FROM appearances WHERE created_at > 0 AND created_at < ?", (cutoff_ts,))
    conn.commit()
    conn.close()
    return [r[0] for r in rows if r[0]]

def list_unknown_retention_candidates(db_path):
    """Return [(id, crop_path, clothes_crop_path, last_created)] for all Unknowns."""
    conn = open_connection(db_path)
    rows = conn.cursor().execute(
        "SELECT p.id, p.crop_path, COALESCE(p.clothes_crop_path, ''), COALESCE(MAX(a.created_at), 0) AS last_ts "
        "FROM people p LEFT JOIN appearances a ON p.id = a.person_id "
        "WHERE p.kind = 'unknown' GROUP BY p.id ORDER BY last_ts ASC, p.id ASC"
    ).fetchall()
    conn.close()
    return rows

def list_oldest_appearance_frames(db_path, limit=50):
    """Return oldest [(appearance_id, frame_path)] rows with non-empty frame_path."""
    conn = open_connection(db_path)
    rows = conn.cursor().execute(
        "SELECT id, frame_path FROM appearances WHERE frame_path != '' ORDER BY created_at ASC, id ASC LIMIT ?",
        (limit,),
    ).fetchall()
    conn.close()
    return rows

def clear_appearance_frames(db_path, appearance_ids):
    """Clear frame_path for deleted snapshot files so rows no longer point to missing files."""
    if not appearance_ids:
        return
    conn = open_connection(db_path)
    conn.executemany("UPDATE appearances SET frame_path = '' WHERE id = ?", [(aid,) for aid in appearance_ids])
    conn.commit()
    conn.close()
