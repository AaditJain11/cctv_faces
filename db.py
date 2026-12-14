import os
import shutil
import sqlite3
import numpy as np

def open_connection(db_path):
    """Open a fresh SQLite connection so each thread stays safe."""
    folder = os.path.dirname(db_path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    return sqlite3.connect(db_path)

def init_db(db_path):
    """Create the people, fingerprints, and appearances tables if missing."""
    conn = open_connection(db_path)
    cursor = conn.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS people (
            id INTEGER PRIMARY KEY,
            name TEXT,
            kind TEXT,
            crop_path TEXT
        )
        """
    )
    # Enforce one row per Known folder name so restarts can never create duplicates.
    cursor.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS idx_people_known_name
        ON people(name)
        WHERE kind = 'known'
        """
    )
    # Store source ('face' or 'clothes') because face and clothes vectors have different lengths.
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS fingerprints (
            person_id INTEGER,
            source TEXT DEFAULT 'face',
            vector BLOB
        )
        """
    )
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS appearances (
            id INTEGER PRIMARY KEY,
            person_id INTEGER,
            clip_seconds REAL,
            frame_path TEXT
        )
        """
    )
    conn.commit()
    conn.close()

def get_person_by_name(db_path, person_name):
    """Return (id, name, kind, crop_path) for an existing person, or None."""
    conn = open_connection(db_path)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT id, name, kind, crop_path FROM people WHERE name = ?",
        (person_name,),
    )
    row = cursor.fetchone()
    conn.close()
    return row

def add_person(db_path, person_name, kind, crop_path):
    """Insert a new person row and return its new integer id."""
    conn = open_connection(db_path)
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO people (name, kind, crop_path) VALUES (?, ?, ?)",
        (person_name, kind, crop_path),
    )
    person_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return person_id

def update_person_crop(db_path, person_id, crop_path):
    """Save the face crop path for an existing person."""
    conn = open_connection(db_path)
    cursor = conn.cursor()
    cursor.execute(
        "UPDATE people SET crop_path = ? WHERE id = ?",
        (crop_path, person_id),
    )
    conn.commit()
    conn.close()

def add_fingerprint(db_path, person_id, fingerprint, source="face"):
    """Store a float32 face or clothes fingerprint as raw bytes in SQLite."""
    vector_bytes = fingerprint.astype(np.float32).tobytes()
    conn = open_connection(db_path)
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO fingerprints (person_id, source, vector) VALUES (?, ?, ?)",
        (person_id, source, vector_bytes),
    )
    conn.commit()
    conn.close()

def add_appearance(db_path, person_id, clip_seconds, frame_path):
    """Record one appearance of a person at clip_seconds and return its id."""
    conn = open_connection(db_path)
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO appearances (person_id, clip_seconds, frame_path) VALUES (?, ?, ?)",
        (person_id, clip_seconds, frame_path),
    )
    appearance_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return appearance_id

def load_fingerprints_by_kind(db_path, kind, source="face"):
    """Return [(person_id, name, float32_vector), ...] for kind and vector source."""
    conn = open_connection(db_path)
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT people.id, people.name, fingerprints.vector
        FROM people
        JOIN fingerprints ON people.id = fingerprints.person_id
        WHERE people.kind = ? AND fingerprints.source = ?
        """,
        (kind, source),
    )
    rows = cursor.fetchall()
    conn.close()

    results = []
    for person_id, person_name, vector_bytes in rows:
        vector = np.frombuffer(vector_bytes, dtype=np.float32).copy()
        results.append((person_id, person_name, vector))
    return results

def next_unknown_number(db_path):
    """Return the next number to use for a brand-new Unknown person."""
    conn = open_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM people WHERE kind = 'unknown'")
    count = cursor.fetchone()[0]
    conn.close()
    return count + 1

def list_people(db_path):
    """Return all saved people with their appearance counts."""
    conn = open_connection(db_path)
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT people.id, people.name, people.kind, people.crop_path,
               COUNT(appearances.id) AS appearance_count
        FROM people
        LEFT JOIN appearances ON people.id = appearances.person_id
        GROUP BY people.id
        ORDER BY people.id ASC
        """
    )
    rows = cursor.fetchall()
    conn.close()
    return rows

def list_appearances(db_path, person_id):
    """Return all recorded appearances for one person ordered by clip time."""
    conn = open_connection(db_path)
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT id, clip_seconds, frame_path
        FROM appearances
        WHERE person_id = ?
        ORDER BY clip_seconds ASC
        """,
        (person_id,),
    )
    rows = cursor.fetchall()
    conn.close()
    return rows

def reset_all(db_path, data_folder):
    """Delete the database and data/ pictures without touching known/."""
    if os.path.exists(data_folder):
        shutil.rmtree(data_folder)
    if os.path.exists(db_path):
        os.remove(db_path)
    init_db(db_path)
