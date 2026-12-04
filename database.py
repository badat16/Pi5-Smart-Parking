"""
Database Manager for Smart Parking System.
Uses SQLite for persistent storage of vehicle check-in / check-out sessions,
license plates, and driver face embeddings.
"""

import sqlite3
import threading
from datetime import datetime
from typing import Optional, List, Dict, Any
import numpy as np

import config


def normalize_plate(plate: Optional[str]) -> str:
    """Normalize a license plate string by stripping whitespace and punctuation."""
    if not plate:
        return ""
    return str(plate).strip().upper().replace(" ", "").replace("-", "").replace(".", "")


def calculate_parking_fee(duration_minutes: float, rate_per_hour: Optional[int] = None) -> Dict[str, Any]:
    """
    Calculate parking fee using the formula: hours * PARKING_FEE_PER_HOUR (4000 VND).
    """
    rate = int(rate_per_hour if rate_per_hour is not None else getattr(config, "PARKING_FEE_PER_HOUR", 4000))
    minutes = max(0.0, float(duration_minutes))
    hours = minutes / 60.0
    fee_vnd = int(round(hours * rate))
    return {
        "duration_minutes": round(minutes, 2),
        "duration_hours": round(hours, 4),
        "rate_per_hour": rate,
        "fee_vnd": fee_vnd,
    }


def get_elapsed_minutes(time_in_str: str) -> float:
    """Calculate elapsed minutes from a stored '%Y-%m-%d %H:%M:%S' timestamp."""
    try:
        time_in_dt = datetime.strptime(time_in_str, "%Y-%m-%d %H:%M:%S")
        return round(max(0.0, (datetime.now() - time_in_dt).total_seconds() / 60.0), 2)
    except Exception:
        return 0.0


class ParkingDatabase:
    def __init__(self, db_path: str):
        self.db_path = str(db_path)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_tables()

    def _init_tables(self) -> None:
        """Create necessary tables with indexing and safe column migrations."""
        with self._lock, self.conn:
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS parking_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    person_name TEXT NOT NULL,
                    plate TEXT NOT NULL,
                    embedding BLOB,
                    time_in TEXT NOT NULL,
                    time_out TEXT,
                    duration_minutes REAL,
                    fee_vnd INTEGER DEFAULT 0,
                    match_score REAL,
                    active INTEGER NOT NULL DEFAULT 1
                )
                """
            )
            cols = {
                row["name"]
                for row in self.conn.execute("PRAGMA table_info(parking_sessions)").fetchall()
            }
            if "fee_vnd" not in cols:
                self.conn.execute("ALTER TABLE parking_sessions ADD COLUMN fee_vnd INTEGER")
                rate = int(getattr(config, "PARKING_FEE_PER_HOUR", 4000))
                self.conn.execute(
                    """
                    UPDATE parking_sessions
                    SET fee_vnd = CAST(ROUND((COALESCE(duration_minutes, 0.0) / 60.0) * ?) AS INTEGER)
                    WHERE active = 0 AND duration_minutes IS NOT NULL
                    """,
                    (rate,),
                )

            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_plate_active ON parking_sessions (plate, active)"
            )
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_active ON parking_sessions (active)"
            )

    def register(self, person_name: str, plate: str, embedding: Optional[np.ndarray] = None) -> int:
        """
        Register a new vehicle entry (Check-in).
        """
        emb_bytes = None
        if embedding is not None:
            emb = np.asarray(embedding, dtype=np.float32)
            emb_bytes = emb.tobytes()

        time_in_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._lock, self.conn:
            cursor = self.conn.execute(
                """
                INSERT INTO parking_sessions(person_name, plate, embedding, time_in, active)
                VALUES (?, ?, ?, ?, 1)
                """,
                (person_name, plate.strip().upper(), emb_bytes, time_in_str),
            )
            session_id = int(cursor.lastrowid)

        # If name was empty, update to Session ID
        if not person_name or person_name.strip() == "":
            self.update_person_name(session_id, f"Guest #{session_id}")

        return session_id

    def update_person_name(self, session_id: int, person_name: str) -> None:
        """Update driver name for a session."""
        with self._lock, self.conn:
            self.conn.execute(
                "UPDATE parking_sessions SET person_name = ? WHERE id = ?",
                (person_name, session_id),
            )

    def find_active_by_plate(self, plate: str) -> Optional[Dict[str, Any]]:
        """
        Find an active parking session by license plate string.
        """
        clean_plate = normalize_plate(plate)
        if not clean_plate or clean_plate == "UNKNOWN":
            return None

        with self._lock:
            rows = self.conn.execute(
                """
                SELECT id, person_name, plate, embedding, time_in
                FROM parking_sessions
                WHERE active = 1
                """
            ).fetchall()

        for row in rows:
            db_plate = normalize_plate(row["plate"])
            if db_plate == clean_plate:
                emb = None
                if row["embedding"] is not None:
                    emb = np.frombuffer(row["embedding"], dtype=np.float32)
                return {
                    "id": row["id"],
                    "person_name": row["person_name"],
                    "plate": row["plate"],
                    "embedding": emb,
                    "time_in": row["time_in"],
                }
        return None

    def find_best_face_active(self, query_embedding: np.ndarray) -> Optional[Dict[str, Any]]:
        """
        Search all active sessions to find the closest matching driver face.
        Calculates Cosine Similarity against stored embeddings.
        """
        query = np.asarray(query_embedding, dtype=np.float32)
        query_norm = np.linalg.norm(query)
        if query_norm == 0:
            return None
        query = query / query_norm

        with self._lock:
            rows = self.conn.execute(
                """
                SELECT id, person_name, plate, embedding, time_in
                FROM parking_sessions
                WHERE active = 1 AND embedding IS NOT NULL
                """
            ).fetchall()

        best_session = None
        best_score = -1.0

        for row in rows:
            blob = row["embedding"]
            if blob is None:
                continue
            saved = np.frombuffer(blob, dtype=np.float32)
            saved_norm = np.linalg.norm(saved)
            if saved_norm == 0 or saved.shape != query.shape:
                continue

            saved = saved / saved_norm
            score = float(np.dot(query, saved))

            if score > best_score:
                best_score = score
                best_session = {
                    "id": row["id"],
                    "person_name": row["person_name"],
                    "plate": row["plate"],
                    "embedding": saved,
                    "time_in": row["time_in"],
                    "score": score,
                }

        return best_session

    def compare_embeddings(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """Calculate cosine similarity between two face embeddings."""
        v1 = np.asarray(emb1, dtype=np.float32)
        v2 = np.asarray(emb2, dtype=np.float32)
        n1 = np.linalg.norm(v1)
        n2 = np.linalg.norm(v2)
        if n1 == 0 or n2 == 0 or v1.shape != v2.shape:
            return 0.0
        return float(np.dot(v1 / n1, v2 / n2))

    def close_session(self, session_id: int, match_score: Optional[float] = None) -> Dict[str, Any]:
        """
        Close an active parking session (Check-out).
        Calculates total parked duration in minutes and parking fee (hours * 4000 VND).
        """
        with self._lock:
            row = self.conn.execute(
                "SELECT time_in FROM parking_sessions WHERE id = ?", (session_id,)
            ).fetchone()

            if not row:
                raise ValueError(f"Session #{session_id} not found.")

            time_in_dt = datetime.strptime(row["time_in"], "%Y-%m-%d %H:%M:%S")
            now_dt = datetime.now()
            duration_minutes = round(max(0.0, (now_dt - time_in_dt).total_seconds() / 60.0), 2)
            fee_info = calculate_parking_fee(duration_minutes)
            time_out_str = now_dt.strftime("%Y-%m-%d %H:%M:%S")

            with self.conn:
                self.conn.execute(
                    """
                    UPDATE parking_sessions
                    SET active = 0, time_out = ?, duration_minutes = ?, fee_vnd = ?, match_score = ?
                    WHERE id = ?
                    """,
                    (time_out_str, duration_minutes, fee_info["fee_vnd"], match_score, session_id),
                )

        return {
            "session_id": session_id,
            "time_in": row["time_in"],
            "time_out": time_out_str,
            "duration_minutes": duration_minutes,
            "duration_hours": fee_info["duration_hours"],
            "fee_vnd": fee_info["fee_vnd"],
            "rate_per_hour": fee_info["rate_per_hour"],
            "match_score": match_score,
        }

    def get_session_by_id(self, session_id: int) -> Optional[Dict[str, Any]]:
        """Retrieve a single session (without embedding blob) with computed fee details."""
        with self._lock:
            row = self.conn.execute(
                """
                SELECT id, person_name, plate, time_in, time_out, duration_minutes, fee_vnd, match_score, active
                FROM parking_sessions
                WHERE id = ?
                """,
                (session_id,),
            ).fetchone()
        if not row:
            return None
        return self._enrich_session_row(dict(row))

    @staticmethod
    def _enrich_session_row(item: Dict[str, Any]) -> Dict[str, Any]:
        """Attach duration_hours and fee_vnd (live estimate if active, final if closed)."""
        if item.get("active") == 1:
            elapsed_min = get_elapsed_minutes(item.get("time_in", ""))
            fee_info = calculate_parking_fee(elapsed_min)
            item["current_duration_minutes"] = fee_info["duration_minutes"]
            item["duration_hours"] = fee_info["duration_hours"]
            item["fee_vnd"] = fee_info["fee_vnd"]
            item["rate_per_hour"] = fee_info["rate_per_hour"]
            item["is_estimated"] = True
        else:
            dur_min = item.get("duration_minutes") or 0.0
            fee_info = calculate_parking_fee(dur_min)
            item["duration_hours"] = fee_info["duration_hours"]
            if item.get("fee_vnd") is None:
                item["fee_vnd"] = fee_info["fee_vnd"]
            item["rate_per_hour"] = fee_info["rate_per_hour"]
            item["is_estimated"] = False
        return item

    def active_count(self) -> int:
        """Get current number of parked vehicles."""
        with self._lock:
            row = self.conn.execute(
                "SELECT COUNT(*) FROM parking_sessions WHERE active = 1"
            ).fetchone()
        return int(row[0]) if row else 0

    def get_recent_sessions(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get list of recent sessions with parking fee info."""
        with self._lock:
            rows = self.conn.execute(
                """
                SELECT id, person_name, plate, time_in, time_out, duration_minutes, fee_vnd, match_score, active
                FROM parking_sessions
                ORDER BY id DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [self._enrich_session_row(dict(r)) for r in rows]

    def close(self) -> None:
        """Close SQLite connection."""
        with self._lock:
            self.conn.close()
