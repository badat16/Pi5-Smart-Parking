"""
Database Manager for Smart Parking System.
Uses SQLite for persistent storage of vehicle check-in / check-out sessions,
license plates, and driver face embeddings.
"""

import math
import os
from pathlib import Path
import sqlite3
import threading
import time
from datetime import datetime
from typing import Optional, List, Dict, Any
import cv2
import numpy as np

import config


def normalize_plate(plate: Optional[str]) -> str:
    """Normalize a license plate string by stripping whitespace and punctuation."""
    if not plate:
        return ""
    return str(plate).strip().upper().replace(" ", "").replace("-", "").replace(".", "")


def get_elapsed_minutes(time_in_str: str) -> float:
    """Calculate elapsed minutes from a stored '%Y-%m-%d %H:%M:%S' timestamp."""
    try:
        time_in_dt = datetime.strptime(time_in_str, "%Y-%m-%d %H:%M:%S")
        return round(max(0.0, (datetime.now() - time_in_dt).total_seconds() / 60.0), 2)
    except Exception:
        return 0.0


def calculate_parking_fee(duration_minutes: float) -> int:
    """
    Calculate automatic parking service fee in VND based on actual parked duration.
    Tariff is configured in config.py (first hour + extra hours rounded up).
    """
    mins = max(0.0, float(duration_minutes or 0.0))
    free_mins = float(getattr(config, "PARKING_FEE_FREE_MINUTES", 0))
    if free_mins > 0 and mins <= free_mins:
        return 0

    first_hour = int(getattr(config, "PARKING_FEE_FIRST_HOUR_VND", 5000))
    extra_hour = int(getattr(config, "PARKING_FEE_EXTRA_HOUR_VND", 5000))
    total_hours = max(1, math.ceil(mins / 60.0)) if mins > 0 else 1
    return first_hour + max(0, total_hours - 1) * extra_hour


def cleanup_old_snapshots(
    snapshots_dir: Optional[Path] = None,
    max_storage_mb: Optional[float] = None,
    retention_days: Optional[float] = None,
) -> int:
    """
    Keep snapshots folder bounded by deleting files older than retention_days
    and pruning oldest files if total folder size exceeds max_storage_mb.
    Returns count of deleted files.
    """
    folder = Path(snapshots_dir) if snapshots_dir is not None else Path(getattr(config, "SNAPSHOTS_DIR", config.BASE_DIR / "snapshots"))
    if not folder.exists():
        return 0

    max_mb = float(max_storage_mb if max_storage_mb is not None else getattr(config, "SNAPSHOT_MAX_STORAGE_MB", 500))
    ret_days = float(retention_days if retention_days is not None else getattr(config, "SNAPSHOT_RETENTION_DAYS", 30))
    max_bytes = int(max(1.0, max_mb) * 1024 * 1024)
    cutoff_ts = time.time() - max(0.0, ret_days) * 86400.0

    deleted = 0
    files_info = []
    for p in folder.iterdir():
        if not p.is_file() or p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        try:
            st = p.stat()
            if ret_days > 0 and st.st_mtime < cutoff_ts:
                p.unlink(missing_ok=True)
                deleted += 1
            else:
                files_info.append((st.st_mtime, st.st_size, p))
        except OSError:
            continue

    total_bytes = sum(size for _, size, _ in files_info)
    if total_bytes > max_bytes:
        # Delete oldest snapshots first until under cap
        files_info.sort(key=lambda item: item[0])
        for _, size, p in files_info:
            if total_bytes <= max_bytes:
                break
            try:
                p.unlink(missing_ok=True)
                total_bytes -= size
                deleted += 1
            except OSError:
                continue

    return deleted


_snapshot_cleanup_lock = threading.Lock()


def _run_async_snapshot_cleanup(folder: Path) -> None:
    """Run snapshot cleanup on a daemon thread without overlapping concurrent directory scans."""
    if not _snapshot_cleanup_lock.acquire(blocking=False):
        return

    def _worker() -> None:
        try:
            cleanup_old_snapshots(snapshots_dir=folder)
        except Exception:
            pass
        finally:
            _snapshot_cleanup_lock.release()

    threading.Thread(target=_worker, daemon=True, name="SnapshotCleanup").start()


def save_snapshot_image(
    frame: Optional[np.ndarray],
    prefix: str,
    session_id: int,
    snapshots_dir: Optional[Path] = None,
    quality: Optional[int] = None,
    async_cleanup: bool = True,
) -> Optional[str]:
    """
    Save a compressed JPEG snapshot to snapshots/ and return its safe basename.
    Runs bounded auto-cleanup so disk usage never grows unbounded.
    """
    if frame is None or frame.size == 0:
        return None

    folder = Path(snapshots_dir) if snapshots_dir is not None else Path(getattr(config, "SNAPSHOTS_DIR", config.BASE_DIR / "snapshots"))
    folder.mkdir(parents=True, exist_ok=True)

    jpg_q = int(quality if quality is not None else getattr(config, "SNAPSHOT_JPEG_QUALITY", 75))
    safe_prefix = "checkin" if prefix == "checkin" else "checkout"
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{safe_prefix}_{int(session_id)}_{ts}.jpg"
    out_path = folder / filename

    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), jpg_q])
    if not ok:
        return None

    out_path.write_bytes(buf.tobytes())
    if async_cleanup:
        _run_async_snapshot_cleanup(folder)
    else:
        cleanup_old_snapshots(snapshots_dir=folder)
    return filename


def delete_snapshot_file(filename: Optional[str], snapshots_dir: Optional[Path] = None) -> None:
    """Safely remove a snapshot file by basename if it exists."""
    if not filename:
        return
    safe_name = os.path.basename(str(filename))
    if not safe_name:
        return
    folder = Path(snapshots_dir) if snapshots_dir is not None else Path(getattr(config, "SNAPSHOTS_DIR", config.BASE_DIR / "snapshots"))
    target = folder / safe_name
    try:
        if target.is_file():
            target.unlink(missing_ok=True)
    except OSError:
        pass


class ParkingDatabase:
    def __init__(self, db_path: str):
        self.db_path = str(db_path)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=5.0)
        self.conn.row_factory = sqlite3.Row
        self._configure_pragmas()
        self._init_tables()

    def _configure_pragmas(self) -> None:
        """Enable SQLite WAL mode and low-latency pragmas for Raspberry Pi SD card performance."""
        with self._lock:
            try:
                if self.db_path != ":memory:":
                    self.conn.execute("PRAGMA journal_mode=WAL")
                    self.conn.execute("PRAGMA synchronous=NORMAL")
                self.conn.execute("PRAGMA busy_timeout=5000")
                self.conn.execute("PRAGMA temp_store=MEMORY")
            except sqlite3.Error:
                pass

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
                    slot_id TEXT,
                    checkin_image TEXT,
                    checkout_image TEXT,
                    time_in TEXT NOT NULL,
                    time_out TEXT,
                    duration_minutes REAL,
                    fee_vnd INTEGER NOT NULL DEFAULT 0,
                    match_score REAL,
                    active INTEGER NOT NULL DEFAULT 1
                )
                """
            )
            cols = {
                row["name"]
                for row in self.conn.execute("PRAGMA table_info(parking_sessions)").fetchall()
            }
            if "slot_id" not in cols:
                self.conn.execute("ALTER TABLE parking_sessions ADD COLUMN slot_id TEXT")
            if "checkin_image" not in cols:
                self.conn.execute("ALTER TABLE parking_sessions ADD COLUMN checkin_image TEXT")
            if "checkout_image" not in cols:
                self.conn.execute("ALTER TABLE parking_sessions ADD COLUMN checkout_image TEXT")
            if "fee_vnd" not in cols:
                self.conn.execute("ALTER TABLE parking_sessions ADD COLUMN fee_vnd INTEGER NOT NULL DEFAULT 0")
                closed_rows = self.conn.execute(
                    "SELECT id, duration_minutes FROM parking_sessions WHERE active = 0 AND duration_minutes IS NOT NULL"
                ).fetchall()
                for crow in closed_rows:
                    backfill_fee = calculate_parking_fee(float(crow["duration_minutes"] or 0.0))
                    self.conn.execute(
                        "UPDATE parking_sessions SET fee_vnd = ? WHERE id = ?",
                        (backfill_fee, int(crow["id"])),
                    )

            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_plate_active ON parking_sessions (plate, active)"
            )
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_active ON parking_sessions (active)"
            )

    def register(
        self,
        person_name: str,
        plate: str,
        embedding: Optional[np.ndarray] = None,
        slot_id: Optional[str] = None,
        checkin_image: Optional[str] = None,
    ) -> int:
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
                INSERT INTO parking_sessions(person_name, plate, embedding, slot_id, checkin_image, time_in, active)
                VALUES (?, ?, ?, ?, ?, ?, 1)
                """,
                (person_name, plate.strip().upper(), emb_bytes, slot_id, checkin_image, time_in_str),
            )
            session_id = int(cursor.lastrowid)

        # If name was empty, update to Session ID
        if not person_name or person_name.strip() == "":
            self.update_person_name(session_id, f"Guest #{session_id}")

        return session_id

    def update_slot(self, session_id: int, slot_id: Optional[str]) -> None:
        """Persist current parking slot_id (e.g. 'A1') for a session."""
        with self._lock, self.conn:
            self.conn.execute(
                "UPDATE parking_sessions SET slot_id = ? WHERE id = ?",
                (slot_id, int(session_id)),
            )

    def update_checkin_image(self, session_id: int, filename: Optional[str]) -> None:
        """Attach saved check-in snapshot filename to a session."""
        with self._lock, self.conn:
            self.conn.execute(
                "UPDATE parking_sessions SET checkin_image = ? WHERE id = ?",
                (filename, int(session_id)),
            )

    def update_person_name(self, session_id: int, person_name: str) -> None:
        """Update driver name for a session."""
        with self._lock, self.conn:
            self.conn.execute(
                "UPDATE parking_sessions SET person_name = ? WHERE id = ?",
                (person_name, session_id),
            )

    def update_plate(self, session_id: int, new_plate: str) -> Dict[str, Any]:
        """
        Update license plate for a session.
        Prevents duplicating another active session's normalized license plate.
        """
        formatted = str(new_plate or "").strip().upper()
        clean_new = normalize_plate(formatted)
        if not clean_new or clean_new == "UNKNOWN":
            raise ValueError("Biển số mới không hợp lệ.")

        with self._lock:
            row = self.conn.execute(
                "SELECT id, plate, active FROM parking_sessions WHERE id = ?",
                (int(session_id),),
            ).fetchone()
            if not row:
                raise LookupError(f"Không tìm thấy phiên #{session_id}.")

            if int(row["active"]) == 1:
                active_rows = self.conn.execute(
                    "SELECT id, plate FROM parking_sessions WHERE active = 1 AND id != ?",
                    (int(session_id),),
                ).fetchall()
                for other in active_rows:
                    if normalize_plate(other["plate"]) == clean_new:
                        raise ValueError(
                            f"Biển số '{formatted}' đang trùng với phiên đang gửi #{other['id']}."
                        )

            old_plate = row["plate"]
            with self.conn:
                self.conn.execute(
                    "UPDATE parking_sessions SET plate = ? WHERE id = ?",
                    (formatted, int(session_id)),
                )

        return {
            "session_id": int(session_id),
            "old_plate": old_plate,
            "plate": formatted,
        }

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

    def find_all_matching_faces_active(
        self,
        query_embedding: np.ndarray,
        threshold: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """
        Search all active sessions and return EVERY parked vehicle whose stored face
        embedding matches the query face at or above threshold (sorted by score desc).
        """
        thresh = float(threshold if threshold is not None else getattr(config, "FACE_MATCH_THRESHOLD", 0.45))
        query = np.asarray(query_embedding, dtype=np.float32)
        query_norm = np.linalg.norm(query)
        if query_norm == 0:
            return []
        query = query / query_norm

        with self._lock:
            rows = self.conn.execute(
                """
                SELECT id, person_name, plate, embedding, time_in
                FROM parking_sessions
                WHERE active = 1 AND embedding IS NOT NULL
                """
            ).fetchall()

        matches: List[Dict[str, Any]] = []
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
            if score >= thresh:
                matches.append({
                    "id": row["id"],
                    "person_name": row["person_name"],
                    "plate": row["plate"],
                    "embedding": saved,
                    "time_in": row["time_in"],
                    "score": score,
                })

        matches.sort(key=lambda item: (item["score"], item["id"]), reverse=True)
        return matches

    def delete_session(self, session_id: int, snapshots_dir: Optional[Path] = None) -> bool:
        """Permanently delete a parking session record by ID and remove its snapshot files."""
        with self._lock:
            row = self.conn.execute(
                "SELECT checkin_image, checkout_image FROM parking_sessions WHERE id = ?",
                (int(session_id),),
            ).fetchone()
            with self.conn:
                cursor = self.conn.execute(
                    "DELETE FROM parking_sessions WHERE id = ?",
                    (int(session_id),),
                )
                deleted = cursor.rowcount > 0

        if deleted and row is not None:
            delete_snapshot_file(row["checkin_image"], snapshots_dir=snapshots_dir)
            delete_snapshot_file(row["checkout_image"], snapshots_dir=snapshots_dir)
        return deleted

    def compare_embeddings(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """Calculate cosine similarity between two face embeddings."""
        v1 = np.asarray(emb1, dtype=np.float32)
        v2 = np.asarray(emb2, dtype=np.float32)
        n1 = np.linalg.norm(v1)
        n2 = np.linalg.norm(v2)
        if n1 == 0 or n2 == 0 or v1.shape != v2.shape:
            return 0.0
        return float(np.dot(v1 / n1, v2 / n2))

    def close_session(
        self,
        session_id: int,
        match_score: Optional[float] = None,
        checkout_image: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Close an active parking session (Check-out).
        Calculates total parked duration in minutes and stores optional checkout snapshot filename.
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
            fee_vnd = calculate_parking_fee(duration_minutes)
            time_out_str = now_dt.strftime("%Y-%m-%d %H:%M:%S")

            with self.conn:
                self.conn.execute(
                    """
                    UPDATE parking_sessions
                    SET active = 0, time_out = ?, duration_minutes = ?, fee_vnd = ?, match_score = ?,
                        checkout_image = COALESCE(?, checkout_image)
                    WHERE id = ?
                    """,
                    (time_out_str, duration_minutes, fee_vnd, match_score, checkout_image, session_id),
                )

        return {
            "session_id": session_id,
            "time_in": row["time_in"],
            "time_out": time_out_str,
            "duration_minutes": duration_minutes,
            "fee_vnd": fee_vnd,
            "match_score": match_score,
            "checkout_image": checkout_image,
        }

    def get_session_by_id(self, session_id: int) -> Optional[Dict[str, Any]]:
        """Retrieve a single session (without embedding blob)."""
        with self._lock:
            row = self.conn.execute(
                """
                SELECT id, person_name, plate, slot_id, checkin_image, checkout_image,
                       time_in, time_out, duration_minutes, fee_vnd, match_score, active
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
        """Attach live elapsed duration and estimated service fee for active sessions."""
        if item.get("active") == 1:
            elapsed_min = get_elapsed_minutes(item.get("time_in", ""))
            item["current_duration_minutes"] = elapsed_min
            item["estimated_fee_vnd"] = calculate_parking_fee(elapsed_min)
        else:
            item["fee_vnd"] = int(item.get("fee_vnd") or 0)
        return item

    def active_count(self) -> int:
        """Get current number of parked vehicles."""
        with self._lock:
            row = self.conn.execute(
                "SELECT COUNT(*) FROM parking_sessions WHERE active = 1"
            ).fetchone()
        return int(row[0]) if row else 0

    def get_active_sessions_with_slots(self) -> List[Dict[str, Any]]:
        """Get all active sessions that already have a persisted parking slot_id (newest first)."""
        with self._lock:
            rows = self.conn.execute(
                """
                SELECT id, person_name, plate, slot_id, time_in
                FROM parking_sessions
                WHERE active = 1 AND slot_id IS NOT NULL AND TRIM(slot_id) != ''
                ORDER BY id DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def get_recent_sessions(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get list of recent sessions."""
        with self._lock:
            rows = self.conn.execute(
                """
                SELECT id, person_name, plate, slot_id, checkin_image, checkout_image,
                       time_in, time_out, duration_minutes, fee_vnd, match_score, active
                FROM parking_sessions
                ORDER BY id DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [self._enrich_session_row(dict(r)) for r in rows]

    def search_sessions(
        self,
        query: str = "",
        status: str = "all",
        date_from: str = "",
        date_to: str = "",
        limit: int = 200,
        offset: int = 0,
    ) -> Dict[str, Any]:
        """
        Search and filter parking sessions by plate/driver/ID, active status, and date range.
        """
        where_clauses: List[str] = []
        params: List[Any] = []

        status_clean = (status or "all").strip().lower()
        if status_clean == "active":
            where_clauses.append("active = 1")
        elif status_clean == "closed":
            where_clauses.append("active = 0")

        df = (date_from or "").strip()
        if df:
            where_clauses.append("substr(time_in, 1, 10) >= ?")
            params.append(df)

        dt = (date_to or "").strip()
        if dt:
            where_clauses.append("substr(time_in, 1, 10) <= ?")
            params.append(dt)

        q_raw = (query or "").strip()
        if q_raw:
            q_like = f"%{q_raw}%"
            q_norm = f"%{normalize_plate(q_raw)}%"
            q_id_str = q_raw.lstrip("#")
            if q_id_str.isdigit():
                where_clauses.append(
                    "(id = ? OR UPPER(plate) LIKE UPPER(?) OR "
                    "REPLACE(REPLACE(REPLACE(UPPER(plate), ' ', ''), '-', ''), '.', '') LIKE ? OR "
                    "LOWER(person_name) LIKE LOWER(?))"
                )
                params.extend([int(q_id_str), q_like, q_norm, q_like])
            else:
                where_clauses.append(
                    "(UPPER(plate) LIKE UPPER(?) OR "
                    "REPLACE(REPLACE(REPLACE(UPPER(plate), ' ', ''), '-', ''), '.', '') LIKE ? OR "
                    "LOWER(person_name) LIKE LOWER(?))"
                )
                params.extend([q_like, q_norm, q_like])

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

        with self._lock:
            total_row = self.conn.execute(
                f"SELECT COUNT(*) FROM parking_sessions {where_sql}",
                params,
            ).fetchone()
            total = int(total_row[0]) if total_row else 0

            rows = self.conn.execute(
                f"""
                SELECT id, person_name, plate, slot_id, checkin_image, checkout_image,
                       time_in, time_out, duration_minutes, fee_vnd, match_score, active
                FROM parking_sessions
                {where_sql}
                ORDER BY id DESC
                LIMIT ? OFFSET ?
                """,
                params + [int(limit), int(offset)],
            ).fetchall()

        return {
            "total": total,
            "sessions": [self._enrich_session_row(dict(r)) for r in rows],
        }

    def get_statistics(self, date_from: str = "", date_to: str = "") -> Dict[str, Any]:
        """Compute parking usage statistics, daily trend, hourly distribution, and top plates."""
        where_clauses: List[str] = []
        params: List[Any] = []

        df = (date_from or "").strip()
        if df:
            where_clauses.append("substr(time_in, 1, 10) >= ?")
            params.append(df)

        dt = (date_to or "").strip()
        if dt:
            where_clauses.append("substr(time_in, 1, 10) <= ?")
            params.append(dt)

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        today_str = datetime.now().strftime("%Y-%m-%d")

        with self._lock:
            summary_row = self.conn.execute(
                f"""
                SELECT
                    COUNT(*) AS total_sessions,
                    SUM(CASE WHEN active = 1 THEN 1 ELSE 0 END) AS active_sessions,
                    SUM(CASE WHEN active = 0 THEN 1 ELSE 0 END) AS completed_sessions,
                    COUNT(DISTINCT REPLACE(REPLACE(REPLACE(UPPER(plate), ' ', ''), '-', ''), '.', '')) AS unique_plates,
                    AVG(CASE WHEN active = 0 AND duration_minutes IS NOT NULL THEN duration_minutes END) AS avg_duration,
                    MAX(CASE WHEN active = 0 AND duration_minutes IS NOT NULL THEN duration_minutes END) AS max_duration,
                    SUM(CASE WHEN active = 0 THEN COALESCE(fee_vnd, 0) ELSE 0 END) AS total_revenue_vnd
                FROM parking_sessions
                {where_sql}
                """,
                params,
            ).fetchone()

            today_row = self.conn.execute(
                """
                SELECT
                    SUM(CASE WHEN substr(time_in, 1, 10) = ? THEN 1 ELSE 0 END) AS today_entries,
                    SUM(CASE WHEN time_out IS NOT NULL AND substr(time_out, 1, 10) = ? THEN 1 ELSE 0 END) AS today_exits,
                    SUM(CASE WHEN active = 0 AND time_out IS NOT NULL AND substr(time_out, 1, 10) = ? THEN COALESCE(fee_vnd, 0) ELSE 0 END) AS today_revenue_vnd
                FROM parking_sessions
                """,
                (today_str, today_str, today_str),
            ).fetchone()

            daily_rows = self.conn.execute(
                f"""
                SELECT
                    substr(time_in, 1, 10) AS day,
                    COUNT(*) AS entries,
                    SUM(CASE WHEN active = 0 THEN 1 ELSE 0 END) AS exits,
                    SUM(CASE WHEN active = 0 THEN COALESCE(fee_vnd, 0) ELSE 0 END) AS revenue_vnd
                FROM parking_sessions
                {where_sql}
                GROUP BY day
                ORDER BY day DESC
                LIMIT 14
                """,
                params,
            ).fetchall()

            hourly_rows = self.conn.execute(
                f"""
                SELECT
                    CAST(substr(time_in, 12, 2) AS INTEGER) AS hour_num,
                    COUNT(*) AS cnt
                FROM parking_sessions
                {where_sql}
                GROUP BY hour_num
                """,
                params,
            ).fetchall()

            top_plate_rows = self.conn.execute(
                f"""
                SELECT
                    UPPER(plate) AS plate,
                    COUNT(*) AS visits,
                    ROUND(AVG(COALESCE(duration_minutes, 0.0)), 1) AS avg_minutes
                FROM parking_sessions
                {where_sql}
                GROUP BY REPLACE(REPLACE(REPLACE(UPPER(plate), ' ', ''), '-', ''), '.', '')
                ORDER BY visits DESC, plate ASC
                LIMIT 5
                """,
                params,
            ).fetchall()

        hour_map = {int(r["hour_num"]): int(r["cnt"]) for r in hourly_rows if r["hour_num"] is not None}
        hourly_distribution = [
            {"hour": f"{h:02d}h", "count": hour_map.get(h, 0)} for h in range(24)
        ]

        daily_counts = [
            {
                "date": r["day"],
                "entries": int(r["entries"] or 0),
                "exits": int(r["exits"] or 0),
                "revenue_vnd": int(r["revenue_vnd"] or 0),
            }
            for r in reversed(daily_rows)
        ]

        top_plates = [
            {
                "plate": r["plate"],
                "visits": int(r["visits"] or 0),
                "avg_duration_minutes": float(r["avg_minutes"] or 0.0),
            }
            for r in top_plate_rows
        ]

        return {
            "total_sessions": int(summary_row["total_sessions"] or 0),
            "active_sessions": int(summary_row["active_sessions"] or 0),
            "completed_sessions": int(summary_row["completed_sessions"] or 0),
            "unique_plates": int(summary_row["unique_plates"] or 0),
            "avg_duration_minutes": round(float(summary_row["avg_duration"] or 0.0), 1),
            "max_duration_minutes": round(float(summary_row["max_duration"] or 0.0), 1),
            "total_revenue_vnd": int(summary_row["total_revenue_vnd"] or 0),
            "today_entries": int(today_row["today_entries"] or 0),
            "today_exits": int(today_row["today_exits"] or 0),
            "today_revenue_vnd": int(today_row["today_revenue_vnd"] or 0),
            "daily_counts": daily_counts,
            "hourly_distribution": hourly_distribution,
            "top_plates": top_plates,
        }

    def close(self) -> None:
        """Close SQLite connection."""
        with self._lock:
            self.conn.close()
