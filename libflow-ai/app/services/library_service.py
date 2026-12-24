from datetime import date, datetime, timedelta
import hashlib
import json
import uuid
from pathlib import Path
from app.db.database import get_connection
from app.services.pdf_service import generate_booking_pdf, generate_loan_pdf


class ServiceUnavailableError(RuntimeError):
    """Raised when a simulated fault is toggled on for a backend API."""


class BusinessRuleError(ValueError):
    """Raised when a request violates a library rule or entity is missing."""


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def make_idempotency_key(*parts: object) -> str:
    raw = "|".join(str(p).strip().lower() for p in parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def _check_fault(conn, service_name: str) -> None:
    row = conn.execute(
        "SELECT enabled, error_message FROM system_faults WHERE service_name = ?",
        (service_name,),
    ).fetchone()
    if row and row["enabled"]:
        raise ServiceUnavailableError(row["error_message"])


def log_audit(actor: str, event: str, detail: dict, thread_id: str | None = None, db_path: Path | None = None) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute(
            "INSERT INTO audit_logs (thread_id, actor, event, detail_json, created_at) VALUES (?, ?, ?, ?, ?)",
            (thread_id, actor, event, json.dumps(detail, ensure_ascii=False), _now_iso()),
        )
        conn.commit()
    finally:
        conn.close()


def get_member(nim: str, db_path: Path | None = None) -> dict | None:
    conn = get_connection(db_path)
    try:
        row = conn.execute("SELECT * FROM members WHERE nim = ?", (nim.strip(),)).fetchone()
        if not row:
            return None
        active_loans = conn.execute(
            "SELECT COUNT(*) FROM loans WHERE nim = ? AND status = 'ACTIVE'",
            (nim.strip(),),
        ).fetchone()[0]
        data = dict(row)
        data["active_loans_count"] = active_loans
        return data
    finally:
        conn.close()


def list_members(db_path: Path | None = None) -> list[dict]:
    conn = get_connection(db_path)
    try:
        rows = conn.execute("SELECT * FROM members ORDER BY nim").fetchall()
        result = []
        for r in rows:
            item = dict(r)
            item["active_loans_count"] = conn.execute(
                "SELECT COUNT(*) FROM loans WHERE nim = ? AND status = 'ACTIVE'",
                (item["nim"],),
            ).fetchone()[0]
            result.append(item)
        return result
    finally:
        conn.close()


def search_books(query: str = "", category: str = "", db_path: Path | None = None) -> list[dict]:
    conn = get_connection(db_path)
    try:
        _check_fault(conn, "catalog_api")
        sql = "SELECT * FROM books WHERE 1=1"
        params: list[str] = []
        if query.strip():
            like = f"%{query.strip()}%"
            sql += " AND (LOWER(title) LIKE LOWER(?) OR LOWER(author) LIKE LOWER(?) OR LOWER(book_id) LIKE LOWER(?) OR LOWER(category) LIKE LOWER(?))"
            params.extend([like, like, like, like])
        if category.strip():
            sql += " AND LOWER(category) LIKE LOWER(?)"
            params.append(f"%{category.strip()}%")
        sql += " ORDER BY available_copies DESC, book_id ASC"
        rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def suggest_alternative_books(book_id: str, db_path: Path | None = None) -> list[dict]:
    conn = get_connection(db_path)
    try:
        _check_fault(conn, "catalog_api")
        target = conn.execute("SELECT category FROM books WHERE book_id = ?", (book_id,)).fetchone()
        if not target:
            return []
        rows = conn.execute(
            "SELECT * FROM books WHERE category = ? AND book_id != ? AND available_copies > 0 ORDER BY available_copies DESC",
            (target["category"], book_id),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def borrow_book(
    nim: str,
    book_id: str,
    idempotency_key: str | None = None,
    bypass_approval: bool = False,
    db_path: Path | None = None,
) -> dict:
    conn = get_connection(db_path)
    try:
        _check_fault(conn, "catalog_api")
        member = conn.execute("SELECT * FROM members WHERE nim = ?", (nim.strip(),)).fetchone()
        if not member:
            raise BusinessRuleError(f"Anggota dengan NIM {nim} tidak ditemukan.")
        if not member["active"]:
            raise BusinessRuleError(f"Anggota {nim} sedang tidak aktif.")

        book = conn.execute("SELECT * FROM books WHERE book_id = ?", (book_id.strip().upper(),)).fetchone()
        if not book:
            raise BusinessRuleError(f"Buku dengan kode {book_id} tidak ditemukan.")

        idem = idempotency_key or make_idempotency_key("loan", nim, book["book_id"], date.today().isoformat())
        existing = conn.execute("SELECT * FROM loans WHERE idempotency_key = ?", (idem,)).fetchone()
        if existing:
            res = dict(existing)
            res["idempotent_replay"] = True
            return res

        if not bypass_approval and member["fine_amount"] > 0:
            raise BusinessRuleError(
                f"Anggota memiliki tunggakan denda Rp{member['fine_amount']:,}. Wajib persetujuan Pustakawan."
            )

        active_count = conn.execute(
            "SELECT COUNT(*) FROM loans WHERE nim = ? AND status = 'ACTIVE'",
            (member["nim"],),
        ).fetchone()[0]
        if active_count >= 3:
            raise BusinessRuleError("Kuota pinjam penuh (maksimal 3 buku aktif).")

        if book["available_copies"] <= 0:
            raise BusinessRuleError(f"Stok buku '{book['title']}' ({book['book_id']}) sedang habis.")

        loan_id = f"LN-{uuid.uuid4().hex[:6].upper()}"
        today = date.today()
        due = today + timedelta(days=7)

        conn.execute(
            "UPDATE books SET available_copies = available_copies - 1 WHERE book_id = ?",
            (book["book_id"],),
        )
        conn.execute(
            """
            INSERT INTO loans (loan_id, idempotency_key, nim, book_id, loan_date, due_date, renewed, status)
            VALUES (?, ?, ?, ?, ?, ?, 0, 'ACTIVE')
            """,
            (loan_id, idem, member["nim"], book["book_id"], today.isoformat(), due.isoformat()),
        )
        loan_dict = {
            "loan_id": loan_id,
            "nim": member["nim"],
            "book_id": book["book_id"],
            "title": book["title"],
            "loan_date": today.isoformat(),
            "due_date": due.isoformat(),
            "status": "ACTIVE",
        }
        pdf_file = generate_loan_pdf(loan_dict, dict(member), dict(book))
        conn.execute("UPDATE loans SET pdf_filename = ? WHERE loan_id = ?", (pdf_file, loan_id))
        conn.commit()

        loan_dict["pdf_filename"] = pdf_file
        loan_dict["pdf_url"] = f"/pdfs/{pdf_file}"
        loan_dict["idempotent_replay"] = False
        return loan_dict
    finally:
        conn.close()


def renew_loan(loan_id: str, db_path: Path | None = None) -> dict:
    conn = get_connection(db_path)
    try:
        _check_fault(conn, "catalog_api")
        loan = conn.execute("SELECT * FROM loans WHERE loan_id = ?", (loan_id.strip().upper(),)).fetchone()
        if not loan:
            raise BusinessRuleError(f"Transaksi pinjam {loan_id} tidak ditemukan.")
        if loan["status"] != "ACTIVE":
            raise BusinessRuleError("Hanya peminjaman aktif yang bisa diperpanjang.")
        if loan["renewed"]:
            raise BusinessRuleError("Peminjaman ini sudah pernah diperpanjang 1x (batas maksimal).")

        old_due = date.fromisoformat(loan["due_date"])
        new_due = max(old_due, date.today()) + timedelta(days=7)
        conn.execute(
            "UPDATE loans SET due_date = ?, renewed = 1 WHERE loan_id = ?",
            (new_due.isoformat(), loan["loan_id"]),
        )
        conn.commit()
        return {
            "loan_id": loan["loan_id"],
            "book_id": loan["book_id"],
            "old_due_date": loan["due_date"],
            "new_due_date": new_due.isoformat(),
            "status": "RENEWED",
        }
    finally:
        conn.close()


def list_loans(nim: str | None = None, db_path: Path | None = None) -> list[dict]:
    conn = get_connection(db_path)
    try:
        sql = """
            SELECT l.*, b.title AS book_title, m.name AS member_name
            FROM loans l
            JOIN books b ON l.book_id = b.book_id
            JOIN members m ON l.nim = m.nim
        """
        params: list[str] = []
        if nim:
            sql += " WHERE l.nim = ?"
            params.append(nim.strip())
        sql += " ORDER BY l.loan_date DESC, l.loan_id DESC"
        return [dict(r) for r in conn.execute(sql, params).fetchall()]
    finally:
        conn.close()


def list_rooms(db_path: Path | None = None) -> list[dict]:
    conn = get_connection(db_path)
    try:
        return [dict(r) for r in conn.execute("SELECT * FROM rooms ORDER BY room_id").fetchall()]
    finally:
        conn.close()


def get_room_detail(room_id: str, db_path: Path | None = None) -> dict | None:
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM rooms WHERE room_id = ?",
            (room_id.strip().upper(),),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def list_bookings(booking_date: str | None = None, db_path: Path | None = None) -> list[dict]:
    conn = get_connection(db_path)
    try:
        sql = """
            SELECT bk.*, r.name AS room_name, r.floor, m.name AS member_name
            FROM bookings bk
            JOIN rooms r ON bk.room_id = r.room_id
            JOIN members m ON bk.nim = m.nim
            WHERE bk.status = 'CONFIRMED'
        """
        params: list[str] = []
        if booking_date:
            sql += " AND bk.booking_date = ?"
            params.append(booking_date)
        sql += " ORDER BY bk.booking_date ASC, bk.start_hour ASC"
        return [dict(r) for r in conn.execute(sql, params).fetchall()]
    finally:
        conn.close()


def check_room_availability(
    booking_date: str,
    start_hour: int,
    end_hour: int,
    attendees: int = 1,
    room_id: str | None = None,
    db_path: Path | None = None,
) -> dict:
    conn = get_connection(db_path)
    try:
        _check_fault(conn, "booking_api")
        rooms = [dict(r) for r in conn.execute("SELECT * FROM rooms ORDER BY capacity ASC").fetchall()]
        existing = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM bookings WHERE booking_date = ? AND status = 'CONFIRMED'",
                (booking_date,),
            ).fetchall()
        ]

        def has_conflict(rid: str, s: int, e: int) -> bool:
            return any(
                b["room_id"] == rid and s < b["end_hour"] and e > b["start_hour"]
                for b in existing
            )

        requested_status = None
        alternatives = []
        for r in rooms:
            fits = r["capacity"] >= attendees
            conflict = has_conflict(r["room_id"], start_hour, end_hour)
            if room_id and r["room_id"] == room_id.upper():
                requested_status = {
                    **r,
                    "fits_capacity": fits,
                    "available": fits and not conflict,
                    "conflict": conflict,
                }
            elif fits and not conflict:
                alternatives.append({**r, "suggested_date": booking_date, "start_hour": start_hour, "end_hour": end_hour})

        # Also suggest next free 2-hour slot for the requested room
        duration = max(1, end_hour - start_hour)
        alt_slots = []
        if room_id:
            for cand_start in range(8, 20 - duration + 1):
                cand_end = cand_start + duration
                if cand_start == start_hour:
                    continue
                if not has_conflict(room_id.upper(), cand_start, cand_end):
                    alt_slots.append({"room_id": room_id.upper(), "booking_date": booking_date, "start_hour": cand_start, "end_hour": cand_end})
                if len(alt_slots) >= 2:
                    break

        return {
            "booking_date": booking_date,
            "start_hour": start_hour,
            "end_hour": end_hour,
            "attendees": attendees,
            "requested_room": requested_status,
            "alternative_rooms": alternatives,
            "alternative_slots": alt_slots,
        }
    finally:
        conn.close()


def book_room(
    nim: str,
    room_id: str,
    booking_date: str,
    start_hour: int,
    end_hour: int,
    attendees: int,
    purpose: str,
    idempotency_key: str | None = None,
    bypass_approval: bool = False,
    db_path: Path | None = None,
) -> dict:
    conn = get_connection(db_path)
    try:
        _check_fault(conn, "booking_api")
        member = conn.execute("SELECT * FROM members WHERE nim = ?", (nim.strip(),)).fetchone()
        if not member:
            raise BusinessRuleError(f"Anggota dengan NIM {nim} tidak ditemukan.")

        rid = room_id.strip().upper()
        room = conn.execute("SELECT * FROM rooms WHERE room_id = ?", (rid,)).fetchone()
        if not room:
            raise BusinessRuleError(f"Ruang rapat {room_id} tidak ditemukan.")

        if end_hour <= start_hour:
            raise BusinessRuleError("Jam selesai harus lebih besar dari jam mulai.")
        if start_hour < 8 or end_hour > 20:
            raise BusinessRuleError("Jam operasional ruang rapat adalah 08:00–20:00 WIB.")
        if attendees > room["capacity"]:
            raise BusinessRuleError(
                f"Jumlah peserta ({attendees}) melebihi kapasitas {room['name']} ({room['capacity']} orang)."
            )

        idem = idempotency_key or make_idempotency_key("booking", nim, rid, booking_date, start_hour, end_hour)
        existing = conn.execute("SELECT * FROM bookings WHERE idempotency_key = ?", (idem,)).fetchone()
        if existing:
            res = dict(existing)
            res["idempotent_replay"] = True
            return res

        duration = end_hour - start_hour
        if not bypass_approval and (duration > 2 or member["fine_amount"] > 0):
            raise BusinessRuleError(
                "Booking memerlukan persetujuan Pustakawan (durasi > 2 jam atau anggota memiliki denda)."
            )

        conflict = conn.execute(
            """
            SELECT * FROM bookings
            WHERE room_id = ? AND booking_date = ? AND status = 'CONFIRMED'
              AND ? < end_hour AND ? > start_hour
            """,
            (rid, booking_date, start_hour, end_hour),
        ).fetchone()
        if conflict:
            raise BusinessRuleError(
                f"{room['name']} bentrok dengan booking {conflict['booking_id']} ({conflict['start_hour']:02d}:00–{conflict['end_hour']:02d}:00)."
            )

        booking_id = f"BG-{uuid.uuid4().hex[:6].upper()}"
        conn.execute(
            """
            INSERT INTO bookings (booking_id, idempotency_key, nim, room_id, booking_date, start_hour, end_hour, attendees, purpose, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'CONFIRMED')
            """,
            (booking_id, idem, member["nim"], rid, booking_date, start_hour, end_hour, attendees, purpose.strip()),
        )
        booking_dict = {
            "booking_id": booking_id,
            "nim": member["nim"],
            "room_id": rid,
            "room_name": room["name"],
            "booking_date": booking_date,
            "start_hour": start_hour,
            "end_hour": end_hour,
            "attendees": attendees,
            "purpose": purpose.strip(),
            "status": "CONFIRMED",
        }
        pdf_file = generate_booking_pdf(booking_dict, dict(member), dict(room))
        conn.execute("UPDATE bookings SET pdf_filename = ? WHERE booking_id = ?", (pdf_file, booking_id))
        conn.commit()

        booking_dict["pdf_filename"] = pdf_file
        booking_dict["pdf_url"] = f"/pdfs/{pdf_file}"
        booking_dict["idempotent_replay"] = False
        return booking_dict
    finally:
        conn.close()


def create_pending_approval(
    thread_id: str,
    action_type: str,
    nim: str,
    summary: str,
    reason: str,
    payload: dict,
    db_path: Path | None = None,
) -> dict:
    conn = get_connection(db_path)
    try:
        approval_id = f"AP-{uuid.uuid4().hex[:6].upper()}"
        conn.execute(
            """
            INSERT INTO pending_approvals (approval_id, thread_id, action_type, nim, summary, reason, payload_json, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, 'PENDING', ?)
            """,
            (approval_id, thread_id, action_type, nim, summary, reason, json.dumps(payload, ensure_ascii=False), _now_iso()),
        )
        conn.commit()
        return {
            "approval_id": approval_id,
            "thread_id": thread_id,
            "action_type": action_type,
            "nim": nim,
            "summary": summary,
            "reason": reason,
            "payload": payload,
            "status": "PENDING",
        }
    finally:
        conn.close()


def list_pending_approvals(status: str | None = None, db_path: Path | None = None) -> list[dict]:
    conn = get_connection(db_path)
    try:
        sql = "SELECT * FROM pending_approvals"
        params: list[str] = []
        if status:
            sql += " WHERE status = ?"
            params.append(status)
        sql += " ORDER BY created_at DESC"
        rows = conn.execute(sql, params).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["payload"] = json.loads(d.pop("payload_json"))
            out.append(d)
        return out
    finally:
        conn.close()


def resolve_pending_approval(approval_id: str, approved: bool, note: str = "", db_path: Path | None = None) -> dict:
    conn = get_connection(db_path)
    try:
        row = conn.execute("SELECT * FROM pending_approvals WHERE approval_id = ?", (approval_id,)).fetchone()
        if not row:
            raise BusinessRuleError(f"Approval {approval_id} tidak ditemukan.")
        if row["status"] != "PENDING":
            raise BusinessRuleError(f"Approval {approval_id} sudah diproses ({row['status']}).")

        payload = json.loads(row["payload_json"])
        execution_result = None
        new_status = "APPROVED" if approved else "REJECTED"

        if approved:
            if row["action_type"] == "borrow_book":
                execution_result = borrow_book(
                    nim=payload["nim"],
                    book_id=payload["book_id"],
                    bypass_approval=True,
                    db_path=db_path,
                )
            elif row["action_type"] == "book_room":
                execution_result = book_room(
                    nim=payload["nim"],
                    room_id=payload["room_id"],
                    booking_date=payload["booking_date"],
                    start_hour=int(payload["start_hour"]),
                    end_hour=int(payload["end_hour"]),
                    attendees=int(payload["attendees"]),
                    purpose=payload.get("purpose", "Booking Ruang Rapat"),
                    bypass_approval=True,
                    db_path=db_path,
                )

        conn.execute(
            "UPDATE pending_approvals SET status = ?, decision_note = ? WHERE approval_id = ?",
            (new_status, note, approval_id),
        )
        conn.commit()
        return {
            "approval_id": approval_id,
            "status": new_status,
            "decision_note": note,
            "execution_result": execution_result,
        }
    finally:
        conn.close()


def list_faults(db_path: Path | None = None) -> list[dict]:
    conn = get_connection(db_path)
    try:
        return [dict(r) for r in conn.execute("SELECT * FROM system_faults ORDER BY service_name").fetchall()]
    finally:
        conn.close()


def set_fault(service_name: str, enabled: bool, db_path: Path | None = None) -> dict:
    conn = get_connection(db_path)
    try:
        conn.execute(
            "UPDATE system_faults SET enabled = ? WHERE service_name = ?",
            (1 if enabled else 0, service_name),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM system_faults WHERE service_name = ?", (service_name,)).fetchone()
        if not row:
            raise BusinessRuleError(f"Service fault '{service_name}' tidak dikenal.")
        return dict(row)
    finally:
        conn.close()


def list_audit_logs(limit: int = 30, db_path: Path | None = None) -> list[dict]:
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM audit_logs ORDER BY log_id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["detail"] = json.loads(d.pop("detail_json"))
            out.append(d)
        return out
    finally:
        conn.close()


def save_thread_message(
    thread_id: str,
    nim: str,
    role: str,
    content: str,
    db_path: Path | None = None,
) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute(
            "INSERT INTO chat_messages (thread_id, nim, role, content, created_at) VALUES (?, ?, ?, ?, ?)",
            (thread_id, nim, role, content, _now_iso()),
        )
        conn.commit()
    finally:
        conn.close()


def get_thread_messages(thread_id: str, limit: int = 16, db_path: Path | None = None) -> list[dict]:
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT role, content, created_at
            FROM (
                SELECT msg_id, role, content, created_at
                FROM chat_messages
                WHERE thread_id = ?
                ORDER BY msg_id DESC
                LIMIT ?
            ) sub
            ORDER BY msg_id ASC
            """,
            (thread_id, limit),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()