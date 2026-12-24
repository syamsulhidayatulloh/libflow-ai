from pathlib import Path
from app.agent.guardrails import evaluate_booking_guardrail, evaluate_borrow_guardrail
from app.db.database import init_db
from app.db.seed import seed_db
from app.services import library_service


def _setup_test_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "test_libflow.db"
    init_db(db_path)
    seed_db(db_path)
    return db_path


def test_get_room_detail_found_and_missing(tmp_path: Path):
    db_path = _setup_test_db(tmp_path)
    rooms = library_service.list_rooms(db_path=db_path)
    assert rooms

    room_id = rooms[0]["room_id"]
    detail = library_service.get_room_detail(room_id, db_path=db_path)
    assert detail is not None
    assert detail["room_id"] == room_id
    assert "capacity" in detail

    assert library_service.get_room_detail("R-999", db_path=db_path) is None


def test_list_loans_by_nim_and_after_borrow(tmp_path: Path):
    db_path = _setup_test_db(tmp_path)
    members = library_service.list_members(db_path=db_path)
    clean_member = next(
        (m for m in members if m["active"] and m["fine_amount"] == 0),
        members[0],
    )
    nim = clean_member["nim"]

    books = library_service.search_books(db_path=db_path)
    available_book = next((b for b in books if b["available_copies"] > 0), None)
    assert available_book is not None

    loan = library_service.borrow_book(
        nim=nim,
        book_id=available_book["book_id"],
        db_path=db_path,
    )
    loans = library_service.list_loans(nim=nim, db_path=db_path)
    assert any(item["loan_id"] == loan["loan_id"] for item in loans)
    assert all(item["nim"] == nim for item in loans)


def test_guardrails_match_module_rules():
    need_borrow_hitl, _ = evaluate_borrow_guardrail(
        {
            "name": "Syamsul",
            "nim": "25090117",
            "active": True,
            "fine_amount": 15000,
        },
        {"book_id": "BK-01", "title": "Test"},
    )
    assert need_borrow_hitl is True

    need_booking_hitl, _ = evaluate_booking_guardrail(
        {
            "name": "Syamsul",
            "nim": "25090117",
            "active": True,
            "fine_amount": 0,
        },
        start_hour=9,
        end_hour=12,  
    )
    assert need_booking_hitl is True