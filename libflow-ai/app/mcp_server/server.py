"""
MCP (Model Context Protocol) Tool Server untuk Perpustakaan Universitas Harkat Negeri.

Menjalankan server MCP via stdio:
    python -m app.mcp_server.server

Seluruh tool ini berbagi lapisan bisnis yang sama dengan LangGraph Agent (`library_service.py`)
sehingga bisa dihubungkan pula ke klien MCP lain seperti Claude Desktop, Cursor, atau IDE AI.
"""
from mcp.server.mcpserver import MCPServer
from app.db.seed import seed_db
from app.services import library_service

mcp = MCPServer("LibFlow-UHN-Library-MCP")


@mcp.tool()
def search_books(query: str = "", category: str = "") -> list[dict]:
    """Cari buku di katalog Perpustakaan Universitas Harkat Negeri."""
    return library_service.search_books(query=query, category=category)


@mcp.tool()
def suggest_alternative_books(book_id: str) -> list[dict]:
    """Cari judul buku alternatif yang masih tersedia jika stok buku habis."""
    return library_service.suggest_alternative_books(book_id=book_id)


@mcp.tool()
def get_member_status(nim: str) -> dict:
    """Cek status keaktifan anggota, jumlah pinjaman aktif, dan tunggakan denda."""
    data = library_service.get_member(nim)
    return data or {"error": f"Anggota {nim} tidak ditemukan."}


@mcp.tool()
def list_my_loans(nim: str) -> list[dict]:
    """Tampilkan daftar peminjaman buku milik anggota berdasarkan NIM."""
    return library_service.list_loans(nim=nim)


@mcp.tool()
def borrow_book(nim: str, book_id: str) -> dict:
    """Pinjamkan buku kepada anggota aktif tanpa denda dan terbitkan PDF bukti pinjam."""
    return library_service.borrow_book(nim=nim, book_id=book_id)


@mcp.tool()
def renew_book_loan(loan_id: str) -> dict:
    """Perpanjang masa pinjam buku aktif sebanyak 1 kali (7 hari)."""
    return library_service.renew_loan(loan_id=loan_id)


@mcp.tool()
def get_room_detail(room_id: str) -> dict:
    """Lihat detail ruang rapat (nama, lantai, kapasitas, fasilitas) berdasarkan kode ruang."""
    data = library_service.get_room_detail(room_id=room_id)
    return data or {"error": f"Ruang rapat {room_id} tidak ditemukan."}


@mcp.tool()
def check_room_availability(booking_date: str, start_hour: int, end_hour: int, attendees: int = 1, room_id: str = "") -> dict:
    """Cek ketersediaan ruang rapat serta sarankan ruang atau jam alternatif bila bentrok."""
    return library_service.check_room_availability(
        booking_date=booking_date,
        start_hour=start_hour,
        end_hour=end_hour,
        attendees=attendees,
        room_id=room_id or None,
    )


@mcp.tool()
def book_meeting_room(
    nim: str,
    room_id: str,
    booking_date: str,
    start_hour: int,
    end_hour: int,
    attendees: int,
    purpose: str,
) -> dict:
    """Booking ruang rapat dan terbitkan PDF surat bukti booking resmi."""
    return library_service.book_room(
        nim=nim,
        room_id=room_id,
        booking_date=booking_date,
        start_hour=start_hour,
        end_hour=end_hour,
        attendees=attendees,
        purpose=purpose,
    )


if __name__ == "__main__":
    seed_db()
    mcp.run()