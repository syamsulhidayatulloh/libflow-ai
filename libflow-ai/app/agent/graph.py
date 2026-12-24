from datetime import date, timedelta
import json
import time
from typing import Any, Callable
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field, ValidationError

from app.agent.guardrails import evaluate_booking_guardrail, evaluate_borrow_guardrail
from app.agent.llm import get_llm_client, get_model_name
from app.agent.retriever import PolicyRetriever
from app.agent.schemas import (
    BookRoomInput,
    BorrowBookInput,
    CheckRoomInput,
    MemberStatusInput,
    PolicySearchInput,
    RenewLoanInput,
    SearchBooksInput,
)
from app.agent.state import AgentState
from app.config import get_settings
from app.observability.tracer import ExecutionTracer
from app.services import library_service


class RoomDetailInput(BaseModel):
    room_id: str = Field(..., description="Kode ruang rapat, misalnya R-101 atau R-201")


_retriever = PolicyRetriever()

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_policy",
            "description": "Cari aturan resmi peminjaman buku atau booking ruang rapat Universitas Harkat Negeri.",
            "parameters": PolicySearchInput.model_json_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_member_status",
            "description": "Cek profil anggota, status aktif, jumlah buku dipinjam, dan tunggakan denda.",
            "parameters": MemberStatusInput.model_json_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_my_loans",
            "description": "Tampilkan daftar peminjaman buku milik anggota berdasarkan NIM.",
            "parameters": MemberStatusInput.model_json_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_room_detail",
            "description": "Lihat detail ruang rapat (nama, lantai, kapasitas, fasilitas) berdasarkan kode ruang.",
            "parameters": RoomDetailInput.model_json_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_books",
            "description": "Cari katalog buku perpustakaan beserta stok tersedia dan lokasi rak.",
            "parameters": SearchBooksInput.model_json_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "borrow_book",
            "description": "Proses peminjaman buku. Otomatis menerbitkan PDF bukti pinjam jika lolos guardrail, atau membuat antrian persetujuan Pustakawan jika ada denda/kuota penuh.",
            "parameters": BorrowBookInput.model_json_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "renew_book_loan",
            "description": "Perpanjang masa pinjam buku aktif sebanyak 1 kali (7 hari).",
            "parameters": RenewLoanInput.model_json_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_room_availability",
            "description": "Cek ketersediaan ruang rapat pada tanggal dan jam tertentu, sekaligus menyarankan ruang atau jam alternatif bila bentrok.",
            "parameters": CheckRoomInput.model_json_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "book_meeting_room",
            "description": "Proses booking ruang rapat dan terbitkan PDF surat bukti booking. Jika durasi > 2 jam atau anggota punya denda, otomatis dialihkan ke persetujuan Pustakawan (HITL).",
            "parameters": BookRoomInput.model_json_schema(),
        },
    },
]


def _run_with_retry(
    fn,
    tracer: ExecutionTracer,
    tool_name: str,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    max_attempts: int = 2,
):
    last_err = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except library_service.ServiceUnavailableError as exc:
            last_err = exc
            if attempt < max_attempts:
                tracer.retries_count += 1
                tracer.add_step(
                    "OBSERVASI",
                    f"Retry {tool_name} (percobaan {attempt})",
                    f"{exc} — mencoba ulang otomatis...",
                    status="warn",
                )
                if on_event:
                    on_event({
                        "type": "step",
                        "step": tracer.steps[-1],
                    })
                time.sleep(0.35)
    raise last_err  # type: ignore[misc]


def _dispatch_tool(
    name: str,
    raw_args: str,
    state: AgentState,
    tracer: ExecutionTracer,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None, str | None]:
    """Menjalankan tool dengan validasi Pydantic v2, retry, dan guardrail HITL."""
    t0 = time.perf_counter()
    tracer.tool_calls_count += 1
    try:
        parsed_json = json.loads(raw_args) if raw_args else {}
    except json.JSONDecodeError as exc:
        return {"error": f"Argumen JSON tidak valid: {exc}"}, None, None

    approval_created: dict[str, Any] | None = None
    pdf_url: str | None = None

    try:
        if name == "search_policy":
            args = PolicySearchInput.model_validate(parsed_json)
            result: Any = {"policies": _retriever.search(args.query, top_k=3)}

        elif name == "get_member_status":
            args = MemberStatusInput.model_validate(parsed_json)
            data = library_service.get_member(args.nim)
            result = data or {"error": f"Anggota NIM {args.nim} tidak ditemukan."}

        elif name == "list_my_loans":
            args = MemberStatusInput.model_validate(parsed_json)
            result = {"loans": library_service.list_loans(nim=args.nim)}

        elif name == "get_room_detail":
            args = RoomDetailInput.model_validate(parsed_json)
            data = library_service.get_room_detail(room_id=args.room_id)
            result = data or {"error": f"Ruang rapat {args.room_id} tidak ditemukan."}

        elif name == "search_books":
            args = SearchBooksInput.model_validate(parsed_json)
            books = _run_with_retry(
                lambda: library_service.search_books(args.query, args.category),
                tracer,
                name,
                on_event,
            )
            alternatives = []
            for b in books:
                if b["available_copies"] == 0:
                    alternatives.extend(library_service.suggest_alternative_books(b["book_id"]))
            result = {"books": books, "suggested_alternatives": alternatives[:3]}

        elif name == "borrow_book":
            args = BorrowBookInput.model_validate(parsed_json)
            member = library_service.get_member(args.nim)
            if not member:
                raise library_service.BusinessRuleError(f"Anggota NIM {args.nim} tidak ditemukan.")
            books = _run_with_retry(lambda: library_service.search_books(args.book_id), tracer, name)
            book = next((b for b in books if b["book_id"] == args.book_id.upper()), None)
            if not book:
                raise library_service.BusinessRuleError(f"Buku {args.book_id} tidak ditemukan.")
            if book["available_copies"] <= 0:
                alts = library_service.suggest_alternative_books(book["book_id"])
                result = {
                    "status": "OUT_OF_STOCK",
                    "message": f"Stok '{book['title']}' habis.",
                    "alternatives": alts,
                }
            else:
                need_hitl, reason = evaluate_borrow_guardrail(member, book)
                if need_hitl:
                    approval_created = library_service.create_pending_approval(
                        thread_id=state["thread_id"],
                        action_type="borrow_book",
                        nim=member["nim"],
                        summary=f"Pinjam buku {book['book_id']} — {book['title']} ({member['name']})",
                        reason=reason,
                        payload={"nim": member["nim"], "book_id": book["book_id"]},
                    )
                    result = {
                        "status": "WAITING_APPROVAL",
                        "approval_id": approval_created["approval_id"],
                        "reason": reason,
                    }
                else:
                    res = _run_with_retry(
                        lambda: library_service.borrow_book(member["nim"], book["book_id"]),
                        tracer,
                        name,
                    )
                    pdf_url = res.get("pdf_url")
                    result = res

        elif name == "renew_book_loan":
            args = RenewLoanInput.model_validate(parsed_json)
            result = _run_with_retry(lambda: library_service.renew_loan(args.loan_id), tracer, name)

        elif name == "check_room_availability":
            args = CheckRoomInput.model_validate(parsed_json)
            result = _run_with_retry(
                lambda: library_service.check_room_availability(
                    booking_date=args.booking_date,
                    start_hour=args.start_hour,
                    end_hour=args.end_hour,
                    attendees=args.attendees,
                    room_id=args.room_id,
                ),
                tracer,
                name,
            )

        elif name == "book_meeting_room":
            args = BookRoomInput.model_validate(parsed_json)
            member = library_service.get_member(args.nim)
            if not member:
                raise library_service.BusinessRuleError(f"Anggota NIM {args.nim} tidak ditemukan.")

            avail = _run_with_retry(
                lambda: library_service.check_room_availability(
                    booking_date=args.booking_date,
                    start_hour=args.start_hour,
                    end_hour=args.end_hour,
                    attendees=args.attendees,
                    room_id=args.room_id,
                ),
                tracer,
                name,
            )
            req_room = avail.get("requested_room")
            if not req_room:
                raise library_service.BusinessRuleError(f"Ruang {args.room_id} tidak ditemukan.")
            if not req_room["fits_capacity"]:
                result = {
                    "status": "CAPACITY_EXCEEDED",
                    "message": f"{req_room['name']} hanya berkapasitas {req_room['capacity']} orang.",
                    "alternative_rooms": avail["alternative_rooms"],
                }
            elif req_room["conflict"]:
                result = {
                    "status": "CONFLICT",
                    "message": f"{req_room['name']} sudah terisi pada {args.booking_date} {args.start_hour:02d}:00–{args.end_hour:02d}:00.",
                    "alternative_rooms": avail["alternative_rooms"],
                    "alternative_slots": avail["alternative_slots"],
                }
            else:
                need_hitl, reason = evaluate_booking_guardrail(member, args.start_hour, args.end_hour)
                if need_hitl:
                    approval_created = library_service.create_pending_approval(
                        thread_id=state["thread_id"],
                        action_type="book_room",
                        nim=member["nim"],
                        summary=(
                            f"Booking {req_room['name']} ({args.booking_date} "
                            f"{args.start_hour:02d}:00–{args.end_hour:02d}:00, {args.attendees} org)"
                        ),
                        reason=reason,
                        payload={
                            "nim": member["nim"],
                            "room_id": args.room_id.upper(),
                            "booking_date": args.booking_date,
                            "start_hour": args.start_hour,
                            "end_hour": args.end_hour,
                            "attendees": args.attendees,
                            "purpose": args.purpose,
                        },
                    )
                    result = {
                        "status": "WAITING_APPROVAL",
                        "approval_id": approval_created["approval_id"],
                        "reason": reason,
                    }
                else:
                    res = _run_with_retry(
                        lambda: library_service.book_room(
                            nim=member["nim"],
                            room_id=args.room_id,
                            booking_date=args.booking_date,
                            start_hour=args.start_hour,
                            end_hour=args.end_hour,
                            attendees=args.attendees,
                            purpose=args.purpose,
                        ),
                        tracer,
                        name,
                    )
                    pdf_url = res.get("pdf_url")
                    result = res
        else:
            result = {"error": f"Tool '{name}' tidak dikenal."}

        status = "ok"
        if isinstance(result, dict) and result.get("status") in {"WAITING_APPROVAL", "CONFLICT", "OUT_OF_STOCK", "CAPACITY_EXCEEDED"}:
            status = "warn"
    except ValidationError as exc:
        result = {"error": "Validasi skema Pydantic gagal", "detail": exc.errors()}
        status = "error"
    except library_service.ServiceUnavailableError as exc:
        result = {"error": "SERVICE_UNAVAILABLE", "message": str(exc), "suggestion": "Informasikan gangguan sistem sementara ke pemustaka dan sarankan eskalasi ke meja Pustakawan."}
        status = "error"
    except library_service.BusinessRuleError as exc:
        result = {"error": "BUSINESS_RULE", "message": str(exc)}
        status = "warn"

    elapsed = (time.perf_counter() - t0) * 1000
    tracer.add_step(
        "AKSI",
        f"MCP Tool: {name}",
        {"input": parsed_json, "output": result},
        duration_ms=elapsed,
        status=status,
    )
    if on_event:
        on_event({"type": "step", "step": tracer.steps[-1]})
    library_service.log_audit(
        actor="libflow-agent",
        event=f"tool:{name}",
        detail={"input": parsed_json, "status": status},
        thread_id=state["thread_id"],
    )
    return result, approval_created, pdf_url


def run_library_agent(
    thread_id: str,
    nim: str,
    user_message: str,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Menjalankan siklus otonom LangGraph: Retrieve Policy -> Plan/LLM -> Tool Call -> Observe -> Respond."""
    settings = get_settings()
    tracer = ExecutionTracer(thread_id)
    tracer.add_step("TUJUAN", "Memahami tujuan permintaan pemustaka", {"nim": nim, "message": user_message})
    if on_event:
        on_event({"type": "step", "step": tracer.steps[-1]})

    client = get_llm_client()
    model = get_model_name()

    today_str = date.today().isoformat()
    tomorrow_str = (date.today() + timedelta(days=1)).isoformat()

    def retrieve_policy_node(state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        docs = _retriever.search(state["user_message"], top_k=3)
        ctx = "\n\n".join(f"[{d['source']}]\n{d['text']}" for d in docs)
        history = library_service.get_thread_messages(state["thread_id"], limit=16)
        tracer.add_step(
            "RENCANA",
            f"Memuat memori percakapan ({len(history)} pesan) & aturan (BM25)",
            {"policy_sources": [d["source"] for d in docs], "history_count": len(history)},
            duration_ms=(time.perf_counter() - t0) * 1000,
        )
        if on_event:
            on_event({"type": "step", "step": tracer.steps[-1]})
        system_prompt = (
            f"Kamu adalah LibFlow AI, agen otonom resmi {settings.library_name} ({settings.campus_name}).\n"
            f"Tanggal hari ini: {today_str} (besok: {tomorrow_str}).\n"
            f"Mahasiswa yang sedang dilayani memiliki NIM: {nim}.\n\n"
            "Tugas utamamu mengelola HANYA 2 layanan: **Buku** dan **Ruang Rapat**.\n"
            "Prinsip kerja wajib:\n"
            "1. Selalu ingat dan gabungkan informasi dari riwayat percakapan sebelumnya (hari, jam, jumlah peserta, fasilitas, nama ruang, judul/kode buku) — JANGAN menanyakan ulang info yang sudah diberikan pengguna.\n"
            "2. Selalu panggil tool nyata untuk memeriksa data anggota, stok buku, atau ketersediaan ruang—JANGAN mengarang data.\n"
            "3. Jika ruang yang diminta bentrok, gunakan hasil `alternative_rooms` / `alternative_slots` dan tawarkan alternatif yang paling sesuai.\n"
            "4. Jika buku yang diminta stoknya 0, tawarkan `suggested_alternatives` yang tersedia.\n"
            "5. Jika sebuah tool mengembalikan `WAITING_APPROVAL`, jelaskan dengan sopan bahwa permintaan sudah masuk antrian persetujuan Pustakawan beserta `approval_id` dan alasannya.\n"
            "6. Jika terjadi error `SERVICE_UNAVAILABLE`, jangan crash—jelaskan gangguan sistem sementara dengan jujur dan arahkan ke petugas meja informasi.\n"
            "7. Jawab singkat, jelas, terstruktur dalam Bahasa Indonesia (gunakan tabel/list Markdown bila perlu). Sertakan kode transaksi/booking dan tautan PDF jika berhasil diterbitkan.\n\n"
            f"Ringkasan Kebijakan Terkait:\n{ctx}"
        )
        prior_msgs = [
            {"role": m["role"], "content": m["content"]}
            for m in history
            if m["role"] in {"user", "assistant"} and m["content"]
        ]
        return {
            **state,
            "policy_context": ctx,
            "messages": [
                {"role": "system", "content": system_prompt},
                *prior_msgs,
                {"role": "user", "content": state["user_message"]},
            ],
            "iterations": 0,
            "max_steps": settings.max_agent_steps,
            "pdf_urls": [],
            "pending_approval": None,
            "status": "completed",
        }

    def llm_reason_node(state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        iters = state.get("iterations", 0) + 1
        if on_event:
            on_event({"type": "status", "label": f"Iterasi {iters}: DeepSeek menentukan langkah berikutnya..."})
        response = client.chat.completions.create(
            model=model,
            messages=state["messages"],
            tools=TOOL_DEFINITIONS,
            tool_choice="auto",
            temperature=0.1,
        )
        elapsed = (time.perf_counter() - t0) * 1000
        if response.usage:
            tracer.add_usage(response.usage.prompt_tokens, response.usage.completion_tokens)

        msg = response.choices[0].message
        assistant_dict: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            assistant_dict["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in msg.tool_calls
            ]
            tracer.add_step(
                "RENCANA",
                f"Iterasi {iters}: memilih tool ({', '.join(tc.function.name for tc in msg.tool_calls)})",
                [tc.function.name for tc in msg.tool_calls],
                duration_ms=elapsed,
            )
            if on_event:
                on_event({"type": "step", "step": tracer.steps[-1]})
        else:
            tracer.add_step(
                "OBSERVASI",
                f"Iterasi {iters}: menyusun jawaban akhir",
                (msg.content or "")[:240],
                duration_ms=elapsed,
            )
            if on_event:
                on_event({"type": "step", "step": tracer.steps[-1]})

        return {
            **state,
            "iterations": iters,
            "messages": [*state["messages"], assistant_dict],
            "final_answer": msg.content or "",
        }

    def execute_tools_node(state: AgentState) -> AgentState:
        last_msg = state["messages"][-1]
        tool_calls = last_msg.get("tool_calls", [])
        new_messages = list(state["messages"])
        pdf_urls = list(state.get("pdf_urls", []))
        pending = state.get("pending_approval")
        status = state.get("status", "completed")

        for tc in tool_calls:
            fn = tc["function"]
            if on_event:
                on_event({"type": "status", "label": f"Menjalankan tool {fn['name']}..."})
            result, approval, pdf_url = _dispatch_tool(fn["name"], fn["arguments"], state, tracer, on_event)
            if approval:
                pending = approval
                status = "waiting_approval"
            if pdf_url and pdf_url not in pdf_urls:
                pdf_urls.append(pdf_url)
            new_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )

        return {
            **state,
            "messages": new_messages,
            "pdf_urls": pdf_urls,
            "pending_approval": pending,
            "status": status,
        }

    def route_after_llm(state: AgentState) -> str:
        last_msg = state["messages"][-1]
        if last_msg.get("tool_calls") and state.get("iterations", 0) < state.get("max_steps", 8):
            return "execute_tools"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("retrieve_policy", retrieve_policy_node)
    graph.add_node("llm_reason", llm_reason_node)
    graph.add_node("execute_tools", execute_tools_node)

    graph.set_entry_point("retrieve_policy")
    graph.add_edge("retrieve_policy", "llm_reason")
    graph.add_conditional_edges("llm_reason", route_after_llm, {"execute_tools": "execute_tools", END: END})
    graph.add_edge("execute_tools", "llm_reason")

    compiled = graph.compile()
    try:
        final_state = compiled.invoke({"thread_id": thread_id, "nim": nim, "user_message": user_message})
        answer_text = final_state.get("final_answer", "")
        library_service.save_thread_message(thread_id, nim, "user", user_message)
        if answer_text:
            library_service.save_thread_message(thread_id, nim, "assistant", answer_text)
        return {
            "thread_id": thread_id,
            "status": final_state.get("status", "completed"),
            "answer": answer_text,
            "pdf_urls": final_state.get("pdf_urls", []),
            "pending_approval": final_state.get("pending_approval"),
            "trace": tracer.summary(),
        }
    except Exception as exc:
        tracer.add_step("OBSERVASI", "Eksekusi gagal", str(exc), status="error")
        return {
            "thread_id": thread_id,
            "status": "error",
            "answer": f"Maaf, terjadi gangguan saat menghubungi mesin AI: {exc}",
            "pdf_urls": [],
            "pending_approval": None,
            "trace": tracer.summary(),
        }