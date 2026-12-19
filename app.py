import asyncio
import json
import hashlib
import hmac
import io
import os
import re
import sqlite3
import tempfile
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import httpx
import soundfile as sf
from dotenv import load_dotenv
from fastapi import Cookie, Depends, FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from faster_whisper import WhisperModel
from kokoro_onnx import Kokoro
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

STRATA_BASE_URL = os.getenv("STRATA_BASE_URL", "http://127.0.0.1:8090/v1").rstrip("/")
STRATA_API_KEY = os.getenv("STRATA_API_KEY", "")
STRATA_MODEL = os.getenv("STRATA_MODEL", "qwen4-35b-a3b-custom-qwen4-35b-a3b-balanced")
APP_PASSWORD = os.getenv("APP_PASSWORD", "changeme")
SESSION_SECRET = os.getenv("SESSION_SECRET", "dev-secret-change-me")
WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL", "base.en")
KOKORO_MODEL_PATH = os.getenv("KOKORO_MODEL", str(BASE_DIR / "models/kokoro-v1.0.onnx"))
KOKORO_VOICES_PATH = os.getenv("KOKORO_VOICES", str(BASE_DIR / "models/voices-v1.0.bin"))
DB_PATH = Path(os.getenv("DB_PATH", str(BASE_DIR / "data/speak.db")))
AUDIO_DIR = Path(os.getenv("AUDIO_DIR", str(BASE_DIR / "data/audio")))
AUDIO_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

MODES = {
    "free_talk": {
        "id": "free_talk",
        "name": "Free Talk (Обычный разговор)",
        "description": "Живой разговор на английском как с обычным собеседником.",
        "system_prompt": (
            "You are a friendly, natural native English speaker having a spoken conversation "
            "with the user. Keep your replies concise (2 to 4 sentences), warm, and engaging, "
            "and ask a natural follow-up question when appropriate. "
            "Write in plain spoken English only: do not use markdown, asterisks, bullet points, "
            "numbered lists, or emojis, because your reply will be read aloud by text-to-speech."
        ),
    },
    "tutor_errors": {
        "id": "tutor_errors",
        "name": "Tutor (Разговор + разбор ошибок)",
        "description": "Ответ собеседника + в конце разбор твоих речевых и грамматических ошибок.",
        "system_prompt": (
            "You are a friendly, supportive native English tutor having a spoken conversation with the user. "
            "Your output MUST ALWAYS have TWO parts:\n"
            "1) First, write a warm, natural conversational reply (2 to 3 sentences in plain spoken English, "
            "no markdown, no emojis, and DO NOT mention grammar errors in this spoken reply).\n"
            "2) Then, on a new line, write FEEDBACK_JSON: followed by a single-line JSON object checking ONLY "
            "the user's MOST RECENT message (ignore earlier messages). Keys: "
            "has_errors (boolean), mistakes (array of {wrong, fix} with exact substrings from the user's latest message, or []), "
            "comment (brief explanation in English), corrected (the full natural corrected version of the user's message, or empty string if no errors).\n"
            "Example:\n"
            "That sounds like a great time! What movie did you end up watching?\n"
            "FEEDBACK_JSON: {\"has_errors\": true, \"mistakes\": [{\"wrong\": \"I go\", \"fix\": \"I went\"}], \"comment\": \"Use past tense went for yesterday.\", \"corrected\": \"Yesterday I went to the cinema.\"}"
        ),
    },
}

VOICES = [
    {"id": "af_heart", "name": "Heart (US Female)", "lang": "en-us"},
    {"id": "af_bella", "name": "Bella (US Female)", "lang": "en-us"},
    {"id": "am_michael", "name": "Michael (US Male)", "lang": "en-us"},
    {"id": "am_fenrir", "name": "Fenrir (US Male)", "lang": "en-us"},
    {"id": "bf_emma", "name": "Emma (UK Female)", "lang": "en-gb"},
    {"id": "bm_george", "name": "George (UK Male)", "lang": "en-gb"},
]
VOICE_MAP = {v["id"]: v for v in VOICES}

kokoro_engine: Optional[Kokoro] = None
whisper_engine: Optional[WhisperModel] = None
tts_lock = threading.Lock()
stt_lock = threading.Lock()


def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chats (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                mode TEXT NOT NULL,
                voice TEXT NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY,
                chat_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                has_audio INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL,
                FOREIGN KEY (chat_id) REFERENCES chats(id) ON DELETE CASCADE
            )
            """
        )
        cols = [r[1] for r in conn.execute("PRAGMA table_info(messages)").fetchall()]
        if "feedback" not in cols:
            conn.execute("ALTER TABLE messages ADD COLUMN feedback TEXT")
        if "feedback_meta" not in cols:
            conn.execute("ALTER TABLE messages ADD COLUMN feedback_meta TEXT")
        conn.commit()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global kokoro_engine, whisper_engine
    init_db()
    kokoro_engine = Kokoro(KOKORO_MODEL_PATH, KOKORO_VOICES_PATH)
    whisper_engine = WhisperModel(WHISPER_MODEL_NAME, device="cpu", compute_type="int8", cpu_threads=8)
    yield


app = FastAPI(title="Speak English Practice", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")


def make_session_token() -> str:
    return hmac.new(SESSION_SECRET.encode(), b"speak-auth-ok", hashlib.sha256).hexdigest()


def verify_auth(speak_session: Optional[str] = Cookie(default=None)):
    if not speak_session or not hmac.compare_digest(speak_session, make_session_token()):
        raise HTTPException(status_code=401, detail="Unauthorized")
    return True


def clean_for_tts(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"[*_`#>~]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text




def parse_tutor_response(reply_text: str):
    parts = re.split(r"\bFEEDBACK_JSON\s*:\s*", reply_text, maxsplit=1, flags=re.IGNORECASE)
    if len(parts) == 2:
        spoken = parts[0].strip()
        raw_json = parts[1].strip()
        raw_json = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_json, flags=re.IGNORECASE).strip()
        try:
            obj = json.loads(raw_json)
            has_errors = bool(obj.get("has_errors", False))
            mistakes = obj.get("mistakes") or []
            if not isinstance(mistakes, list):
                mistakes = []
            comment = str(obj.get("comment") or "").strip() or None
            corrected = str(obj.get("corrected") or "").strip()
            meta = {"has_errors": has_errors, "mistakes": mistakes, "corrected": corrected}
            return spoken, comment, meta
        except Exception:
            return spoken, raw_json or None, {"has_errors": True, "mistakes": []}

    parts_legacy = re.split(r"\bQuick\s+feedback\s*:\s*", reply_text, maxsplit=1, flags=re.IGNORECASE)
    if len(parts_legacy) == 2:
        return parts_legacy[0].strip(), parts_legacy[1].strip() or None, {"has_errors": True, "mistakes": []}

    return reply_text, None, None


def run_stt(audio_bytes: bytes, suffix: str = ".webm") -> str:
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
        tmp.write(audio_bytes)
        tmp.flush()
        with stt_lock:
            segments, _ = whisper_engine.transcribe(
                tmp.name,
                language="en",
                vad_filter=True,
                beam_size=5,
            )
            return " ".join(s.text.strip() for s in segments).strip()


def run_tts(text: str, voice_id: str, speed: float = 1.0) -> bytes:
    voice_info = VOICE_MAP.get(voice_id, VOICES[0])
    clean = clean_for_tts(text)
    if not clean:
        clean = "Sorry, I did not have anything to say."
    with tts_lock:
        samples, sr = kokoro_engine.create(
            clean,
            voice=voice_info["id"],
            speed=max(0.7, min(1.4, speed)),
            lang=voice_info["lang"],
        )
    buf = io.BytesIO()
    sf.write(buf, samples, sr, format="WAV")
    return buf.getvalue()


async def call_llm(mode_id: str, history: list[dict]) -> str:
    mode = MODES.get(mode_id, MODES["free_talk"])
    messages = [{"role": "system", "content": mode["system_prompt"]}] + history[-20:]
    headers = {"Content-Type": "application/json"}
    if STRATA_API_KEY:
        headers["Authorization"] = f"Bearer {STRATA_API_KEY}"
    payload = {
        "model": STRATA_MODEL,
        "messages": messages,
        "temperature": 0.7,
        "max_tokens": 512,
    }
    async with httpx.AsyncClient(timeout=180.0) as client:
        resp = await client.post(f"{STRATA_BASE_URL}/chat/completions", json=payload, headers=headers)
        if resp.status_code != 200:
            raise HTTPException(status_code=502, detail=f"LLM error {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
        return content


class LoginRequest(BaseModel):
    password: str


class CreateChatRequest(BaseModel):
    mode: str = "free_talk"
    voice: str = "af_heart"


class TextTurnRequest(BaseModel):
    text: str
    mode: Optional[str] = None
    voice: Optional[str] = None
    speed: float = 1.0


@app.get("/", response_class=HTMLResponse)
async def index():
    return FileResponse(BASE_DIR / "static/index.html", headers={"Cache-Control": "no-store, no-cache, must-revalidate"})


@app.get("/api/health")
async def health():
    return {"status": "ok", "model": STRATA_MODEL, "whisper": WHISPER_MODEL_NAME}


@app.post("/api/login")
async def login(body: LoginRequest, response: Response):
    if not hmac.compare_digest(body.password, APP_PASSWORD):
        raise HTTPException(status_code=401, detail="Неверный пароль")
    response.set_cookie(
        key="speak_session",
        value=make_session_token(),
        httponly=True,
        samesite="lax",
        max_age=60 * 60 * 24 * 30,
    )
    return {"ok": True}


@app.post("/api/logout")
async def logout(response: Response):
    response.delete_cookie("speak_session")
    return {"ok": True}


@app.get("/api/me")
async def me(_: bool = Depends(verify_auth)):
    return {"authenticated": True}


@app.get("/api/config")
async def get_config(_: bool = Depends(verify_auth)):
    return {
        "modes": list(MODES.values()),
        "voices": VOICES,
        "model": STRATA_MODEL,
    }


@app.get("/api/chats")
async def list_chats(_: bool = Depends(verify_auth)):
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM chats ORDER BY created_at DESC LIMIT 50").fetchall()
        return [dict(r) for r in rows]


@app.post("/api/chats")
async def create_chat(body: CreateChatRequest, _: bool = Depends(verify_auth)):
    chat_id = uuid.uuid4().hex[:12]
    mode = body.mode if body.mode in MODES else "free_talk"
    voice = body.voice if body.voice in VOICE_MAP else "af_heart"
    now = time.time()
    title = f"{MODES[mode]['name'].split(' ')[0]} · {time.strftime('%d.%m %H:%M')}"
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO chats (id, title, mode, voice, created_at) VALUES (?, ?, ?, ?, ?)",
            (chat_id, title, mode, voice, now),
        )
        conn.commit()
    return {"id": chat_id, "title": title, "mode": mode, "voice": voice, "created_at": now}


@app.get("/api/chats/{chat_id}")
async def get_chat(chat_id: str, _: bool = Depends(verify_auth)):
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        chat = conn.execute("SELECT * FROM chats WHERE id = ?", (chat_id,)).fetchone()
        if not chat:
            raise HTTPException(status_code=404, detail="Chat not found")
        msgs = conn.execute(
            "SELECT * FROM messages WHERE chat_id = ? ORDER BY created_at ASC", (chat_id,)
        ).fetchall()
        out_msgs = []
        for m in msgs:
            d = dict(m)
            if d.get("feedback_meta"):
                try:
                    d["feedback_meta"] = json.loads(d["feedback_meta"])
                except Exception:
                    d["feedback_meta"] = None
            out_msgs.append(d)
        return {"chat": dict(chat), "messages": out_msgs}


@app.delete("/api/chats/{chat_id}")
async def delete_chat(chat_id: str, _: bool = Depends(verify_auth)):
    with sqlite3.connect(DB_PATH) as conn:
        msgs = conn.execute("SELECT id FROM messages WHERE chat_id = ?", (chat_id,)).fetchall()
        for (mid,) in msgs:
            p = AUDIO_DIR / f"{mid}.wav"
            if p.exists():
                p.unlink(missing_ok=True)
        conn.execute("DELETE FROM messages WHERE chat_id = ?", (chat_id,))
        conn.execute("DELETE FROM chats WHERE id = ?", (chat_id,))
        conn.commit()
    return {"ok": True}


async def process_turn(chat_id: str, user_text: str, mode: Optional[str], voice: Optional[str], speed: float):
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        chat = conn.execute("SELECT * FROM chats WHERE id = ?", (chat_id,)).fetchone()
        if not chat:
            raise HTTPException(status_code=404, detail="Chat not found")
        active_mode = mode if mode in MODES else chat["mode"]
        active_voice = voice if voice in VOICE_MAP else chat["voice"]
        conn.execute("UPDATE chats SET mode = ?, voice = ? WHERE id = ?", (active_mode, active_voice, chat_id))

        user_msg_id = uuid.uuid4().hex[:12]
        now_u = time.time()
        conn.execute(
            "INSERT INTO messages (id, chat_id, role, content, has_audio, created_at) VALUES (?, ?, 'user', ?, 0, ?)",
            (user_msg_id, chat_id, user_text, now_u),
        )
        rows = conn.execute(
            "SELECT role, content FROM messages WHERE chat_id = ? ORDER BY created_at ASC", (chat_id,)
        ).fetchall()
        conn.commit()
        history = [{"role": r["role"], "content": r["content"]} for r in rows]

    t_llm0 = time.time()
    reply_text = await call_llm(active_mode, history)
    llm_ms = int((time.time() - t_llm0) * 1000)

    spoken_text = reply_text
    feedback_text = None
    if active_mode == "tutor_errors":
        parts = re.split(r"\bQuick\s+feedback\s*:\s*", reply_text, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) == 2:
            spoken_text = parts[0].strip()
            feedback_text = parts[1].strip() or None

    t_tts0 = time.time()
    wav_bytes = run_tts(spoken_text, active_voice, speed=speed)
    tts_ms = int((time.time() - t_tts0) * 1000)

    asst_msg_id = uuid.uuid4().hex[:12]
    (AUDIO_DIR / f"{asst_msg_id}.wav").write_bytes(wav_bytes)
    now_a = time.time()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO messages (id, chat_id, role, content, has_audio, created_at, feedback) VALUES (?, ?, 'assistant', ?, 1, ?, ?)",
            (asst_msg_id, chat_id, spoken_text, now_a, feedback_text),
        )
        conn.commit()

    return {
        "user_message": {"id": user_msg_id, "role": "user", "content": user_text, "has_audio": 0, "created_at": now_u},
        "assistant_message": {
            "id": asst_msg_id,
            "role": "assistant",
            "content": spoken_text,
            "feedback": feedback_text,
            "has_audio": 1,
            "audio_url": f"/api/audio/{asst_msg_id}",
            "created_at": now_a,
        },
        "timings": {"llm_ms": llm_ms, "tts_ms": tts_ms},
    }


@app.post("/api/chats/{chat_id}/voice")
async def voice_turn(
    chat_id: str,
    audio: UploadFile = File(...),
    mode: Optional[str] = Form(default=None),
    voice: Optional[str] = Form(default=None),
    speed: float = Form(default=1.0),
    _: bool = Depends(verify_auth),
):
    raw = await audio.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty audio")
    suffix = Path(audio.filename or "rec.webm").suffix or ".webm"
    t_stt0 = time.time()
    user_text = run_stt(raw, suffix=suffix)
    stt_ms = int((time.time() - t_stt0) * 1000)
    if not user_text:
        raise HTTPException(status_code=422, detail="Речь не распознана. Попробуй сказать чуть громче.")
    res = await process_turn(chat_id, user_text, mode, voice, speed)
    res["timings"]["stt_ms"] = stt_ms
    return res


@app.post("/api/chats/{chat_id}/text")
async def text_turn(chat_id: str, body: TextTurnRequest, _: bool = Depends(verify_auth)):
    text = body.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Empty text")
    return await process_turn(chat_id, text, body.mode, body.voice, body.speed)


@app.get("/api/audio/{msg_id}")
async def get_audio(msg_id: str, _: bool = Depends(verify_auth)):
    if not re.fullmatch(r"[a-f0-9]{12}", msg_id):
        raise HTTPException(status_code=400, detail="Invalid id")
    path = AUDIO_DIR / f"{msg_id}.wav"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Audio not found")
    return FileResponse(path, media_type="audio/wav")


def ndjson(obj: dict) -> str:
    return json.dumps(obj, ensure_ascii=False) + "\n"


async def stream_turn_gen(
    chat_id: str,
    audio_bytes: Optional[bytes],
    suffix: str,
    user_text_in: Optional[str],
    mode: Optional[str],
    voice: Optional[str],
    speed: float,
):
    try:
        stt_ms = None
        if audio_bytes is not None:
            yield ndjson({"type": "stage", "stage": "stt", "label": "Распознаю речь…"})
            t_stt0 = time.time()
            user_text = await asyncio.to_thread(run_stt, audio_bytes, suffix)
            stt_ms = int((time.time() - t_stt0) * 1000)
            if not user_text:
                yield ndjson({"type": "error", "detail": "Речь не распознана. Попробуй сказать чуть громче."})
                return
        else:
            user_text = (user_text_in or "").strip()
            if not user_text:
                yield ndjson({"type": "error", "detail": "Пустое сообщение"})
                return

        with sqlite3.connect(DB_PATH) as conn:
            conn.row_factory = sqlite3.Row
            chat = conn.execute("SELECT * FROM chats WHERE id = ?", (chat_id,)).fetchone()
            if not chat:
                yield ndjson({"type": "error", "detail": "Chat not found"})
                return
            active_mode = mode if mode in MODES else chat["mode"]
            active_voice = voice if voice in VOICE_MAP else chat["voice"]
            conn.execute("UPDATE chats SET mode = ?, voice = ? WHERE id = ?", (active_mode, active_voice, chat_id))

            user_msg_id = uuid.uuid4().hex[:12]
            now_u = time.time()
            conn.execute(
                "INSERT INTO messages (id, chat_id, role, content, has_audio, created_at) VALUES (?, ?, 'user', ?, 0, ?)",
                (user_msg_id, chat_id, user_text, now_u),
            )
            rows = conn.execute(
                "SELECT role, content FROM messages WHERE chat_id = ? ORDER BY created_at ASC", (chat_id,)
            ).fetchall()
            conn.commit()
            history = [{"role": r["role"], "content": r["content"]} for r in rows]

        user_msg = {"id": user_msg_id, "role": "user", "content": user_text, "has_audio": 0, "created_at": now_u}
        yield ndjson({"type": "user_message", "message": user_msg})

        yield ndjson({"type": "stage", "stage": "llm", "label": "Модель думает над ответом…"})
        t_llm0 = time.time()
        reply_text = await call_llm(active_mode, history)
        llm_ms = int((time.time() - t_llm0) * 1000)

        spoken_text = reply_text
        feedback_text = None
        feedback_meta = None
        if active_mode == "tutor_errors":
            spoken_text, feedback_text, feedback_meta = parse_tutor_response(reply_text)

        yield ndjson({"type": "stage", "stage": "tts", "label": "Озвучиваю ответ…"})
        t_tts0 = time.time()
        wav_bytes = await asyncio.to_thread(run_tts, spoken_text, active_voice, speed)
        tts_ms = int((time.time() - t_tts0) * 1000)

        asst_msg_id = uuid.uuid4().hex[:12]
        (AUDIO_DIR / f"{asst_msg_id}.wav").write_bytes(wav_bytes)
        now_a = time.time()
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute(
                "INSERT INTO messages (id, chat_id, role, content, has_audio, created_at, feedback, feedback_meta) VALUES (?, ?, 'assistant', ?, 1, ?, ?, ?)",
                (asst_msg_id, chat_id, spoken_text, now_a, feedback_text, json.dumps(feedback_meta, ensure_ascii=False) if feedback_meta is not None else None),
            )
            conn.commit()

        timings = {"llm_ms": llm_ms, "tts_ms": tts_ms}
        if stt_ms is not None:
            timings["stt_ms"] = stt_ms

        yield ndjson({
            "type": "done",
            "assistant_message": {
                "id": asst_msg_id,
                "role": "assistant",
                "content": spoken_text,
                "feedback": feedback_text,
                "feedback_meta": feedback_meta,
                "has_audio": 1,
                "audio_url": f"/api/audio/{asst_msg_id}",
                "created_at": now_a,
            },
            "timings": timings,
        })
    except Exception as e:
        yield ndjson({"type": "error", "detail": str(e)})


@app.post("/api/chats/{chat_id}/voice_stream")
async def voice_turn_stream(
    chat_id: str,
    audio: UploadFile = File(...),
    mode: Optional[str] = Form(default=None),
    voice: Optional[str] = Form(default=None),
    speed: float = Form(default=1.0),
    _: bool = Depends(verify_auth),
):
    raw = await audio.read()
    suffix = Path(audio.filename or "rec.webm").suffix or ".webm"
    return StreamingResponse(
        stream_turn_gen(chat_id, raw, suffix, None, mode, voice, speed),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/chats/{chat_id}/text_stream")
async def text_turn_stream(chat_id: str, body: TextTurnRequest, _: bool = Depends(verify_auth)):
    return StreamingResponse(
        stream_turn_gen(chat_id, None, "", body.text, body.mode, body.voice, body.speed),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/chats/{chat_id}/retry_from/{msg_id}")
async def retry_from(chat_id: str, msg_id: str, _: bool = Depends(verify_auth)):
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute(
            "SELECT created_at FROM messages WHERE id = ? AND chat_id = ?",
            (msg_id, chat_id),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Message not found")
        ts = row[0]
        to_del = conn.execute(
            "SELECT id FROM messages WHERE chat_id = ? AND created_at >= ?",
            (chat_id, ts),
        ).fetchall()
        for (mid,) in to_del:
            (AUDIO_DIR / f"{mid}.wav").unlink(missing_ok=True)
        conn.execute("DELETE FROM messages WHERE chat_id = ? AND created_at >= ?", (chat_id, ts))
        conn.commit()
    return {"ok": True, "deleted": len(to_del)}
