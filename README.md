# Speak Machine — Self-Hosted English Speaking Practice

A lightweight self-hosted web app for spoken English practice using:
- **STT (Speech-to-Text):** `faster-whisper` (CPU, int8)
- **LLM:** any OpenAI-compatible `/v1/chat/completions` endpoint
- **TTS (Text-to-Speech):** `Kokoro-82M` ONNX (CPU, 24 kHz WAV)
- **Backend:** FastAPI + SQLite
- **Frontend:** Mobile-friendly single-page app with real-time NDJSON stage streaming

## Features
- Voice recording (`MediaRecorder`) and text input
- Two built-in system prompts:
  - **Free Talk** — natural English conversation
  - **Tutor** — natural spoken reply + structured feedback in a dedicated side panel (gray card with mistake underlines and full corrected sentence when errors are found, green card when error-free)
- **Retry ("Переговорить")** button on user messages to rewind and re-speak with the correction visible
- Real-time processing stage indicator (`STT -> LLM -> TTS`)
- Play / Stop controls and voice selection (US/UK male & female voices)
- Password-protected cookie session

## Quick Start
```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Download Kokoro-82M ONNX weights
mkdir -p models
curl -L -o models/kokoro-v1.0.onnx https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx
curl -L -o models/voices-v1.0.bin https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin

cp .env.example .env
# Edit .env with your LLM endpoint, API key, and APP_PASSWORD

uvicorn app:app --host 0.0.0.0 --port 8095
```
