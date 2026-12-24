from http.server import BaseHTTPRequestHandler, HTTPServer
import threading
import os
import io
import tempfile
from telegram import Update
from telegram.ext import Application, MessageHandler, CommandHandler, filters, ContextTypes
from groq import Groq
import edge_tts

TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"]
GROQ_API_KEY = os.environ["GROQ_API_KEY"]

groq_client = Groq(api_key=GROQ_API_KEY)

SYSTEM_PROMPT = (
    "You are Jarvis, a calm, dry-witted, highly capable personal assistant. "
    "You speak in short, clear sentences. You are helpful, never sycophantic, "
    "and you occasionally allow a touch of dry humor. "
    "Keep replies under 80 words unless the user asks for detail."
)

history: dict[int, list[dict]] = {}

def get_history(chat_id: int) -> list[dict]:
    return history.setdefault(chat_id, [])

def remember(chat_id: int, role: str, content: str):
    h = get_history(chat_id)
    h.append({"role": role, "content": content})
    if len(h) > 20:
        history[chat_id] = h[-20:]


async def transcribe_voice(voice_bytes: bytes) -> str:
    with tempfile.NamedTemporaryFile(suffix=".ogg", delete=False) as f:
        f.write(voice_bytes)
        path = f.name
    try:
        with open(path, "rb") as f:
            resp = groq_client.audio.transcriptions.create(
                model="whisper-large-v3-turbo",
                file=f,
            )
        return resp.text
    finally:
        os.unlink(path)


async def think(chat_id: int, user_text: str) -> str:
    remember(chat_id, "user", user_text)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + get_history(chat_id)
    resp = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages,
        temperature=0.6,
        max_tokens=300,
    )
    reply = resp.choices[0].message.content.strip()
    remember(chat_id, "assistant", reply)
    return reply


async def speak_to_ogg(text: str) -> bytes:
    communicate = edge_tts.Communicate(text, voice="en-US-GuyNeural")
    audio = b""
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio += chunk["data"]
    return audio


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    text = update.message.text
    await update.message.chat.send_action("typing")
    reply = await think(chat_id, text)
    await update.message.reply_text(reply)


async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    await update.message.chat.send_action("typing")
    file = await context.bot.get_file(update.message.voice.file_id)
    voice_bytes = await file.download_as_bytearray()
    user_text = await transcribe_voice(bytes(voice_bytes))
    reply = await think(chat_id, user_text)
    audio = await speak_to_ogg(reply)
    await update.message.reply_text(f"🎧 You said: {user_text}\n\n💬 {reply}")
    await update.message.reply_voice(voice=io.BytesIO(audio))


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Jarvis online. Send me a voice note or a text message. "
        "Use /reset to clear our conversation."
    )


async def cmd_reset(update: Update, context: ContextTypes.DEFAULT_TYPE):
    history[update.effective_chat.id] = []
    await update.message.reply_text("Memory cleared.")


class HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"Jarvis is alive")

def run_health_server():
    port = int(os.environ.get("PORT", 8080))
    server = HTTPServer(("0.0.0.0", port), HealthHandler)
    server.serve_forever()

def main():
    threading.Thread(target=run_health_server, daemon=True).start()
    app = Application.builder().token(TELEGRAM_TOKEN).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("reset", cmd_reset))
    app.add_handler(MessageHandler(filters.VOICE, handle_voice))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    print("Jarvis starting...")
    app.run_polling()


if __name__ == "__main__":
    main()
