import os
import tempfile
import requests
from fastapi import FastAPI, Form, BackgroundTasks
from fastapi.responses import Response
from twilio.rest import Client
from agente import procesar_mensaje
from memoria import limpiar_historial
from config import groq_audio_client

TWILIO_ACCOUNT_SID = os.environ["TWILIO_ACCOUNT_SID"]
TWILIO_AUTH_TOKEN  = os.environ["TWILIO_AUTH_TOKEN"]
TWILIO_PHONE       = os.environ["TWILIO_PHONE"]

twilio_client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)

app = FastAPI(title="WhatsApp Bot ERP")


@app.get("/")
def health():
    return {"status": "ok"}


def _transcribir_audio(media_url: str) -> str:
    # Descargar el audio de Twilio (requiere autenticación básica)
    resp = requests.get(media_url, auth=(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN), timeout=15)
    resp.raise_for_status()

    with tempfile.NamedTemporaryFile(suffix=".ogg", delete=False) as f:
        f.write(resp.content)
        tmp_path = f.name

    try:
        with open(tmp_path, "rb") as audio_file:
            transcripcion = groq_audio_client.audio.transcriptions.create(
                model="whisper-large-v3-turbo",
                file=audio_file,
                language="es",
            )
        return transcripcion.text.strip()
    finally:
        os.unlink(tmp_path)


def _procesar_y_responder(
    telefono: str,
    mensaje: str,
    destino_whatsapp: str,
    media_url: str = None,
    media_content_type: str = None,
):
    try:
        # Si es audio, transcribir primero
        if not mensaje and media_url and media_content_type and "audio" in media_content_type:
            mensaje = _transcribir_audio(media_url)

        if not mensaje:
            return

        if mensaje.strip().lower() == "!olvida":
            limpiar_historial(telefono)
            respuesta = "Conversación reiniciada. ¿En qué puedo ayudarte?"
        else:
            respuesta = procesar_mensaje(telefono, mensaje)
    except Exception as e:
        import traceback
        traceback.print_exc()
        respuesta = f"Error interno: {e}"

    twilio_client.messages.create(
        from_=f"whatsapp:{TWILIO_PHONE}",
        to=destino_whatsapp,
        body=respuesta,
    )


@app.post("/whatsapp")
async def whatsapp_webhook(
    background_tasks: BackgroundTasks,
    From: str = Form(...),
    Body: str = Form(""),
    NumMedia: str = Form("0"),
    MediaUrl0: str = Form(None),
    MediaContentType0: str = Form(None),
):
    telefono = From.replace("whatsapp:+34", "").replace("whatsapp:+", "").strip()

    background_tasks.add_task(
        _procesar_y_responder,
        telefono,
        Body.strip(),
        From,
        MediaUrl0 if NumMedia != "0" else None,
        MediaContentType0,
    )

    return Response(
        content='<?xml version="1.0" encoding="UTF-8"?><Response></Response>',
        media_type="text/xml",
    )
