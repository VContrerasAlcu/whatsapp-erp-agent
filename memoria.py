import redis
import json
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, messages_to_dict, messages_from_dict

TTL_SEGUNDOS = 1800  # 30 minutos
MAX_MENSAJES = 20

_r = redis.Redis(host="localhost", port=6379, decode_responses=True)


def _clave(telefono: str) -> str:
    return f"historial:{telefono}"


def obtener_historial(telefono: str) -> list[BaseMessage]:
    items = _r.lrange(_clave(telefono), 0, -1)
    if not items:
        return []
    dicts = [json.loads(item) for item in items]
    msgs = messages_from_dict(dicts)
    # Descartar ToolMessages y AIMessages intermedios que puedan haberse colado
    return [
        m for m in msgs
        if isinstance(m, HumanMessage)
        or (isinstance(m, AIMessage) and m.content and not getattr(m, "tool_calls", None))
    ]


def guardar_historial(telefono: str, messages: list[BaseMessage]):
    clave = _clave(telefono)
    # Solo guardar la conversación visible: preguntas del usuario y respuestas finales del bot.
    # Excluir ToolMessages e AIMessages intermedios (los que solo tienen tool_calls sin texto).
    visibles = [
        m for m in messages
        if isinstance(m, HumanMessage)
        or (isinstance(m, AIMessage) and m.content and not getattr(m, "tool_calls", None))
    ]
    ultimos = visibles[-MAX_MENSAJES:]
    pipe = _r.pipeline()
    pipe.delete(clave)
    for msg_dict in messages_to_dict(ultimos):
        pipe.rpush(clave, json.dumps(msg_dict, ensure_ascii=False))
    pipe.expire(clave, TTL_SEGUNDOS)
    pipe.execute()


def limpiar_historial(telefono: str):
    _r.delete(_clave(telefono))
