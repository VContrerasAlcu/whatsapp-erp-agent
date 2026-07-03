from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage
from typing import TypedDict, Annotated
from datetime import date, timedelta
import operator
import logging
import json
import re
import uuid

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

import os
from langfuse import Langfuse, propagate_attributes
from langfuse.langchain import CallbackHandler as LangfuseCallbackHandler
from langfuse.types import TraceContext

from config import get_llm, LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST

os.environ["LANGFUSE_PUBLIC_KEY"] = LANGFUSE_PUBLIC_KEY
os.environ["LANGFUSE_SECRET_KEY"] = LANGFUSE_SECRET_KEY
os.environ["LANGFUSE_HOST"] = LANGFUSE_HOST

langfuse = Langfuse()
from tools import TOOLS_COMUNES, TOOLS_EMPLEADO, TOOLS_ADMIN, identificar_usuario
from memoria import obtener_historial, guardar_historial


# ---------------------------------------------------------------------------
# Estado del grafo
# ---------------------------------------------------------------------------

class BotState(TypedDict):
    messages: Annotated[list, operator.add]
    telefono: str
    usuario: dict
    id_permiso: int


# ---------------------------------------------------------------------------
# Nodos
# ---------------------------------------------------------------------------

def nodo_identificar(state: BotState) -> dict:
    resultado = identificar_usuario.invoke({"telefono": state["telefono"]})

    if "error" in resultado:
        msg = AIMessage(content=resultado["error"])
        return {"messages": [msg], "usuario": {}, "id_permiso": -1}

    return {"usuario": resultado, "id_permiso": resultado["id_permiso"]}


def _reparar_tool_use_failed(error_str: str):
    """
    Groq/llama a veces genera <function=nombre{...}</function> en vez de JSON.
    Parseamos ese formato y construimos un AIMessage válido con el tool_call correcto.
    Devuelve AIMessage si se pudo parsear, None si no.
    """
    # Buscar directamente el patrón <function=nombre{...}> sin depender del texto previo
    m = re.search(r"<function=(\w+)(\{[^<]*\})", error_str)
    if not m:
        logger.warning("tool_use_failed: no se pudo parsear el failed_generation")
        return None
    tool_name = m.group(1)
    try:
        args = json.loads(m.group(2))
    except json.JSONDecodeError:
        logger.warning("tool_use_failed: args no es JSON válido: %s", m.group(2))
        return None
    logger.warning("tool_use_failed: parseado y corregido → %s(%s)", tool_name, args)
    return AIMessage(
        content="",
        tool_calls=[{"name": tool_name, "args": args, "id": f"fix_{uuid.uuid4().hex[:8]}"}],
    )


def _sanitizar_messages(messages: list) -> list:
    """Convierte ToolMessage.content a str si Groq lo rechazaría (lista vacía, None o str vacío)."""
    resultado = []
    for msg in messages:
        if isinstance(msg, ToolMessage):
            c = msg.content
            if c is None or c == "" or (isinstance(c, list) and len(c) == 0):
                msg = ToolMessage(
                    content="Sin resultados.",
                    tool_call_id=msg.tool_call_id,
                    name=msg.name,
                )
        resultado.append(msg)
    return resultado


def nodo_agente(state: BotState) -> dict:
    usuario = state["usuario"]
    if not usuario:
        return {"messages": []}

    es_admin = state["id_permiso"] == 1
    tools = TOOLS_COMUNES + (TOOLS_ADMIN if es_admin else TOOLS_EMPLEADO)
    llm = get_llm(admin=es_admin).bind_tools(tools)

    # Pre-calcular fechas para que el LLM solo pase parámetros, no genere SQL
    hoy = date.today()
    primer_dia_mes = hoy.replace(day=1)
    ultimo_dia_mes_pasado = primer_dia_mes - timedelta(days=1)
    primer_dia_mes_pasado = ultimo_dia_mes_pasado.replace(day=1)

    fechas_admin = (
        f" Fechas: hoy={hoy}, mes_actual={primer_dia_mes} a {hoy}, "
        f"mes_pasado={primer_dia_mes_pasado} a {ultimo_dia_mes_pasado}, "
        f"anyo_actual={hoy.replace(month=1, day=1)} a {hoy}."
    ) if es_admin else ""

    system = SystemMessage(content=(
        f"Eres un asistente de gestión empresarial por WhatsApp para el restaurante El Patio."
        f"{fechas_admin}"
        f" El usuario es: {usuario['nombre']} (rol: {usuario['rol']}, id: {usuario['id']})."
        f" {'Administrador con acceso completo a todos los datos.' if es_admin else 'Solo puede consultar sus propios datos (id=' + str(usuario['id']) + ').'}"
        f" Responde en español, de forma concisa y amigable."
        f" IMPORTANTE: responde SOLO con la información que devuelven las herramientas. No añadas datos ni detalles que no estén en los resultados. Cuando una herramienta devuelva una lista, inclúyela COMPLETA en la respuesta."
        f" Al llamar herramientas de empleado usa siempre id_entidad={usuario['id']}."
        f" REGLA CRÍTICA: si ya tienes el resultado de una herramienta en el historial, escribe la respuesta final DIRECTAMENTE. NUNCA llames la misma herramienta dos veces."
        f" FLUJO EMAIL OBLIGATORIO: para enviar un email sigue este orden estrictamente: Ronda 1: llama buscar_empleado para obtener el email del destinatario Y llama cualquier herramienta de datos que necesites (ventas_resumen, fichajes_todos, etc.) en la MISMA ronda. Ronda 2: con los resultados reales ya obtenidos, llama enviar_email usando el email EXACTO de buscar_empleado y los datos EXACTOS de las herramientas de la ronda anterior. NUNCA llames enviar_email en la misma ronda que ventas_resumen u otras herramientas de consulta. NUNCA inventes ni estimes datos en el cuerpo del email."
        f" Usa SIEMPRE el formato JSON estándar para llamar herramientas. NUNCA uses formato XML como <function=nombre{{...}}>."
        f" Cuando envíes un email, tu respuesta de WhatsApp debe ser una confirmación BREVE (1-2 frases). NUNCA copies el cuerpo del email en el WhatsApp."
    ))

    msgs = [system] + _sanitizar_messages(state["messages"])
    try:
        respuesta = llm.invoke(msgs)
    except Exception as e:
        if "tool_use_failed" in str(e):
            respuesta = _reparar_tool_use_failed(str(e))
            if respuesta is None:
                logger.warning("tool_use_failed sin parseo posible, reintentando...")
                respuesta = llm.invoke(msgs)
        else:
            raise

    if hasattr(respuesta, "tool_calls") and respuesta.tool_calls:
        logger.info("TOOL CALLS: %s", [(t["name"], t["args"]) for t in respuesta.tool_calls])
    else:
        logger.info("RESPUESTA DIRECTA: %s", respuesta.content[:150])

    return {"messages": [respuesta]}


def routing(state: BotState) -> str:
    if not state["usuario"]:
        return END

    ultimo = state["messages"][-1]
    if not (hasattr(ultimo, "tool_calls") and ultimo.tool_calls):
        return END

    # Forzar síntesis si ya hay 2 rondas de herramientas ejecutadas
    rondas = sum(1 for m in state["messages"] if isinstance(m, ToolMessage))
    if rondas >= 3:
        logger.warning("Límite de rondas alcanzado (%d), forzando síntesis", rondas)
        return "sintetizar"

    # Forzar síntesis si el LLM repite la misma tool con los mismos args
    calls_previos = set()
    for msg in state["messages"][:-1]:
        if isinstance(msg, AIMessage) and hasattr(msg, "tool_calls"):
            for tc in msg.tool_calls:
                calls_previos.add((tc["name"], str(sorted(tc.get("args", {}).items()))))

    for tc in ultimo.tool_calls:
        key = (tc["name"], str(sorted(tc.get("args", {}).items())))
        if key in calls_previos:
            logger.warning("Tool repetida detectada: %s, forzando síntesis", tc["name"])
            return "sintetizar"

    return "herramientas"


_DATA_TOOLS = {
    "ventas_resumen", "ultima_venta", "fichajes_todos", "empleados_trabajando_ahora",
    "lista_empleados", "stock_bajo", "buscar_empleado", "mis_fichajes", "mis_datos",
    "menu_categoria", "buscar_en_carta",
}


def nodo_herramientas(state: BotState) -> dict:
    """Ejecuta tool calls y garantiza que ToolMessage.content siempre es string válido para Groq."""
    all_tools = TOOLS_COMUNES + TOOLS_EMPLEADO + TOOLS_ADMIN
    tool_map = {t.name: t for t in all_tools}

    ultimo_ai = state["messages"][-1]
    nombres = {tc["name"] for tc in ultimo_ai.tool_calls}
    bloquear_email = "enviar_email" in nombres and bool(nombres & _DATA_TOOLS)

    if bloquear_email:
        logger.warning("enviar_email bloqueado: llamado en la misma ronda que herramientas de datos.")

    nuevos_msgs = []
    for tc in ultimo_ai.tool_calls:
        if bloquear_email and tc["name"] == "enviar_email":
            content = json.dumps({
                "error": "Email bloqueado. Espera los resultados de las otras herramientas de esta ronda y llama enviar_email en la siguiente ronda con los datos REALES obtenidos."
            }, ensure_ascii=False)
        else:
            tool_fn = tool_map.get(tc["name"])
            try:
                if tool_fn is None:
                    raise ValueError(f"Herramienta '{tc['name']}' no encontrada.")
                resultado = tool_fn.invoke(tc["args"])
                content = json.dumps(resultado, ensure_ascii=False, default=str)
            except Exception as e:
                content = f"Error al ejecutar la herramienta: {e}"
                logger.error("Error en herramienta %s: %s", tc["name"], e)

        nuevos_msgs.append(ToolMessage(
            content=content,
            tool_call_id=tc["id"],
            name=tc["name"],
        ))
        logger.info("TOOL RESULT %s: %s", tc["name"], content[:200])

    return {"messages": nuevos_msgs}


def nodo_sintetizar(state: BotState) -> dict:
    """Llama al LLM sin herramientas para forzar una respuesta de texto final."""
    usuario = state["usuario"]
    es_admin = state["id_permiso"] == 1
    llm = get_llm(admin=es_admin)  # sin bind_tools

    system = SystemMessage(content=(
        f"Eres un asistente de gestión empresarial para el restaurante El Patio."
        f" El usuario es: {usuario['nombre']} (rol: {usuario['rol']})."
        f" Basándote EXCLUSIVAMENTE en los resultados de herramientas que ya aparecen en el historial,"
        f" escribe ahora la respuesta final en español de forma concisa y directa, como en WhatsApp."
        f" No inventes datos que no estén en el historial."
        f" NO uses formato de carta (sin 'Estimado', sin 'Atentamente', sin '[Tu nombre]')."
        f" NO generes llamadas a herramientas — solo texto."
    ))

    forzar = HumanMessage(content="Redacta la respuesta final con la información obtenida.")
    respuesta = llm.invoke([system] + _sanitizar_messages(state["messages"]) + [forzar])
    logger.info("SÍNTESIS FORZADA: %s", respuesta.content[:150])
    return {"messages": [respuesta]}


# ---------------------------------------------------------------------------
# Construcción del grafo
# ---------------------------------------------------------------------------

def construir_grafo():
    grafo = StateGraph(BotState)
    grafo.add_node("identificar", nodo_identificar)
    grafo.add_node("agente", nodo_agente)
    grafo.add_node("herramientas", nodo_herramientas)
    grafo.add_node("sintetizar", nodo_sintetizar)

    grafo.set_entry_point("identificar")
    grafo.add_edge("identificar", "agente")
    grafo.add_conditional_edges("agente", routing, {
        "herramientas": "herramientas",
        "sintetizar": "sintetizar",
        END: END,
    })
    grafo.add_edge("herramientas", "agente")
    grafo.add_edge("sintetizar", END)

    return grafo.compile()


app_grafo = construir_grafo()


# ---------------------------------------------------------------------------
# Función pública
# ---------------------------------------------------------------------------

def procesar_mensaje(telefono: str, mensaje: str) -> str:
    trace_id = Langfuse.create_trace_id()
    ctx = TraceContext(trace_id=trace_id)
    session_id = f"{telefono}_{date.today().strftime('%Y%m%d')}"
    langfuse_handler = LangfuseCallbackHandler(trace_context=ctx)

    historial = obtener_historial(telefono)
    estado_inicial = {
        "messages": historial + [HumanMessage(content=mensaje)],
        "telefono": telefono,
        "usuario": {},
        "id_permiso": -1,
    }

    with propagate_attributes(user_id=telefono, session_id=session_id):
        with langfuse.start_as_current_observation(
            trace_context=ctx,
            name="mensaje_whatsapp",
            as_type="agent",
            input={"mensaje": mensaje},
        ):
            try:
                resultado = app_grafo.invoke(estado_inicial, config={"callbacks": [langfuse_handler], "recursion_limit": 10})
                guardar_historial(telefono, resultado["messages"])

                respuesta = "No pude procesar tu consulta."
                for msg in reversed(resultado["messages"]):
                    if isinstance(msg, AIMessage) and msg.content:
                        respuesta = msg.content
                        break

                langfuse.update_current_span(output={"respuesta": respuesta})
                return respuesta
            except Exception as e:
                langfuse.update_current_span(output={"error": str(e)}, level="ERROR")
                raise
            finally:
                langfuse.flush()


# ---------------------------------------------------------------------------
# Prueba rápida en local
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    tel_admin    = os.environ.get("TEST_PHONE_ADMIN", "")
    tel_empleado = os.environ.get("TEST_PHONE_EMPLEADO", "")

    print("=== TEST EMPLEADO ===")
    print(procesar_mensaje(tel_empleado, "¿Cuáles son mis últimos fichajes?"))

    print("\n=== TEST ADMIN ===")
    print(procesar_mensaje(tel_admin, "¿Cuántas ventas hubo el mes pasado?"))
