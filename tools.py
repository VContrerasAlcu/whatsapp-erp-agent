from langchain_core.tools import tool
from config import get_connection, BREVO_API_KEY, BREVO_SENDER_NAME, BREVO_SENDER_EMAIL
from decimal import Decimal
from datetime import datetime, date
from qdrant_client import QdrantClient
from langchain_ollama import OllamaEmbeddings
import requests

_qdrant = QdrantClient(host="localhost", port=6333)
_embeddings = OllamaEmbeddings(model="nomic-embed-text", base_url="http://localhost:11434")


def _serializar(valor):
    if isinstance(valor, (datetime, date)):
        return str(valor)
    if isinstance(valor, Decimal):
        return float(valor)
    return valor


# ---------------------------------------------------------------------------
# Identificación (sin restricción de rol)
# ---------------------------------------------------------------------------

@tool
def identificar_usuario(telefono: str) -> dict:
    """
    Dado un número de teléfono, devuelve el id, nombre completo y rol del empleado.
    Devuelve un error si el teléfono no está registrado.
    """
    sql = """
        SELECT e.id, e.nombre, e.apellidos, p.nombre AS rol, p.id AS id_permiso
        FROM entidad e
        JOIN permiso p ON e.id_permiso = p.id
        WHERE e.telefono1 = %s OR e.telefono2 = %s
        LIMIT 1
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (telefono, telefono))
            row = cur.fetchone()

    if not row:
        return {"error": f"Teléfono {telefono} no registrado en el sistema."}

    id_entidad, nombre, apellidos, rol, id_permiso = row
    return {
        "id": id_entidad,
        "nombre": f"{nombre} {apellidos}".strip(),
        "rol": rol,
        "id_permiso": id_permiso,
    }


# ---------------------------------------------------------------------------
# Herramientas de EMPLEADO
# ---------------------------------------------------------------------------

@tool
def mis_fichajes(id_entidad: int, fecha: str = None) -> list[dict]:
    """
    Devuelve los fichajes del empleado. fecha opcional en formato YYYY-MM-DD.
    Solo debe llamarse con el id del propio empleado.
    """
    params = [id_entidad]
    filtro = ""
    if fecha:
        filtro = "AND DATE(fe.fecha_hora) = %s"
        params.append(fecha)

    sql = f"""
        SELECT fe.fecha_hora, tf.nombre AS tipo
        FROM fichaje_empleado fe
        JOIN tipo_movimiento_fichaje tf ON fe.id_tipo_movimiento = tf.id
        WHERE fe.id_entidad_empleado = %s {filtro}
        ORDER BY fe.fecha_hora DESC
        LIMIT 20
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()

    return [{"fecha_hora": str(r[0]), "tipo": r[1]} for r in rows] or [{"mensaje": "No hay fichajes registrados en ese período."}]


@tool
def mis_datos(id_entidad: int) -> dict:
    """
    Devuelve nombre, apellidos, email, teléfono y rol del empleado.
    Solo debe llamarse con el id del propio empleado.
    """
    sql = """
        SELECT e.nombre, e.apellidos, e.email, e.telefono1, p.nombre AS rol
        FROM entidad e
        JOIN permiso p ON e.id_permiso = p.id
        WHERE e.id = %s
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (id_entidad,))
            row = cur.fetchone()

    if not row:
        return {"error": "Empleado no encontrado."}

    return {"nombre": row[0], "apellidos": row[1], "email": row[2],
            "telefono": row[3], "rol": row[4]}


# ---------------------------------------------------------------------------
# Herramientas de ADMINISTRADOR
# ---------------------------------------------------------------------------

@tool
def ventas_resumen(fecha_inicio: str = None, fecha_fin: str = None) -> dict:
    """
    [SOLO ADMINISTRADOR] Total de dinero recaudado y número de tickets vendidos a CLIENTES.
    Úsala para: ¿cuánto facturamos?, ¿cuántos tickets hubo?, ¿cuánto se vendió en mayo?
    NO tiene nada que ver con empleados ni fichajes.
    fecha_inicio y fecha_fin opcionales (YYYY-MM-DD). Sin parámetros devuelve el mes actual.
    Para el total histórico pasa fecha_inicio='2000-01-01'.
    """
    if not fecha_inicio and not fecha_fin:
        hoy = date.today()
        fecha_inicio = hoy.replace(day=1).isoformat()
        fecha_fin = hoy.isoformat()

    params = []
    if fecha_inicio and fecha_fin:
        filtro = "AND DATE(cd.fecha) BETWEEN %s AND %s"
        params = [fecha_inicio, fecha_fin]
    elif fecha_inicio:
        filtro = "AND DATE(cd.fecha) >= %s"
        params = [fecha_inicio]
    elif fecha_fin:
        filtro = "AND DATE(cd.fecha) <= %s"
        params = [fecha_fin]
    else:
        filtro = ""

    sql = f"""
        SELECT COUNT(DISTINCT cd.id_documento) AS num_tickets,
               COALESCE(SUM(c.importe), 0) AS total_ventas
        FROM cab_documento cd
        LEFT JOIN cobro c ON c.id_documento = cd.id_documento
        WHERE cd.id_tipo_documento = 1 {filtro}
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            row = cur.fetchone()

    return {"num_tickets": int(row[0]), "total_ventas": float(row[1])}


@tool
def ultima_venta() -> dict:
    """
    [SOLO ADMINISTRADOR] Fecha e importe del último ticket vendido a un CLIENTE.
    Úsala para: ¿cuándo fue la última venta?, ¿cuál fue el último ticket?
    NO tiene nada que ver con empleados ni con a qué hora se fue alguien.
    """
    sql = """
        SELECT cd.id_documento, cd.fecha, COALESCE(c.importe, 0) AS importe
        FROM cab_documento cd
        LEFT JOIN cobro c ON c.id_documento = cd.id_documento
        WHERE cd.id_tipo_documento = 1
        ORDER BY cd.fecha DESC
        LIMIT 1
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
            row = cur.fetchone()

    if not row:
        return {"error": "No hay ventas registradas."}

    return {"id_documento": row[0], "fecha": str(row[1]), "importe": float(row[2])}


@tool
def fichajes_todos(fecha_inicio: str = None, fecha_fin: str = None) -> list[dict]:
    """
    [SOLO ADMINISTRADOR] Registros de entrada y salida al trabajo de los EMPLEADOS (fichajes).
    Úsala para: ¿a qué hora llegó X?, ¿cuándo se fue Y?, ¿quién trabajó el día Z?,
    ¿a qué hora salió Antonio?, ¿cuál fue el último día que trabajó alguien?
    NO tiene nada que ver con ventas ni tickets de clientes.
    fecha_inicio y fecha_fin opcionales (YYYY-MM-DD). Sin parámetros devuelve los 50 más recientes.
    """
    params = []
    if fecha_inicio and fecha_fin:
        filtro = "WHERE DATE(fe.fecha_hora) BETWEEN %s AND %s"
        params = [fecha_inicio, fecha_fin]
    elif fecha_inicio:
        filtro = "WHERE DATE(fe.fecha_hora) >= %s"
        params = [fecha_inicio]
    elif fecha_fin:
        filtro = "WHERE DATE(fe.fecha_hora) <= %s"
        params = [fecha_fin]
    else:
        filtro = ""

    sql = f"""
        SELECT e.nombre, e.apellidos, fe.fecha_hora, tf.nombre AS tipo
        FROM fichaje_empleado fe
        JOIN entidad e ON fe.id_entidad_empleado = e.id
        JOIN tipo_movimiento_fichaje tf ON fe.id_tipo_movimiento = tf.id
        {filtro}
        ORDER BY fe.fecha_hora DESC
        LIMIT 50
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()

    return [{"empleado": f"{r[0]} {r[1]}".strip(),
             "fecha_hora": str(r[2]), "tipo": r[3]} for r in rows] or [{"mensaje": "No hay fichajes en ese período."}]


@tool
def empleados_trabajando_ahora() -> list[dict]:
    """
    [SOLO ADMINISTRADOR] Devuelve los empleados que están trabajando en este momento,
    es decir, cuyo último fichaje registrado es de tipo entrada (no han fichado salida).
    """
    sql = """
        SELECT DISTINCT ON (fe.id_entidad_empleado)
               e.nombre, e.apellidos, fe.fecha_hora, tf.nombre AS ultimo_fichaje
        FROM fichaje_empleado fe
        JOIN entidad e ON fe.id_entidad_empleado = e.id
        JOIN tipo_movimiento_fichaje tf ON fe.id_tipo_movimiento = tf.id
        ORDER BY fe.id_entidad_empleado, fe.fecha_hora DESC
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
            rows = cur.fetchall()

    trabajando = [
        {"empleado": f"{r[0]} {r[1]}".strip(), "desde": str(r[2])}
        for r in rows if r[3] in ("entrada", "regreso_temporal")
    ]
    return trabajando if trabajando else [{"mensaje": "Ningún empleado está trabajando ahora mismo."}]


@tool
def lista_empleados() -> list[dict]:
    """
    [SOLO ADMINISTRADOR] Lista todos los empleados con nombre y rol.
    """
    sql = """
        SELECT e.id, e.nombre, e.apellidos, p.nombre AS rol
        FROM entidad e
        JOIN permiso p ON e.id_permiso = p.id
        ORDER BY e.nombre
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
            rows = cur.fetchall()

    return [{"id": r[0], "nombre": f"{r[1]} {r[2]}".strip(), "rol": r[3]}
            for r in rows]


@tool
def stock_bajo(umbral: int = 5) -> list[dict]:
    """
    [SOLO ADMINISTRADOR] Artículos con stock por debajo del umbral (por defecto 5).
    """
    sql = """
        SELECT nombre, stock FROM articulo
        WHERE stock < %s ORDER BY stock ASC LIMIT 20
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (umbral,))
            rows = cur.fetchall()

    return [{"articulo": r[0], "stock": r[1]} for r in rows] or [{"mensaje": "No hay artículos con stock bajo."}]


# ---------------------------------------------------------------------------
# Búsqueda semántica en Qdrant (carta, productos, precios)
# ---------------------------------------------------------------------------

@tool
def menu_categoria(categoria: str) -> list[dict]:
    """
    Devuelve los artículos del menú filtrados por categoría.
    Valores válidos para categoria: 'bebidas', 'vinos', 'entrantes', 'principales', 'postres', 'todo'.
    Úsala para: ¿qué bebidas hay?, ¿qué vinos tenéis?, ¿cuáles son los postres?, ¿cuánto cuesta X?
    """
    filtros = {
        "bebidas":    "referencia LIKE 'BEB-%'",
        "vinos":      "referencia LIKE 'VIN-%'",
        "entrantes":  "referencia LIKE 'ENT-%'",
        "principales":"referencia LIKE 'PRI-%'",
        "postres":    "referencia LIKE 'POS-%'",
        "todo":       "1=1",
    }
    condicion = filtros.get(categoria.lower(), "1=1")
    sql = f"""
        SELECT nombre, descripcion_corta, precio_base, referencia
        FROM articulo
        WHERE {condicion}
        ORDER BY referencia
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
            rows = cur.fetchall()

    return [{"nombre": r[0], "descripcion": r[1],
             "precio": float(r[2]), "referencia": r[3]} for r in rows] or [{"mensaje": "No hay artículos en esa categoría."}]


@tool
def buscar_en_carta(consulta: str) -> list[dict]:
    """
    Busca en las DESCRIPCIONES de los platos usando lenguaje natural.
    Úsala SOLO para preguntas sobre ingredientes, alérgenos o características:
    ¿qué lleva la paella?, ¿hay opciones vegetarianas?, ¿qué platos llevan marisco?
    NO la uses para listar categorías — usa menu_categoria para eso.
    Los resultados incluyen una puntuación de similitud (0-1). Lee cada descripción y SOLO
    incluye los platos donde el ingrediente o característica buscada esté mencionada
    explícitamente en el texto. Descarta los que no tengan relación directa.
    """
    vector = _embeddings.embed_query(consulta)
    respuesta = _qdrant.query_points(
        collection_name="restaurante-articulos",
        query=vector,
        limit=5,
        with_payload=True,
    )
    return [
        {"articulo": r.payload["page_content"], "similitud": round(r.score, 3)}
        for r in respuesta.points
    ] or [{"mensaje": "No se encontraron platos que coincidan con esa descripción."}]


# ---------------------------------------------------------------------------
# Búsqueda de empleado por nombre
# ---------------------------------------------------------------------------

@tool
def buscar_empleado(nombre: str) -> list[dict]:
    """
    [SOLO ADMINISTRADOR] Busca empleados cuyo nombre o apellidos contengan el texto indicado.
    Úsala para obtener el email, id o rol de un empleado antes de enviarle un correo.
    Ejemplo: buscar_empleado('Laura') devuelve los datos de Laura Moreno.
    """
    sql = """
        SELECT e.id, e.nombre, e.apellidos, e.email, p.nombre AS rol
        FROM entidad e
        JOIN permiso p ON e.id_permiso = p.id
        WHERE LOWER(e.nombre || ' ' || e.apellidos) LIKE LOWER(%s)
        ORDER BY e.nombre
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (f"%{nombre}%",))
            rows = cur.fetchall()

    return [{"id": r[0], "nombre": f"{r[1]} {r[2]}".strip(),
             "email": r[3], "rol": r[4]} for r in rows] or [{"mensaje": "No se encontró ningún empleado con ese nombre."}]


# ---------------------------------------------------------------------------
# Email
# ---------------------------------------------------------------------------

@tool
def enviar_email(destinatario: str, asunto: str, cuerpo: str) -> dict:
    """
    [SOLO ADMINISTRADOR] Envía un email a la dirección indicada.
    Úsala cuando el usuario pida mandar, enviar o remitir un correo o email.
    destinatario: dirección de email REAL obtenida previamente de buscar_empleado (ej: juan@gmail.com). NUNCA uses un placeholder ni texto descriptivo.
    asunto: línea de asunto del email, clara y descriptiva.
    cuerpo: redacta un email profesional y bien estructurado en español. Incluye: saludo personalizado con el nombre del destinatario, introducción breve explicando el motivo, los datos presentados de forma clara y legible (usa líneas separadas, no todo en una línea), y cierre cordial firmado como 'El equipo de El Patio'. NUNCA pongas todos los datos en una sola línea. Usa saltos de línea para separar secciones. Al listar platos del menú incluye solo el nombre del plato y su descripción; omite referencias, códigos y precios salvo que el usuario los haya pedido explícitamente.
    IMPORTANTE: llama esta herramienta SOLO en una ronda posterior a buscar_empleado, con el email exacto de su resultado.
    """
    payload = {
        "sender": {"name": BREVO_SENDER_NAME, "email": BREVO_SENDER_EMAIL},
        "to": [{"email": destinatario}],
        "subject": asunto,
        "textContent": cuerpo,
    }
    resp = requests.post(
        "https://api.brevo.com/v3/smtp/email",
        json=payload,
        headers={"api-key": BREVO_API_KEY, "Content-Type": "application/json"},
        timeout=10,
    )
    if resp.status_code in (200, 201):
        return {"ok": True, "mensaje": f"Email enviado a {destinatario}."}
    return {"ok": False, "error": resp.text}


# ---------------------------------------------------------------------------
# Conjuntos de herramientas por rol
# ---------------------------------------------------------------------------

TOOLS_EMPLEADO = [mis_fichajes, mis_datos]
TOOLS_ADMIN    = [ventas_resumen, ultima_venta, fichajes_todos, empleados_trabajando_ahora, lista_empleados, stock_bajo, buscar_empleado, enviar_email]
TOOLS_COMUNES  = [identificar_usuario, menu_categoria, buscar_en_carta]
