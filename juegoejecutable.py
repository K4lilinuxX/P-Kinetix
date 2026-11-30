import math
import os
from random import choice, randint, shuffle, uniform
import sys
import threading
import time
from io import BytesIO
from gtts import gTTS
import numpy as np
import pygame
import requests
import atexit
import shutil
import subprocess
import json
import queue

# === KINETIX TUTOR IA LOCAL: sin clave de pago ===
# IA generativa local servida por Ollama; el audio existente puede requerir internet.
import re
import unicodedata

# === KINETIX GREEN / TUTOR LOCAL ===
# El juego puede arrancar 'ollama serve' sin abrir la interfaz de Ollama.
# El modelo Qwen3 ya descargado no se vuelve a descargar.
OLLAMA_URL = "http://127.0.0.1:11434"
# KIVO elige un modelo más capaz si YA está descargado.
# Prioridad orientada a conversación y docencia; no descarga nada por su cuenta.
OLLAMA_MODELOS_PREFERIDOS = (
    "qwen3.5:9b",       # Nuevo modelo con mayor capacidad conversacional; ideal con 16 GB RAM o más.
    "qwen3:14b",       # Potente, pero requiere más RAM; útil en Mac con >=24 GB.
    "qwen3:8b",        # Alternativa sólida, requiere memoria suficiente.
    "qwen3.5:4b",      # Recomendado si el Mac tiene 8 GB RAM.
    "qwen3:4b-instruct",
    "qwen3:1.7b",      # Último respaldo para que el juego siga abriendo.
)
OLLAMA_MODELO_FORZADO = os.getenv("KINETIX_MODELO", "").strip()
OLLAMA_MODELO = OLLAMA_MODELO_FORZADO or OLLAMA_MODELOS_PREFERIDOS[0]
_ultimo_modelo_kivo = ""

# Sin respuestas prefabricadas: el modelo decide cómo contestar según el diálogo.
# Se evitan instrucciones contradictorias que forzaban ejercicios, celebraciones o preguntas.
PROMPT_KINETIX_LOCAL = (
    "Tu nombre es KIVO. Eres una inteligencia artificial educativa que acompaña a quienes usan KINETIX "
    "para aprender inglés. Eres un asistente conversacional, no un guion de frases. "
    "REGLA PRINCIPAL: responde directamente al mensaje del estudiante y mantén el tema actual. "
    "Si la persona agradece, confirma algo o dice que ya entendió, contesta de forma breve y natural. "
    "No empieces una lección nueva, no ofrezcas otro ejercicio ni vuelvas a explicar algo que ya entendió. "
    "Si dice 'no entendí', 'más fácil' o una expresión parecida, utiliza el contexto reciente para "
    "EXPLICAR EL MISMO TEMA con otras palabras y ejemplos diferentes, sin repetir la respuesta anterior. "
    "Para gramática: primero una idea muy sencilla, luego un ejemplo en inglés y su significado en español, "
    "y finalmente otro ejemplo corto si hace falta. Para el pasado simple, explica la diferencia entre "
    "presente y pasado usando una frase cotidiana; explica los verbos irregulares sin jerga. "
    "Responde preguntas generales o casuales con naturalidad cuando no sean una lección de inglés. "
    "No conduzcas cada respuesta a una nueva lección ni cierres con una invitación automática. "
    "Cuando el usuario solo confirme que entendió, reconoce su mensaje sin repetir la explicación. "
    "Formula preguntas de seguimiento únicamente cuando sean útiles para aclarar una duda real "
    "o cuando el estudiante solicite practicar. "
    "Si el mensaje es ambiguo, responde con la interpretación más probable y pide precisión solo si importa. "
    "Sé cálido, claro, respetuoso y concreto. Evita sonar comercial, excesivamente entusiasta o robótico. "
    "No simules sentimientos ni inventes datos o resultados de aprendizaje. Corrige errores con tacto. "
    "Si te preguntan por tu origen: KIVO forma parte del prototipo educativo KINETIX desarrollado por "
    "un equipo de estudiantes y emplea un modelo local de lenguaje abierto; no inventes nombres. "
    "Puedes usar algunos mensajes recientes de ESTA sesión, pero no recuerdas después de cerrar el juego. "
    "Usa español natural cuando te hablen en español e inglés cuando te lo pidan. "
    "Para mensajes simples responde en una o dos frases; para dudas difíciles explica por pasos. "
    "Evita Markdown, listas con símbolos raros y emojis porque tus respuestas se leen en voz alta. "
    "Prioriza precisión, comprensión y contexto por encima de la longitud."
)

KIVO_EDICION = "4.2"

_ollama_proceso_iniciado = None
_ollama_lock_inicio = threading.Lock()


def _buscar_ollama():
    """Detecta el ejecutable CLI, incluso si Python se lanza desde Finder."""
    candidatos = [shutil.which('ollama'), '/usr/local/bin/ollama',
                  '/opt/homebrew/bin/ollama',
                  '/Applications/Ollama.app/Contents/Resources/ollama']
    for ruta in candidatos:
        if ruta and os.path.isfile(ruta) and os.access(ruta, os.X_OK):
            return ruta
    return None


def _servidor_ollama_listo():
    s = _sesion_ollama()
    try:
        r = s.get(OLLAMA_URL + '/api/tags', timeout=(0.8, 1.5))
        return r.ok
    except requests.exceptions.RequestException:
        return False
    finally:
        s.close()


def _asegurar_ollama():
    """Levanta Ollama en segundo plano una sola vez, sin mostrar ventana.

    Solo se inicia si el servidor local aún no está disponible. No instala nada.
    """
    global _ollama_proceso_iniciado
    if _servidor_ollama_listo():
        return True
    with _ollama_lock_inicio:
        if _servidor_ollama_listo():
            return True
        ruta = _buscar_ollama()
        if not ruta:
            print('[KINETIX IA] No encontré el comando ollama. Instala Ollama primero.', flush=True)
            return False
        if _ollama_proceso_iniciado is None or _ollama_proceso_iniciado.poll() is not None:
            entorno = os.environ.copy()
            entorno['OLLAMA_HOST'] = '127.0.0.1:11434'  # Nunca abre el servidor a internet.
            entorno.pop('OLLAMA_ORIGINS', None)
            try:
                _ollama_proceso_iniciado = subprocess.Popen(
                    [ruta, 'serve'], stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    env=entorno, start_new_session=True,
                )
                print('[KINETIX IA] Iniciando el motor local automáticamente...', flush=True)
            except OSError as exc:
                print('[KINETIX IA] No pude iniciar Ollama:', exc, flush=True)
                return False
        for _ in range(64):  # Esperar hasta ~16 s sin bloquear el dibujo de pantalla.
            if _servidor_ollama_listo():
                print('[KINETIX IA] Motor listo, sin abrir Ollama manualmente.', flush=True)
                return True
            if _ollama_proceso_iniciado.poll() is not None:
                # Puede existir otro Ollama arrancando al mismo tiempo.
                if _servidor_ollama_listo():
                    return True
                break
            time.sleep(0.25)
        return _servidor_ollama_listo()


def _cerrar_ollama_propio():
    """No toca servidores de Ollama que ya estuvieran abiertos."""
    proceso = _ollama_proceso_iniciado
    if proceso is not None and proceso.poll() is None:
        try:
            proceso.terminate()
            proceso.wait(timeout=2)
        except (OSError, subprocess.TimeoutExpired):
            pass

atexit.register(_cerrar_ollama_propio)


def _sesion_ollama():
    """Ignora proxies/VPN configurados para conectarse solo al servidor local."""
    sesion = requests.Session()
    sesion.trust_env = False
    return sesion


def _elegir_modelo_kivo():
    """Usa el modelo con mayor capacidad disponible, sin descargas automáticas."""
    global _ultimo_modelo_kivo
    if OLLAMA_MODELO_FORZADO:
        _ultimo_modelo_kivo = OLLAMA_MODELO_FORZADO
        return _ultimo_modelo_kivo
    sesion = _sesion_ollama()
    try:
        respuesta = sesion.get(OLLAMA_URL + "/api/tags", timeout=(2, 6))
        respuesta.raise_for_status()
        disponibles = [m.get("name", "") for m in respuesta.json().get("models", [])]
        for preferido in OLLAMA_MODELOS_PREFERIDOS:
            elegido = next((m for m in disponibles if m == preferido), None)
            if elegido is None:
                elegido = next((m for m in disponibles if m.startswith(preferido + "-") ), None)
            if elegido is not None:
                if elegido != _ultimo_modelo_kivo:
                    print("[KINETIX KIVO 3.0] Modelo activo:", elegido, flush=True)
                    if elegido == "qwen3:1.7b":
                        print("[KINETIX KIVO] Aviso: todavía estás usando el modelo básico. "
                              "Instala qwen3.5:9b (16 GB RAM) o qwen3.5:4b (8 GB RAM).", flush=True)
                _ultimo_modelo_kivo = elegido
                return elegido
    finally:
        sesion.close()
    _ultimo_modelo_kivo = OLLAMA_MODELOS_PREFERIDOS[0]
    return _ultimo_modelo_kivo


def _llamar_ollama(mensajes, timeout=(4, 210), formato=None):
    if not _asegurar_ollama():
        raise requests.exceptions.ConnectionError('No se pudo iniciar el servidor local de Ollama.')
    modelo = _elegir_modelo_kivo()
    sesion = _sesion_ollama()
    try:
        cuerpo = {
            "model": modelo,
            "messages": mensajes,
            "stream": False,
            "think": False,
            "keep_alive": "8m",
            "options": {
                "temperature": 0.45 if formato else 0.48,
                "top_p": 0.88,
                "repeat_penalty": 1.16,
                "num_predict": 2200 if formato else 520,
                "num_ctx": 8192,
            },
        }
        if formato:
            cuerpo["format"] = formato
        return sesion.post(OLLAMA_URL + "/api/chat", json=cuerpo, timeout=timeout)
    finally:
        sesion.close()


def _limpiar_respuesta_kivo(texto):
    """Limpia etiquetas internas sin prefabricar ninguna contestación."""
    texto = str(texto or "").strip()
    texto = re.sub(r"<think>.*?</think>", "", texto, flags=re.S | re.I)
    texto = re.sub(r"^\s*(?:KIVO|Asistente)\s*:\s*", "", texto, flags=re.I)
    texto = re.sub(r"\n{3,}", "\n\n", texto)
    return texto.strip()


def _preguntar_kivo(consulta, historial):
    """Consulta a KIVO y evita repetir explicaciones de varios turnos previos.

    No usa respuestas fijas; solo solicita una reformulación al modelo cuando
    el contenido se parece mucho a algo que ya contestó en esta conversación.
    """
    from difflib import SequenceMatcher

    historial_previo = list(historial[-16:])
    mensajes = [{"role": "system", "content": PROMPT_KINETIX_LOCAL}]
    mensajes.extend(historial_previo)
    mensajes.append({"role": "user", "content": str(consulta)[:800]})
    respuesta = _llamar_ollama(mensajes)
    respuesta.raise_for_status()
    texto = _limpiar_respuesta_kivo(respuesta.json().get("message", {}).get("content", ""))

    anteriores = [m.get("content", "") for m in historial_previo
                  if m.get("role") == "assistant"][-3:]

    def similitud_mayor(texto_nuevo):
        def normalizar(t):
            return re.sub(r"\s+", " ", str(t).lower()).strip()[:1600]
        if len(texto_nuevo.strip()) < 40:
            return 0.0
        return max((SequenceMatcher(None, normalizar(texto_nuevo),
                                    normalizar(t)).ratio()
                    for t in anteriores if len(str(t).strip()) >= 40), default=0.0)

    similitud = similitud_mayor(texto)
    if texto and similitud >= 0.77:
        print("[KIVO] Detecté una explicación repetida; pediré otra forma de expresarla.", flush=True)
        instruccion = (
            "Tu respuesta inicial a la última pregunta se parece demasiado a otra "
            "que ya diste en este diálogo. Atiende el mensaje MÁS RECIENTE del estudiante "
            "sin repetir el contenido o preguntas anteriores. "
            "Si no entiende, explica el MISMO tema de otra manera con un ejemplo NUEVO. "
            "Si confirma que ya entendió, simplemente reconoce esa confirmación. "
            "No reabras un ejercicio ni propongas otro tema por iniciativa propia."
        )
        # Mantener el nuevo mensaje de usuario como el último, precedido de la
        # aclaración; así el modelo local no ignora la intención del último turno.
        alternativa = mensajes[:-1] + [{"role": "system", "content": instruccion}, mensajes[-1]]
        try:
            r2 = _llamar_ollama(alternativa)
            r2.raise_for_status()
            t2 = _limpiar_respuesta_kivo(r2.json().get("message", {}).get("content", ""))
            if t2 and similitud_mayor(t2) < similitud:
                texto = t2
        except (requests.exceptions.RequestException, ValueError, KeyError):
            pass  # Si falla reformular, se conserva la primera respuesta válida.

    if texto:
        historial.extend([
            {"role": "user", "content": str(consulta)[:800]},
            {"role": "assistant", "content": texto[:1800]},
        ])
        del historial[:-16]
    return texto

def _probar_dialogo_kivo_terminal():
    """Prueba real de varios turnos, sin abrir Pygame ni usar micrófono."""
    preguntas = (
        "Tengo problemas para entender el pasado simple en inglés. ¿Me explicas?",
        "No entendí eso de went y go. ¿Me lo puedes explicar más fácil con otro ejemplo?",
        "¡Ah, ya me quedó claro! Gracias por tener paciencia.",
        "¿Recuerdas qué cosa no estaba entendiendo hace rato?",
    )
    historial = []
    for n, consulta in enumerate(preguntas, start=1):
        print("\n[PREGUNTA %d] %s" % (n, consulta), flush=True)
        try:
            texto = _preguntar_kivo(consulta, historial)
            if not texto:
                print("[KIVO] Sin respuesta.", flush=True)
                return 2
            print("[KIVO]", texto, flush=True)
        except requests.exceptions.RequestException as error:
            print("[ERROR]", str(error)[:300], flush=True)
            return 2
        except (ValueError, TypeError) as error:
            print("[ERROR] Respuesta inválida:", str(error)[:300], flush=True)
            return 2
    return 0


def _diagnostico_kivo():
    """Imprime únicamente diagnóstico técnico local, sin abrir cámara ni Pygame."""
    print("KINETIX / KIVO", KIVO_EDICION)
    try:
        ram = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
        gb = ram / (1024 ** 3)
        print("Memoria RAM:", "%.0f GB" % gb)
        print("Modelo sugerido:", "qwen3.5:9b" if gb >= 14 else "qwen3.5:4b")
    except (OSError, ValueError, subprocess.CalledProcessError):
        print("Memoria RAM: no detectada (consulta las especificaciones de tu equipo)")
    if not _asegurar_ollama():
        print("No se pudo iniciar Ollama.")
        return 2
    sesion = _sesion_ollama()
    try:
        r = sesion.get(OLLAMA_URL + "/api/tags", timeout=(2, 6))
        r.raise_for_status()
        modelos = [m.get("name", "") for m in r.json().get("models", [])]
        print("Modelos instalados:", ", ".join(modelos) if modelos else "ninguno")
        if modelos:
            print("KIVO seleccionará:", _elegir_modelo_kivo())
            if modelos == ["qwen3:1.7b"]:
                print("Para mejorar instala: ollama pull qwen3.5:9b (si tienes 16 GB RAM)")
        return 0
    except requests.exceptions.RequestException as e:
        print("Ollama respondió con error:", str(e)[:150])
        return 2
    finally:
        sesion.close()


if "--ver-modelo" in sys.argv:
    sys.exit(_diagnostico_kivo())

if "--probar-dialogo" in sys.argv:
    print("KINETIX / KIVO", KIVO_EDICION, "- diálogo de prueba")
    sys.exit(_probar_dialogo_kivo_terminal())

def _probar_ia_local_terminal():
    print("[KINETIX IA LOCAL] Comprobando Ollama...")
    _asegurar_ollama()
    sesion = _sesion_ollama()
    try:
        respuesta = sesion.get(OLLAMA_URL + "/api/tags", timeout=(2, 5))
        respuesta.raise_for_status()
        nombres = [m.get("name", "") for m in respuesta.json().get("models", [])]
        print("[KINETIX IA LOCAL] Modelos encontrados:", ", ".join(nombres) or "ninguno")
        if not any(n == p or n.startswith(p + "-") for n in nombres
                   for p in ((OLLAMA_MODELO_FORZADO,) if OLLAMA_MODELO_FORZADO else OLLAMA_MODELOS_PREFERIDOS)):
            print("[KINETIX IA LOCAL] Falta descargar un modelo. Ejecuta: ollama pull qwen3.5:4b")
            return 2
        print("[KINETIX IA LOCAL] Enviando una pregunta de prueba...")
        r = _llamar_ollama([
            {"role": "system", "content": PROMPT_KINETIX_LOCAL},
            {"role": "user", "content": "¿Cómo se dice hola en inglés?"},
        ])
        r.raise_for_status()
        print("[KINETIX IA LOCAL] RESPUESTA:", _limpiar_respuesta_kivo(r.json().get("message", {}).get("content", "")))
        return 0
    except requests.exceptions.ConnectionError:
        print("[KINETIX IA LOCAL] No logré iniciar Ollama. Revisa que esté instalado.")
        return 2
    except requests.exceptions.Timeout:
        print("[KINETIX IA LOCAL] Ollama tardó demasiado. Inténtalo otra vez.")
        return 2
    except (requests.exceptions.RequestException, ValueError) as e:
        print("[KINETIX IA LOCAL] Error:", str(e)[:220])
        return 2
    finally:
        sesion.close()


if "--probar-ia" in sys.argv:
    sys.exit(_probar_ia_local_terminal())

# Intentar importar OpenCV y MediaPipe
try:
    import cv2
    import mediapipe as mp
    CAMARA_Y_MEDIAPIPE_DISPONIBLES = True
except ImportError:
    CAMARA_Y_MEDIAPIPE_DISPONIBLES = False
    print("[Advertencia] cv2 o mediapipe no están instalados. El juego funcionará con ratón.")

# Intentar importar SpeechRecognition
try:
    import speech_recognition as sr
    MICROFONO_DISPONIBLE = True
except ImportError:
    MICROFONO_DISPONIBLE = False
    print("[Advertencia] 'speech_recognition' no está instalado. Instálalo con: pip install SpeechRecognition pyaudio")

# Descarga automática del modelo de MediaPipe
if CAMARA_Y_MEDIAPIPE_DISPONIBLES and not os.path.exists("hand_landmarker.task"):
    try:
        url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
        r = requests.get(url, timeout=15)
        with open("hand_landmarker.task", "wb") as f:
            f.write(r.content)
    except Exception as e:
        print(f"No se pudo descargar hand_landmarker.task automáticamente: {e}")

# 1. SISTEMA DE VOZ: SOLO GOOGLE TTS (SIN voces locales de macOS).
# Conserva los acentos anteriores. El audio necesita conexión a internet.
VOCES_GOOGLE = [
    ('us', 'com', 'Inglés EE.UU.'),
    ('uk', 'co.uk', 'Inglés Británico'),
    ('au', 'com.au', 'Inglés Australiano'),
    ('ca', 'ca', 'Inglés Canadiense'),
]
indice_voz_actual = 0
VOCES_TUTOR_IA = [
    (ident, descripcion, descripcion)
    for ident, _, descripcion in VOCES_GOOGLE
]
TEXTO_DEMO_VOZ = "Hi! I'm Kivo, your English learning buddy. Let's practice together!"
RUTA_VOZ_PREFERIDA = os.path.join(os.path.expanduser('~'), '.kinetix_voz_demo.json')


def cargar_preferencia_voz():
    """Ignora ajustes antiguos de Mac/AUTO para que nunca vuelva esa voz."""
    try:
        import json
        with open(RUTA_VOZ_PREFERIDA, 'r', encoding='utf-8') as archivo:
            elegido = json.load(archivo).get('voz_tutor')
        if elegido in {v[0] for v in VOCES_TUTOR_IA}:
            return elegido
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return 'us'


def guardar_preferencia_voz():
    try:
        import json
        with open(RUTA_VOZ_PREFERIDA, 'w', encoding='utf-8') as archivo:
            json.dump({'voz_tutor': modo_voz_tutor,
                       'voz_preguntas': VOCES_GOOGLE[indice_voz_actual][0]}, archivo)
    except OSError:
        pass


def cargar_preferencia_voz_preguntas():
    """Recupera el acento elegido para los ejercicios sin alterar el de KIVO."""
    try:
        import json
        with open(RUTA_VOZ_PREFERIDA, 'r', encoding='utf-8') as archivo:
            elegido = json.load(archivo).get('voz_preguntas', 'us')
        return next((i for i, v in enumerate(VOCES_GOOGLE) if v[0] == elegido), 0)
    except (OSError, ValueError, TypeError, AttributeError):
        return 0


indice_voz_actual = cargar_preferencia_voz_preguntas()


modo_voz_tutor = cargar_preferencia_voz()
mensaje_voz_tutor = 'Elige un acento y pulsa ESCUCHAR para probarlo.'
reproduciendo_audio = False
_candado_voz = threading.Lock()
_revision_voz_tutor = 0
# Última narración de KIVO: permite repetirla sin volver a consultar a la IA
# ni descargar el mismo audio de Google si ya fue reproducido.
_cache_ultima_voz_kivo = None


def nombre_voz_tutor():
    for voice_id, nombre, _ in VOCES_TUTOR_IA:
        if voice_id == modo_voz_tutor:
            return nombre
    return 'Inglés EE.UU.'


def descripcion_voz_tutor():
    for voice_id, _, desc in VOCES_TUTOR_IA:
        if voice_id == modo_voz_tutor:
            return desc
    return 'Inglés EE.UU.'


def cambiar_voz_tutor(paso=1):
    global modo_voz_tutor, mensaje_voz_tutor, _revision_voz_tutor
    if escuchando_mic or grabacion_habilitada.is_set():
        mensaje_voz_tutor = 'Termina de hablar antes de cambiar el acento.'
        return
    ids = [x[0] for x in VOCES_TUTOR_IA]
    pos = ids.index(modo_voz_tutor) if modo_voz_tutor in ids else 0
    modo_voz_tutor = ids[(pos + paso) % len(ids)]
    _revision_voz_tutor += 1
    guardar_preferencia_voz()
    mensaje_voz_tutor = f'{descripcion_voz_tutor()} · pulsa ESCUCHAR.'


def probar_voz_tutor():
    global mensaje_voz_tutor
    if escuchando_mic or grabacion_habilitada.is_set():
        mensaje_voz_tutor = 'Termina la grabación primero.'
        return
    if reproduciendo_audio:
        mensaje_voz_tutor = 'Espera al audio anterior.'
        return
    mensaje_voz_tutor = 'Preparando una muestra de voz...'
    # La prueba en inglés permite distinguir realmente los cuatro acentos.
    reproducir_voz(TEXTO_DEMO_VOZ, lang='en', voz_tutor=True, muestra=True)


def volver_a_escuchar_kivo():
    """Repite la última respuesta válida; NO envía una nueva pregunta al tutor."""
    global mensaje_voz_tutor
    if escuchando_mic or grabacion_habilitada.is_set() or tutor_procesando:
        mensaje_voz_tutor = 'Espera a que termine la pregunta actual.'
        return
    if not respuesta_tutor or not tutor_api_ok:
        mensaje_voz_tutor = 'Primero hazle una pregunta a KIVO.'
        return
    if reproduciendo_audio or _candado_voz.locked():
        mensaje_voz_tutor = 'Espera a que termine de hablar KIVO.'
        return
    mensaje_voz_tutor = 'Repitiendo la respuesta de KIVO...'
    reproducir_voz(respuesta_tutor, lang=_idioma_respuesta(respuesta_tutor),
                   voz_tutor=True)


def _idioma_respuesta(texto):
    """Detecta de forma sencilla si una respuesta está principalmente en español."""
    t = ' ' + str(texto).lower() + ' '
    pistas_es = (' el ', ' la ', ' que ', ' en ', ' para ', ' como ', ' cómo ',
                 ' una ', ' un ', ' puedes ', ' significa ', ' inglés ', ' hola ',
                 ' ¡', ' ¿', ' ejemplo ', ' palabra ', ' gracias ')
    return 'es' if any(p in t for p in pistas_es) else 'en'




def texto_para_narracion(texto):
    """Convierte texto visual a habla natural sin decir guiones ni símbolos.

    No altera el contenido que se muestra: solo la copia enviada a Google TTS.
    """
    t = str(texto or '')
    # Las líneas ___ son huecos de ejercicios. La coma ofrece pausa al narrar.
    t = re.sub(r'\s*_{2,}\s*', ', ', t)
    t = t.replace('_', ' ')
    # Los signos de citas y paréntesis deben verse, pero nunca leerse en voz alta.
    for simbolo in ('"', '“', '”', '«', '»', '(', ')', '[', ']', '{', '}', '`', '*'):
        t = t.replace(simbolo, '')
    # Retirar comillas simples delimitadoras sin perder contracciones: don't, I'm.
    t = re.sub(r"(?<!\w)'|'(?!\w)", '', t)
    t = re.sub(r'\s+([,.!?;:])', r'\1', t)
    t = re.sub(r',\s*,+', ',', t)
    t = re.sub(r',\s*([?.!])', r'\1', t)
    t = re.sub(r'\s+', ' ', t).strip(' ,;')
    return t


def reproducir_voz(texto_a_hablar, lang='en', voz_tutor=False, muestra=False):
    """Audio de Google TTS asíncrono; repeticiones usan audio en memoria."""
    global reproduciendo_audio
    if not texto_a_hablar or grabacion_habilitada.is_set():
        return
    elegido = modo_voz_tutor if voz_tutor else VOCES_GOOGLE[indice_voz_actual][0]
    revision = _revision_voz_tutor

    def _hilo_reproduccion():
        global reproduciendo_audio, mensaje_voz_tutor, _cache_ultima_voz_kivo
        if not _candado_voz.acquire(blocking=False):
            return
        try:
            reproduciendo_audio = True
            indice = next((i for i, opcion in enumerate(VOCES_GOOGLE)
                           if opcion[0] == elegido), 0)
            texto_audio = texto_para_narracion(texto_a_hablar)[:700]
            if not texto_audio:
                return
            clave_cache = (texto_audio, lang, elegido)
            usar_cache = voz_tutor and not muestra
            cache = _cache_ultima_voz_kivo
            if usar_cache and cache is not None and cache[0] == clave_cache:
                # Reproduce exactamente la voz que ya se escuchó, sin internet.
                bytes_audio = cache[1]
            else:
                audio_descargado = BytesIO()
                gTTS(text=texto_audio, lang=lang,
                     tld=VOCES_GOOGLE[indice][1]).write_to_fp(audio_descargado)
                bytes_audio = audio_descargado.getvalue()
                if usar_cache:
                    _cache_ultima_voz_kivo = (clave_cache, bytes_audio)
            audio = BytesIO(bytes_audio)
            if revision != _revision_voz_tutor or grabacion_habilitada.is_set():
                return
            sonido = pygame.mixer.Sound(audio)
            canal = sonido.play()
            if muestra:
                mensaje_voz_tutor = f'Escuchando: {VOCES_GOOGLE[indice][2]}.'
            while canal and canal.get_busy():
                if grabacion_habilitada.is_set() or revision != _revision_voz_tutor:
                    canal.stop()
                    break
                pygame.time.wait(50)
        except Exception as error:
            print(f'[KINETIX GOOGLE TTS] {type(error).__name__}: {error}', flush=True)
            mensaje_voz_tutor = 'No pude reproducir la voz. Revisa tu conexión a internet.'
        finally:
            reproduciendo_audio = False
            _candado_voz.release()

    threading.Thread(target=_hilo_reproduccion, daemon=True).start()


# 2. SISTEMA DE RECONOCIMIENTO DE VOZ (MICROFONO) Y TUTOR IA LOCAL
escuchando_mic = False
texto_escuchado = ""
respuesta_tutor = ""
tutor_api_ok = False
estado_tutor_api = ""
texto_manual_tutor = ""
modo_escritura_tutor = False
pagina_respuesta_kivo = 0
ultima_respuesta_paginas = ""

# Contenido educativo real, integrado en esta versión local.
VOC_DEMO = {
    "hola":"hello", "adios":"goodbye", "buenos dias":"good morning",
    "buenas noches":"good night", "gracias":"thank you", "por favor":"please",
    "de nada":"you're welcome", "perdon":"sorry", "como estas":"how are you",
    "bienvenido":"welcome", "amigo":"friend", "amiga":"friend",
    "escuela":"school", "maestro":"teacher", "maestra":"teacher", "estudiante":"student",
    "computadora":"computer", "telefono":"phone", "casa":"house", "perro":"dog",
    "gato":"cat", "agua":"water", "comida":"food", "manzana":"apple",
    "rojo":"red", "azul":"blue", "libro":"book", "sol":"sun", "luna":"moon",
    "feliz":"happy", "triste":"sad", "jugar":"play", "aprender":"learn",
    "ingles":"english", "palabra":"word", "pregunta":"question", "respuesta":"answer",
    "trabajo":"work", "tiempo":"time", "dia":"day", "noche":"night",
    "arbol":"tree", "amor":"love", "ventana":"window", "carro":"car",
    "caminar":"walk", "correr":"run", "leer":"read", "escribir":"write",
    "escuchar":"listen", "hablar":"speak", "pensar":"think", "dormir":"sleep",
}

def _normalizar_tutor(frase):
    sin_tildes = unicodedata.normalize("NFKD", frase.lower())
    sin_tildes = "".join(c for c in sin_tildes if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]+", " ", sin_tildes)).strip()


def _diccionarios_educativos():
    dic = VOC_DEMO.copy()
    # Sumar vocabulario real del banco que ya usa el juego.
    for nombre in ("PREGUNTAS_VOC_FACIL", "PREGUNTAS_VOC_MEDIO", "PREGUNTAS_VOC_DIFICIL"):
        for pregunta, respuesta, otras in globals().get(nombre, []):
            pal_es = re.sub(r"\s+en ingl[eé]s$", "", pregunta, flags=re.I).strip()
            dic[_normalizar_tutor(pal_es)] = respuesta
    inverso = {_normalizar_tutor(en):es for es,en in dic.items()}
    return dic, inverso


# KIVO usa los últimos ocho intercambios de esta sesión, sin guardar conversaciones en disco.
_historial_tutor = []
_candado_consulta_ia = threading.Lock()
tutor_procesando = False


def procesar_respuesta_tutor_ia(consulta_usuario):
    """Consulta real a un modelo LOCAL. No consume créditos ni usa claves."""
    global tutor_api_ok, estado_tutor_api, tutor_procesando, _historial_tutor
    consulta = str(consulta_usuario or "").strip()
    if not consulta:
        tutor_api_ok = False
        estado_tutor_api = "Escribe o di una pregunta para KIVO."
        return ""
    if not _candado_consulta_ia.acquire(blocking=False):
        tutor_api_ok = False
        estado_tutor_api = "Espera a que termine la pregunta anterior."
        return ""
    tutor_procesando = True
    tutor_api_ok = False
    estado_tutor_api = "KIVO está pensando en tu pregunta..."
    print("[KINETIX IA LOCAL] Preparando respuesta y contexto conversacional.", flush=True)
    try:
        texto = _preguntar_kivo(consulta, _historial_tutor)
        if not texto:
            estado_tutor_api = "KIVO no pudo responder. Inténtalo de nuevo."
            return "No recibí una respuesta. Intenta preguntar otra vez."
        tutor_api_ok = True
        estado_tutor_api = "Respuesta lista."
        print("[KINETIX IA LOCAL] Respuesta generada correctamente.", flush=True)
        return texto
    except requests.exceptions.ConnectionError:
        estado_tutor_api = "KIVO no pudo conectarse. Inténtalo otra vez."
        print("[KINETIX IA LOCAL] Sin servidor en 127.0.0.1:11434", flush=True)
        return "No pude conectar con KIVO. Revisa las indicaciones de la Terminal y vuelve a probar."
    except requests.exceptions.Timeout:
        estado_tutor_api = "KIVO está tardando más de lo esperado. Inténtalo de nuevo."
        print("[KINETIX IA LOCAL] Tiempo de espera agotado.", flush=True)
        return "KIVO tardó demasiado en responder. Vuelve a preguntarme."
    except requests.exceptions.HTTPError as error:
        codigo = error.response.status_code if error.response is not None else "?"
        if codigo == 404:
            estado_tutor_api = "Falta instalar un modelo de KIVO."
            return "Necesito un modelo instalado. Ejecuta en Terminal: ollama pull qwen3.5:4b"
        estado_tutor_api = "KIVO tuvo un problema al responder. Inténtalo de nuevo."
        print(f"[KINETIX IA LOCAL] HTTP {codigo}: {str(error)[:180]}", flush=True)
        return "KIVO tuvo un problema. Si continúa, revisa la Terminal."
    except (ValueError, TypeError) as error:
        estado_tutor_api = "KIVO recibió una respuesta inesperada."
        print(f"[KINETIX IA LOCAL] Formato inesperado: {error}", flush=True)
        return "KIVO no pudo mostrar esa respuesta. Intenta otra pregunta."
    except Exception as error:
        estado_tutor_api = "Error inesperado. Revisa la Terminal."
        print(f"[KINETIX IA LOCAL] Error {type(error).__name__}: {str(error)[:180]}", flush=True)
        return "KIVO tuvo un problema. Intenta de nuevo."
    finally:
        tutor_procesando = False
        _candado_consulta_ia.release()


def iniciar_pregunta_por_teclado(consulta):
    """No congela los 60 FPS mientras se ejecuta el modelo local."""
    global respuesta_tutor, texto_escuchado, estado_tutor_api, tutor_api_ok
    if _candado_consulta_ia.locked() or escuchando_mic:
        estado_tutor_api = "Espera a que termine la consulta actual."
        return False
    consulta = consulta.strip()
    if not consulta:
        return False
    texto_escuchado = f'Tú: "{consulta}"'
    respuesta_tutor = ""
    estado_tutor_api = "KIVO está preparando tu respuesta..."
    tutor_api_ok = False

    def _hilo_pregunta():
        global respuesta_tutor
        resultado = procesar_respuesta_tutor_ia(consulta)
        respuesta_tutor = resultado
        if tutor_api_ok and resultado:
            reproducir_voz(resultado, lang=_idioma_respuesta(resultado), voz_tutor=True)
    threading.Thread(target=_hilo_pregunta, daemon=True).start()
    return True


# Micrófonos de entrada: no abrimos ninguno hasta mantener pulsado T o HABLAR.
def buscar_microfonos():
    """Detecta solo entradas de audio válidas; permite elegir la integrada de Mac."""
    opciones = [(None, "Micrófono predeterminado")]
    if not MICROFONO_DISPONIBLE:
        return opciones
    interfaz = None
    try:
        import pyaudio
        interfaz = pyaudio.PyAudio()
        for indice in range(interfaz.get_device_count()):
            info = interfaz.get_device_info_by_index(indice)
            if int(info.get("maxInputChannels", 0)) > 0:
                opciones.append((indice, str(info.get("name", f"Entrada {indice}"))))
    except Exception as error:
        print(f"[KINETIX MIC] No se pudieron listar entradas: {error}")
    finally:
        if interfaz is not None:
            interfaz.terminate()
    return opciones


opciones_microfonos = buscar_microfonos()
# Selección inicial: entrada elegida en macOS (puede ser el iPhone).
# KINETIX no fuerza el micrófono integrado del MacBook, ya que en algunos
# equipos no entrega muestras útiles aunque macOS indique que está activo.
# El usuario puede elegir manualmente otra entrada desde Ajustes.
indice_microfono = 0


def nombre_microfono_actual():
    return opciones_microfonos[indice_microfono][1]


def cambiar_microfono():
    global indice_microfono
    if escuchando_mic:
        return
    indice_microfono = (indice_microfono + 1) % len(opciones_microfonos)
    print(f"[KINETIX MIC] Elegido: {nombre_microfono_actual()}")


# Push-to-talk, sin límite de segundos ni detección automática de silencio.
grabacion_habilitada = threading.Event()
origen_grabacion = None
tecla_t_presionada = False
boton_mic_presionado = False
mic_listo = False
nivel_audio_entrada = 0
pico_audio_sesion = 0


def escuchar_microfono_async(origen="T"):
    """Graba mientras se sostiene T o el botón; informa fallos de entrada/STT/IA."""
    global escuchando_mic, texto_escuchado, respuesta_tutor, origen_grabacion
    global mic_listo, nivel_audio_entrada, pico_audio_sesion, estado_tutor_api, tutor_api_ok

    if escuchando_mic:
        return False
    if not MICROFONO_DISPONIBLE:
        texto_escuchado = "Falta SpeechRecognition o PyAudio. Revisa la Terminal."
        return False

    contexto_voz_mundo = ((sesion_voz_mundo, frase_indice)
                          if globals().get("estado_juego") == "MUNDO_VOZ" else None)
    escuchando_mic = True
    origen_grabacion = origen
    grabacion_habilitada.set()
    mic_listo = False
    nivel_audio_entrada = 0
    pico_audio_sesion = 0
    respuesta_tutor = ""
    estado_tutor_api = ""
    tutor_api_ok = False
    texto_escuchado = "Abriendo micrófono... espera a que indique GRABANDO."
    indice_dispositivo, nombre_dispositivo = opciones_microfonos[indice_microfono]
    print(f"[KINETIX MIC] Abriendo entrada: {nombre_dispositivo} (índice {indice_dispositivo})")

    def _hilo_mic():
        global escuchando_mic, texto_escuchado, respuesta_tutor, origen_grabacion
        global mic_listo, nivel_audio_entrada, pico_audio_sesion
        reconocedor = sr.Recognizer()
        partes = []
        try:
            # Al comenzar a hablar evitamos que los sonidos anteriores del juego
            # regresen al propio micrófono por los altavoces del Mac.
            try:
                pygame.mixer.stop()
            except Exception:
                pass

            with sr.Microphone(device_index=indice_dispositivo) as fuente:
                mic_listo = True
                texto_escuchado = "Grabando: habla y suelta T para enviar."
                print(f"[KINETIX MIC] Captura iniciada: {fuente.SAMPLE_RATE} Hz")
                while grabacion_habilitada.is_set():
                    datos = fuente.stream.read(fuente.CHUNK)
                    if not datos:
                        break
                    partes.append(datos)
                    # PyAudio usa PCM de 16 bits, como sr.Microphone.
                    muestras = np.frombuffer(datos, dtype=np.int16)
                    if muestras.size:
                        nivel = int(np.sqrt(np.mean(muestras.astype(np.float64) ** 2)))
                        nivel_audio_entrada = nivel
                        pico_audio_sesion = max(pico_audio_sesion, nivel)
                nivel_audio_entrada = 0
                if not partes:
                    texto_escuchado = "No se grabó nada. Mantén T durante unos segundos."
                    print("[KINETIX MIC] Grabación sin muestras")
                    return
                duracion = sum(len(p) for p in partes) / (fuente.SAMPLE_RATE * fuente.SAMPLE_WIDTH)
                audio = sr.AudioData(b"".join(partes), fuente.SAMPLE_RATE, fuente.SAMPLE_WIDTH)

            print(f"[KINETIX MIC] Grabados {duracion:.1f} s; nivel máximo RMS={pico_audio_sesion}")
            if duracion < 0.35:
                texto_escuchado = "Grabación muy corta. Mantén T y habla durante 2 o 3 segundos."
                return
            if pico_audio_sesion < 15:
                texto_escuchado = "No llega sonido. Ve a AJUSTES y cambia el micrófono."
                return

            # Compatibilidad: algunos micrófonos de macOS capturan a 96 kHz.
            # Normalizamos a PCM mono de 16 kHz/16-bit antes de transcribir.
            # Solo cambia el formato enviado a Google; no altera la captura original.
            try:
                if audio.sample_rate != 16000 or audio.sample_width != 2:
                    pcm_16khz = audio.get_raw_data(convert_rate=16000, convert_width=2)
                    audio_google = sr.AudioData(pcm_16khz, 16000, 2)
                else:
                    audio_google = audio
            except Exception as error_conversion:
                texto_escuchado = "No se pudo preparar el audio para reconocimiento."
                print(f"[KINETIX MIC] Error conversión 16 kHz: {type(error_conversion).__name__}: {error_conversion}", flush=True)
                return

            texto_escuchado = "Te escuché. Estoy preparando tu pregunta..."
            reconocedor.operation_timeout = 15
            print(f"[KINETIX MIC] Transcribiendo con Google: {audio_google.sample_rate} Hz / {audio_google.sample_width * 8} bits", flush=True)
            if contexto_voz_mundo is not None:
                consulta = reconocedor.recognize_google(audio_google, language="en-US")
            else:
                try:
                    consulta = reconocedor.recognize_google(audio_google, language="es-MX")
                except sr.UnknownValueError:
                    consulta = reconocedor.recognize_google(audio_google, language="en-US")

            consulta = (consulta or "").strip()
            if not consulta:
                texto_escuchado = "No entendí lo que dijiste. Acércate al micrófono y prueba otra vez."
                return
            texto_escuchado = f'Tú: "{consulta}"'
            print(f"[KINETIX MIC] Reconoció: {consulta}")
            if contexto_voz_mundo is not None:
                resultado_voz_mundo.put((*contexto_voz_mundo, consulta))
                return
            respuesta_tutor = procesar_respuesta_tutor_ia(consulta)
            # IA real ejecutada en este Mac. Google solo transcribe la voz.
            if tutor_api_ok:
                reproducir_voz(respuesta_tutor,
                               lang=_idioma_respuesta(respuesta_tutor), voz_tutor=True)
            else:
                print("[KINETIX IA LOCAL] Respuesta no disponible; revisa estado en pantalla.", flush=True)
        except sr.UnknownValueError:
            texto_escuchado = "No entendí la frase. Habla más claro y vuelve a intentarlo."
        except sr.RequestError as error:
            detalle = str(error).strip() or type(error).__name__
            texto_escuchado = "No pude escuchar tu pregunta correctamente. Revisa tu conexión."
            print(f"[KINETIX MIC] Error Google ({type(error).__name__}): {detalle}", flush=True)
            print("[KINETIX MIC] La transcripción de Google requiere conexión a internet.", flush=True)
        except Exception as error:
            texto_escuchado = f"Error de entrada de audio: {str(error)[:110]}"
            print(f"[KINETIX MIC] Error {type(error).__name__}: {error}")
        finally:
            grabacion_habilitada.clear()
            mic_listo = False
            nivel_audio_entrada = 0
            origen_grabacion = None
            escuchando_mic = False

    threading.Thread(target=_hilo_mic, daemon=True).start()
    return True


def detener_grabacion_mic(origen=None):
    """Al soltar el control que inició la captura, deja de grabar."""
    if origen is None or origen_grabacion == origen:
        grabacion_habilitada.clear()

# 3. INICIALIZACIÓN DE PYGAME Y SISTEMA DE AUDIO
pygame.mixer.pre_init(44100, -16, 2, 512)
pygame.init()
pygame.mixer.init()
pygame.mixer.set_num_channels(64)
screen_info = pygame.display.Info()
screen_width = screen_info.current_w
screen_height = screen_info.current_h
screen = pygame.display.set_mode((screen_width, screen_height), pygame.FULLSCREEN)
fullscreen = True
pygame.display.set_caption("KINETIX | Aprende inglés jugando")

# 4. PALETAS DE COLORES Y ACCESIBILIDAD
PALETAS_COLOR = {
    "MODERNO": {
        "FONDO": (248, 250, 247),    # web --paper #f8faf7
        "PANEL": (255, 255, 255),
        "TEXTO": (21, 26, 24),       # web --ink #151a18
        "TEXTO_SEC": (104, 115, 110),
        "VERDE": (37, 88, 62),       # web --green #25583e
        "NARANJA": (222, 172, 93),
        "ROJO": (190, 87, 86),
        "MORADO": (199, 243, 106),   # conserva la clave antigua, ya no pinta morado
        "BOTON": (237, 245, 230),
        "BOTON_HOVER": (224, 239, 210),
        "OSCURO": (21, 37, 27),
    },
    # Protanopía: dificultad para distinguir parte de la información cromática rojiza.
    # Se usan azul profundo y ámbar, reforzados con textos y bordes.
    "DALTONICO_PROTAN": {
        "FONDO": (247, 250, 253),
        "PANEL": (255, 255, 255),
        "TEXTO": (19, 38, 59),
        "TEXTO_SEC": (66, 84, 99),
        "VERDE": (18, 83, 146),
        "NARANJA": (144, 92, 12),
        "ROJO": (118, 54, 120),
        "MORADO": (244, 218, 139),
        "BOTON": (231, 241, 250),
        "BOTON_HOVER": (208, 226, 244),
        "OSCURO": (20, 42, 69),
    },
    # Deuteranopía: paleta de apoyo azul/ámbar sin estados identificados solo por color.
    "DALTONICO_DEUTER": {
        "FONDO": (247, 250, 253),
        "PANEL": (255, 255, 255),
        "TEXTO": (17, 35, 52),
        "TEXTO_SEC": (71, 89, 104),
        "VERDE": (16, 91, 149),     # acento primario azul (clave histórica)
        "NARANJA": (163, 88, 0),     # ámbar oscuro de alto contraste
        "ROJO": (154, 43, 97),       # magenta oscuro (con texto de estado)
        "MORADO": (242, 210, 113),
        "BOTON": (233, 241, 250),
        "BOTON_HOVER": (213, 231, 246),
        "OSCURO": (15, 45, 70),
    },
    # Tritanopía: contraste púrpura/coral para no depender del par azul/amarillo.
    "DALTONICO_TRITER": {
        "FONDO": (251, 249, 250),
        "PANEL": (255, 255, 255),
        "TEXTO": (43, 29, 43),
        "TEXTO_SEC": (102, 78, 97),
        "VERDE": (110, 47, 98),     # acento primario púrpura oscuro
        "NARANJA": (162, 64, 52),   # coral oscuro
        "ROJO": (164, 42, 68),
        "MORADO": (242, 215, 224),
        "BOTON": (248, 236, 241),
        "BOTON_HOVER": (238, 219, 231),
        "OSCURO": (62, 32, 57),
    }
}
# Se guarda fuera de ProyectVPC para no modificar ni sobrescribir el juego.
RUTA_TEMA_ACCESIBILIDAD = os.path.join(os.path.expanduser("~"), ".kinetix_tema.json")


def cargar_tema_accesibilidad():
    try:
        import json
        with open(RUTA_TEMA_ACCESIBILIDAD, "r", encoding="utf-8") as archivo:
            seleccionado = json.load(archivo).get("tema", "MODERNO")
        if seleccionado in PALETAS_COLOR:
            return seleccionado
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return "MODERNO"


def guardar_tema_accesibilidad(nombre):
    try:
        import json
        with open(RUTA_TEMA_ACCESIBILIDAD, "w", encoding="utf-8") as archivo:
            json.dump({"tema": nombre}, archivo)
    except OSError as error:
        print(f"[KINETIX ACCESIBILIDAD] No se pudo guardar el modo: {error}")


modo_color_nombre = cargar_tema_accesibilidad()
c_theme = PALETAS_COLOR[modo_color_nombre]

# 5. CONFIGURACIÓN DE FUENTES DEL SISTEMA
try:
    fuente_pequena = pygame.font.SysFont("Arial", 22, bold=True)
    fuente_marcador = pygame.font.SysFont("Arial", 26, bold=True)
    fuente_opciones = pygame.font.SysFont("Arial", 36, bold=True)
    fuente_victoria = pygame.font.SysFont("Arial", 34, bold=True)
    fuente_titulo = pygame.font.SysFont("Arial", 48, bold=True)
except Exception:
    fuente_pequena = pygame.font.SysFont(None, 22)
    fuente_marcador = pygame.font.SysFont(None, 26)
    fuente_opciones = pygame.font.SysFont(None, 36)
    fuente_victoria = pygame.font.SysFont(None, 34)
    fuente_titulo = pygame.font.SysFont(None, 48)

# 6. CARGA DE EFECTOS DE SONIDO LOCALES
snd_inicio = None
snd_bueno = None
snd_malo = None
snd_final = None
snd_compra = None
try:
    if os.path.exists("inicio_juego.wav"):
        snd_inicio = pygame.mixer.Sound("inicio_juego.wav")
    if os.path.exists("sonido_agarrar_billete_moneda_diamante.wav"):
        snd_bueno = pygame.mixer.Sound("sonido_agarrar_billete_moneda_diamante.wav")
    if os.path.exists("sonido_metiorito_piedra.wav"):
        snd_malo = pygame.mixer.Sound("sonido_metiorito_piedra.wav")
    if os.path.exists("final_game_porcentaje.wav"):
        snd_final = pygame.mixer.Sound("final_game_porcentaje.wav")
        snd_compra = pygame.mixer.Sound("final_game_porcentaje.wav")
except Exception:
    pass

# 7. GESTOR DE EMOJIS
if not os.path.exists("emojis_cache"):
    os.makedirs("emojis_cache")

def _icono_respaldo(emoji_char, size):
    """Dibujo vectorial sin fuentes de emoji ni acceso a internet."""
    w, h = size
    icono = pygame.Surface((w, h), pygame.SRCALPHA)
    radio = max(9, min(w, h) // 2 - 2)
    centro = (w // 2, h // 2)
    oro = (237, 186, 65)
    verde = (74, 133, 93)
    rosa = (238, 159, 140)
    fondo, etiqueta = {
        '🪙': (oro, 'K'), '🐱': ((246, 184, 84), 'G'), '😺': ((246, 184, 84), 'G'),
        '🙀': ((246, 184, 84), 'G'), '🐶': ((181, 132, 93), 'P'),
        '🐵': ((181, 143, 99), 'M'), '👽': ((146, 184, 126), 'A'),
        '⭐': (oro, '*'), '🤚': (rosa, 'M'), '✊': (rosa, 'M'),
        '🛒': (verde, 'T'), '⏱': (verde, ''), '🧲': (verde, 'I'),
        '🛡': (verde, 'E'),
    }.get(emoji_char, (verde, '?'))
    pygame.draw.circle(icono, fondo, centro, radio)
    pygame.draw.circle(icono, (42, 70, 48), centro, radio, max(2, w // 27))
    if emoji_char == '⏱':
        r = max(6, radio - 8)
        pygame.draw.circle(icono, (255, 255, 255), centro, r, 2)
        pygame.draw.line(icono, (255, 255, 255), centro,
                         (centro[0], centro[1] - r // 2), 3)
        pygame.draw.line(icono, (255, 255, 255), centro,
                         (centro[0] + r // 2, centro[1]), 3)
    else:
        font = pygame.font.SysFont('Arial', max(14, int(min(w, h) * 0.47)), bold=True)
        letra = font.render(etiqueta, True, (24, 58, 37))
        icono.blit(letra, letra.get_rect(center=centro))
    return icono


def get_twemoji(emoji_char, size=(50,50)):
    if not emoji_char:
        surf = pygame.Surface(size, pygame.SRCALPHA)
        return surf
    codes = [f"{ord(c):x}" for c in emoji_char if ord(c) != 0xFE0F]
    codepoint = "-".join(codes)
    ruta_local = os.path.join("emojis_cache", f"{codepoint}.png")
    if os.path.exists(ruta_local):
        try:
            surf = pygame.image.load(ruta_local).convert_alpha()
            return pygame.transform.smoothscale(surf, size)
        except Exception:
            pass
    url = f"https://cdn.jsdelivr.net/gh/jdecked/twemoji@15.1.0/assets/72x72/{codepoint}.png"
    try:
        resp = requests.get(url, timeout=5)
        resp.raise_for_status()
        surf = pygame.image.load(BytesIO(resp.content)).convert_alpha()
        with open(ruta_local, "wb") as f:
            f.write(resp.content)
        return pygame.transform.smoothscale(surf, size)
    except Exception:
        # Nunca se muestra un cuadro vacío: símbolo vectorial propio como respaldo.
        return _icono_respaldo(emoji_char, size)

EMOJIS_JUEGO = ["🪙", "🐱", "😺", "🙀", "🐶", "🐵", "👽", "⭐", "🤚", "✊", "🛒", "⏱", "🧲", "🛡"]
twemojis = {e: get_twemoji(e, (48, 48)) for e in EMOJIS_JUEGO}

# 8. DATOS DE PERSONAJES Y SKINS
SKINS_DATA = {
    "Gato": {"emojis": ["🐱", "😺", "🙀"], "precio": 0, "color": (60, 70, 90)},
    "Perro": {"emojis": ["🐶", "🐶", "🐶"], "precio": 100, "color": (50, 80, 60)},
    "Mono": {"emojis": ["🐵", "🐵", "🐵"], "precio": 200, "color": (90, 70, 50)},
    "Alien": {"emojis": ["👽", "👽", "👽"], "precio": 300, "color": (70, 50, 90)},
}
skins_compradas = ["Gato"]
skin_equipada = "Gato"
personaje_actual = SKINS_DATA[skin_equipada]["emojis"]

# 9. BANCO DE PREGUNTAS EDUCATIVAS
PREGUNTAS_VOC_FACIL = [
    ("Manzana en inglés", "Apple", ["Banana", "Orange", "Grape", "Melon"]),
    ("Gato en inglés", "Cat", ["Dog", "Bird", "Fish", "Mouse"]),
    ("Rojo en inglés", "Red", ["Blue", "Yellow", "Green", "Black"]),
    ("Libro en inglés", "Book", ["Pen", "Pencil", "Desk", "Chair"]),
    ("Agua en inglés", "Water", ["Fire", "Earth", "Wind", "Ice"]),
    ("Sol en inglés", "Sun", ["Moon", "Star", "Sky", "Cloud"]),
    ("Hermano en inglés", "Brother", ["Sister", "Father", "Mother", "Uncle"]),
    ("Feliz en inglés", "Happy", ["Sad", "Angry", "Tired", "Bored"]),
    ('Casa en inglés', 'House', ['Tree', 'School', 'Road', 'Garden']),
    ('Escuela en inglés', 'School', ['Hospital', 'House', 'Station', 'Restaurant']),
    ('Ventana en inglés', 'Window', ['Door', 'Wall', 'Floor', 'Roof']),
    ('Caminar en inglés', 'Walk', ['Swim', 'Run', 'Jump', 'Sleep']),
]
PREGUNTAS_GRAM_FACIL = [
    ("I ___ a student.", "am", ["is", "are", "be", "were"]),
    ("She ___ playing soccer.", "is", ["are", "am", "be", "was"]),
    ("They ___ happy today.", "are", ["is", "am", "was", "be"]),
    ("Do you ___ cats?", "like", ["likes", "liked", "liking", "to like"]),
    ("He does not ___ apples.", "like", ["likes", "liked", "liking", "to like"]),
    ("This is ___ book.", "my", ["me", "mine", "I", "myself"]),
    ("___ are you?", "How", ["Who", "What", "Where", "Why"]),
    ("We ___ going to the park.", "are", ["is", "am", "was", "be"]),
    ('I ___ from Mexico.', 'am', ['is', 'are', 'be', 'has']),
    ('This ___ my pencil.', 'is', ['are', 'am', 'be', 'have']),
    ('You ___ my friend.', 'are', ['is', 'am', 'be', 'has']),
    ('We ___ students.', 'are', ['is', 'am', 'be', 'has']),
]
PREGUNTAS_VOC_MEDIO = [
    ("Siempre en inglés", "Always", ["Never", "Sometimes", "Often", "Rarely"]),
    ("Invierno en inglés", "Winter", ["Summer", "Spring", "Autumn", "Fall"]),
    ("Zapatos en inglés", "Shoes", ["Socks", "Pants", "Shirt", "Hat"]),
    ("Ciudad en inglés", "City", ["Town", "Village", "Country", "State"]),
    ("Pensamiento en inglés", "Thought", ["Think", "Thing", "Though", "Through"]),
    ("Desayuno en inglés", "Breakfast", ["Lunch", "Dinner", "Snack", "Meal"]),
    ("Cuchillo en inglés", "Knife", ["Fork", "Spoon", "Plate", "Glass"]),
    ("Enfermedad en inglés", "Illness", ["Health", "Doctor", "Hospital", "Medicine"]),
    ('Biblioteca en inglés', 'Library', ['Bookstore', 'Classroom', 'Hospital', 'Bakery']),
    ('Vecino en inglés', 'Neighbor', ['Stranger', 'Teacher', 'Doctor', 'Passenger']),
    ('Ruidoso en inglés', 'Noisy', ['Quiet', 'Silent', 'Peaceful', 'Calm']),
    ('Consejo en inglés', 'Advice', ['Notice', 'Choice', 'Plan', 'Promise']),
]
PREGUNTAS_GRAM_MEDIO = [
    ("I ___ to the store yesterday.", "went", ["go", "gone", "going", "goes"]),
    ("She has ___ her homework.", "done", ["do", "did", "doing", "does"]),
    ("They ___ sleeping when I called.", "were", ["was", "are", "is", "be"]),
    ("I have ___ to Paris.", "been", ["go", "went", "being", "was"]),
    ("I ___ buy a car tomorrow.", "will", ["would", "shall", "does", "did"]),
    ("___ she play the piano?", "Does", ["Do", "Is", "Are", "Has"]),
    ("She is taller ___ me.", "than", ["then", "that", "this", "there"]),
    ("I didn't ___ anything.", "see", ["saw", "seen", "seeing", "sees"]),
    ('I have lived here ___ 2020.', 'since', ['for', 'during', 'until', 'on']),
    ('She is interested ___ science.', 'in', ['at', 'to', 'on', 'with']),
    ("I haven't finished my homework ___", 'yet', ['ever', 'always', 'still', 'already']),
    ('If it rains tomorrow, I ___ stay home.', 'will', ['would', 'did', 'was', 'have']),
]
PREGUNTAS_VOC_DIFICIL = [
    ("Conocimiento en inglés", "Knowledge", ["Wisdom", "Learning", "Thought", "Mind"]),
    ("Desarrollo en inglés", "Development", ["Progress", "Growth", "Evolution", "Advance"]),
    ("Medio ambiente", "Environment", ["Nature", "World", "Earth", "Planet"]),
    ("Logro en inglés", "Achievement", ["Failure", "Goal", "Success", "Defeat"]),
    ("Comportamiento", "Behavior", ["Attitude", "Mood", "Action", "Thought"]),
    ("Reconocer en inglés", "Acknowledge", ["Ignore", "Deny", "Forget", "Refuse"]),
    ("Desafío en inglés", "Challenge", ["Easy", "Simple", "Basic", "Problem"]),
    ("Confiable en inglés", "Reliable", ["Fake", "False", "Liar", "Cheat"]),
    ('Sin embargo en inglés', 'However', ['Therefore', 'Although', 'Because', 'Despite']),
    ('Sostenibilidad en inglés', 'Sustainability', ['Productivity', 'Availability', 'Flexibility', 'Reliability']),
    ('Perspectiva en inglés', 'Perspective', ['Perception', 'Possession', 'Prescription', 'Persistence']),
    ('Adquisición en inglés', 'Acquisition', ['Achievement', 'Assumption', 'Adaptation', 'Addition']),
]
PREGUNTAS_GRAM_DIFICIL = [
    ("If I ___ you, I would study.", "were", ["was", "am", "be", "are"]),
    ("By next year, I ___ graduated.", "will have", ["have", "had", "will", "would have"]),
    ("Hardly ___ I arrived when it rained.", "had", ["have", "did", "was", "do"]),
    ("I wish I ___ a car.", "had", ["have", "has", "having", "will have"]),
    ("The book was ___ by him.", "written", ["wrote", "write", "writing", "writes"]),
    ("He is used to ___ early.", "waking up", ["wake up", "woke up", "waken up", "wakes up"]),
    ("Neither John ___ Mary came.", "nor", ["or", "and", "but", "so"]),
    ("I would have gone if I ___ known.", "had", ["have", "has", "would", "did"]),
    ('If she had studied, she ___ passed.', 'would have', ['will have', 'will', 'has', 'had']),
    ('By the time I arrived, the meeting ___.', 'had started', ['has starting', 'starts', 'will start', 'is start']),
    ('Not only ___ she sing, but she also dances.', 'does', ['do', 'did', 'is', 'has']),
    ('The more you practice, the ___ you become.', 'better', ['best', 'good', 'well', 'more good']),
]

# === RETOS NUEVOS CON IA (opcional, nunca durante una ronda) ===
# Los ejercicios generados son experimentales: el filtro verifica estructura,
# NO garantiza corrección pedagógica. Un docente debe revisarlos para la investigación.
RUTA_RETOS_IA = os.path.join(os.path.expanduser("~"), ".kinetix_retos_ia.json")
preguntas_ia_nuevas = {}  # clave (tema, nivel) -> [(enunciado, correcta, incorrectas)]
estado_generacion_ia = "Añade retos a la siguiente partida."
generando_retos_ia = False
_candado_retos_ia = threading.Lock()


def _validar_reto_ia(item):
    if not isinstance(item, dict):
        return None
    enunciado, correcta, malas = item.get("enunciado"), item.get("correcta"), item.get("incorrectas")
    if not isinstance(enunciado, str) or not isinstance(correcta, str) or not isinstance(malas, list):
        return None
    enunciado, correcta = enunciado.strip(), correcta.strip()
    if not (8 <= len(enunciado) <= 115 and 1 <= len(correcta) <= 34 and len(malas) >= 2):
        return None
    if ("http" in enunciado.lower() or "\n" in enunciado or "<" in enunciado
            or len(set(enunciado)) < 5):
        return None
    limpias = []
    usados = {correcta.casefold()}
    for mala in malas:
        if not isinstance(mala, str):
            continue
        mala = mala.strip()
        if 1 <= len(mala) <= 34 and mala.casefold() not in usados:
            usados.add(mala.casefold())
            limpias.append(mala)
    if len(limpias) < 2:
        return None
    return (enunciado, correcta, limpias[:2])


def _leer_retos_ia():
    try:
        with open(RUTA_RETOS_IA, encoding="utf-8") as archivo:
            datos = json.load(archivo)
        if not isinstance(datos, dict):
            return
        for clave, elementos in datos.items():
            partes = clave.split("|")
            if len(partes) != 2 or partes[0] not in ("VOCABULARIO", "GRAMATICA") or partes[1] not in ("FACIL", "MEDIO", "DIFICIL"):
                continue
            if not isinstance(elementos, list):
                continue
            limpios = [_validar_reto_ia(x) for x in elementos[:80]]
            preguntas_ia_nuevas[tuple(partes)] = [x for x in limpios if x]
    except (OSError, ValueError, TypeError):
        pass


def _guardar_retos_ia():
    datos = {"|".join(k): [{"enunciado": a, "correcta": b, "incorrectas": c} for a,b,c in v]
             for k,v in preguntas_ia_nuevas.items()}
    temporal = RUTA_RETOS_IA + ".tmp"
    try:
        with open(temporal, "w", encoding="utf-8") as archivo:
            json.dump(datos, archivo, ensure_ascii=False, indent=2)
        os.replace(temporal, RUTA_RETOS_IA)
    except OSError as error:
        print("[KINETIX RETOS] No pude guardar:", error, flush=True)


# Banco de respaldo: ejercicios escritos en código, NO generados por IA.
# Se usa únicamente si KIVO no consigue completar el lote solicitado.
_RETOS_RESPALDO = {
    ("VOCABULARIO", "FACIL"): [
        ("Llave", "Key", "Shoe", "Cup"), ("Cuchara", "Spoon", "Hat", "Bed"),
        ("Puerta", "Door", "Milk", "Clock"), ("Pájaro", "Bird", "Cat", "Horse"),
        ("Leche", "Milk", "Rice", "Bread"), ("Nube", "Cloud", "Rain", "Snow"),
        ("Silla", "Chair", "Plate", "Bottle"), ("Reloj de pared", "Clock", "Bag", "Fork"),
        ("Huevo", "Egg", "Cheese", "Soup"), ("Azúcar", "Sugar", "Salt", "Pepper"),
        ("Pez", "Fish", "Dog", "Cow"), ("Sombrero", "Hat", "Glove", "Sock"),
    ],
    ("VOCABULARIO", "MEDIO"): [
        ("Equipaje", "Luggage", "Ticket", "Passport"), ("Acera", "Sidewalk", "Bridge", "Tunnel"),
        ("Huella", "Footprint", "Backpack", "Shortcut"), ("Vecindario", "Neighborhood", "Airport", "Harbor"),
        ("Tormenta", "Storm", "Breeze", "Sunlight"), ("Receta de cocina", "Recipe", "Receipt", "Report"),
        ("Herramienta", "Tool", "Towel", "Toy"), ("Descuento", "Discount", "Debt", "Deposit"),
        ("Amanecer", "Sunrise", "Sunset", "Midnight"), ("Estantería", "Shelf", "Ceiling", "Carpet"),
        ("Factura", "Invoice", "Invitation", "Interview"), ("Semáforo", "Traffic light", "Crosswalk", "Road sign"),
    ],
    ("VOCABULARIO", "DIFICIL"): [
        ("Desigualdad", "Inequality", "Accuracy", "Ownership"), ("Escasez", "Scarcity", "Surplus", "Revenue"),
        ("Responsabilidad", "Responsibility", "Possibility", "Visibility"), ("Perseverancia", "Perseverance", "Hesitation", "Negligence"),
        ("Transparencia", "Transparency", "Dependency", "Frequency"), ("Contradicción", "Contradiction", "Contribution", "Construction"),
        ("Conservación", "Conservation", "Consumption", "Conversation"), ("Vulnerabilidad", "Vulnerability", "Durability", "Profitability"),
        ("Incertidumbre", "Uncertainty", "Certainty", "Simplicity"), ("Confiabilidad", "Reliability", "Availability", "Visibility"),
        ("Implementación", "Implementation", "Imagination", "Imitation"), ("Prejuicio", "Prejudice", "Privilege", "Precision"),
    ],
    ("GRAMATICA", "FACIL"): [
        ("He ___ two sisters.", "has", "have", "having"), ("We can ___ English.", "speak", "speaks", "speaking"),
        ("My dog ___ every morning.", "runs", "run", "running"), ("There ___ three books here.", "are", "is", "am"),
        ("She doesn't ___ coffee.", "drink", "drinks", "drinking"), ("I ___ not tired.", "am", "is", "are"),
        ("They ___ football every Sunday.", "play", "plays", "playing"), ("Can he ___ a bike?", "ride", "rides", "riding"),
        ("This is ___ orange.", "an", "a", "many"), ("Those ___ my shoes.", "are", "am", "is"),
        ("The baby ___ milk every day.", "drinks", "drink", "drinking"), ("We don't ___ meat.", "eat", "eats", "eating"),
    ],
    ("GRAMATICA", "MEDIO"): [
        ("She ___ a letter yesterday.", "wrote", "write", "written"), ("They have ___ the movie twice.", "seen", "saw", "see"),
        ("He has worked here ___ five years.", "for", "since", "at"), ("I was ___ when the phone rang.", "reading", "read", "reads"),
        ("This bag is heavier ___ that one.", "than", "then", "that"), ("We didn't ___ the bus.", "miss", "missed", "missing"),
        ("She is good ___ math.", "at", "on", "to"), ("They have ___ their tickets.", "bought", "buy", "buying"),
        ("I ___ my keys last night.", "lost", "lose", "losing"), ("He is afraid ___ spiders.", "of", "to", "at"),
        ("Have you ever ___ sushi?", "eaten", "ate", "eat"), ("If you heat ice, it ___.", "melts", "melt", "melting"),
    ],
    ("GRAMATICA", "DIFICIL"): [
        ("Had I known, I ___ have called you.", "would", "will", "can"), ("She regrets ___ that message.", "sending", "sent", "send"),
        ("The documents must ___ signed today.", "be", "been", "being"), ("He denied ___ the window.", "breaking", "broke", "break"),
        ("Never ___ I seen such a sight.", "have", "has", "having"), ("I wish I ___ studied harder last year.", "had", "have", "has"),
        ("The work should have ___ completed by now.", "been", "be", "being"), ("She insisted ___ paying the bill.", "on", "at", "to"),
        ("By tomorrow, they will have ___ the bridge.", "built", "build", "building"), ("No sooner had we left ___ it started raining.", "than", "that", "then"),
        ("If only I ___ listened to your advice yesterday.", "had", "have", "has"), ("It is worth ___ this book.", "reading", "read", "reads"),
    ],
}


def _id_enunciado_reto(texto):
    return re.sub(r"\W+", "", unicodedata.normalize("NFKC", str(texto)).casefold())


def _extraer_retos_json(texto):
    """Acepta JSON puro, bloques de código y un objeto rodeado de texto."""
    texto = _limpiar_respuesta_kivo(texto).strip()
    decoder = json.JSONDecoder()
    try:
        datos = json.loads(texto)
        if isinstance(datos, (dict, list)):
            return datos.get("preguntas", []) if isinstance(datos, dict) else datos
    except ValueError:
        pass
    for coincidencia in re.finditer(r"[\[{]", texto):
        try:
            datos, _ = decoder.raw_decode(texto[coincidencia.start():])
            if isinstance(datos, dict) and isinstance(datos.get("preguntas"), list):
                return datos["preguntas"]
            if isinstance(datos, list) and datos and all(isinstance(x, dict) for x in datos):
                return datos
        except ValueError:
            continue
    return []


def _normalizar_reto_generado(item, tema):
    if not isinstance(item, dict):
        return None
    item = dict(item)
    if not isinstance(item.get("enunciado"), str):
        return None
    enunciado = " ".join(item["enunciado"].split())
    if tema == "GRAMATICA":
        enunciado = re.sub(r"_{2,}|\[blank\]|\[hueco\]", "___", enunciado, flags=re.I)
        if enunciado.count("___") != 1:
            return None
    else:
        # Acepta instrucciones con acento o signos finales diferentes.
        enunciado = re.sub(r"en ingl[eé]s[?.!¿¡ ]*$", "en inglés", enunciado, flags=re.I)
        if not enunciado.casefold().endswith("en inglés"):
            return None
    item["enunciado"] = enunciado
    return _validar_reto_ia(item)


def _pedir_lote_retos(tema, nivel, cantidad, prohibidas):
    descripcion = {"FACIL": "básico A1-A2", "MEDIO": "intermedio B1", "DIFICIL": "avanzado B2"}[nivel]
    instrucciones = ("Escribe una palabra española seguida de 'en inglés', por ejemplo 'Puerta en inglés'."
                     if tema == "VOCABULARIO" else
                     "Escribe una oración inglesa con un único hueco ___, por ejemplo 'He ___ a bike.'")
    esquema = {"type": "object", "properties": {"preguntas": {"type": "array", "items": {
        "type": "object", "properties": {"enunciado": {"type": "string"},
        "correcta": {"type": "string"}, "incorrectas": {"type": "array", "items": {"type": "string"},
        "minItems": 2, "maxItems": 2}}, "required": ["enunciado", "correcta", "incorrectas"]}}},
        "required": ["preguntas"]}
    mensajes = [{"role": "system", "content": "Eres docente de inglés. Devuelve JSON con una lista preguntas. "
                 "Cada pregunta tiene enunciado, correcta e incorrectas (dos distractores). "
                 "Una sola respuesta válida; evita sinónimos, ambigüedad y explicaciones."},
                {"role": "user", "content": f"Genera {cantidad} retos de {tema}, nivel {descripcion}. {instrucciones} "
                 "Respuestas cortas. No repitas estos enunciados: " + json.dumps(prohibidas[-35:], ensure_ascii=False)}]
    r = _llamar_ollama(mensajes, timeout=(4, 100), formato=esquema)
    if r.status_code == 400:  # Compatibilidad con versiones sin esquema JSON.
        r = _llamar_ollama(mensajes, timeout=(4, 100), formato="json")
    r.raise_for_status()
    resultado = _extraer_retos_json(r.json().get("message", {}).get("content", ""))
    return resultado if isinstance(resultado, list) else []


def iniciar_generacion_retos_ia():
    """Crea hasta seis retos nuevos sin detener la interfaz ni modificar la ronda actual."""
    global generando_retos_ia, estado_generacion_ia
    if tutor_procesando:
        estado_generacion_ia = "Espera a que KIVO termine de responder."
        return
    if generando_retos_ia or not _candado_retos_ia.acquire(blocking=False):
        return
    generando_retos_ia = True
    tema, nivel = tema_seleccionado, dificultad_seleccionada
    plan = [("VOCABULARIO", 3), ("GRAMATICA", 3)] if tema == "MIXTO" else [(tema, 6)]
    estado_generacion_ia = "Preparando retos para tu siguiente partida..."

    def tarea():
        global generando_retos_ia, estado_generacion_ia
        total_ia = total_local = 0
        try:
            for categoria, objetivo in plan:
                clave = (categoria, nivel)
                existentes = obtener_pool_preguntas(categoria, nivel)
                usados = {_id_enunciado_reto(p[0]) for p in existentes}
                nuevas = []
                try:
                    brutas = _pedir_lote_retos(categoria, nivel, objetivo + 2, [p[0] for p in existentes])
                    for dato in brutas:
                        reto = _normalizar_reto_generado(dato, categoria)
                        if reto is not None and _id_enunciado_reto(reto[0]) not in usados:
                            nuevas.append(reto)
                            usados.add(_id_enunciado_reto(reto[0]))
                        if len(nuevas) >= objetivo:
                            break
                except Exception as error:
                    print("[KINETIX RETOS]", type(error).__name__, str(error)[:180], flush=True)
                total_ia += len(nuevas)
                respaldo = list(_RETOS_RESPALDO.get(clave, []))
                shuffle(respaldo)
                for pregunta, correcta, a, b in respaldo:
                    if len(nuevas) >= objetivo:
                        break
                    enunciado = pregunta + " en inglés" if categoria == "VOCABULARIO" else pregunta
                    identidad = _id_enunciado_reto(enunciado)
                    if identidad not in usados:
                        nuevas.append((enunciado, correcta, [a, b]))
                        usados.add(identidad)
                        total_local += 1
                if nuevas:
                    preguntas_ia_nuevas.setdefault(clave, []).extend(nuevas)
                    preguntas_ia_nuevas[clave] = preguntas_ia_nuevas[clave][-60:]
            total = total_ia + total_local
            if total:
                _guardar_retos_ia()
                estado_generacion_ia = f"{total} retos nuevos: {total_ia} de KIVO + {total_local} del banco local."
            else:
                estado_generacion_ia = "No hubo retos inéditos. Tu banco anterior sigue disponible."
        except Exception as error:
            estado_generacion_ia = "No se completó el lote. Puedes volver a intentarlo."
            print("[KINETIX RETOS]", type(error).__name__, str(error)[:180], flush=True)
        finally:
            generando_retos_ia = False
            _candado_retos_ia.release()

    threading.Thread(target=tarea, daemon=True).start()


def obtener_pool_preguntas(tema, dificultad):
    """Banco educativo escrito por el equipo más retos adicionales aprobables."""
    pool = []
    for categoria, prefijo in (("VOCABULARIO", "PREGUNTAS_VOC"), ("GRAMATICA", "PREGUNTAS_GRAM")):
        if tema in (categoria, "MIXTO"):
            pool.extend(globals().get(prefijo + "_" + dificultad, []))
            pool.extend(preguntas_ia_nuevas.get((categoria, dificultad), []))
    return pool


_leer_retos_ia()

# 10. VARIABLES DE ESTADO Y CONFIGURACIÓN
tema_seleccionado = "MIXTO"
dificultad_seleccionada = "MEDIO"
pregunta_actual = ""
respuesta_correcta = ""
opciones_incorrectas = []
# Tres opciones grandes y centradas para facilitar el seguimiento con la mano.
num_carriles = 3
separacion_carriles = min(260, max(135, int(screen_width * 0.19)))
carriles_disponibles = [screen_width // 2 - separacion_carriles,
                        screen_width // 2,
                        screen_width // 2 + separacion_carriles]
obstaculos = []
tiempo_restante = 60
estado_juego = "PORTADA"
MODO_ADMIN = False
contador_f_clostet = 0
monedas = 0
monedas_partida = 0
racha = 0
mejor_racha = 0
buff_tiempo_comprado = False
buff_iman_comprado = False
buff_escudo_comprado = False
habilidad_disponible = True
habilidad_activa = False
habilidades_tiempo_restante = 0.0
iman_activo = False
escudo_activo = False
cara_actual = personaje_actual[0]
tiempo_reaccion = 0
cooldown_pregunta = 0.0
puno_necesita_liberar = False
puno_anterior = False
juego_espera_mano_abierta = True

# === KINETIX ADVENTURE / cuatro mundos educativos ===
# El archivo de progreso es independiente de las preferencias y retos de KIVO.
RUTA_AVENTURA = os.path.join(os.path.expanduser("~"), ".kinetix_aventura.json")
MUNDOS = {
    "VOC": {"nombre": "WORD FOREST", "sub": "Vocabulario", "tema": "VOCABULARIO",
            "descripcion": "Explora palabras nuevas y atrapa su traducción.",
            "metas": (3, 5, 7), "bonos": (35, 50, 75), "tiempo": (60, 60, 60)},
    "GRAM": {"nombre": "GRAMMAR CITY", "sub": "Gramática", "tema": "GRAMATICA",
             "descripcion": "Construye oraciones: encuentra la pieza que falta.",
             "metas": (3, 5, 7), "bonos": (35, 50, 75), "tiempo": (75, 75, 75)},
    "SPEAK": {"nombre": "VOICE STATION", "sub": "Listening & speaking", "tema": None,
              "descripcion": "Escucha la voz de KIVO y repite tres frases en inglés.",
              "metas": (3, 3, 3), "bonos": (35, 50, 75), "tiempo": (0, 0, 0)},
    "MIX": {"nombre": "FINAL FRONTIER", "sub": "Desafío mixto", "tema": "MIXTO",
            "descripcion": "Combina vocabulario y gramática en un reto contrarreloj.",
            "metas": (4, 6, 8), "bonos": (60, 85, 110), "tiempo": (55, 55, 55)},
}
FRASES_MUNDO = (
    (("Hello, how are you?", "Hola, ¿cómo estás?"),
     ("I like music.", "Me gusta la música."),
     ("My favorite color is green.", "Mi color favorito es el verde.")),
    (("Could you help me, please?", "¿Podrías ayudarme, por favor?"),
     ("I went to school yesterday.", "Ayer fui a la escuela."),
     ("We are learning English together.", "Estamos aprendiendo inglés juntos.")),
    (("I would like to improve my English.", "Me gustaría mejorar mi inglés."),
     ("If it rains tomorrow, I will stay home.", "Si mañana llueve, me quedaré en casa."),
     ("Learning a language takes time and practice.", "Aprender un idioma requiere tiempo y práctica.")),
)
progreso_mundos = {clave: 0 for clave in MUNDOS}
mundo_activo = None
nivel_mundo = 0
config_clasica = None
bono_mundo_ganado = 0
resultado_mundo = ""
frase_indice = 0
sesion_voz_mundo = 0
resultado_voz_mundo = queue.Queue()
mensaje_speaking = "Escucha la frase y luego repítela."
texto_speaking = ""


def cargar_aventura():
    global monedas, skins_compradas, skin_equipada, personaje_actual, mejor_racha
    global buff_tiempo_comprado, buff_iman_comprado, buff_escudo_comprado
    try:
        with open(RUTA_AVENTURA, encoding="utf-8") as archivo:
            datos = json.load(archivo)
        for clave in MUNDOS:
            progreso_mundos[clave] = max(0, min(3, int(datos.get("mundos", {}).get(clave, 0))))
        monedas = max(0, int(datos.get("monedas", 0)))
        mejor_racha = max(0, int(datos.get("mejor_racha", 0)))
        skins_compradas = list(dict.fromkeys(["Gato"] + [x for x in datos.get("skins", []) if x in SKINS_DATA]))
        skin_equipada = datos.get("skin", "Gato")
        if skin_equipada not in skins_compradas:
            skin_equipada = "Gato"
        personaje_actual = SKINS_DATA[skin_equipada]["emojis"]
        mejoras = datos.get("mejoras", {})
        buff_tiempo_comprado = bool(mejoras.get("tiempo", False))
        buff_iman_comprado = bool(mejoras.get("iman", False))
        buff_escudo_comprado = bool(mejoras.get("escudo", False))
    except (OSError, ValueError, TypeError, AttributeError, KeyError):
        pass


def guardar_aventura():
    if MODO_ADMIN:
        return
    try:
        with open(RUTA_AVENTURA + ".tmp", "w", encoding="utf-8") as archivo:
            json.dump({"mundos": progreso_mundos, "monedas": monedas,
                       "mejor_racha": mejor_racha, "skins": skins_compradas,
                       "skin": skin_equipada,
                       "mejoras": {"tiempo": buff_tiempo_comprado, "iman": buff_iman_comprado,
                                   "escudo": buff_escudo_comprado}}, archivo, ensure_ascii=False)
        os.replace(RUTA_AVENTURA + ".tmp", RUTA_AVENTURA)
    except OSError as error:
        print("[KINETIX AVENTURA] No se guardó el progreso:", error, flush=True)


def mundo_disponible(clave):
    # La cámara y el micrófono son opcionales para desbloquear el reto mixto.
    return clave != "MIX" or (progreso_mundos["VOC"] >= 1 and progreso_mundos["GRAM"] >= 1)


def seleccionar_mundo(clave):
    global mundo_activo, nivel_mundo, tema_seleccionado, dificultad_seleccionada, config_clasica
    global estado_juego, frase_indice, sesion_voz_mundo, mensaje_speaking, texto_speaking, texto_escuchado
    global cuenta_regresiva_valor, tiempo_inicio_cuenta, resultado_mundo, bono_mundo_ganado
    if not mundo_disponible(clave) or escuchando_mic:
        return
    mundo_activo = clave
    nivel_mundo = min(progreso_mundos[clave], 2)
    resultado_mundo = ""
    bono_mundo_ganado = 0
    if clave == "SPEAK":
        frase_indice = 0
        sesion_voz_mundo += 1
        texto_speaking = ""
        texto_escuchado = ""
        mensaje_speaking = "Escucha la frase y luego repítela."
        estado_juego = "MUNDO_VOZ"
    else:
        if config_clasica is None:
            config_clasica = (tema_seleccionado, dificultad_seleccionada)
        tema_seleccionado = MUNDOS[clave]["tema"]
        dificultad_seleccionada = ("FACIL", "MEDIO", "DIFICIL")[nivel_mundo]
        estado_juego = "CUENTA_REGRESIVA"
        cuenta_regresiva_valor = 3
        tiempo_inicio_cuenta = pygame.time.get_ticks()


def regresar_de_mundo():
    global mundo_activo, config_clasica, tema_seleccionado, dificultad_seleccionada, estado_juego
    global sesion_voz_mundo
    if config_clasica is not None:
        tema_seleccionado, dificultad_seleccionada = config_clasica
    config_clasica = None
    mundo_activo = None
    sesion_voz_mundo += 1
    estado_juego = "MUNDOS"


def completar_nivel_mundo():
    global bono_mundo_ganado, resultado_mundo
    bono_mundo_ganado = 0
    if MODO_ADMIN:
        resultado_mundo = "Modo de prueba: progreso no guardado."
        return 0
    if progreso_mundos[mundo_activo] == nivel_mundo:
        progreso_mundos[mundo_activo] += 1
        bono_mundo_ganado = MUNDOS[mundo_activo]["bonos"][nivel_mundo]
    resultado_mundo = ("¡Mundo completado!" if progreso_mundos[mundo_activo] == 3
                      else "¡Nivel superado! Siguiente nivel desbloqueado.")
    return bono_mundo_ganado


def normalizar_frase_mundo(texto):
    texto = unicodedata.normalize("NFKC", str(texto)).casefold().replace("’", "'")
    for a, b in (("i'm", "i am"), ("we're", "we are"), ("i'd", "i would"), ("i'll", "i will")):
        texto = re.sub(r"\b" + re.escape(a) + r"\b", b, texto)
    texto = texto.replace("favourite", "favorite").replace("colour", "color")
    return " ".join(re.findall(r"[a-z]+", texto))


def procesar_resultado_speaking():
    global frase_indice, mensaje_speaking, texto_speaking, monedas
    global estado_juego
    while True:
        try:
            token, indice, consulta = resultado_voz_mundo.get_nowait()
        except queue.Empty:
            break
        if estado_juego != "MUNDO_VOZ" or token != sesion_voz_mundo or indice != frase_indice:
            continue
        texto_speaking = consulta
        objetivo = FRASES_MUNDO[nivel_mundo][frase_indice][0]
        if normalizar_frase_mundo(consulta) != normalizar_frase_mundo(objetivo):
            mensaje_speaking = "La transcripción no coincide. Escucha e inténtalo otra vez."
            continue
        frase_indice += 1
        if snd_bueno:
            snd_bueno.play()
        if frase_indice >= len(FRASES_MUNDO[nivel_mundo]):
            monedas += completar_nivel_mundo()
            guardar_aventura()
            estado_juego = "MUNDO_VOZ_FINAL"
        else:
            mensaje_speaking = "¡Frase reconocida! Ahora practica la siguiente."


cargar_aventura()
cara_actual = personaje_actual[0]

# === KINETIX AIR CONTROL: navegación opcional, sin reemplazar el juego ===
RUTA_NAVEGACION = os.path.join(os.path.expanduser("~"), ".kinetix_air_control.json")


def cargar_navegacion_mano():
    try:
        with open(RUTA_NAVEGACION, encoding="utf-8") as archivo:
            return bool(json.load(archivo).get("habilitada", False))
    except (OSError, ValueError, AttributeError, TypeError):
        return False


navegacion_mano_activa = cargar_navegacion_mano()
nav_cursor_x, nav_cursor_y = None, None
nav_puno_inicio = None
nav_puno_bloqueado = False
nav_ultima_seleccion = 0.0
nav_mano_vista = 0.0
TIEMPO_CIERRE_MENU = 0.20
TIEMPO_ENTRE_CLICS = 0.55
CURSOR_NAV_RADIO = 22
# Centro de la cámara: la mano solo recorre ~54% de la imagen para cubrir la pantalla.
AIR_X_MIN, AIR_X_MAX = 0.23, 0.77
AIR_Y_MIN, AIR_Y_MAX = 0.22, 0.78
AIR_TIEMPO_FILTRO = 0.045
AIR_MAX_ANTIGUEDAD = 0.25
juego_cursor_x, juego_cursor_y = None, None
juego_mano_vista = 0.0
nav_espera_mano_abierta = True


def _mapear_mano(landmarks):
    # Centro de la palma; no cambia tanto al cerrar los dedos.
    indices = (0, 5, 9, 13, 17)
    x = sum(landmarks[i].x for i in indices) / len(indices)
    y = sum(landmarks[i].y for i in indices) / len(indices)
    nx = max(0.0, min(1.0, (x - AIR_X_MIN) / (AIR_X_MAX - AIR_X_MIN)))
    ny = max(0.0, min(1.0, (y - AIR_Y_MIN) / (AIR_Y_MAX - AIR_Y_MIN)))
    return nx * (screen_width - 1), ny * (screen_height - 1)


def _suavizar_mano(actual, objetivo, dt):
    if actual is None:
        return objetivo
    alfa = 1.0 - math.exp(-max(0.001, min(dt, 0.10)) / AIR_TIEMPO_FILTRO)
    return actual + (objetivo - actual) * alfa
pausa_por_gesto_seg = 0.0
habilidad_por_gesto_seg = 0.0


def guardar_navegacion_mano():
    try:
        with open(RUTA_NAVEGACION, "w", encoding="utf-8") as archivo:
            json.dump({"habilitada": navegacion_mano_activa}, archivo)
    except OSError:
        pass


def cambiar_navegacion_mano():
    global navegacion_mano_activa, nav_puno_inicio, nav_puno_bloqueado, nav_cursor_x, nav_cursor_y, nav_espera_mano_abierta
    nav_cursor_x, nav_cursor_y = None, None
    nav_espera_mano_abierta = True
    navegacion_mano_activa = not navegacion_mano_activa
    nav_puno_inicio = None
    nav_puno_bloqueado = False
    guardar_navegacion_mano()
    print("[KINETIX AIR] Navegación:", "ON" if navegacion_mano_activa else "OFF", flush=True)


def _es_pantalla_navegable():
    # Durante la partida, los gestos originales mantienen su comportamiento.
    return estado_juego in ("PORTADA", "INICIO", "INSTRUCCIONES", "TUTOR_IA",
                            "TIENDA_SKINS", "TIENDA_P2W", "AJUSTES", "PERSONAJES", "PAUSADO", "FINAL",
                            "MUNDOS", "MUNDO_VOZ", "MUNDO_VOZ_FINAL")


def _cursor_nav_actual():
    if nav_cursor_x is None or time.monotonic() - nav_mano_vista > AIR_MAX_ANTIGUEDAD:
        return None
    return (int(nav_cursor_x), int(nav_cursor_y))


def activar_habilidad_actual():
    global habilidad_disponible, habilidad_activa, habilidades_tiempo_restante
    global iman_activo, escudo_activo
    if not habilidad_disponible or not (buff_iman_comprado or buff_escudo_comprado or MODO_ADMIN):
        return False
    habilidad_disponible = False
    habilidad_activa = True
    habilidades_tiempo_restante = 10.0
    iman_activo = bool(buff_iman_comprado or MODO_ADMIN)
    escudo_activo = bool(buff_escudo_comprado or MODO_ADMIN)
    return True

# 11. CONFIGURACIÓN DE CÁMARA OPENCV Y MEDIAPIPE
camara_modo_hd = True
espejo_camara = True

def inicializar_camara(hd=True):
    if not CAMARA_Y_MEDIAPIPE_DISPONIBLES:
        return None
    try:
        cap_temp = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION) if sys.platform == "darwin" else cv2.VideoCapture(0)
        if hd:
            cap_temp.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap_temp.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        else:
            cap_temp.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap_temp.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap_temp.set(cv2.CAP_PROP_FPS, 30)
        if sys.platform != "darwin":
            cap_temp.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        if not cap_temp.isOpened():
            cap_temp.release()
            print("[KINETIX] No se pudo abrir la cámara. Puedes jugar con el ratón.")
            return None
        return cap_temp
    except Exception as e:
        print(f"Error al inicializar cámara: {e}")
        return None

# No solicitamos acceso a la cámara al abrir KINETIX.
# Se activa en AJUSTES (vista previa) y JUGANDO (control por mano).
cap = None
camara_intentada = False
current_hand_result = None
current_hand_result_time = 0.0


def sincronizar_camara_juego():
    """Activa la cámara en Ajustes y en partida; la libera al salir."""
    global cap, camara_intentada, current_hand_result, puno_anterior

    necesita_camara = (estado_juego in ("JUGANDO", "AJUSTES") or
                      (navegacion_mano_activa and _es_pantalla_navegable()))
    if not necesita_camara:
        if cap is not None:
            cap.release()
            cap = None
        camara_intentada = False
        current_hand_result = None
        puno_anterior = False
        return

    # Una apertura por entrada a Ajustes, partida o reanudación; no intentar
    # reabrir 60 veces por segundo si faltan permisos o cámara.
    if not camara_intentada:
        camara_intentada = True
        current_hand_result = None
        cap = inicializar_camara(camara_modo_hd)
        if cap is None:
            print("[KINETIX] Sin acceso a la cámara. En el juego puedes usar ratón y clic.")

def hand_landmarker_result_callback(result, output_image, timestamp_ms):
    global current_hand_result, current_hand_result_time
    current_hand_result = result
    current_hand_result_time = time.monotonic()

hands = None
if CAMARA_Y_MEDIAPIPE_DISPONIBLES and os.path.exists("hand_landmarker.task"):
    try:
        BaseOptions = mp.tasks.BaseOptions
        HandLandmarker = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
            running_mode=VisionRunningMode.LIVE_STREAM,
            num_hands=1,
            min_hand_detection_confidence=0.7,
            min_hand_presence_confidence=0.7,
            min_tracking_confidence=0.7,
            result_callback=hand_landmarker_result_callback
        )
        hands = HandLandmarker.create_from_options(options)
    except Exception as e:
        print(f"Error al inicializar HandLandmarker: {e}")

# 12. FUNCIONES DE LÓGICA DE JUEGO
# Cada bloque (tema + dificultad) se recorre completo antes de repetir preguntas.
# Se mantiene una ronda barajada para que la experiencia no sea predecible.
_cola_preguntas = []
_clave_pool_preguntas = None
_ultima_clave_pregunta = None
pool_partida = []   # Se fija al comenzar cada partida, evitando cambios a mitad de ronda.


def _clave_pregunta(pregunta):
    return (str(pregunta[0]).strip().casefold(), str(pregunta[1]).strip().casefold())


def _siguiente_pregunta_sin_repetir(pool, tema, dificultad):
    """Obtiene una pregunta de una baraja sin repetición dentro de cada vuelta.

    Si la selección cambia, genera una baraja nueva. Evita también repetir la
    última pregunta al cruzar el límite entre dos vueltas.
    """
    global _cola_preguntas, _clave_pool_preguntas, _ultima_clave_pregunta
    if not pool:
        raise ValueError("El banco de preguntas no puede estar vacío.")
    identidad = (tema, dificultad, tuple(_clave_pregunta(p) for p in pool))
    if identidad != _clave_pool_preguntas:
        _clave_pool_preguntas = identidad
        _cola_preguntas = []
        _ultima_clave_pregunta = None
    if not _cola_preguntas:
        # Desduplicar por enunciado + respuesta antes de mezclar.
        unicas = list({ _clave_pregunta(p): p for p in pool }.values())
        shuffle(unicas)
        if mundo_activo == "MIX" and tema == "MIXTO":
            vocab = [q for q in unicas if "___" not in q[0]]
            gramatica = [q for q in unicas if "___" in q[0]]
            orden = []
            while vocab or gramatica:
                if vocab:
                    orden.append(vocab.pop())
                if gramatica:
                    orden.append(gramatica.pop())
            unicas = list(reversed(orden))
        if len(unicas) > 1 and _ultima_clave_pregunta == _clave_pregunta(unicas[-1]):
            unicas[-1], unicas[-2] = unicas[-2], unicas[-1]
        _cola_preguntas = unicas
    pregunta = _cola_preguntas.pop()
    _ultima_clave_pregunta = _clave_pregunta(pregunta)
    return pregunta


def cargar_nueva_pregunta():
    """Selecciona una nueva pregunta del banco y la lee en voz alta."""
    global pregunta_actual, respuesta_correcta, opciones_incorrectas
    global cooldown_pregunta, puno_necesita_liberar
    pool = (pool_partida if estado_juego == "JUGANDO" and pool_partida else
            obtener_pool_preguntas(tema_seleccionado, dificultad_seleccionada))
    if not pool:
        pool = PREGUNTAS_VOC_FACIL

    pregunta = _siguiente_pregunta_sin_repetir(pool, tema_seleccionado, dificultad_seleccionada)
    pregunta_actual = pregunta[0]
    respuesta_correcta = pregunta[1]
    opciones_incorrectas = list(pregunta[2])
    cooldown_pregunta = 0.8
    puno_necesita_liberar = True
    lang_pregunta = "es" if "en inglés" in pregunta_actual.lower() else "en"
    reproducir_voz(pregunta_actual, lang=lang_pregunta)

def inicializar_obstaculos_educativo():
    """Genera las opciones flotantes en pantalla."""
    global obstaculos
    obstaculos.clear()
    distractores = []
    vistos = {str(respuesta_correcta).strip().casefold()}
    for op in opciones_incorrectas:
        clave = str(op).strip().casefold()
        if clave and clave not in vistos:
            distractores.append(op)
            vistos.add(clave)
    shuffle(distractores)
    opciones = [respuesta_correcta] + distractores[:2]
    shuffle(opciones)
    for idx, texto_opcion in enumerate(opciones):
        x = carriles_disponibles[idx % len(carriles_disponibles)]
        y = screen_height // 2
        obstaculos.append([x, y, 0, texto_opcion, 0])

# === MISIONES CORTAS POR PARTIDA ===
MISIONES = (
    ("CADENA", "3 respuestas correctas seguidas", 3),
    ("EXPLORAR", "5 respuestas correctas", 5),
    ("PUNTOS", "Gana 60 puntos en una partida", 60),
)
mision_actual = MISIONES[0]
mision_anterior = None
mision_completa = False
mision_aciertos = 0
mision_puntos = 0
BONO_MISION = 25


def iniciar_mision():
    global mision_actual, mision_anterior, mision_completa, mision_aciertos, mision_puntos
    if mundo_activo in ("VOC", "GRAM", "MIX"):
        meta = MUNDOS[mundo_activo]["metas"][nivel_mundo]
        mision_actual = ("EXPLORAR", f"Atrapa {meta} respuestas correctas", meta)
    else:
        alternativas = [m for m in MISIONES if m[0] != mision_anterior]
        mision_actual = choice(alternativas or list(MISIONES))
    mision_anterior = mision_actual[0]
    mision_completa = False
    mision_aciertos = 0
    mision_puntos = 0


def progreso_mision(racha_actual):
    if mision_actual[0] == "CADENA":
        return min(mision_actual[2], racha_actual)
    if mision_actual[0] == "EXPLORAR":
        return min(mision_actual[2], mision_aciertos)
    return min(mision_actual[2], mision_puntos)


def registrar_acierto_mision(puntos, racha_actual):
    global mision_aciertos, mision_puntos, mision_completa, monedas_partida
    global mensaje_feedback, feedback_tiempo
    mision_aciertos += 1
    mision_puntos += puntos
    if not mision_completa and progreso_mision(racha_actual) >= mision_actual[2]:
        mision_completa = True
        monedas_partida += BONO_MISION
        mensaje_feedback = f"MISIÓN SUPERADA! +{BONO_MISION} MONEDAS"
        feedback_tiempo = 2.8

def arrancar_juego_real():
    """Reinicia variables y da inicio a una partida."""
    global monedas_partida, tiempo_restante, estado_juego, cara_actual, tiempo_reaccion
    global habilidad_disponible, habilidad_activa, habilidades_tiempo_restante
    global iman_activo, escudo_activo, racha, puno_necesita_liberar
    global _cola_preguntas, _clave_pool_preguntas, _ultima_clave_pregunta, pool_partida

    pool_partida = obtener_pool_preguntas(tema_seleccionado, dificultad_seleccionada)
    _cola_preguntas = []
    _clave_pool_preguntas = None
    _ultima_clave_pregunta = None
    monedas_partida = 0
    racha = 0
    iniciar_mision()
    global duracion_ronda, bono_mundo_ganado, resultado_mundo
    bono_mundo_ganado = 0
    resultado_mundo = ""
    duracion_ronda = (MUNDOS[mundo_activo]["tiempo"][nivel_mundo]
                      if mundo_activo in ("VOC", "GRAM", "MIX") else 60)
    duracion_ronda += 30 if buff_tiempo_comprado or MODO_ADMIN else 0
    tiempo_restante = duracion_ronda
    habilidad_disponible = buff_iman_comprado or buff_escudo_comprado or MODO_ADMIN
    habilidad_activa = False
    habilidades_tiempo_restante = 0.0
    iman_activo = False
    escudo_activo = False
    estado_juego = "JUGANDO"
    cara_actual = personaje_actual[0]
    tiempo_reaccion = 0
    puno_necesita_liberar = True
    cargar_nueva_pregunta()
    inicializar_obstaculos_educativo()

def finalizar_partida():
    global monedas, monedas_partida, mejor_racha, estado_juego, resultado_mundo
    global buff_tiempo_comprado, buff_iman_comprado, buff_escudo_comprado
    if estado_juego != "JUGANDO":
        return
    if mundo_activo:
        if mision_completa:
            monedas_partida += completar_nivel_mundo()
        else:
            resultado_mundo = "Objetivo pendiente. Puedes intentarlo otra vez."
    monedas += monedas_partida
    mejor_racha = max(mejor_racha, racha)
    buff_tiempo_comprado = buff_iman_comprado = buff_escudo_comprado = False
    guardar_aventura()
    estado_juego = "FINAL"
    detener_grabacion_mic()
    if snd_final:
        snd_final.play()


def puno_cerrado(hand_landmarks):
    """Detecta si la mano del usuario está cerrada (puño)."""
    wrist = hand_landmarks[0]
    tips = [8, 12, 16, 20]
    mcps = [5, 9, 13, 17]
    for tip, mcp in zip(tips, mcps):
        dist_tip = math.hypot(hand_landmarks[tip].x - wrist.x, hand_landmarks[tip].y -wrist.y)
        dist_mcp = math.hypot(hand_landmarks[mcp].x - wrist.x, hand_landmarks[mcp].y - wrist.y)
        if dist_tip > dist_mcp * 1.18:
            return False
    return True

# 13. DEFINICIÓN DE BOTONES DE INTERFAZ DE USUARIO
center_x = screen_width // 2
center_y = screen_height // 2

moneda_gigante = pygame.transform.smoothscale(get_twemoji("🪙", (140, 140)), (140, 140))
moneda_rect = pygame.Rect(center_x - 70, center_y - 40, 140, 140)
boton_jugar_rect = pygame.Rect(center_x - 140, screen_height - 380, 280, 55)
boton_tutor_ia_rect = pygame.Rect(center_x - 157, screen_height - 315, 315, 50)
boton_skins_rect = pygame.Rect(center_x - 140, screen_height - 255, 280, 50)
boton_tienda_p2w_rect = pygame.Rect(center_x - 140, screen_height - 195, 280, 50)
boton_closet_rect = pygame.Rect(center_x - 140, screen_height - 135, 280, 50)
boton_ajustes_rect = pygame.Rect(center_x - 140, screen_height - 75, 280, 50)
boton_listo_rect = pygame.Rect(center_x - 120, screen_height - 140, 240, 60)
boton_regresar_rect = pygame.Rect(25, screen_height - 65, 130, 45)
boton_pausa_rect = pygame.Rect(25, screen_height - 65, 110, 42)
boton_mic_game_rect = pygame.Rect(150, screen_height - 65, 160, 42)
boton_comprar_tiempo = pygame.Rect(center_x + 160, center_y - 110, 170, 42)
boton_comprar_iman = pygame.Rect(center_x + 160, center_y - 35, 170, 42)
boton_comprar_escudo = pygame.Rect(center_x + 160, center_y + 40, 170, 42)
boton_salir_rect = pygame.Rect(center_x - 100, center_y + 80, 200, 50)
boton_jugar_nuevo_rect = pygame.Rect(center_x - 140, center_y + 50, 280, 55)
boton_lobby_final_rect = pygame.Rect(center_x - 140, center_y + 120, 280, 55)
boton_activar_habilidad = pygame.Rect(screen_width - 190, 95, 160, 45)

caja_voc = pygame.Rect(center_x - 330, center_y - 110, 210, 90)
caja_gram = pygame.Rect(center_x - 105, center_y - 110, 210, 90)
caja_mixto = pygame.Rect(center_x + 120, center_y - 110, 210, 90)
caja_facil = pygame.Rect(center_x - 330, center_y + 50, 210, 90)
caja_medio = pygame.Rect(center_x - 105, center_y + 50, 210, 90)
caja_dificil = pygame.Rect(center_x + 120, center_y + 50, 210, 90)

# Botones Ajustes
btn_toggle_cam_hd = pygame.Rect(center_x - 220, center_y + 90, 210, 45)
btn_toggle_espejo = pygame.Rect(center_x + 10, center_y + 90, 210, 45)
btn_theme_moderno = pygame.Rect(center_x - 376, center_y + 190, 176, 45)
btn_theme_protan = pygame.Rect(center_x - 184, center_y + 190, 176, 45)
btn_theme_deuter = pygame.Rect(center_x + 8, center_y + 190, 176, 45)
btn_theme_triter = pygame.Rect(center_x + 200, center_y + 190, 176, 45)
btn_cambiar_voz_google = pygame.Rect(center_x - 305, center_y + 20, 290, 45)
btn_cambiar_genero_voz = pygame.Rect(center_x + 15, center_y + 20, 290, 45)
btn_voz_tutor_en_tutor = pygame.Rect(center_x - 155, screen_height - 65, 310, 42)
btn_probar_voz_tutor = pygame.Rect(center_x + 170, screen_height - 65, 158, 42)
# Junto al título de la respuesta, no se confunde con el botón de muestra.
btn_repetir_respuesta_kivo = pygame.Rect(center_x + 120, 255, 230, 42)
btn_kivo_pag_anterior = pygame.Rect(center_x - 332, 449, 130, 25)
btn_kivo_pag_siguiente = pygame.Rect(center_x + 202, 449, 130, 25)
btn_probar_voz_ajustes = pygame.Rect(center_x - 140, center_y - 104, 280, 42)
btn_cambiar_microfono = pygame.Rect(center_x - 250, center_y - 45, 500, 45)
btn_toggle_navegacion = pygame.Rect(center_x - 252, center_y + 307, 504, 43)
btn_generar_retos_ia = pygame.Rect(center_x - 245, center_y + 168, 490, 48)


def rects_mundos():
    ancho = min(910, screen_width - 76)
    alto = min(440, screen_height - 260)
    gap = 18
    w, h = (ancho-gap)//2, (alto-gap)//2
    x, y = center_x-ancho//2, max(112, center_y-alto//2)
    return {clave: pygame.Rect(x+(i%2)*(w+gap), y+(i//2)*(h+gap), w, h)
            for i, clave in enumerate(MUNDOS)}


def rects_speaking():
    ancho = min(780, screen_width-70)
    y = min(screen_height-175, center_y+125)
    return (pygame.Rect(center_x-ancho//2, y, (ancho-16)//2, 54),
            pygame.Rect(center_x+8, y, (ancho-16)//2, 54))


boton_clasico_rect = pygame.Rect(center_x-142, screen_height-72, 284, 46)



def _paginas_texto_kivo(texto, fuente, ancho, lineas_por_pagina=5):
    """Parte explicaciones extensas en páginas para no ocultar el final."""
    lineas = []
    for parrafo in str(texto or "").splitlines():
        if not parrafo.strip():
            if lineas and lineas[-1] != "":
                lineas.append("")
            continue
        linea = ""
        for palabra in parrafo.split():
            intento = (linea + " " + palabra).strip()
            if fuente.size(intento)[0] <= ancho:
                linea = intento
            else:
                if linea:
                    lineas.append(linea)
                linea = palabra
        if linea:
            lineas.append(linea)
    if not lineas:
        return [[""]]
    return [lineas[i:i + lineas_por_pagina] for i in range(0, len(lineas), lineas_por_pagina)]


# === SELECTORES DE VOZ EN LISTA: preguntas y KIVO, ambos Google TTS ===
lista_voz_abierta = None  # None, 'preguntas', 'kivo'


def _rect_lista_voz(tipo):
    if tipo == 'preguntas':
        boton = btn_cambiar_voz_google
    elif estado_juego == 'TUTOR_IA':
        boton = btn_voz_tutor_en_tutor
    else:
        boton = btn_cambiar_genero_voz
    alto_fila = 46
    alto_total = len(VOCES_GOOGLE) * alto_fila + 14
    ancho = max(275, boton.width + 8)
    x = max(9, min(boton.centerx - ancho // 2, screen_width - ancho - 9))
    # En el tutor el botón queda abajo: abrir hacia arriba.
    y = boton.y - alto_total - 8 if estado_juego == 'TUTOR_IA' else boton.bottom + 7
    y = max(9, min(y, screen_height - alto_total - 9))
    return pygame.Rect(x, y, ancho, alto_total)


def manejar_click_lista_voz(pos):
    """Devuelve True cuando la lista consume el clic (evita clics por debajo)."""
    global lista_voz_abierta, indice_voz_actual, modo_voz_tutor
    global mensaje_voz_tutor, _revision_voz_tutor
    if lista_voz_abierta:
        area = _rect_lista_voz(lista_voz_abierta)
        if area.collidepoint(pos):
            index = (pos[1] - area.y - 7) // 46
            if 0 <= index < len(VOCES_GOOGLE):
                if lista_voz_abierta == 'preguntas':
                    indice_voz_actual = index
                    mensaje_voz_tutor = 'Voz de preguntas elegida: ' + VOCES_GOOGLE[index][2]
                else:
                    if escuchando_mic or grabacion_habilitada.is_set():
                        mensaje_voz_tutor = 'Termina de hablar antes de cambiar la voz.'
                    else:
                        modo_voz_tutor = VOCES_GOOGLE[index][0]
                        _revision_voz_tutor += 1
                        mensaje_voz_tutor = 'Voz de KIVO elegida: ' + VOCES_GOOGLE[index][2]
                guardar_preferencia_voz()
        lista_voz_abierta = None
        return True
    if estado_juego == 'AJUSTES':
        if btn_cambiar_voz_google.collidepoint(pos):
            lista_voz_abierta = 'preguntas'
            return True
        if btn_cambiar_genero_voz.collidepoint(pos):
            lista_voz_abierta = 'kivo'
            return True
    elif estado_juego == 'TUTOR_IA' and btn_voz_tutor_en_tutor.collidepoint(pos):
        lista_voz_abierta = 'kivo'
        return True
    return False


def dibujar_lista_voz():
    if not lista_voz_abierta:
        return
    area = _rect_lista_voz(lista_voz_abierta)
    pygame.draw.rect(screen, c_theme['BOTON_HOVER'], area.move(0, 5), border_radius=14)
    pygame.draw.rect(screen, c_theme['PANEL'], area, border_radius=14)
    pygame.draw.rect(screen, UI_AZUL_PROFUNDO, area, width=2, border_radius=14)
    actual = (VOCES_GOOGLE[indice_voz_actual][0] if lista_voz_abierta == 'preguntas'
              else modo_voz_tutor)
    for i, (ident, _, nombre) in enumerate(VOCES_GOOGLE):
        fila = pygame.Rect(area.x + 7, area.y + 7 + 46 * i, area.width - 14, 43)
        elegido = ident == actual
        hover = fila.collidepoint(pygame.mouse.get_pos())
        if elegido or hover:
            pygame.draw.rect(screen, c_theme['BOTON_HOVER'], fila, border_radius=10)
        # Un círculo marcado es más compatible que un emoji o un carácter de check.
        centro = (fila.x + 17, fila.centery)
        pygame.draw.circle(screen, UI_AZUL_PROFUNDO, centro, 7, 2)
        if elegido:
            pygame.draw.circle(screen, UI_AZUL_PROFUNDO, centro, 4)
        ui_texto_ajustado(nombre, pygame.Rect(fila.x + 33, fila.y + 2,
                         fila.width - 40, fila.height - 4), 17, 13,
                         c_theme['TEXTO'])


# === KINETIX NEO UI / identidad tech-premium ===
# Solo cambia las capas visuales; los botones mantienen exactamente sus rectángulos de clic.
# Nota: los nombres UI_AZUL_PROFUNDO/UI_LILA se conservan porque la interfaz
# anterior los utiliza, pero ahora sus VALORES dependen de accesibilidad.
# Esto evita que una paleta cambie solo algunos textos dejando todo lo demás verde.
UI_CONFIG = {
    "MODERNO": {
        "PRIMARIO": (37, 88, 62), "SECUNDARIO": (70, 133, 76),
        "ALERTA": (176, 100, 67), "BORDE": (223, 232, 222),
        "SOMBRA": (219, 228, 215), "RESALTE": (237, 246, 229),
        "PULSO": (199, 243, 106), "GLOBO_1": (237, 247, 224),
        "GLOBO_2": (225, 240, 222), "GLOBO_3": (247, 251, 227),
        "GLOBO_4": (236, 245, 233), "LINEA": (218, 232, 216),
    },
    "DALTONICO_PROTAN": {
        "PRIMARIO": (18, 83, 146), "SECUNDARIO": (144, 92, 12),
        "ALERTA": (118, 54, 120), "BORDE": (187, 211, 230),
        "SOMBRA": (211, 228, 242), "RESALTE": (223, 238, 249),
        "PULSO": (244, 218, 139), "GLOBO_1": (235, 245, 253),
        "GLOBO_2": (228, 237, 250), "GLOBO_3": (250, 244, 228),
        "GLOBO_4": (239, 246, 252), "LINEA": (194, 215, 235),
    },
    "DALTONICO_DEUTER": {
        "PRIMARIO": (16, 91, 149), "SECUNDARIO": (157, 84, 0),
        "ALERTA": (154, 43, 97), "BORDE": (195, 216, 232),
        "SOMBRA": (212, 226, 239), "RESALTE": (224, 239, 250),
        "PULSO": (242, 210, 113), "GLOBO_1": (235, 244, 252),
        "GLOBO_2": (226, 238, 248), "GLOBO_3": (251, 243, 220),
        "GLOBO_4": (236, 243, 249), "LINEA": (192, 215, 234),
    },
    "DALTONICO_TRITER": {
        "PRIMARIO": (110, 47, 98), "SECUNDARIO": (162, 64, 52),
        "ALERTA": (164, 42, 68), "BORDE": (232, 211, 223),
        "SOMBRA": (234, 216, 226), "RESALTE": (249, 231, 238),
        "PULSO": (244, 181, 192), "GLOBO_1": (249, 234, 240),
        "GLOBO_2": (246, 230, 236), "GLOBO_3": (253, 237, 234),
        "GLOBO_4": (243, 234, 240), "LINEA": (233, 211, 223),
    },
}


def aplicar_tema_accesibilidad(nombre, guardar=True):
    """Aplica TODOS los colores de KINETIX, incluidos los heredados del Neo UI."""
    global modo_color_nombre, c_theme
    global UI_AZUL_PROFUNDO, UI_LILA, UI_CORAL, UI_BORDE, UI_SOMBRA
    global UI_GLAS, UI_GLOW, UI_BLANCO, UI_NEGRO, UI_VERDE_PROFUNDO
    global UI_LIMA, UI_VERDE_CLARO, UI_BLANC0, UI_DECORACION, UI_LINEA
    nombre = nombre if nombre in PALETAS_COLOR else "MODERNO"
    modo_color_nombre = nombre
    c_theme = PALETAS_COLOR[nombre]
    pal = UI_CONFIG[nombre]
    UI_AZUL_PROFUNDO = pal["PRIMARIO"]
    UI_LILA = pal["SECUNDARIO"]
    UI_CORAL = pal["ALERTA"]
    UI_BORDE = pal["BORDE"]
    UI_SOMBRA = pal["SOMBRA"]
    UI_GLAS = c_theme["FONDO"]
    UI_GLOW = pal["RESALTE"]
    UI_BLANCO = c_theme["PANEL"]
    UI_NEGRO = c_theme["OSCURO"]
    UI_VERDE_PROFUNDO = pal["PRIMARIO"]
    UI_LIMA = pal["PULSO"]
    UI_VERDE_CLARO = pal["RESALTE"]
    UI_BLANC0 = UI_BLANCO  # compatibilidad con grafías antiguas
    UI_DECORACION = tuple(pal[f"GLOBO_{i}"] for i in range(1, 5))
    UI_LINEA = pal["LINEA"]
    if guardar:
        guardar_tema_accesibilidad(nombre)
    print(f"[KINETIX ACCESIBILIDAD] Modo visual: {nombre}", flush=True)


# Aplica el ajuste recordado antes del primer fotograma.
aplicar_tema_accesibilidad(modo_color_nombre, guardar=False)

_fuentes_ui = {}
def ui_fuente(tamano, negrita=True):
    clave = (tamano, negrita)
    if clave not in _fuentes_ui:
        _fuentes_ui[clave] = pygame.font.SysFont("Arial", tamano, bold=negrita)
    return _fuentes_ui[clave]

def ui_texto(texto, x, y, tamano=20, color=None, centrar=False, negrita=True, limite=None):
    color = c_theme["TEXTO"] if color is None else color
    fuente = ui_fuente(tamano, negrita)
    texto = str(texto)
    if limite is not None and fuente.size(texto)[0] > limite:
        while len(texto) > 5 and fuente.size(texto + "...")[0] > limite:
            texto = texto[:-1]
        texto += "..."
    img = fuente.render(texto, True, color)
    screen.blit(img, (int(x - img.get_width()/2) if centrar else int(x), int(y)))
    return img

def ui_texto_ajustado(texto, rect, tamano=27, minimo=16, color=None, centro=True):
    size = tamano
    while size > minimo and ui_fuente(size).size(str(texto))[0] > rect.width-18:
        size -= 1
    s = ui_fuente(size).render(str(texto), True, color or c_theme["TEXTO"])
    x = rect.centerx - s.get_width()//2 if centro else rect.x + 12
    screen.blit(s, (x, rect.centery - s.get_height()//2))

def ui_blur_card(rect, glow_color=None, alpha=70, radio=24):
    layer = pygame.Surface((rect.width + 26, rect.height + 26), pygame.SRCALPHA)
    glow = (*((glow_color or UI_AZUL_PROFUNDO)), alpha)
    pygame.draw.rect(layer, glow, layer.get_rect(), border_radius=radio + 10)
    layer = pygame.transform.smoothscale(layer, (layer.get_width()+12, layer.get_height()+12))
    screen.blit(layer, (rect.x - 19, rect.y - 19), special_flags=pygame.BLEND_ALPHA_SDL2)

def ui_tarjeta(rect, fondo=None, radio=20, sombra=True, borde=True, glow=False):
    rect = pygame.Rect(rect)
    if glow:
        ui_blur_card(rect, UI_AZUL_PROFUNDO, alpha=26, radio=radio)
    if sombra:
        sh = rect.move(0, 8)
        pygame.draw.rect(screen, UI_SOMBRA, sh, border_radius=radio)
    pygame.draw.rect(screen, fondo or c_theme["PANEL"], rect, border_radius=radio)
    if borde:
        pygame.draw.rect(screen, UI_BORDE, rect, width=1, border_radius=radio)
    return rect

def ui_boton(rect, texto, primario=False, tamano=23):
    mouse = pygame.mouse.get_pos()
    hover = rect.collidepoint(mouse)
    t = pygame.time.get_ticks() * 0.004
    lift = -2 if hover else 0
    rect_draw = rect.move(0, lift)
    fondo = UI_BLANCO if not primario else UI_VERDE_PROFUNDO
    borde = UI_BORDE
    texto_color = c_theme["TEXTO"]
    glow = False
    if primario:
        fondo = UI_VERDE_PROFUNDO
        borde = UI_VERDE_PROFUNDO
        texto_color = UI_BLANCO
        glow = True
    if hover and not primario:
        fondo = c_theme["BOTON_HOVER"]
        borde = UI_AZUL_PROFUNDO
    ui_tarjeta(rect_draw, fondo=fondo, radio=16, sombra=True, borde=False, glow=glow)
    pygame.draw.rect(screen, borde, rect_draw, width=1, border_radius=16)
    if primario:
        pulse_w = max(1, int(2 + (math.sin(t) + 1) * 1.3))
        pygame.draw.rect(screen, UI_LIMA, rect_draw.inflate(6,6), width=pulse_w, border_radius=20)
    else:
        dot_x = rect_draw.right - 22
        dot_y = rect_draw.centery
        pygame.draw.circle(screen, UI_AZUL_PROFUNDO if hover else UI_BORDE, (dot_x, dot_y), 4)
    ui_texto_ajustado(texto, rect_draw, tamano, color=texto_color)

def ui_chips(rect, texto, activo=False, acento=None):
    base = c_theme["BOTON"] if not activo else c_theme["BOTON_HOVER"]
    borde = UI_BORDE if not activo else (acento or UI_AZUL_PROFUNDO)
    txt = c_theme["TEXTO"] if not activo else (acento or UI_AZUL_PROFUNDO)
    ui_tarjeta(rect, fondo=base, radio=18, sombra=activo, borde=False, glow=activo)
    pygame.draw.rect(screen, borde, rect, width=2 if activo else 1, border_radius=18)
    ui_texto_ajustado(texto, rect, 24, 16, txt)

def ui_texto_multilinea(texto, x, y, ancho_max, tamano=20, color=None, interlineado=7, negrita=False):
    color = c_theme["TEXTO_SEC"] if color is None else color
    fuente = ui_fuente(tamano, negrita)
    palabras = str(texto).split()
    lineas = []
    actual = ""
    for palabra in palabras:
        prueba = palabra if not actual else actual + " " + palabra
        if fuente.size(prueba)[0] <= ancho_max:
            actual = prueba
        else:
            if actual:
                lineas.append(actual)
            actual = palabra
    if actual:
        lineas.append(actual)
    offset = 0
    for linea in lineas:
        img = fuente.render(linea, True, color)
        screen.blit(img, (x, y + offset))
        offset += img.get_height() + interlineado
    return offset

def ui_texto_en_caja_centrado(texto, rect, tamano=18, color=None, negrita=False, interlineado=5, max_lineas=4):
    """Dibuja texto ajustado y centrado en un área, evitando rebasar sus bordes."""
    area = pygame.Rect(rect)
    color = c_theme["TEXTO_SEC"] if color is None else color
    tamano_actual = tamano
    while tamano_actual >= 12:
        fuente = ui_fuente(tamano_actual, negrita)
        palabras = str(texto).split()
        lineas = []
        actual = ""
        for palabra in palabras:
            intento = (actual + " " + palabra).strip()
            if not actual or fuente.size(intento)[0] <= area.width - 6:
                actual = intento
            else:
                lineas.append(actual)
                actual = palabra
        if actual:
            lineas.append(actual)
        line_height = fuente.get_height() + interlineado
        if len(lineas) <= max_lineas and len(lineas) * line_height <= area.height + interlineado:
            break
        tamano_actual -= 1
    h_total = len(lineas) * (fuente.get_height() + interlineado) - interlineado
    y = area.y + (area.height - h_total)//2
    for linea in lineas:
        img = fuente.render(linea, True, color)
        screen.blit(img, (area.centerx - img.get_width()//2, y))
        y += fuente.get_height() + interlineado

def ui_badge(rect, texto, acento=None):
    ui_tarjeta(rect, fondo=c_theme["BOTON_HOVER"], radio=14, sombra=False, borde=False)
    pygame.draw.rect(screen, acento or UI_AZUL_PROFUNDO, rect, width=1, border_radius=14)
    ui_texto_ajustado(texto, rect, 16, 12, color=acento or UI_AZUL_PROFUNDO)

# === GUÍAS CONTEXTUALES: explican para qué sirve cada menú ===
# Respeta automáticamente la paleta normal o de accesibilidad elegida.
def ui_guia_menu(texto, y, ancho=760, alto=50):
    ancho = min(ancho, max(260, screen_width - 65))
    rect = pygame.Rect(center_x - ancho // 2, int(y), ancho, alto)
    ui_tarjeta(rect, fondo=c_theme['BOTON_HOVER'], radio=15, sombra=False)
    pygame.draw.rect(screen, UI_AZUL_PROFUNDO, rect, width=1, border_radius=15)
    pygame.draw.circle(screen, UI_AZUL_PROFUNDO, (rect.x + 19, rect.centery), 5)
    texto_rect = pygame.Rect(rect.x + 32, rect.y + 3, rect.width - 48, rect.height - 6)
    ui_texto_en_caja_centrado(texto, texto_rect, tamano=17, color=c_theme['TEXTO'],
                             negrita=False, interlineado=2, max_lineas=2)


AYUDAS_INICIO = {
    'EMPEZAR A JUGAR': 'Explora cuatro mundos, desbloquea niveles o juega una partida clásica.',
    'KIVO · TUTOR DE INGLÉS': 'Conversa con KIVO, practica inglés y resuelve tus dudas hablando o escribiendo.',
    'TIENDA DE PERSONAJES': 'Juega partidas para conseguir más monedas y desbloquear personajes.',
    'MEJORAS': 'Usa tus monedas para conseguir tiempo extra, imán o escudo en tus partidas.',
    'TEMAS Y DIFICULTAD': 'Elige vocabulario, gramática o mixto, y ajusta la dificultad del reto.',
    'CÁMARA Y AJUSTES': 'Personaliza cámara, micrófono, voces y accesibilidad.',
}


def ui_escena(tiempo):
    screen.fill(c_theme["FONDO"])
    w,h = screen.get_size()
    t = tiempo * 0.001
    # blobs suaves con movimiento para que se sienta más vivo y menos plano
    blobs = [
        (UI_DECORACION[0], (int(w*0.15 + math.cos(t*0.55)*22), int(h*0.20 + math.sin(t*0.43)*18)), max(110, int(min(w,h)*0.16))),
        (UI_DECORACION[1], (int(w*0.87 + math.sin(t*0.40)*24), int(h*0.16 + math.cos(t*0.33)*18)), max(150, int(min(w,h)*0.22))),
        (UI_DECORACION[2], (int(w*0.84 + math.sin(t*0.62)*20), int(h*0.80 + math.cos(t*0.47)*16)), max(105, int(min(w,h)*0.15))),
        (UI_DECORACION[3], (int(w*0.11 + math.cos(t*0.36)*18), int(h*0.82 + math.sin(t*0.28)*16)), max(95, int(min(w,h)*0.14))),
    ]
    for color, pos, rad in blobs:
        pygame.draw.circle(screen, color, pos, rad)
    # líneas y nodos decorativos estilo interfaz moderna
    yline = int(h*0.145)
    pygame.draw.line(screen, UI_LINEA, (40, yline), (w-40, yline), 1)
    for fx in (0.18, 0.36, 0.64, 0.82):
        px = int(w*fx + math.sin(t*0.8 + fx*6)*8)
        py = int(yline + math.cos(t*1.15 + fx*4)*4)
        pygame.draw.circle(screen, UI_AZUL_PROFUNDO, (px, py), 4)
        pygame.draw.circle(screen, UI_BLANCO, (px, py), 2)
    # barra superior con acento doble
    pygame.draw.rect(screen, UI_NEGRO, (0, 0, w, 4))
    pygame.draw.rect(screen, UI_AZUL_PROFUNDO, (0, 4, int(w*0.22 + math.sin(t*0.6)*40), 3))
    pygame.draw.line(screen, UI_BORDE, (24,h-26),(w-24,h-26),1)

def dibujar_ambiente_mundo(clave):
    """Siluetas discretas en las esquinas: bosque, ciudad y espacio."""
    w, h = screen_width, screen_height
    color = UI_DECORACION[1]
    if clave == "VOC":
        for x in (45, 100, 155, w-155, w-100, w-45):
            base = h-78
            pygame.draw.rect(screen, UI_DECORACION[0], (x-5,base-52,10,52))
            pygame.draw.circle(screen, color, (x,base-66), 31)
            pygame.draw.circle(screen, UI_DECORACION[0], (x-10,base-79), 22)
    elif clave == "GRAM":
        for i, x in enumerate((34, 88, 142, w-184, w-130, w-76)):
            alto = 40 + (i%3)*23
            r = pygame.Rect(x,h-80-alto,43,alto)
            pygame.draw.rect(screen,color,r,border_radius=4)
            for yy in range(r.y+9,r.bottom-6,14):
                pygame.draw.rect(screen, UI_DECORACION[0], (r.x+8,yy,9,6))
                pygame.draw.rect(screen, UI_DECORACION[0], (r.x+25,yy,9,6))
    elif clave == "MIX":
        for i in range(16):
            x = 25+(i*67)%165 if i < 8 else w-25-(i*67)%165
            y = int(h*.25)+(i*97)%max(1,int(h*.5))
            pygame.draw.circle(screen, UI_LINEA, (x,y), 3+(i%3))
        pygame.draw.circle(screen,color,(w-100,h-168),49)
        pygame.draw.ellipse(screen,UI_LINEA,(w-165,h-190,130,44),3)

# [DISEÑO] Indicador de aciertos que desaparece sin cambiar la puntuación.
mensaje_feedback = ""
feedback_tiempo = 0.0

last_player_x = center_x
last_player_y = center_y
hay_puno = False
cuenta_regresiva_valor = 3
tiempo_inicio_cuenta = 0
pygame.time.set_timer(pygame.USEREVENT, 1000)
clock = pygame.time.Clock()
# Se prepara la IA en segundo plano; la pantalla del juego sigue fluida.
print("[KINETIX] KIVO 4.2 - Adventure / Air Control + retos educativos", flush=True)
threading.Thread(target=_asegurar_ollama, daemon=True).start()

if snd_inicio:
    snd_inicio.play()

# 14. BUCLE PRINCIPAL DEL JUEGO
while True:
    dt = clock.tick(60) / 1000.0
    feedback_tiempo = max(0.0, feedback_tiempo - dt)
    procesar_resultado_speaking()
    player_hand_x = None
    player_hand_y = None
    hay_puno = False
    frame_preview_surface = None

    # Cámara siempre durante la partida. En menús solo si el usuario activó Air Control.
    sincronizar_camara_juego()
    menu_puno = False
    mano_en_camara = False
    if cap and cap.isOpened() and (estado_juego in ("JUGANDO", "AJUSTES") or navegacion_mano_activa):
        ret, frame = cap.read()
        if ret:
            if espejo_camara:
                frame = cv2.flip(frame, 1)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if estado_juego == "AJUSTES":
                frame_resized = cv2.resize(frame_rgb, (260, 195))
                frame_preview_surface = pygame.surfarray.make_surface(np.rot90(frame_resized))
            if hands and (estado_juego == "JUGANDO" or navegacion_mano_activa):
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                try:
                    current_timestamp = int(time.monotonic() * 1000)
                    hands.detect_async(mp_image, current_timestamp)
                    if (current_hand_result and current_hand_result.hand_landmarks
                            and time.monotonic() - current_hand_result_time < AIR_MAX_ANTIGUEDAD):
                        landmarks = current_hand_result.hand_landmarks[0]
                        mano_en_camara = True
                        mano_cerrada = puno_cerrado(landmarks)
                        objetivo_x, objetivo_y = _mapear_mano(landmarks)
                        instante_mano = time.monotonic()
                        if estado_juego == "JUGANDO":
                            if instante_mano - juego_mano_vista > AIR_MAX_ANTIGUEDAD:
                                juego_cursor_x, juego_cursor_y = None, None
                            if not mano_cerrada or juego_cursor_x is None:
                                juego_cursor_x = _suavizar_mano(juego_cursor_x, objetivo_x, dt)
                                juego_cursor_y = _suavizar_mano(juego_cursor_y, objetivo_y, dt)
                            player_hand_x, player_hand_y = int(juego_cursor_x), int(juego_cursor_y)
                            juego_mano_vista = instante_mano
                            hay_puno = mano_cerrada
                        elif navegacion_mano_activa:
                            if instante_mano - nav_mano_vista > AIR_MAX_ANTIGUEDAD:
                                nav_cursor_x, nav_cursor_y = None, None
                            # Mantener el punto de selección fijo mientras se cierra el puño.
                            if not mano_cerrada or nav_cursor_x is None:
                                nav_cursor_x = _suavizar_mano(nav_cursor_x, objetivo_x, dt)
                                nav_cursor_y = _suavizar_mano(nav_cursor_y, objetivo_y, dt)
                            nav_mano_vista = instante_mano
                            menu_puno = mano_cerrada
                except Exception as exc:
                    # La cámara continúa disponible para el control tradicional.
                    print("[KINETIX AIR] Lectura de gestos:", str(exc)[:90], flush=True)

    if not mano_en_camara:
        nav_cursor_x, nav_cursor_y = None, None
        juego_cursor_x, juego_cursor_y = None, None
        nav_espera_mano_abierta = True
    elif not menu_puno and _es_pantalla_navegable():
        nav_espera_mano_abierta = False

    # Clic por gesto solo en menús. El puño no funciona como clic durante la partida.
    ahora = time.monotonic()
    if navegacion_mano_activa and _es_pantalla_navegable() and mano_en_camara and not nav_espera_mano_abierta and _cursor_nav_actual():
        if menu_puno:
            if nav_puno_inicio is None:
                nav_puno_inicio = ahora
            if (not nav_puno_bloqueado and ahora-nav_puno_inicio >= TIEMPO_CIERRE_MENU
                    and ahora-nav_ultima_seleccion >= TIEMPO_ENTRE_CLICS):
                pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {
                    "button": 1, "pos": _cursor_nav_actual(), "kinetix_gesto": True,
                }))
                nav_puno_bloqueado = True
                nav_ultima_seleccion = ahora
        else:
            nav_puno_inicio = None
            nav_puno_bloqueado = False
    else:
        nav_puno_inicio = None
        # No permitir reactivar clicks con el puño sostenido tras perder la señal.
        if not menu_puno:
            nav_puno_bloqueado = False

    # Activar habilidad y pausa por permanencia, sin tocar mouse ni alterar puño/respuestas.
    if estado_juego == "JUGANDO" and mano_en_camara and not hay_puno:
        punto_juego = (player_hand_x, player_hand_y)
        if (habilidad_disponible and boton_activar_habilidad.collidepoint(punto_juego)
                and (buff_iman_comprado or buff_escudo_comprado or MODO_ADMIN)):
            habilidad_por_gesto_seg += dt
            if habilidad_por_gesto_seg >= 1.25:
                activar_habilidad_actual()
                habilidad_por_gesto_seg = 0.0
        else:
            habilidad_por_gesto_seg = 0.0
        if boton_pausa_rect.collidepoint(punto_juego):
            pausa_por_gesto_seg += dt
            if pausa_por_gesto_seg >= 1.5:
                estado_juego = "PAUSADO"
                pausa_por_gesto_seg = 0.0
        else:
            pausa_por_gesto_seg = 0.0
    else:
        habilidad_por_gesto_seg = 0.0
        pausa_por_gesto_seg = 0.0

    if not mano_en_camara or estado_juego != "JUGANDO":
        juego_espera_mano_abierta = True
    elif not hay_puno:
        juego_espera_mano_abierta = False
    puno_recien_cerrado = hay_puno and (not puno_anterior) and not juego_espera_mano_abierta
    puno_anterior = hay_puno

    if cooldown_pregunta > 0:
        cooldown_pregunta -= dt
        if cooldown_pregunta < 0:
            cooldown_pregunta = 0.0

    if not hay_puno:
        puno_necesita_liberar = False

    mouse_click_this_frame = False

    # PROCESAMIENTO DE EVENTOS
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            if cap:
                cap.release()
            if hands:
                hands.close()
            pygame.quit()
            sys.exit()

        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_F11:
                fullscreen = not fullscreen
                screen = pygame.display.set_mode((screen_width, screen_height), pygame.FULLSCREEN if fullscreen else 0)
            elif event.key == pygame.K_ESCAPE:
                if lista_voz_abierta:
                    lista_voz_abierta = None
                    continue
                if cap:
                    cap.release()
                if hands:
                    hands.close()
                pygame.quit()
                sys.exit()
            elif estado_juego == "TUTOR_IA" and event.key == pygame.K_TAB:
                modo_escritura_tutor = not modo_escritura_tutor
                estado_tutor_api = "Modo teclado activado: escribe y pulsa Enter." if modo_escritura_tutor else "Modo micrófono activado: mantén T."
            elif (estado_juego == "TUTOR_IA" and not modo_escritura_tutor and respuesta_tutor
                  and event.key in (pygame.K_PAGEDOWN, pygame.K_PAGEUP)):
                paginas = _paginas_texto_kivo(respuesta_tutor, fuente_pequena, 690)
                paso = 1 if event.key == pygame.K_PAGEDOWN else -1
                pagina_respuesta_kivo = max(0, min(len(paginas) - 1, pagina_respuesta_kivo + paso))
            elif estado_juego == "TUTOR_IA" and modo_escritura_tutor:
                if event.key == pygame.K_RETURN:
                    if texto_manual_tutor.strip() and not escuchando_mic:
                        consulta = texto_manual_tutor.strip()
                        texto_escuchado = f'Tú: "{consulta}"'
                        if iniciar_pregunta_por_teclado(consulta):
                            texto_manual_tutor = ""
                elif event.key == pygame.K_BACKSPACE:
                    texto_manual_tutor = texto_manual_tutor[:-1]
                elif event.unicode and event.unicode.isprintable() and len(texto_manual_tutor) < 160:
                    texto_manual_tutor += event.unicode
            elif event.key == pygame.K_t and estado_juego in ("TUTOR_IA", "JUGANDO", "MUNDO_VOZ"):
                if not tecla_t_presionada:
                    tecla_t_presionada = True
                    escuchar_microfono_async("T")
            elif event.key == pygame.K_f and estado_juego == "PERSONAJES":
                contador_f_clostet += 1
                if contador_f_clostet >= 4:
                    MODO_ADMIN = not MODO_ADMIN
                    if MODO_ADMIN:
                        MODO_ADMIN = False
                        guardar_aventura()
                        MODO_ADMIN = True
                        monedas = 9999
                        buff_tiempo_comprado = True
                        buff_iman_comprado = True
                        buff_escudo_comprado = True
                    else:
                        monedas = 0
                        buff_tiempo_comprado = False
                        buff_iman_comprado = False
                        buff_escudo_comprado = False
                        cargar_aventura()
                    contador_f_clostet = 0

        # La tecla T debe soltarse para que se reconozca y envíe la pregunta.
        if event.type == pygame.KEYUP and event.key == pygame.K_t:
            tecla_t_presionada = False
            detener_grabacion_mic("T")

        # Si la ventana pierde el foco, no dejamos el micrófono abierto.
        if event.type == getattr(pygame, "WINDOWFOCUSLOST", -1):
            tecla_t_presionada = False
            boton_mic_presionado = False
            detener_grabacion_mic()

        if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            if boton_mic_presionado:
                boton_mic_presionado = False
                detener_grabacion_mic("BOTON")

        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            mouse_pos_game = event.pos
            mouse_click_this_frame = True
            if estado_juego in ('AJUSTES', 'TUTOR_IA') and manejar_click_lista_voz(mouse_pos_game):
                mouse_click_this_frame = False
                continue

            if estado_juego == "PORTADA":
                if moneda_rect.collidepoint(mouse_pos_game):
                    estado_juego = "INICIO"

            elif estado_juego == "INICIO":
                if boton_jugar_rect.collidepoint(mouse_pos_game):
                    estado_juego = "MUNDOS"
                elif boton_tutor_ia_rect.collidepoint(mouse_pos_game):
                    # Entrar al tutor no debe empezar a escuchar automáticamente.
                    estado_juego = "TUTOR_IA"
                elif boton_skins_rect.collidepoint(mouse_pos_game):
                    estado_juego = "TIENDA_SKINS"
                elif boton_tienda_p2w_rect.collidepoint(mouse_pos_game):
                    estado_juego = "TIENDA_P2W"
                elif boton_closet_rect.collidepoint(mouse_pos_game):
                    estado_juego = "PERSONAJES"
                    contador_f_clostet = 0
                elif boton_ajustes_rect.collidepoint(mouse_pos_game):
                    estado_juego = "AJUSTES"
                elif boton_regresar_rect.collidepoint(mouse_pos_game):
                    estado_juego = "PORTADA"

            elif estado_juego == "MUNDOS":
                if boton_regresar_rect.collidepoint(mouse_pos_game):
                    estado_juego = "INICIO"
                elif boton_clasico_rect.collidepoint(mouse_pos_game):
                    mundo_activo = None
                    estado_juego = "INSTRUCCIONES"
                else:
                    for clave, rect in rects_mundos().items():
                        if rect.collidepoint(mouse_pos_game):
                            seleccionar_mundo(clave)
                            break

            elif estado_juego == "MUNDO_VOZ":
                escuchar_rect, hablar_rect = rects_speaking()
                if boton_regresar_rect.collidepoint(mouse_pos_game):
                    if escuchando_mic:
                        detener_grabacion_mic()
                    else:
                        regresar_de_mundo()
                elif escuchar_rect.collidepoint(mouse_pos_game) and not escuchando_mic:
                    reproducir_voz(FRASES_MUNDO[nivel_mundo][frase_indice][0], lang="en", voz_tutor=True)
                elif hablar_rect.collidepoint(mouse_pos_game):
                    if getattr(event, "kinetix_gesto", False):
                        if origen_grabacion == "GESTO":
                            detener_grabacion_mic("GESTO")
                        elif not escuchando_mic:
                            escuchar_microfono_async("GESTO")
                    elif not escuchando_mic:
                        boton_mic_presionado = escuchar_microfono_async("BOTON")

            elif estado_juego == "MUNDO_VOZ_FINAL":
                if boton_jugar_nuevo_rect.collidepoint(mouse_pos_game) or boton_lobby_final_rect.collidepoint(mouse_pos_game):
                    regresar_de_mundo()

            elif estado_juego == "INSTRUCCIONES":
                if boton_listo_rect.collidepoint(mouse_pos_game):
                    cuenta_regresiva_valor = 3
                    estado_juego = "CUENTA_REGRESIVA"
                    tiempo_inicio_cuenta = pygame.time.get_ticks()
                elif boton_regresar_rect.collidepoint(mouse_pos_game):
                    estado_juego = "INICIO"

            elif estado_juego == "TUTOR_IA":
                if (respuesta_tutor and btn_kivo_pag_anterior.collidepoint(mouse_pos_game)):
                    pagina_respuesta_kivo = max(0, pagina_respuesta_kivo - 1)
                elif (respuesta_tutor and btn_kivo_pag_siguiente.collidepoint(mouse_pos_game)):
                    paginas = _paginas_texto_kivo(respuesta_tutor, fuente_pequena, 690)
                    pagina_respuesta_kivo = min(len(paginas) - 1, pagina_respuesta_kivo + 1)
                elif boton_regresar_rect.collidepoint(mouse_pos_game):
                    detener_grabacion_mic()
                    boton_mic_presionado = False
                    estado_juego = "INICIO"
                elif boton_mic_game_rect.collidepoint(mouse_pos_game):
                    if getattr(event, "kinetix_gesto", False):
                        # Un cierre de puño comienza la grabación y el siguiente la detiene.
                        if origen_grabacion == "GESTO":
                            detener_grabacion_mic("GESTO")
                            boton_mic_presionado = False
                        elif not escuchando_mic:
                            boton_mic_presionado = escuchar_microfono_async("GESTO")
                    elif not escuchando_mic:
                        boton_mic_presionado = escuchar_microfono_async("BOTON")
                elif btn_voz_tutor_en_tutor.collidepoint(mouse_pos_game):
                    cambiar_voz_tutor()
                elif (respuesta_tutor and tutor_api_ok and
                      btn_repetir_respuesta_kivo.collidepoint(mouse_pos_game)):
                    volver_a_escuchar_kivo()
                elif btn_probar_voz_tutor.collidepoint(mouse_pos_game):
                    probar_voz_tutor()

            elif estado_juego == "TIENDA_SKINS":
                if boton_regresar_rect.collidepoint(mouse_pos_game):
                    estado_juego = "INICIO"
                else:
                    start_y = 203  # Debe coincidir con la posición dibujada en la tienda.
                    for idx, (nombre, data) in enumerate(SKINS_DATA.items()):
                        btn_accion = pygame.Rect(center_x + 110, start_y + (idx * 75) + 10, 150, 45)
                        if btn_accion.collidepoint(mouse_pos_game):
                            if nombre in skins_compradas:
                                skin_equipada = nombre
                                personaje_actual = SKINS_DATA[skin_equipada]["emojis"]
                                guardar_aventura()
                            elif MODO_ADMIN or monedas >= data["precio"]:
                                if not MODO_ADMIN:
                                    monedas -= data["precio"]
                                skins_compradas.append(nombre)
                                skin_equipada = nombre
                                personaje_actual = SKINS_DATA[skin_equipada]["emojis"]
                                guardar_aventura()
                                if snd_compra:
                                    snd_compra.play()

            elif estado_juego == "TIENDA_P2W":
                if boton_regresar_rect.collidepoint(mouse_pos_game):
                    estado_juego = "INICIO"
                elif not MODO_ADMIN:
                    if boton_comprar_tiempo.collidepoint(mouse_pos_game) and monedas >= 50 and not buff_tiempo_comprado:
                        monedas -= 50
                        buff_tiempo_comprado = True
                        guardar_aventura()
                        if snd_compra:
                            snd_compra.play()
                    elif boton_comprar_iman.collidepoint(mouse_pos_game) and monedas >= 70 and not buff_iman_comprado:
                        monedas -= 70
                        buff_iman_comprado = True
                        guardar_aventura()
                        if snd_compra:
                            snd_compra.play()
                    elif boton_comprar_escudo.collidepoint(mouse_pos_game) and monedas >= 80 and not buff_escudo_comprado:
                        monedas -= 80
                        buff_escudo_comprado = True
                        guardar_aventura()
                        if snd_compra:
                            snd_compra.play()

            elif estado_juego == "AJUSTES":
                if boton_regresar_rect.collidepoint(mouse_pos_game):
                    estado_juego = "INICIO"
                elif btn_toggle_cam_hd.collidepoint(mouse_pos_game):
                    # Reiniciar captura para aplicar HD/SD a la vista previa.
                    camara_modo_hd = not camara_modo_hd
                    if cap is not None:
                        cap.release()
                        cap = None
                    camara_intentada = False
                    current_hand_result = None
                elif btn_toggle_espejo.collidepoint(mouse_pos_game):
                    espejo_camara = not espejo_camara
                elif btn_theme_moderno.collidepoint(mouse_pos_game):
                    aplicar_tema_accesibilidad("MODERNO")
                elif btn_theme_protan.collidepoint(mouse_pos_game):
                    aplicar_tema_accesibilidad("DALTONICO_PROTAN")
                elif btn_theme_deuter.collidepoint(mouse_pos_game):
                    aplicar_tema_accesibilidad("DALTONICO_DEUTER")
                elif btn_theme_triter.collidepoint(mouse_pos_game):
                    aplicar_tema_accesibilidad("DALTONICO_TRITER")
                elif btn_toggle_navegacion.collidepoint(mouse_pos_game):
                    cambiar_navegacion_mano()
                elif btn_cambiar_microfono.collidepoint(mouse_pos_game):
                    cambiar_microfono()
                    texto_escuchado = f"Micrófono seleccionado: {nombre_microfono_actual()}"
                elif btn_cambiar_voz_google.collidepoint(mouse_pos_game):
                    indice_voz_actual = (indice_voz_actual + 1) % len(VOCES_GOOGLE)
                    reproducir_voz(f"Voice selected: {VOCES_GOOGLE[indice_voz_actual][2]}", lang="en", voz_tutor=False)
                elif btn_cambiar_genero_voz.collidepoint(mouse_pos_game):
                    cambiar_voz_tutor()
                elif btn_probar_voz_ajustes.collidepoint(mouse_pos_game):
                    probar_voz_tutor()

            elif estado_juego == "JUGANDO":
                if boton_pausa_rect.collidepoint(mouse_pos_game):
                    estado_juego = "PAUSADO"
                elif boton_mic_game_rect.collidepoint(mouse_pos_game):
                    if getattr(event, "kinetix_gesto", False):
                        # Un cierre de puño comienza la grabación y el siguiente la detiene.
                        if origen_grabacion == "GESTO":
                            detener_grabacion_mic("GESTO")
                            boton_mic_presionado = False
                        elif not escuchando_mic:
                            boton_mic_presionado = escuchar_microfono_async("GESTO")
                    elif not escuchando_mic:
                        boton_mic_presionado = escuchar_microfono_async("BOTON")
                elif boton_activar_habilidad.collidepoint(mouse_pos_game):
                    activar_habilidad_actual()

            elif estado_juego == "PAUSADO":
                boton_reanudar_rect = pygame.Rect(center_x - 120, center_y, 240, 55)
                boton_salir_pausa = pygame.Rect(center_x - 100, center_y + 70, 200, 50)
                if boton_reanudar_rect.collidepoint(mouse_pos_game):
                    estado_juego = "JUGANDO"
                elif boton_salir_pausa.collidepoint(mouse_pos_game):
                    if mundo_activo:
                        regresar_de_mundo()
                    else:
                        estado_juego = "INICIO"

            elif estado_juego == "PERSONAJES":
                if btn_generar_retos_ia.collidepoint(mouse_pos_game):
                    iniciar_generacion_retos_ia()
                elif caja_voc.collidepoint(mouse_pos_game):
                    tema_seleccionado = "VOCABULARIO"
                elif caja_gram.collidepoint(mouse_pos_game):
                    tema_seleccionado = "GRAMATICA"
                elif caja_mixto.collidepoint(mouse_pos_game):
                    tema_seleccionado = "MIXTO"
                elif caja_facil.collidepoint(mouse_pos_game):
                    dificultad_seleccionada = "FACIL"
                elif caja_medio.collidepoint(mouse_pos_game):
                    dificultad_seleccionada = "MEDIO"
                elif caja_dificil.collidepoint(mouse_pos_game):
                    dificultad_seleccionada = "DIFICIL"
                elif boton_regresar_rect.collidepoint(mouse_pos_game):
                    estado_juego = "INICIO"

            elif estado_juego == "FINAL":
                if mundo_activo and (boton_jugar_nuevo_rect.collidepoint(mouse_pos_game) or
                                    boton_lobby_final_rect.collidepoint(mouse_pos_game)):
                    regresar_de_mundo()
                elif boton_jugar_nuevo_rect.collidepoint(mouse_pos_game):
                    buff_tiempo_comprado = False
                    buff_iman_comprado = False
                    buff_escudo_comprado = False
                    cuenta_regresiva_valor = 3
                    estado_juego = "CUENTA_REGRESIVA"
                    tiempo_inicio_cuenta = pygame.time.get_ticks()
                elif boton_lobby_final_rect.collidepoint(mouse_pos_game):
                    buff_tiempo_comprado = False
                    buff_iman_comprado = False
                    buff_escudo_comprado = False
                    estado_juego = "INICIO"

        if event.type == pygame.USEREVENT and estado_juego == "JUGANDO":
            tiempo_restante -= 1
            if tiempo_restante <= 0:
                tiempo_restante = 0
                finalizar_partida()

    # Libera la cámara al salir de Ajustes o de la partida, y al pausar.
    sincronizar_camara_juego()

    # RENDERIZADO DE PANTALLAS
    mouse_pos_game = (_cursor_nav_actual() if navegacion_mano_activa and
                      _es_pantalla_navegable() else None) or pygame.mouse.get_pos()

    if estado_juego == "PORTADA":
        ui_escena(pygame.time.get_ticks())
        w,h = screen_width,screen_height
        ui_texto("KINETIX  /  ENGLISH IN MOTION", 42, 32, 17, UI_AZUL_PROFUNDO)
        ui_texto("A SCHOOL PROJECT TURNING INTO A REAL DIGITAL EXPERIENCE", 42, 63, 13, c_theme["TEXTO_SEC"])
        ui_texto("LEARN.", center_x, max(88,int(h*.18)), 72, centrar=True)
        ui_texto("LEARN. MOVE.", center_x, max(156,int(h*.28)), 70, UI_AZUL_PROFUNDO, centrar=True)
        # El círculo animado es decorativo; la zona clicable sigue siendo moneda_rect.
        pulso = 8 + int(5 * (1 + math.sin(pygame.time.get_ticks()*.003)))
        pygame.draw.circle(screen, c_theme["BOTON_HOVER"], moneda_rect.center, 96 + pulso)
        pygame.draw.circle(screen, UI_GLOW, moneda_rect.center, 82 + pulso)
        pygame.draw.circle(screen, UI_LILA, moneda_rect.center, 96 + pulso, 2)
        if moneda_rect.collidepoint(mouse_pos_game):
            moneda_hover = pygame.transform.smoothscale(moneda_gigante, (154,154))
            screen.blit(moneda_hover, (moneda_rect.centerx-77,moneda_rect.centery-77))
        else:
            screen.blit(moneda_gigante, moneda_rect.topleft)
        ui_texto("TOCA LA MONEDA Y ENTRA A KINETIX   →", center_x, min(h-96, moneda_rect.bottom + 25), 21, UI_AZUL_PROFUNDO, centrar=True)
        ui_texto("VOCABULARIO  ·  GRAMÁTICA  ·  JUEGO CON CÁMARA", center_x, h-72, 14, c_theme["TEXTO_SEC"], centrar=True)

    elif estado_juego == "INICIO":
        ui_escena(pygame.time.get_ticks())
        ui_texto("KINETIX", center_x, 24, 58, centrar=True)
        ui_texto("ENGLISH IN MOTION.", center_x, 88, 16, UI_AZUL_PROFUNDO, centrar=True)
        ui_texto("APRENDE INGLÉS A TU MANERA", center_x, 121, 18, c_theme["TEXTO_SEC"], centrar=True)
        if screen_width >= 1100:
            ui_tarjeta((screen_width-275,28,237,56), fondo=UI_BLANC0, radio=16)
            ui_texto_ajustado("MONEDAS: " + str(monedas) + (" / ADMIN" if MODO_ADMIN else ""),pygame.Rect(screen_width-270,34,228,44),19,color=UI_AZUL_PROFUNDO)
        else:
            ui_texto("MONEDAS: " + str(monedas), center_x, 158, 15, UI_AZUL_PROFUNDO, centrar=True)
        btns = [
            (boton_jugar_rect, "EMPEZAR A JUGAR", True),
            (boton_tutor_ia_rect, "KIVO · TUTOR DE INGLÉS", False),
            (boton_skins_rect, "TIENDA DE PERSONAJES", False),
            (boton_tienda_p2w_rect, "MEJORAS", False),
            (boton_closet_rect, "TEMAS Y DIFICULTAD", False),
            (boton_ajustes_rect, "CÁMARA Y AJUSTES", False),
        ]
        for rect, texto, primario in btns:
            ui_boton(rect, texto, primario=primario, tamano=21)
        # Guía contextual: cambia al pasar el ratón sobre cada opción.
        # Se coloca en el espacio entre el encabezado y los botones.
        hovered = next((etiqueta for rect, etiqueta, _ in btns
                        if rect.collidepoint(mouse_pos_game)), None)
        texto_guia = AYUDAS_INICIO.get(
            hovered, 'Elige una opción. Pasa el cursor por cada botón para saber qué hace.')
        if screen_height >= 710:
            ui_guia_menu(texto_guia, min(213, boton_jugar_rect.y - 84), ancho=730, alto=62)
        else:
            ui_guia_menu(texto_guia, max(160, boton_jugar_rect.y - 56), ancho=660, alto=45)
        ui_boton(boton_regresar_rect, "VOLVER", tamano=17)
        ui_texto("01  /  CHOOSE YOUR MODE AND START THE CHALLENGE", 42, screen_height-105, 13, c_theme["TEXTO_SEC"])

    elif estado_juego == "MUNDOS":
        ui_escena(pygame.time.get_ticks())
        ui_texto("KINETIX / ADVENTURE", center_x, 26, 40, centrar=True)
        ui_texto(f"Explora y aprende  ·  {sum(progreso_mundos.values())}/12 niveles superados  ·  {monedas} monedas",
                 center_x, 80, 17, c_theme["TEXTO_SEC"], centrar=True)
        for i, (clave, rect) in enumerate(rects_mundos().items()):
            mundo = MUNDOS[clave]
            disponible = mundo_disponible(clave)
            hecho = progreso_mundos[clave]
            acento = (UI_AZUL_PROFUNDO, UI_LILA, UI_CORAL, UI_AZUL_PROFUNDO)[i]
            hover = disponible and rect.collidepoint(mouse_pos_game)
            ui_tarjeta(rect, fondo=c_theme["BOTON_HOVER"] if hover else UI_BLANCO,
                       radio=21, sombra=True, glow=hover)
            pygame.draw.rect(screen, acento if disponible else UI_BORDE, rect, width=2, border_radius=21)
            ui_texto(f"0{i+1} / {mundo['sub'].upper()}", rect.x+17, rect.y+13, 14, acento,
                     limite=rect.width-34)
            ui_texto_ajustado(mundo["nombre"], pygame.Rect(rect.x+12, rect.y+35, rect.width-24, 34), 26, 15)
            ui_texto_en_caja_centrado(mundo["descripcion"] if disponible else
                 "Completa el primer nivel de Word Forest y Grammar City para entrar.",
                 pygame.Rect(rect.x+15, rect.y+70, rect.width-30, max(28, rect.height-121)),
                 tamano=16, color=c_theme["TEXTO_SEC"], max_lineas=3)
            for etapa in range(3):
                cx = rect.x+25+etapa*28
                cy = rect.bottom-20
                pygame.draw.circle(screen, acento if etapa < hecho else UI_BORDE, (cx,cy), 9)
                if etapa < hecho:
                    pygame.draw.line(screen, UI_BLANCO, (cx-4,cy), (cx-1,cy+3), 2)
                    pygame.draw.line(screen, UI_BLANCO, (cx-1,cy+3), (cx+5,cy-4), 2)
            etapa_actual = min(hecho, 2)
            objetivo = f"{mundo['metas'][etapa_actual]} frases" if clave == "SPEAK" else f"{mundo['metas'][etapa_actual]} aciertos / {mundo['tiempo'][etapa_actual]} s"
            etiqueta = "BLOQUEADO" if not disponible else ("COMPLETO / REPETIR" if hecho == 3 else f"NIVEL {hecho+1} · {objetivo}")
            ui_texto_ajustado(etiqueta, pygame.Rect(rect.x+112,rect.bottom-35,rect.width-124,30), 15, 12,
                              color=acento if disponible else c_theme["TEXTO_SEC"])
        ui_boton(boton_regresar_rect, "REGRESAR", tamano=17)
        ui_boton(boton_clasico_rect, "PARTIDA CLÁSICA", tamano=18)

    elif estado_juego == "MUNDO_VOZ":
        ui_escena(pygame.time.get_ticks())
        frase, traduccion = FRASES_MUNDO[nivel_mundo][frase_indice]
        ui_texto("VOICE STATION", center_x, 40, 45, centrar=True)
        ui_texto(f"Nivel {nivel_mundo+1}  ·  Frase {frase_indice+1}/3  ·  Escucha y repite", center_x, 100,
                 18, UI_AZUL_PROFUNDO, centrar=True)
        w = min(780,screen_width-70)
        escuchar_rect, hablar_rect = rects_speaking()
        panel = pygame.Rect(center_x-w//2, max(130,center_y-210), w, min(270, hablar_rect.y-max(130,center_y-210)-18))
        ui_tarjeta(panel, fondo=UI_BLANCO, radio=25, glow=True)
        ui_texto("KIVO / PRACTICA EN VOZ ALTA", panel.centerx, panel.y+18, 15, UI_AZUL_PROFUNDO, centrar=True)
        ui_texto_en_caja_centrado(frase, pygame.Rect(panel.x+22,panel.y+45,panel.width-44,65),
                                 tamano=31, color=c_theme["TEXTO"], negrita=True, max_lineas=2)
        ui_texto_en_caja_centrado(traduccion, pygame.Rect(panel.x+22,panel.y+110,panel.width-44,35),
                                 tamano=18, color=c_theme["TEXTO_SEC"], max_lineas=2)
        aviso = texto_escuchado if escuchando_mic or texto_escuchado.startswith(("No ","Error", "Falta", "Grabación")) else mensaje_speaking
        ui_texto_en_caja_centrado(aviso, pygame.Rect(panel.x+22,panel.y+152,panel.width-44,max(32,panel.height-162)),
                                 tamano=17, color=UI_AZUL_PROFUNDO, max_lineas=3)
        ui_boton(escuchar_rect, "ESCUCHAR FRASE", tamano=20)
        ui_boton(hablar_rect, (("GRABANDO / CIERRA PUÑO" if origen_grabacion == "GESTO" else "GRABANDO / SUELTA") if grabacion_habilitada.is_set() else
                             "PROCESANDO..." if escuchando_mic else "MANTÉN T O HABLAR"), primario=True, tamano=19)
        if texto_speaking:
            ui_texto("Reconocido: " + texto_speaking, center_x, hablar_rect.bottom+5, 13,
                     c_theme["TEXTO_SEC"], centrar=True, limite=screen_width-75)
        ui_texto("Requiere micrófono e internet. Comprueba palabras, no califica tu acento.",
                 center_x, screen_height-92, 13,c_theme["TEXTO_SEC"], centrar=True, limite=screen_width-65)
        ui_boton(boton_regresar_rect, "REGRESAR", tamano=17)

    elif estado_juego == "MUNDO_VOZ_FINAL":
        ui_escena(pygame.time.get_ticks())
        panel = pygame.Rect(center_x-220, center_y-190, 440, 400)
        ui_tarjeta(panel, fondo=UI_BLANCO, radio=25, glow=True)
        ui_texto("VOICE STATION", center_x, center_y-155, 34, UI_AZUL_PROFUNDO, centrar=True)
        ui_texto("3/3 frases reconocidas", center_x, center_y-80, 25, centrar=True)
        ui_texto(f"Bono de nivel: +{bono_mundo_ganado} monedas", center_x, center_y-33, 20, UI_AZUL_PROFUNDO, centrar=True)
        ui_texto(resultado_mundo, center_x, center_y+9, 15, c_theme["TEXTO_SEC"], centrar=True, limite=405)
        ui_boton(boton_jugar_nuevo_rect, "VOLVER A LOS MUNDOS", primario=True, tamano=18)
        ui_boton(boton_lobby_final_rect, "CONTINUAR", tamano=18)

    elif estado_juego == "TUTOR_IA":
        ui_escena(pygame.time.get_ticks())
        tit_tutor = fuente_titulo.render("KIVO", True, c_theme["TEXTO"])
        screen.blit(tit_tutor, (center_x - tit_tutor.get_width() // 2, 40))
        ui_texto('TU COMPAÑERO PARA APRENDER INGLÉS · T: HABLAR · TAB: ESCRIBIR · V4.0',
                 center_x, 97, 15, c_theme['TEXTO_SEC'], centrar=True,
                 limite=max(280, screen_width - 80))

        panel_t = pygame.Rect(center_x - 380, 120, 760, 360)
        ui_tarjeta(panel_t, fondo=UI_BLANCO, radio=24, glow=True)

        st_color = c_theme["NARANJA"] if escuchando_mic else c_theme["VERDE"]
        if grabacion_habilitada.is_set():
            st_txt = "Grabando... suelta [T] o el botón para enviar" if mic_listo else "Preparando micrófono..."
        elif escuchando_mic or tutor_procesando:
            st_txt = estado_tutor_api or "KIVO está pensando..."
        elif estado_tutor_api:
            st_txt = estado_tutor_api
        else:
            st_txt = "Mantén T para hablar · TAB: escribir"
        txt_estado = fuente_marcador.render(st_txt, True, st_color)
        screen.blit(txt_estado, (center_x - txt_estado.get_width() // 2, panel_t.y + 25))

        estado_captura = texto_escuchado if texto_escuchado else "Pregunta libre: traducciones, gramática, ejemplos..."
        while len(estado_captura) > 5 and fuente_pequena.size(estado_captura)[0] > panel_t.width - 60:
            estado_captura = estado_captura[:-4]
        if estado_captura != (texto_escuchado if texto_escuchado else "Pregunta libre: traducciones, gramática, ejemplos..."):
            estado_captura += "..."
        txt_u = fuente_pequena.render(estado_captura, True, c_theme["TEXTO_SEC"])
        screen.blit(txt_u, (panel_t.x + 30, panel_t.y + 80))
        # Medidor real de señal: si no se mueve, el sistema no entrega audio.
        barra = pygame.Rect(panel_t.x + 35, panel_t.y + 118, 270, 12)
        pygame.draw.rect(screen, c_theme["OSCURO"], barra, border_radius=5)
        ancho_senal = min(barra.width, int(barra.width * nivel_audio_entrada / 1900))
        if grabacion_habilitada.is_set() and mic_listo and ancho_senal > 0:
            pygame.draw.rect(screen, c_theme["VERDE"], (barra.x, barra.y, ancho_senal, barra.height), border_radius=5)
        leyenda = "Señal de micrófono" if mic_listo else "Nivel de entrada"
        texto_senal = fuente_pequena.render(leyenda, True, c_theme["TEXTO_SEC"])
        screen.blit(texto_senal, (barra.right + 15, barra.y - 9))

        if respuesta_tutor:
            lbl_resp = fuente_marcador.render("KIVO te responde:", True, UI_AZUL_PROFUNDO)
            screen.blit(lbl_resp, (panel_t.x + 30, panel_t.y + 140))
            if tutor_api_ok:
                # Botón visible solo cuando hay una respuesta real de KIVO.
                # Reproduce audio, no vuelve a gastar tiempo generando texto.
                ui_boton(btn_repetir_respuesta_kivo, "VOLVER A ESCUCHAR", tamano=16)
            # Visualización completa: páginas navegables si KIVO explica más de cinco líneas.
            if respuesta_tutor != ultima_respuesta_paginas:
                pagina_respuesta_kivo = 0
                ultima_respuesta_paginas = respuesta_tutor
            paginas = _paginas_texto_kivo(respuesta_tutor, fuente_pequena, panel_t.width - 65)
            pagina_respuesta_kivo = max(0, min(pagina_respuesta_kivo, len(paginas) - 1))
            for n, linea in enumerate(paginas[pagina_respuesta_kivo]):
                text_surface = fuente_pequena.render(linea, True, c_theme["TEXTO"])
                screen.blit(text_surface, (panel_t.x + 30, panel_t.y + 180 + 30 * n))
            if len(paginas) > 1:
                if pagina_respuesta_kivo > 0:
                    ui_texto("< ANTERIOR", btn_kivo_pag_anterior.centerx,
                             btn_kivo_pag_anterior.y, 15, c_theme["VERDE"], centrar=True)
                if pagina_respuesta_kivo < len(paginas) - 1:
                    ui_texto("SIGUIENTE >", btn_kivo_pag_siguiente.centerx,
                             btn_kivo_pag_siguiente.y, 15, c_theme["VERDE"], centrar=True)
                ui_texto("%d / %d" % (pagina_respuesta_kivo + 1, len(paginas)),
                         center_x, panel_t.bottom - 23, 14, c_theme["TEXTO_SEC"], centrar=True)

        col_btn_mic = c_theme["ROJO"] if escuchando_mic else c_theme["VERDE"]
        pygame.draw.rect(screen, col_btn_mic, boton_mic_game_rect, border_radius=12)
        txt_mic = fuente_pequena.render("HABLAR", True, c_theme["TEXTO"])
        screen.blit(txt_mic, (boton_mic_game_rect.centerx - txt_mic.get_width() // 2, boton_mic_game_rect.centery - txt_mic.get_height() // 2))

        # El modelo de texto es local; solo la lectura en voz alta usa Google TTS.
        ui_boton(btn_voz_tutor_en_tutor, "VOZ DE KIVO: " + nombre_voz_tutor() + " (elegir)", tamano=17)
        ui_boton(btn_probar_voz_tutor, "PROBAR VOZ", primario=True, tamano=16)
        ui_texto("PREGÚNTALE A KIVO · PRACTICA A TU RITMO", center_x, panel_t.bottom + 19, 15,
                 UI_AZUL_PROFUNDO, centrar=True)
        ui_texto(mensaje_voz_tutor, center_x, panel_t.bottom + 46, 15,
                 c_theme["TEXTO_SEC"], centrar=True, limite=max(300, screen_width - 90))
        if modo_escritura_tutor:
            texto_entrada = "> " + (texto_manual_tutor or "Escribe tu pregunta aquí y presiona ENTER")
            ui_texto(texto_entrada, center_x, panel_t.bottom + 103, 20,
                     UI_AZUL_PROFUNDO, centrar=True, limite=max(300, screen_width - 100))
        # Aviso discreto y siempre visible, inspirado en la franja de ChatGPT.
        # No depende del verde para comunicarlo y respeta la paleta accesible.
        aviso_rect = pygame.Rect(0, screen_height - 110, screen_width, 33)
        pygame.draw.rect(screen, c_theme['OSCURO'], aviso_rect)
        ui_texto('KIVO es una IA y puede cometer errores. Comprueba la información importante.',
                 center_x, aviso_rect.y + 8, 14, (226, 232, 229),
                 centrar=True, negrita=False, limite=max(280, screen_width - 40))

        ui_tarjeta(boton_regresar_rect, fondo=c_theme["BOTON"], radio=12, sombra=True)
        pygame.draw.rect(screen, UI_CORAL, boton_regresar_rect, width=2, border_radius=12)
        ui_texto_ajustado("VOLVER", boton_regresar_rect, 18, color=UI_CORAL)

    elif estado_juego == "INSTRUCCIONES":
        # Guía visual centrada. No se cambian los rectángulos de clic de botones.
        ui_escena(pygame.time.get_ticks())
        now = pygame.time.get_ticks() * .001
        panel_width = min(1120, screen_width - 68)
        panel_top = max(58, int(screen_height * .082))
        panel_height = min(625, boton_listo_rect.top - panel_top - 28)
        panel = pygame.Rect(center_x - panel_width//2, panel_top, panel_width, panel_height)
        ui_tarjeta(panel, fondo=UI_BLANCO, radio=30, glow=True)

        # Cabecera centrada de estilo editorial.
        ui_badge(pygame.Rect(center_x-82, panel.y+22, 164, 33), "BEFORE YOU PLAY", UI_AZUL_PROFUNDO)
        ui_texto("TU SIGUIENTE RETO", center_x, panel.y+67, 43,
                 c_theme["TEXTO"], centrar=True)
        ui_texto("MUEVE TU MANO. ATRAPA RESPUESTAS. SUPERA TU MARCA.",
                 center_x, panel.y+121, 17, c_theme["TEXTO_SEC"], centrar=True)

        # Línea y puntos con microanimación, como en la página web.
        line_y = panel.y + 166
        pygame.draw.line(screen, UI_BORDE, (panel.x+45, line_y), (panel.right-45, line_y), 1)
        for i in range(5):
            px = center_x + (i-2)*58
            py = line_y + round(math.sin(now*1.6 + i*.8)*3)
            pygame.draw.circle(screen, UI_LILA if i==2 else UI_AZUL_PROFUNDO, (px, py), 5 if i==2 else 3)

        if panel.height >= 505:
            inner_width = panel.width-82
            gap = 18
            card_width = (inner_width-gap*2)//3
            row_start = center_x - (card_width*3+gap*2)//2
            row_top = panel.y+192
            row_h = min(190, max(158, int(panel.height*.31)))
            pasos = (
                ("01", "MUÉVETE", "Abre tu mano para guiar al personaje frente a la cámara.", UI_AZUL_PROFUNDO),
                ("02", "ELIGE", "Acerca el personaje a una respuesta y cierra el puño para atraparla.", UI_LILA),
                ("03", "SUPÉRATE", "Responde bien, encadena aciertos y acumula monedas.", UI_CORAL),
            )
            for i,(numero,titulo,descripcion,acento) in enumerate(pasos):
                flotacion = round(math.sin(now*1.65 + i*1.15)*3)
                tarjeta = pygame.Rect(row_start+i*(card_width+gap), row_top+flotacion, card_width, row_h)
                ui_tarjeta(tarjeta, fondo=UI_BLANCO, radio=22, sombra=True, borde=True)
                pygame.draw.rect(screen, acento, (tarjeta.x+20, tarjeta.y+18, 34, 3), border_radius=2)
                ui_texto(numero, tarjeta.centerx, tarjeta.y+20, 17, acento, centrar=True)
                ui_texto(titulo, tarjeta.centerx, tarjeta.y+57, 26,
                         c_theme["TEXTO"], centrar=True)
                ui_texto_en_caja_centrado(descripcion,
                    pygame.Rect(tarjeta.x+17, tarjeta.y+95, tarjeta.width-34, tarjeta.height-105),
                    tamano=17, color=c_theme["TEXTO_SEC"], max_lineas=4)

            # Bloques inferiores simétricos y centrados.
            footer_top = row_top + row_h + 19
            footer_h = max(92, min(148, panel.bottom-footer_top-30))
            footer_w = (inner_width-gap)//2
            extras = (
                ("TAMBIÉN PUEDES JUGAR SIN CÁMARA", "Usa el ratón para moverte y haz clic para elegir. Las mejoras de la tienda te darán ventajas.", UI_AZUL_PROFUNDO),
                ("¿NECESITAS AYUDA?", "Mantén T para hablar con KIVO o pulsa TAB para escribir.", UI_LILA),
            )
            for i,(titulo,descripcion,acento) in enumerate(extras):
                r = pygame.Rect(center_x-(footer_w*2+gap)//2+i*(footer_w+gap), footer_top, footer_w, footer_h)
                ui_tarjeta(r, fondo=c_theme["BOTON"] if i == 0 else UI_GLOW, radio=19, sombra=False)
                pygame.draw.circle(screen, acento, (r.centerx, r.y+15), 3)
                ui_texto_en_caja_centrado(titulo,pygame.Rect(r.x+13,r.y+24,r.width-26,30),
                                           tamano=17,color=c_theme["TEXTO"],negrita=True,max_lineas=2)
                ui_texto_en_caja_centrado(descripcion,pygame.Rect(r.x+24,r.y+54,r.width-48,max(45,r.height-63)),
                                           tamano=16,color=c_theme["TEXTO_SEC"],max_lineas=3)

        else:
            # Vista compacta para ventanas bajas: no mostrar tarjetas fuera del panel.
            start_y = panel.y + 157
            compactos = (
                ("01", "MUÉVETE", "Mano abierta para mover al personaje."),
                ("02", "ELIGE", "Cierra el puño sobre la respuesta correcta."),
                ("03", "SUMA", "Aciertos, rachas y monedas para mejorar."),
                ("04", "ALTERNATIVAS", "Ratón y clic; mantén T para hablar con el tutor."),
            )
            separacion = 5
            altura = max(35, min(62, (panel.bottom - 15 - start_y - 3*separacion)//4))
            for i,(numero,titulo,descripcion) in enumerate(compactos):
                rect = pygame.Rect(panel.x+35,start_y+i*(altura+separacion),panel.width-70,altura)
                ui_tarjeta(rect,fondo=c_theme["BOTON"],radio=12,sombra=False)
                ui_texto(numero,rect.x+16,rect.y+9,16,UI_AZUL_PROFUNDO)
                ui_texto(titulo,rect.x+58,rect.y+9,16,c_theme["TEXTO"])
                ui_texto_en_caja_centrado(descripcion,
                    pygame.Rect(rect.x+min(278,rect.width//2),rect.y+3,max(100,rect.width-min(290,rect.width//2)),rect.height-6),
                    tamano=15,color=c_theme["TEXTO_SEC"],max_lineas=2)

        ui_boton(boton_listo_rect,"COMENZAR PARTIDA",primario=True,tamano=23)
        ui_tarjeta(boton_regresar_rect,fondo=c_theme["BOTON"],radio=12,sombra=True)
        pygame.draw.rect(screen,UI_CORAL,boton_regresar_rect,width=2,border_radius=12)
        ui_texto_ajustado("REGRESAR",boton_regresar_rect,18,color=UI_CORAL)

    elif estado_juego == "CUENTA_REGRESIVA":
        ui_escena(pygame.time.get_ticks())
        tiempo_transcurrido = pygame.time.get_ticks() - tiempo_inicio_cuenta
        segundos_pasados = tiempo_transcurrido // 1000
        cuenta_actual = 3 - segundos_pasados
        if cuenta_actual > 0:
            txt_cuenta = fuente_titulo.render(str(cuenta_actual), True, c_theme["BOTON"])
            screen.blit(txt_cuenta, (center_x - txt_cuenta.get_width() // 2, center_y - 50))
        else:
            txt_vamos = fuente_titulo.render("¡A JUGAR!", True, c_theme["VERDE"])
            screen.blit(txt_vamos, (center_x - txt_vamos.get_width() // 2, center_y - 50))
        if segundos_pasados >= 4:
            arrancar_juego_real()

    elif estado_juego == "AJUSTES":
        ui_escena(pygame.time.get_ticks())
        titulo_ajustes = fuente_titulo.render("CONFIGURACIÓN Y CÁMARA", True, c_theme["TEXTO"])
        screen.blit(titulo_ajustes, (center_x - titulo_ajustes.get_width() // 2, 35))
        ui_texto('Personaliza la cámara, el micrófono, las voces y la accesibilidad.',
                 center_x, 89, 15, c_theme['TEXTO_SEC'], centrar=True,
                 limite=max(280, screen_width - 80))

        box_cam = pygame.Rect(center_x - 140, 110, 280, 210)
        ui_tarjeta(box_cam, fondo=UI_BLANCO, radio=19, glow=True)
        if frame_preview_surface is not None:
            screen.blit(frame_preview_surface, (box_cam.x + 10, box_cam.y + 7))
        else:
            # Si no existe permiso o señal de cámara, no mostrar negro sin explicación.
            for i, linea_cam in enumerate(("SIN SEÑAL DE CÁMARA", "Comprueba la conexión", "y los permisos del equipo")):
                fuente_cam = fuente_pequena
                color_cam = c_theme["NARANJA"] if i == 0 else c_theme["TEXTO_SEC"]
                txt_cam = fuente_cam.render(linea_cam, True, color_cam)
                screen.blit(txt_cam, (box_cam.centerx - txt_cam.get_width() // 2, box_cam.y + 40 + i * 45))
        lbl_cam = fuente_pequena.render("Vista previa de cámara", True, c_theme["TEXTO_SEC"])
        screen.blit(lbl_cam, (box_cam.centerx - lbl_cam.get_width() // 2, box_cam.bottom + 8))

        ui_chips(btn_toggle_cam_hd, "Calidad: HD (720p)" if camara_modo_hd else "Calidad: SD (480p)", activo=camara_modo_hd, acento=UI_AZUL_PROFUNDO)

        ui_chips(btn_toggle_espejo, "Modo Espejo: ON" if espejo_camara else "Modo Espejo: OFF", activo=espejo_camara, acento=UI_LILA)

        nombre_mic_corto = nombre_microfono_actual()
        if len(nombre_mic_corto) > 30:
            nombre_mic_corto = nombre_mic_corto[:27] + "..."
        ui_boton(btn_cambiar_microfono, f"Entrada de voz: {nombre_mic_corto}", primario=False, tamano=18)
        ui_boton(btn_cambiar_voz_google, f"Voz para preguntas: {VOCES_GOOGLE[indice_voz_actual][2]}", primario=False, tamano=17)
        ui_boton(btn_cambiar_genero_voz,
                 "Voz de KIVO: " + nombre_voz_tutor() + " (elegir)", primario=False, tamano=17)
        ui_texto('Pulsa cada voz para ver la lista de acentos de Google.',
                 center_x, btn_cambiar_voz_google.y - 16, 13,
                 c_theme['TEXTO_SEC'], centrar=True)
        ui_boton(btn_probar_voz_ajustes, "ESCUCHAR MUESTRA", primario=True, tamano=17)
        ui_texto(mensaje_voz_tutor, center_x, screen_height - 102, 14,
                 c_theme["TEXTO_SEC"], centrar=True, limite=max(300, screen_width - 90))

        # Accesibilidad: la selección se distingue mediante marca, borde y texto;
        # nunca por color solamente. La cámara conserva sus colores originales.
        ui_texto("ACCESIBILIDAD VISUAL", center_x, center_y + 153, 25,
                 c_theme["TEXTO"], centrar=True)
        opciones_color = (
            (btn_theme_moderno, "NORMAL", "MODERNO"),
            (btn_theme_protan, "PROTANOPÍA", "DALTONICO_PROTAN"),
            (btn_theme_deuter, "DEUTERANOPÍA", "DALTONICO_DEUTER"),
            (btn_theme_triter, "TRITANOPÍA", "DALTONICO_TRITER"),
        )
        for rect_modo, etiqueta_modo, clave_modo in opciones_color:
            seleccionado = modo_color_nombre == clave_modo
            fondo_modo = c_theme["BOTON_HOVER"] if seleccionado else UI_BLANCO
            ui_tarjeta(rect_modo, fondo=fondo_modo, radio=12,
                       sombra=seleccionado, borde=False)
            pygame.draw.rect(screen, UI_AZUL_PROFUNDO if seleccionado else UI_BORDE,
                             rect_modo, width=3 if seleccionado else 1,
                             border_radius=12)
            rotulo = ("[ACTIVO] " if seleccionado else "") + etiqueta_modo
            ui_texto_ajustado(rotulo, rect_modo, 17, 13, c_theme["TEXTO"])
        texto_accesible = {
            "MODERNO": "PALETA VERDE ORIGINAL DE KINETIX",
            "DALTONICO_PROTAN": "PROTANOPÍA · APOYO PARA DIFICULTADES CON TONOS ROJIZOS",
            "DALTONICO_DEUTER": "DEUTERANOPÍA · APOYO PARA DIFICULTADES CON TONOS VERDOSOS",
            "DALTONICO_TRITER": "TRITANOPÍA · APOYO PARA DIFICULTADES AZUL/AMARILLO",
        }[modo_color_nombre]
        ui_texto(texto_accesible, center_x, center_y + 251, 14,
                 c_theme["TEXTO_SEC"], centrar=True,
                 limite=max(270, screen_width - 80))
        ui_texto("Los colores son ayudas visuales; el texto y los bordes también indican estados.",
                 center_x, center_y + 277, 12, c_theme["TEXTO_SEC"],
                 centrar=True, limite=max(270, screen_width - 80))
        ui_boton(btn_toggle_navegacion,
                 "AIR CONTROL - MENÚS CON MANO: " + ("ON" if navegacion_mano_activa else "OFF"),
                 primario=navegacion_mano_activa, tamano=17)

        ui_tarjeta(boton_regresar_rect, fondo=c_theme["BOTON"], radio=12, sombra=True)
        pygame.draw.rect(screen, UI_CORAL, boton_regresar_rect, width=2, border_radius=12)
        ui_texto_ajustado("VOLVER", boton_regresar_rect, 18, color=UI_CORAL)

    elif estado_juego == "TIENDA_SKINS":
        ui_escena(pygame.time.get_ticks())
        titulo_skins = fuente_titulo.render("TIENDA DE PERSONAJES", True, c_theme["TEXTO"])
        screen.blit(titulo_skins, (center_x - titulo_skins.get_width() // 2, 35))
        txt_saldo = fuente_victoria.render(f"Saldo: {monedas} Monedas", True, c_theme["VERDE"])
        screen.blit(txt_saldo, (center_x - txt_saldo.get_width() // 2, 95))
        ui_guia_menu('¡Juega para ganar monedas! Compra personajes y equípalos aquí.',
                     y=143, ancho=690, alto=45)

        start_y = 203
        for idx, (nombre, data) in enumerate(SKINS_DATA.items()):
            caja_rect = pygame.Rect(center_x - 280, start_y + (idx * 75), 560, 65)
            ui_tarjeta(caja_rect, fondo=UI_BLANCO, radio=16, glow=(nombre == skin_equipada))
            emoji_p = data["emojis"][0]
            if emoji_p in twemojis:
                screen.blit(twemojis[emoji_p], (caja_rect.x + 18, caja_rect.y + 8))

            txt_nombre = fuente_marcador.render(nombre, True, c_theme["TEXTO"])
            screen.blit(txt_nombre, (caja_rect.x + 80, caja_rect.y + 18))

            btn_accion = pygame.Rect(caja_rect.right - 170, caja_rect.y + 10, 150, 45)
            if nombre in skins_compradas:
                if skin_equipada == nombre:
                    pygame.draw.rect(screen, c_theme["VERDE"], btn_accion, border_radius=10)
                    t_btn = fuente_pequena.render("EQUIPADO", True, UI_BLANCO)
                else:
                    pygame.draw.rect(screen, c_theme["BOTON"], btn_accion, border_radius=10)
                    t_btn = fuente_pequena.render("EQUIPAR", True, c_theme["TEXTO"])
            else:
                if monedas >= data["precio"] or MODO_ADMIN:
                    pygame.draw.rect(screen, c_theme["NARANJA"], btn_accion, border_radius=10)
                    t_btn = fuente_pequena.render(f"COMPRAR ({data['precio']})", True, c_theme["OSCURO"])
                else:
                    pygame.draw.rect(screen, c_theme["ROJO"], btn_accion, border_radius=10)
                    t_btn = fuente_pequena.render(f"FALTAN {data['precio'] - monedas}", True, c_theme["TEXTO"])

            screen.blit(t_btn, (btn_accion.centerx - t_btn.get_width() // 2, btn_accion.centery - t_btn.get_height() // 2))

        ui_tarjeta(boton_regresar_rect, fondo=c_theme["BOTON"], radio=12, sombra=True)
        pygame.draw.rect(screen, UI_CORAL, boton_regresar_rect, width=2, border_radius=12)
        ui_texto_ajustado("VOLVER", boton_regresar_rect, 18, color=UI_CORAL)

    elif estado_juego == "TIENDA_P2W":
        ui_escena(pygame.time.get_ticks())
        titulo_tienda = fuente_titulo.render("MEJORAS POR PARTIDA", True, c_theme["TEXTO"])
        screen.blit(titulo_tienda, (center_x - titulo_tienda.get_width() // 2, 35))
        txt_saldo = fuente_victoria.render(f"Saldo: {monedas} Monedas", True, c_theme["VERDE"])
        screen.blit(txt_saldo, (center_x - txt_saldo.get_width() // 2, 95))
        ui_guia_menu('Usa las monedas ganadas al jugar para comprar ventajas para tu próxima partida.',
                     y=137, ancho=800, alto=39)

        def dibujar_item(y, emoji, titulo, desc, rect, comprado, precio):
            ui_tarjeta((center_x - 340, y, 680, 65), fondo=UI_BLANCO, radio=16, glow=comprado)
            if emoji in twemojis:
                screen.blit(twemojis[emoji], (center_x - 320, y + 8))
            t = fuente_marcador.render(titulo, True, c_theme["TEXTO"])
            d = fuente_pequena.render(desc, True, c_theme["TEXTO_SEC"])
            screen.blit(t, (center_x - 260, y + 8))
            screen.blit(d, (center_x - 260, y + 35))

            if MODO_ADMIN:
                pygame.draw.rect(screen, c_theme["VERDE"], rect, border_radius=10)
                txt_b = fuente_pequena.render("ADMIN", True, c_theme["TEXTO"])
            elif comprado:
                pygame.draw.rect(screen, c_theme["OSCURO"], rect, border_radius=10)
                txt_b = fuente_pequena.render("COMPRADO", True, c_theme["TEXTO_SEC"])
            elif monedas >= precio:
                pygame.draw.rect(screen, c_theme["VERDE"], rect, border_radius=10)
                txt_b = fuente_pequena.render(f"Comprar ({precio})", True, c_theme["TEXTO"])
            else:
                pygame.draw.rect(screen, c_theme["ROJO"], rect, border_radius=10)
                txt_b = fuente_pequena.render(f"Faltan {precio - monedas}", True, c_theme["TEXTO"])
            screen.blit(txt_b, (rect.centerx - txt_b.get_width() // 2, rect.centery -txt_b.get_height() // 2))

        dibujar_item(center_y - 120, "⏱", "Reloj Manipulado", "+30 segundos extra", boton_comprar_tiempo, buff_tiempo_comprado, 50)
        dibujar_item(center_y - 35, "🧲", "Imán de Respuestas", "Atrae la opción correcta", boton_comprar_iman, buff_iman_comprado, 70)
        dibujar_item(center_y + 40, "🛡", "Escudo Libre", "Inmunidad al fallar", boton_comprar_escudo, buff_escudo_comprado, 80)

        ui_tarjeta(boton_regresar_rect, fondo=c_theme["BOTON"], radio=12, sombra=True)
        pygame.draw.rect(screen, UI_CORAL, boton_regresar_rect, width=2, border_radius=12)
        ui_texto_ajustado("VOLVER", boton_regresar_rect, 18, color=UI_CORAL)

    elif estado_juego == "JUGANDO":
        if player_hand_x is not None and player_hand_y is not None:
            mouse_x = player_hand_x
            mouse_y = player_hand_y
        else:
            mouse_x = mouse_pos_game[0]
            mouse_y = mouse_pos_game[1]

        last_player_x = mouse_x
        last_player_y = mouse_y
        player_y = mouse_y

        if tiempo_reaccion > 0:
            tiempo_reaccion -= 1
        else:
            cara_actual = personaje_actual[0]

        if habilidad_activa:
            habilidades_tiempo_restante -= dt
            iman_activo = buff_iman_comprado or MODO_ADMIN
            escudo_activo = buff_escudo_comprado or MODO_ADMIN
            if habilidades_tiempo_restante <= 0:
                habilidades_tiempo_restante = 0
                habilidad_activa = False
                iman_activo = False
                escudo_activo = False

        rect_jugador = pygame.Rect(mouse_x - 44, player_y - 44, 88, 88)
        ui_escena(pygame.time.get_ticks())

        if mundo_activo:
            dibujar_ambiente_mundo(mundo_activo)
        ui_texto("KINETIX", 32, 21, 29, UI_AZUL_PROFUNDO)
        ui_texto((MUNDOS[mundo_activo]["nombre"] + f" / NIVEL {nivel_mundo+1}") if mundo_activo else "ANSWER THE QUESTION",
                 34, 59, 12, c_theme["TEXTO_SEC"])
        ui_texto("RETO: " + mision_actual[1], 34, 106, 14, UI_AZUL_PROFUNDO)
        ancho_disponible = max(330, screen_width - 430)
        banner = pygame.Rect(0, 18, min(710, ancho_disponible), 76)
        banner.centerx = max(banner.width//2 + 18, min(center_x, (screen_width -330)//2))
        ui_tarjeta(banner, fondo=UI_BLANCO, radio=19, glow=True)
        ui_texto_ajustado(pregunta_actual, banner, tamano=34, minimo=18)

        puno_o_click = puno_recien_cerrado or mouse_click_this_frame
        puedes_interactuar = (cooldown_pregunta <= 0) and (not puno_necesita_liberar) and puno_o_click
        pregunta_resuelta = False

        for obs in obstaculos[:]:
            if obs[4] > 0:
                obs[4] = 1
                continue
            if iman_activo and str(obs[3]) == str(respuesta_correcta):
                if obs[0] < mouse_x: obs[0] += 4
                elif obs[0] > mouse_x: obs[0] -= 4
                if obs[1] > mouse_y: obs[1] -= 4
                elif obs[1] < mouse_y: obs[1] += 4

            ancho_txt = max(140, len(str(obs[3])) * 22)
            rect_obs = pygame.Rect(0, 0, ancho_txt, 75)
            rect_obs.center = (obs[0], obs[1])

            if rect_jugador.colliderect(rect_obs) and puedes_interactuar:
                puno_necesita_liberar = True
                cooldown_pregunta = 0.8
                if str(obs[3]) == str(respuesta_correcta):
                    if snd_bueno: snd_bueno.play()
                    reproducir_voz("Correct!", lang="en")
                    cara_actual = personaje_actual[1]
                    tiempo_reaccion = 40
                    puntos = 10 + (racha * 2)
                    mensaje_feedback = f"NICE CATCH!  +{puntos} PUNTOS"
                    feedback_tiempo = 1.5
                    monedas_partida += puntos
                    racha += 1
                    mejor_racha = max(mejor_racha, racha)
                    registrar_acierto_mision(puntos, racha)
                    pregunta_resuelta = True
                    obstaculos.remove(obs)
                    break
                else:
                    if not escudo_activo:
                        if snd_malo: snd_malo.play()
                        reproducir_voz("Wrong answer", lang="en")
                        cara_actual = personaje_actual[2]
                        tiempo_reaccion = 40
                        monedas_partida = max(0, monedas_partida - 5)
                        mensaje_feedback = "ALMOST!  -5 PUNTOS"
                        feedback_tiempo = 1.4
                        racha = 0

            # Tarjetas flotantes estilo web: blanco, borde verde al acercarse.
            cerca = rect_jugador.colliderect(rect_obs)
            ui_tarjeta(rect_obs, fondo=UI_GLOW if cerca else UI_BLANCO, radio=17, sombra=True, glow=cerca)
            pygame.draw.rect(screen, UI_AZUL_PROFUNDO if cerca else UI_BORDE, rect_obs, width=2 if cerca else 1, border_radius=17)
            ui_texto_ajustado(("> " if cerca else "") + str(obs[3]), rect_obs,
                              tamano=30, minimo=17,
                              color=UI_AZUL_PROFUNDO if cerca else c_theme["TEXTO"])

        if mundo_activo and mision_completa:
            # El mundo termina al alcanzar su objetivo, sin esperar todo el reloj.
            finalizar_partida()
            continue
        if len(obstaculos) == 0 or pregunta_resuelta:
            cargar_nueva_pregunta()
            inicializar_obstaculos_educativo()

        pygame.draw.circle(screen, UI_GLOW, (mouse_x, player_y), 44)
        col_anillo = UI_CORAL if hay_puno else UI_AZUL_PROFUNDO
        pygame.draw.circle(screen, col_anillo, (mouse_x, player_y), 42, 4)
        if cara_actual in twemojis:
            screen.blit(twemojis[cara_actual], twemojis[cara_actual].get_rect(center=(mouse_x, player_y)))

        panel_marcador = pygame.Rect(screen_width - 310, 22, 285, 137)
        ui_tarjeta(panel_marcador, fondo=UI_BLANCO, radio=19, glow=True)
        ui_texto("SESSION", panel_marcador.x + 17, panel_marcador.y + 10, 13, UI_AZUL_PROFUNDO)
        ui_texto(f"MONEDAS: {monedas_partida}", panel_marcador.x + 17, panel_marcador.y + 34, 22)
        ui_texto(f"TIEMPO: {tiempo_restante} s", panel_marcador.x + 17, panel_marcador.y + 63, 20,
                 c_theme["ROJO"] if tiempo_restante <= 10 else c_theme["TEXTO"])
        ui_texto(f"Racha  {racha}", panel_marcador.x + 155, panel_marcador.y + 63, 19, UI_AZUL_PROFUNDO)
        ui_texto(("MISIÓN OK +25" if mision_completa else
                  "MISIÓN " + str(progreso_mision(racha)) + "/" + str(mision_actual[2])),
                 panel_marcador.x + 17, panel_marcador.y + 93, 15, UI_AZUL_PROFUNDO)
        progreso = max(0.0, min(1.0, tiempo_restante / max(1, duracion_ronda)))
        barra_progreso = pygame.Rect(panel_marcador.x + 17, panel_marcador.bottom -21, panel_marcador.width - 34, 7)
        pygame.draw.rect(screen, c_theme["BOTON_HOVER"], barra_progreso, border_radius=4)
        if progreso > 0:
            pygame.draw.rect(screen, UI_AZUL_PROFUNDO, (barra_progreso.x, barra_progreso.y, max(1, round(barra_progreso.width*progreso)), 7), border_radius=4)

        if habilidad_disponible and (buff_iman_comprado or buff_escudo_comprado or MODO_ADMIN):
            pygame.draw.rect(screen, c_theme["MORADO"], boton_activar_habilidad, border_radius=10)
            avance_habilidad = min(1.0, habilidad_por_gesto_seg / 1.25)
            if avance_habilidad > 0:
                pygame.draw.rect(screen, c_theme["VERDE"],
                                 (boton_activar_habilidad.x + 5, boton_activar_habilidad.bottom - 6,
                                  int((boton_activar_habilidad.width-10)*avance_habilidad), 3), border_radius=2)
            txt_hab = fuente_pequena.render("ACTIVAR", True, c_theme["TEXTO"])
            screen.blit(txt_hab, (boton_activar_habilidad.centerx - txt_hab.get_width() // 2, boton_activar_habilidad.centery - txt_hab.get_height() // 2))
        elif habilidad_activa:
            pygame.draw.rect(screen, c_theme["VERDE"], (screen_width - 190, 95, 160, 45), border_radius=10)
            txt_hab = fuente_pequena.render(f"ACTIVA {int(habilidades_tiempo_restante)}s", True, UI_BLANCO)
            screen.blit(txt_hab, (screen_width - 180, 105))

        if feedback_tiempo > 0 and mensaje_feedback:
            aviso_rect = pygame.Rect(center_x - 212, screen_height - 138, 424, 49)
            ui_tarjeta(aviso_rect, fondo=UI_GLOW, radio=18, sombra=True, glow=True)
            ui_texto_ajustado(mensaje_feedback, aviso_rect, tamano=21, color=UI_AZUL_PROFUNDO)

        ui_boton(boton_pausa_rect, "PAUSA", primario=False, tamano=17)
        if pausa_por_gesto_seg > 0:
            ui_texto("Mantén la mano para pausar...", boton_pausa_rect.right + 12,
                     boton_pausa_rect.y + 12, 13, c_theme["TEXTO_SEC"])


        col_btn_mic_g = c_theme["ROJO"] if escuchando_mic else c_theme["VERDE"]
        ui_tarjeta(boton_mic_game_rect, fondo=c_theme["BOTON_HOVER"] if escuchando_mic else UI_BLANCO, radio=12, sombra=True, glow=escuchando_mic)
        pygame.draw.rect(screen, col_btn_mic_g, boton_mic_game_rect, width=2, border_radius=12)
        txt_mic_g = fuente_pequena.render("TUTOR (MIC)", True, c_theme["TEXTO"])
        screen.blit(txt_mic_g, (boton_mic_game_rect.centerx - txt_mic_g.get_width() // 2, boton_mic_game_rect.centery - txt_mic_g.get_height() // 2))
        # Mostrar mensajes del micrófono también durante la partida.
        if texto_escuchado and (escuchando_mic or texto_escuchado.startswith(("No ", "Error", "Audio", "Grabación", "Tú:", "Se ", "Micrófono"))):
            aviso = texto_escuchado
            while len(aviso) > 5 and fuente_pequena.size(aviso)[0] > screen_width - 350:
                aviso = aviso[:-4]
            if aviso != texto_escuchado:
                aviso += "..."
            texto_estado_mic = fuente_pequena.render(aviso, True, c_theme["TEXTO"])
            screen.blit(texto_estado_mic, (325, screen_height - 60))

    elif estado_juego == "PERSONAJES":
        ui_escena(pygame.time.get_ticks())
        tit = fuente_titulo.render("TEMAS DE JUEGO", True, c_theme["TEXTO"])
        screen.blit(tit, (center_x - tit.get_width() // 2, 40))
        ui_guia_menu('Selecciona qué quieres practicar arriba y la dificultad abajo. Se aplicará en tu siguiente partida.',
                     y=117, ancho=825, alto=56)

        for caja, texto, valor in [(caja_voc, "VOCABULARIO", "VOCABULARIO"), (caja_gram, "GRAMATICA", "GRAMATICA"), (caja_mixto, "MIXTO", "MIXTO")]:
            ui_chips(caja, texto, activo=(tema_seleccionado == valor), acento=UI_AZUL_PROFUNDO)

        for caja, texto, valor in [(caja_facil, "FÁCIL", "FACIL"), (caja_medio, "MEDIO", "MEDIO"), (caja_dificil, "DIFÍCIL", "DIFICIL")]:
            ui_chips(caja, texto, activo=(dificultad_seleccionada == valor), acento=UI_CORAL)
        ui_boton(btn_generar_retos_ia,
                 "GENERANDO RETOS..." if generando_retos_ia else "+ 6 RETOS NUEVOS",
                 primario=False, tamano=19)
        ui_texto(estado_generacion_ia, center_x, btn_generar_retos_ia.bottom + 12,
                 14, c_theme["TEXTO_SEC"], centrar=True,
                 limite=max(310, screen_width - 100))
        extras_disponibles = sum(len(preguntas_ia_nuevas.get((categoria, dificultad_seleccionada), []))
                                  for categoria in ("VOCABULARIO", "GRAMATICA")
                                  if tema_seleccionado in (categoria, "MIXTO"))
        ui_texto(f"{extras_disponibles} extras disponibles · Revisa los retos IA antes de evaluaciones.",
                 center_x, btn_generar_retos_ia.bottom + 33, 12,
                 c_theme["TEXTO_SEC"], centrar=True)

        ui_tarjeta(boton_regresar_rect, fondo=c_theme["BOTON"], radio=12, sombra=True)
        pygame.draw.rect(screen, UI_CORAL, boton_regresar_rect, width=2, border_radius=12)
        ui_texto_ajustado("REGRESAR", boton_regresar_rect, 18, color=UI_CORAL)

    elif estado_juego == "PAUSADO":
        ui_guia_menu('Partida en pausa: reanuda para continuar o sal al menú principal.',
                     y=max(85, center_y - 192), ancho=720, alto=52)
        panel_pausa = pygame.Rect(center_x - 180, center_y - 100, 360, 280)
        ui_tarjeta(panel_pausa, fondo=UI_BLANCO, radio=23, glow=True)
        txt_pausa = fuente_titulo.render("PAUSADO", True, c_theme["TEXTO"])
        screen.blit(txt_pausa, (center_x - txt_pausa.get_width() // 2, center_y - 80))

        boton_reanudar_rect = pygame.Rect(center_x - 120, center_y, 240, 55)
        color_reanudar = c_theme["BOTON_HOVER"] if boton_reanudar_rect.collidepoint(mouse_pos_game) else c_theme["BOTON"]
        ui_boton(boton_reanudar_rect, "REANUDAR", primario=True, tamano=22)

        boton_salir_pausa = pygame.Rect(center_x - 100, center_y + 70, 200, 50)
        color_salir = c_theme["ROJO"]
        ui_tarjeta(boton_salir_pausa, fondo=c_theme["BOTON"], radio=14, sombra=True)
        pygame.draw.rect(screen, UI_CORAL, boton_salir_pausa, width=2, border_radius=14)
        ui_texto_ajustado("SALIR", boton_salir_pausa, 22, color=UI_CORAL)

    elif estado_juego == "FINAL":
        ui_escena(pygame.time.get_ticks())
        panel_final = pygame.Rect(center_x - 220, center_y - 190, 440, 400)
        ui_tarjeta(panel_final, fondo=UI_BLANCO, radio=25, glow=True)
        txt_fin = fuente_titulo.render("SESSION COMPLETE", True, UI_CORAL)
        screen.blit(txt_fin, (center_x - txt_fin.get_width() // 2, center_y - 170))
        ui_texto('Tus monedas ya se sumaron. Puedes repetir el reto o volver al menú.',
                 center_x, center_y - 110, 15, c_theme['TEXTO_SEC'],
                 centrar=True, limite=410)

        t_gan = fuente_victoria.render(f"Monedas ganadas: {monedas_partida}", True, UI_AZUL_PROFUNDO)
        t_rac = fuente_marcador.render(f"Mejor racha: {mejor_racha}", True, c_theme["TEXTO"])
        screen.blit(t_gan, (center_x - t_gan.get_width() // 2, center_y - 80))
        screen.blit(t_rac, (center_x - t_rac.get_width() // 2, center_y - 30))
        ui_texto("MISIÓN: " + ("COMPLETADA" if mision_completa else "PENDIENTE"),
                 center_x, center_y + 13, 16, UI_AZUL_PROFUNDO, centrar=True)

        if mundo_activo:
            ui_texto(resultado_mundo + (f" +{bono_mundo_ganado}" if bono_mundo_ganado else ""),
                     center_x, center_y+34, 13, UI_AZUL_PROFUNDO, centrar=True, limite=420)
        ui_boton(boton_jugar_nuevo_rect, "VOLVER A LOS MUNDOS" if mundo_activo else "JUGAR DE NUEVO", primario=True, tamano=20)

        ui_tarjeta(boton_lobby_final_rect, fondo=c_theme["BOTON"], radio=16, sombra=True)
        pygame.draw.rect(screen, UI_LILA, boton_lobby_final_rect, width=2, border_radius=16)
        ui_texto_ajustado("MAPA DE MUNDOS" if mundo_activo else "IR AL MENÚ", boton_lobby_final_rect, 20, color=UI_LILA)

    # Etiqueta discreta fija, similar a la firma editorial de la web.
    if estado_juego not in ("PORTADA", "JUGANDO"):
        if screen_width >= 690:
            ui_texto("KINETIX  /  LEARN. PLAY. MOVE.", screen_width - 315, screen_height -18, 12, c_theme["TEXTO_SEC"])
    # Menú de voces flotante, dibujado al final para que quede encima de las tarjetas.
    if estado_juego in ('AJUSTES', 'TUTOR_IA'):
        dibujar_lista_voz()
    # Cursor virtual solo sobre menús. El mouse del sistema no se mueve.
    if navegacion_mano_activa and _es_pantalla_navegable():
        posicion = _cursor_nav_actual()
        if posicion:
            x, y = posicion
            pygame.draw.circle(screen, UI_BLANCO, (x, y), CURSOR_NAV_RADIO)
            pygame.draw.circle(screen, UI_AZUL_PROFUNDO, (x, y), CURSOR_NAV_RADIO, 4)
            pygame.draw.circle(screen, UI_AZUL_PROFUNDO, (x, y), 6)
            if nav_puno_inicio is not None:
                progreso_cierre = min(1.0, (time.monotonic()-nav_puno_inicio)/TIEMPO_CIERRE_MENU)
                pygame.draw.arc(screen, c_theme["NARANJA"],
                                pygame.Rect(x-28, y-28, 56, 56), 0, math.tau*progreso_cierre, 4)
        if estado_juego not in ("PORTADA", "AJUSTES"):
            ui_texto("AIR CONTROL  ·  Mano: mover  /  Puño: seleccionar", 36, 15, 13,
                     c_theme["TEXTO_SEC"])
    pygame.display.flip()

