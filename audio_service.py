import asyncio
import concurrent.futures
import io
import logging
import os
import re
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import httpx
import imageio_ffmpeg
import soundfile as sf
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
KOKORO_DIR = MODELS_DIR / "kokoro"
WHISPER_DIR = MODELS_DIR / "whisper"

KOKORO_RELEASE_BASE = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
)
KOKORO_MODEL_CANDIDATES = ("kokoro-v1.0.int8.onnx", "kokoro-v1.0.onnx")
KOKORO_VOICES_FILENAME = "voices-v1.0.bin"

AVAILABLE_VOICES: Dict[str, str] = {
    "pf_dora": "Dora (PT-BR Feminina)",
    "pm_alex": "Alex (PT-BR Masculina)",
}
DEFAULT_VOICE: str = os.getenv("KOKORO_VOICE", "pf_dora")
DEFAULT_SPEED: float = float(os.getenv("KOKORO_SPEED", "1.0"))
SSL_VERIFY: bool = os.getenv("SSL_VERIFY", "false").lower() == "true"
TTS_PROVIDER: str = os.getenv("TTS_PROVIDER", "edge").strip().lower()

EDGE_VOICE_MAP: Dict[str, str] = {
    "pf_dora": "pt-BR-FranciscaNeural",
    "pm_alex": "pt-BR-AntonioNeural",
}

_kokoro_lock = threading.Lock()
_kokoro_instance: Any = None
_kokoro_last_error: Optional[str] = None

_whisper_lock = threading.Lock()
_whisper_instance: Any = None
_whisper_last_error: Optional[str] = None

_EMOJI_PATTERN = re.compile(
    "["
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F700-\U0001F77F"
    "\U0001F780-\U0001F7FF"
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FA6F"
    "\U0001FA70-\U0001FAFF"
    "\U0001F1E0-\U0001F1FF"
    "\u2600-\u26FF"
    "\u2700-\u27BF"
    "\uFE0E\uFE0F\u200D"
    "]+",
    flags=re.UNICODE,
)


def limpar_texto_para_tts(texto: str) -> str:
    """Remove emojis, formatação markdown e colapsa espaços para leitura natural em PT-BR."""
    if not texto:
        return ""

    limpo = texto.replace("\r\n", "\n").replace("\r", "\n")
    # Remove imagens e links markdown preservando apenas o rótulo visível
    limpo = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", limpo)
    limpo = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", limpo)
    # Remove URLs soltas para evitar leitura literal de endereços
    limpo = re.sub(r"https?://\S+", "", limpo)
    # Remove cercas de código e backticks
    limpo = re.sub(r"```[a-zA-Z0-9_-]*\n?", " ", limpo)
    limpo = limpo.replace("```", " ").replace("`", "")
    # Remove emojis e símbolos pictográficos
    limpo = _EMOJI_PATTERN.sub(" ", limpo)
    # Remove cabeçalhos, blockquotes e bullets no início das linhas
    limpo = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", limpo)
    limpo = re.sub(r"(?m)^\s{0,3}>\s*", "", limpo)
    limpo = re.sub(r"(?m)^\s*[-*•+]\s+", "", limpo)
    # Remove marcadores de ênfase markdown (**negrito**, *itálico*, __sub__, ~~riscado~~)
    limpo = limpo.replace("**", "").replace("__", "").replace("~~", "")
    limpo = re.sub(r"(?<!\w)\*|\*(?!\w)", "", limpo)
    limpo = re.sub(r"(?<!\w)_|_(?!\w)", "", limpo)
    # Converte quebras de linha em pausas leves ou espaços e colapsa múltiplos espaços
    limpo = re.sub(r"\n+", " ", limpo)
    limpo = re.sub(r"\s+", " ", limpo).strip()
    return limpo


def _find_cached_kokoro_files() -> Optional[Tuple[Path, Path]]:
    voices_path = KOKORO_DIR / KOKORO_VOICES_FILENAME
    if not voices_path.is_file() or voices_path.stat().st_size == 0:
        return None
    for candidate in KOKORO_MODEL_CANDIDATES:
        model_path = KOKORO_DIR / candidate
        if model_path.is_file() and model_path.stat().st_size > 0:
            return model_path, voices_path
    return None


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    try:
        with httpx.Client(verify=SSL_VERIFY, follow_redirects=True, timeout=120.0) as client:
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                with open(tmp_path, "wb") as f:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                        if chunk:
                            f.write(chunk)
        os.replace(tmp_path, dest)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _ensure_kokoro_files() -> Tuple[Path, Path]:
    cached = _find_cached_kokoro_files()
    if cached is not None:
        return cached

    KOKORO_DIR.mkdir(parents=True, exist_ok=True)

    # Verifica se kokoro-v1.0.int8.onnx existe na release; caso contrário usa kokoro-v1.0.onnx
    model_filename = "kokoro-v1.0.onnx"
    int8_url = f"{KOKORO_RELEASE_BASE}/kokoro-v1.0.int8.onnx"
    try:
        with httpx.Client(verify=SSL_VERIFY, follow_redirects=True, timeout=20.0) as client:
            head_resp = client.head(int8_url)
            if head_resp.status_code == 200:
                model_filename = "kokoro-v1.0.int8.onnx"
    except Exception as exc:
        logger.debug("Falha ao verificar int8 via HEAD (%s); tentando fallback padrão.", exc)

    model_path = KOKORO_DIR / model_filename
    voices_path = KOKORO_DIR / KOKORO_VOICES_FILENAME

    if not model_path.is_file() or model_path.stat().st_size == 0:
        _download_file(f"{KOKORO_RELEASE_BASE}/{model_filename}", model_path)
    if not voices_path.is_file() or voices_path.stat().st_size == 0:
        _download_file(f"{KOKORO_RELEASE_BASE}/{KOKORO_VOICES_FILENAME}", voices_path)

    return model_path, voices_path


def _get_kokoro():
    global _kokoro_instance, _kokoro_last_error
    if _kokoro_instance is not None:
        return _kokoro_instance

    with _kokoro_lock:
        if _kokoro_instance is not None:
            return _kokoro_instance
        try:
            from kokoro_onnx import EspeakConfig, Kokoro

            espeak_lib = None
            espeak_data = None
            try:
                import espeakng_loader
                from phonemizer.backend.espeak.wrapper import EspeakWrapper

                espeak_data = espeakng_loader.get_data_path()
                espeak_lib = espeakng_loader.get_library_path()
                EspeakWrapper.set_data_path(espeak_data)
                EspeakWrapper.set_library(espeak_lib)
            except Exception as exc:
                logger.warning("Aviso ao inicializar espeakng_loader/EspeakWrapper: %s", exc)

            model_path, voices_path = _ensure_kokoro_files()
            espeak_cfg = (
                EspeakConfig(lib_path=espeak_lib, data_path=espeak_data)
                if (espeak_lib or espeak_data)
                else None
            )
            _kokoro_instance = Kokoro(
                str(model_path),
                str(voices_path),
                espeak_config=espeak_cfg,
            )
            _kokoro_last_error = None
            return _kokoro_instance
        except Exception as exc:
            _kokoro_last_error = str(exc)
            raise


def _sintetizar_kokoro(texto_limpo: str, voice: str, speed: float) -> Tuple[bytes, str]:
    kokoro = _get_kokoro()
    samples, sample_rate = kokoro.create(
        texto_limpo,
        voice=voice,
        speed=speed,
        lang="pt-br",
    )
    buf = io.BytesIO()
    sf.write(buf, samples, sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue(), "audio/wav"


def _resolve_proxy() -> Optional[str]:
    return (
        os.getenv("HTTPS_PROXY")
        or os.getenv("https_proxy")
        or os.getenv("HTTP_PROXY")
        or os.getenv("http_proxy")
        or None
    )


async def _edge_tts_async(texto_limpo: str, edge_voice: str, rate_str: str) -> bytes:
    import ssl
    import aiohttp
    import edge_tts
    import edge_tts.communicate as edge_comm

    if not SSL_VERIFY and hasattr(edge_comm, "_SSL_CTX"):
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        edge_comm._SSL_CTX = ctx

    proxy = _resolve_proxy()
    connector = aiohttp.TCPConnector(ssl=False) if not SSL_VERIFY else None
    try:
        communicate = edge_tts.Communicate(
            texto_limpo,
            voice=edge_voice,
            rate=rate_str,
            connector=connector,
            proxy=proxy,
        )
        out = io.BytesIO()

        async def _collect():
            async for chunk in communicate.stream():
                if chunk.get("type") == "audio" and chunk.get("data"):
                    out.write(chunk["data"])

        await asyncio.wait_for(_collect(), timeout=12.0)
        return out.getvalue()
    finally:
        if connector is not None and not connector.closed:
            await connector.close()


def _sintetizar_edge_tts(texto_limpo: str, voice: str, speed: float) -> Tuple[bytes, str]:
    edge_voice = EDGE_VOICE_MAP.get(voice, EDGE_VOICE_MAP["pf_dora"])
    rate_pct = int(round((speed - 1.0) * 100))
    rate_str = f"{rate_pct:+d}%"

    try:
        asyncio.get_running_loop()
        in_running_loop = True
    except RuntimeError:
        in_running_loop = False

    if in_running_loop:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            mp3_bytes = pool.submit(
                asyncio.run, _edge_tts_async(texto_limpo, edge_voice, rate_str)
            ).result()
    else:
        mp3_bytes = asyncio.run(_edge_tts_async(texto_limpo, edge_voice, rate_str))

    if not mp3_bytes:
        raise RuntimeError("edge-tts retornou áudio vazio")
    return mp3_bytes, "audio/mpeg"


def sintetizar_frase(
    texto: str,
    voice: Optional[str] = None,
    speed: Optional[float] = None,
) -> Tuple[bytes, str]:
    """Sintetiza texto limpo em PT-BR usando Kokoro ONNX com fallback automático para edge-tts."""
    texto_limpo = limpar_texto_para_tts(texto)
    if not texto_limpo:
        return b"", ""

    selected_voice = voice if voice in AVAILABLE_VOICES else DEFAULT_VOICE
    if selected_voice not in AVAILABLE_VOICES:
        selected_voice = "pf_dora"

    selected_speed = DEFAULT_SPEED if speed is None else float(speed)
    selected_speed = max(0.5, min(2.0, selected_speed))

    if TTS_PROVIDER == "kokoro":
        try:
            return _sintetizar_kokoro(texto_limpo, selected_voice, selected_speed)
        except Exception as exc:
            logger.warning("Kokoro TTS falhou (%s); acionando fallback edge-tts.", exc)
            return _sintetizar_edge_tts(texto_limpo, selected_voice, selected_speed)

    try:
        return _sintetizar_edge_tts(texto_limpo, selected_voice, selected_speed)
    except Exception as exc:
        logger.warning("edge-tts falhou (%s); acionando fallback Kokoro ONNX.", exc)
        return _sintetizar_kokoro(texto_limpo, selected_voice, selected_speed)


def _configure_hf_ssl_if_needed() -> None:
    if SSL_VERIFY:
        return
    os.environ.setdefault("HF_HUB_DISABLE_SSL_VERIFY", "1")
    os.environ.setdefault("CURL_CA_BUNDLE", "")
    try:
        import huggingface_hub
        import httpx2

        def _insecure_client_factory() -> httpx2.Client:
            return httpx2.Client(verify=False, follow_redirects=True, timeout=60.0)

        huggingface_hub.set_client_factory(_insecure_client_factory)
    except Exception as exc:
        logger.debug("Não foi possível configurar factory SSL para huggingface_hub: %s", exc)


def _get_whisper_model():
    global _whisper_instance, _whisper_last_error
    if _whisper_instance is not None:
        return _whisper_instance

    with _whisper_lock:
        if _whisper_instance is not None:
            return _whisper_instance

        WHISPER_DIR.mkdir(parents=True, exist_ok=True)
        model_name = os.getenv("WHISPER_MODEL", "small")
        cpu_threads = max(2, os.cpu_count() or 4)
        _configure_hf_ssl_if_needed()

        from faster_whisper import WhisperModel

        try:
            _whisper_instance = WhisperModel(
                model_name,
                device="cpu",
                compute_type="int8",
                cpu_threads=cpu_threads,
                download_root=str(WHISPER_DIR),
            )
            _whisper_last_error = None
            return _whisper_instance
        except Exception as exc:
            # Em último caso de erro SSL durante o download, força factory sem verificação e tenta novamente
            err_msg = str(exc).lower()
            if any(token in err_msg for token in ("ssl", "certificate", "cert")):
                os.environ["HF_HUB_DISABLE_SSL_VERIFY"] = "1"
                os.environ["CURL_CA_BUNDLE"] = ""
                _configure_hf_ssl_if_needed()
                _whisper_instance = WhisperModel(
                    model_name,
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=cpu_threads,
                    download_root=str(WHISPER_DIR),
                )
                _whisper_last_error = None
                return _whisper_instance
            _whisper_last_error = str(exc)
            raise


STT_INITIAL_PROMPT = (
    "Transcrição em português do Brasil. "
    "Oi, tudo bem? Meu nome é Caio, faço parte do setor de inovação, "
    "RH, TI, Faturamento, Farmácia, Recepção, Logística. "
    "Não tenho nenhuma ideia formada no momento."
)


def transcrever_audio(audio_bytes: bytes, filename: str = "audio.webm") -> str:
    """Converte áudio de entrada para WAV 16kHz mono via ffmpeg e transcreve em PT-BR com faster-whisper."""
    if not audio_bytes:
        return ""

    suffix = Path(filename or "audio.webm").suffix
    if not suffix or len(suffix) > 10 or not re.fullmatch(r"\.[A-Za-z0-9]+", suffix):
        suffix = ".webm"

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    with tempfile.TemporaryDirectory(prefix="totem_stt_") as tmpdir:
        in_path = Path(tmpdir) / f"input{suffix}"
        wav_path = Path(tmpdir) / "audio_16k.wav"
        in_path.write_bytes(audio_bytes)

        proc = subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-i",
                str(in_path),
                "-af",
                "highpass=f=80,dynaudnorm=f=150:g=15",
                "-ar",
                "16000",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(wav_path),
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0 or not wav_path.is_file():
            raise RuntimeError(
                f"Falha ao converter áudio com ffmpeg (code={proc.returncode}): {proc.stderr[-300:]}"
            )

        model = _get_whisper_model()
        segments, _info = model.transcribe(
            str(wav_path),
            language="pt",
            task="transcribe",
            beam_size=5,
            temperature=0.0,
            condition_on_previous_text=False,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500, "speech_pad_ms": 400},
            initial_prompt=STT_INITIAL_PROMPT,
        )
        texto = " ".join(seg.text.strip() for seg in segments if seg.text and seg.text.strip())
        return re.sub(r"\s+", " ", texto).strip()


def is_local_tts_active() -> bool:
    """Retorna True apenas quando o TTS local em CPU (Kokoro ONNX) está selecionado como principal."""
    if TTS_PROVIDER != "kokoro":
        return False
    try:
        import kokoro_onnx  # noqa: F401
        return True
    except Exception:
        return False


def warmup_tts() -> None:
    """Pré-carrega e aquece o Kokoro ONNX em background se selecionado e já em cache."""
    if not is_local_tts_active():
        return
    if _find_cached_kokoro_files() is None:
        return
    try:
        _sintetizar_kokoro("Olá", DEFAULT_VOICE if DEFAULT_VOICE in AVAILABLE_VOICES else "pf_dora", DEFAULT_SPEED)
        logger.info("Kokoro TTS pré-aquecido com sucesso.")
    except Exception as exc:
        logger.debug("Aviso no warmup do Kokoro TTS: %s", exc)


def get_audio_status() -> Dict[str, Any]:
    """Retorna o estado atual dos provedores de TTS e STT sem disparar downloads pesados."""
    kokoro_pkg_ok = False
    edge_pkg_ok = False
    whisper_pkg_ok = False
    ffmpeg_ok = False

    try:
        import kokoro_onnx  # noqa: F401
        kokoro_pkg_ok = True
    except Exception:
        pass

    try:
        import edge_tts  # noqa: F401
        edge_pkg_ok = True
    except Exception:
        pass

    try:
        import faster_whisper  # noqa: F401
        whisper_pkg_ok = True
    except Exception:
        pass

    try:
        ffmpeg_ok = bool(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        pass

    kokoro_cached = _find_cached_kokoro_files() is not None
    if TTS_PROVIDER == "kokoro" and kokoro_pkg_ok:
        active_tts = "kokoro-onnx" if (_kokoro_instance is not None or kokoro_cached) else "kokoro-onnx (on-demand)"
        tts_ready = True
    elif edge_pkg_ok:
        active_tts = "edge-tts"
        tts_ready = True
    elif kokoro_pkg_ok:
        active_tts = "kokoro-onnx" if (_kokoro_instance is not None or kokoro_cached) else "kokoro-onnx (on-demand)"
        tts_ready = True
    else:
        active_tts = "unavailable"
        tts_ready = False

    stt_ready = whisper_pkg_ok and ffmpeg_ok

    notes_parts = []
    if active_tts == "edge-tts":
        notes_parts.append("edge-tts paralelo ativo (~1s/frase).")
        if kokoro_pkg_ok:
            notes_parts.append("Fallback offline Kokoro ONNX disponível.")
    elif kokoro_cached:
        notes_parts.append("Modelos Kokoro em cache local.")
    elif kokoro_pkg_ok:
        notes_parts.append("Modelos Kokoro serão baixados na primeira síntese.")
    if edge_pkg_ok and active_tts != "edge-tts":
        notes_parts.append("Fallback edge-tts disponível.")
    if _kokoro_last_error:
        notes_parts.append(f"Último aviso Kokoro: {_kokoro_last_error}")
    if _whisper_last_error:
        notes_parts.append(f"Último aviso Whisper: {_whisper_last_error}")
    if not stt_ready:
        notes_parts.append("STT indisponível: verifique faster-whisper e imageio-ffmpeg.")

    return {
        "tts_provider": active_tts,
        "tts_ready": tts_ready,
        "stt_provider": "faster-whisper",
        "stt_ready": stt_ready,
        "default_voice": DEFAULT_VOICE if DEFAULT_VOICE in AVAILABLE_VOICES else "pf_dora",
        "voices": [{"id": k, "label": v} for k, v in AVAILABLE_VOICES.items()],
        "notes": " ".join(notes_parts).strip() or "Áudio pronto.",
    }
