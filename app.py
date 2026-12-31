import asyncio
import datetime
import io
import json
import os
import queue
import re
import socket
import sqlite3
import subprocess
import threading
import time
import wave
import zipfile
from pathlib import Path

import edge_tts
import requests
from flask import Flask, jsonify, render_template, request, send_file

try:
    import numpy as np
except ImportError:
    np = None

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None

APP_DIR = Path(__file__).resolve().parent
DB_PATH = Path(os.environ.get("CLOCK_DB_PATH", "/var/lib/ai-desk-clock/clock.db"))
VER_JSON_PATH = Path("/var/lib/ai-desk-clock/current_version.json")
TTS_MP3_PATH = Path("/tmp/ai_clock_tts.mp3")
MIC_WAV_PATH = Path("/tmp/ai_clock_mic.wav")

app = Flask(__name__, template_folder=str(APP_DIR / "templates"), static_folder=str(APP_DIR / "static"))

# Runtime shared state for 800x480 display
ai_state = {
    "status": "idle",  # idle | listening | thinking | speaking | error
    "last_question": "",
    "last_answer": "헤이렉스 대기 중입니다. 하단 [음성 질문] 버튼이나 호출어로 말씀해 주세요.",
    "updated_at": time.time(),
}
state_lock = threading.Lock()
tts_lock = threading.Lock()
manual_voice_trigger = threading.Event()
wakeword_active = False
last_speaking_end_ts = 0.0
weather_cache = {"data": None, "ts": 0.0}
gemini_client_cache = {"key": "", "client": None}
last_alarm_fired = ""


def set_ai_state(status=None, question=None, answer=None):
    with state_lock:
        if status is not None:
            ai_state["status"] = status
        if question is not None:
            ai_state["last_question"] = question
        if answer is not None:
            ai_state["last_answer"] = answer
        ai_state["updated_at"] = time.time()


def get_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT NOT NULL,
            time TEXT DEFAULT '',
            title TEXT NOT NULL
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS alarms (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            time TEXT NOT NULL,
            label TEXT DEFAULT '알람',
            briefing INTEGER DEFAULT 1,
            enabled INTEGER DEFAULT 1
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
    """)
    defaults = {
        "gemini_api_key": os.environ.get("GEMINI_API_KEY", ""),
        "gemini_model": "gemini-3.5-flash-lite",
        "voice": "ko-KR-SunHiNeural",
        "city_name": "서울",
        "lat": "37.5665",
        "lon": "126.9780",
        "mic_seconds": "5",
        "volume": "500",
        "wakeword_enabled": "1",
        "wakeword_name": "헤이렉스",
        "audio_output": "internal",  # internal | bluetooth
        "bt_mac": "",
        "bt_name": "",
    }
    for k, v in defaults.items():
        cur.execute("INSERT OR IGNORE INTO settings (key, value) VALUES (?, ?)", (k, v))
    # One-time migration for v1.0.9 (wakeword -> 헤이렉스, volume -> 500%)
    mig = cur.execute("SELECT value FROM settings WHERE key = 'migrated_v109'").fetchone()
    if not mig:
        cur.execute("INSERT OR REPLACE INTO settings (key, value) VALUES ('wakeword_name', '헤이렉스')")
        cur.execute("INSERT OR REPLACE INTO settings (key, value) VALUES ('volume', '500')")
        cur.execute("INSERT OR REPLACE INTO settings (key, value) VALUES ('migrated_v109', '1')")
    conn.commit()
    conn.close()


def get_display_mode(now: datetime.datetime = None) -> str:
    """Auto time-based theme: 08:00-19:00 day, 19:00-24:00 night, 00:00-08:00 sleep."""
    h = (now or datetime.datetime.now()).hour
    if 8 <= h < 19:
        return "day"
    if h >= 19:
        return "night"
    return "sleep"


def is_sleep_mode() -> bool:
    return get_display_mode() == "sleep"


def get_settings():
    conn = get_db()
    rows = conn.execute("SELECT key, value FROM settings").fetchall()
    conn.close()
    return {r["key"]: r["value"] for r in rows}


def update_settings(updates: dict):
    conn = get_db()
    for k, v in updates.items():
        conn.execute("INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)", (k, str(v)))
    conn.commit()
    conn.close()
    weather_cache["ts"] = 0.0


WMO_KO = {
    0: ("맑음", "☀️"),
    1: ("대체로 맑음", "🌤️"),
    2: ("구름 조금", "⛅"),
    3: ("흐림", "☁️"),
    45: ("안개", "🌫️"),
    48: ("짙은 안개", "🌫️"),
    51: ("이슬비", "🌦️"),
    53: ("이슬비", "🌦️"),
    55: ("강한 이슬비", "🌧️"),
    61: ("약한 비", "🌦️"),
    63: ("비", "🌧️"),
    65: ("강한 비", "🌧️"),
    71: ("약한 눈", "🌨️"),
    73: ("눈", "❄️"),
    75: ("강한 눈", "❄️"),
    80: ("소나기", "🌦️"),
    81: ("소나기", "🌧️"),
    82: ("강한 소나기", "⛈️"),
    95: ("뇌우", "⛈️"),
}


def fetch_weather():
    now = time.time()
    if weather_cache["data"] and (now - weather_cache["ts"] < 900):
        return weather_cache["data"]
    s = get_settings()
    try:
        url = (
            f"https://api.open-meteo.com/v1/forecast?"
            f"latitude={s['lat']}&longitude={s['lon']}"
            f"&current=temperature_2m,relative_humidity_2m,weather_code"
            f"&daily=temperature_2m_max,temperature_2m_min&timezone=Asia%2FSeoul&forecast_days=1"
        )
        r = requests.get(url, timeout=6)
        r.raise_for_status()
        d = r.json()
        cur = d.get("current", {})
        daily = d.get("daily", {})
        code = int(cur.get("weather_code", 0))
        desc, icon = WMO_KO.get(code, ("맑음", "🌤️"))
        data = {
            "city": s["city_name"],
            "temp": round(cur.get("temperature_2m", 0), 1),
            "humidity": cur.get("relative_humidity_2m", 0),
            "desc": desc,
            "icon": icon,
            "tmax": round(daily.get("temperature_2m_max", [0])[0], 1),
            "tmin": round(daily.get("temperature_2m_min", [0])[0], 1),
        }
        weather_cache["data"] = data
        weather_cache["ts"] = now
        return data
    except Exception:
        return weather_cache["data"] or {
            "city": s["city_name"],
            "temp": "--",
            "humidity": "--",
            "desc": "날씨 확인 중",
            "icon": "🌡️",
            "tmax": "--",
            "tmin": "--",
        }


def get_events_summary():
    conn = get_db()
    today = datetime.date.today()
    tomorrow = today + datetime.timedelta(days=1)
    rows = conn.execute(
        "SELECT date, time, title FROM events WHERE date IN (?, ?) ORDER BY date, time",
        (today.isoformat(), tomorrow.isoformat()),
    ).fetchall()
    conn.close()
    if not rows:
        return "등록된 오늘/내일 일정이 없습니다."
    lines = []
    for r in rows:
        day_lbl = "오늘" if r["date"] == today.isoformat() else "내일"
        t = f" {r['time']}" if r["time"] else ""
        lines.append(f"- {day_lbl}{t}: {r['title']}")
    return "\n".join(lines)


def set_amp_power(on: bool):
    """Control MAX98357A SD pin on Pin 32 (GPIO 12): HIGH=ON, LOW=Shutdown (zero idle noise)."""
    level = "dh" if on else "dl"
    try:
        subprocess.run(["/usr/bin/pinctrl", "set", "12", "op", level], stderr=subprocess.DEVNULL, timeout=2)
    except Exception:
        pass


bt_lock = threading.Lock()
bt_setup_state = {"running": False, "message": "", "needs_reboot": False}
MAC_RE = re.compile(r"^([0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}$")


def _bt_run(cmd, timeout=15):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def bt_has_controller() -> bool:
    try:
        r = _bt_run(["bluetoothctl", "list"], timeout=4)
        return "Controller " in (r.stdout or "")
    except Exception:
        return False


def bt_is_connected(mac: str) -> bool:
    if not mac or not MAC_RE.match(mac):
        return False
    try:
        r = _bt_run(["bluetoothctl", "info", mac], timeout=4)
        return "Connected: yes" in (r.stdout or "")
    except Exception:
        return False


def play_bt_wav(wav_s16_path: Path, mac: str, timeout: int = 90) -> bool:
    """Play 16-bit WAV to Bluetooth A2DP speaker via bluealsa. Returns True on success."""
    if not mac or not MAC_RE.match(mac):
        return False
    dev = f"bluealsa:DEV={mac},PROFILE=a2dp"
    for alsa_dev in (f"plug:{dev}", dev):
        try:
            r = subprocess.run(
                ["aplay", "-q", "-D", alsa_dev, str(wav_s16_path)],
                stderr=subprocess.DEVNULL,
                timeout=timeout,
            )
            if r.returncode == 0:
                return True
        except Exception:
            pass
    return False


def _synth_tts_mp3_bytes(text: str, voice: str) -> bytes:
    """Synthesize edge-tts MP3 directly into memory (no temp file write)."""
    async def _gen():
        comm = edge_tts.Communicate(text, voice)
        buf = bytearray()
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                buf.extend(chunk["data"])
        return bytes(buf)

    return asyncio.run(_gen())


def _play_mp3_bytes_piped(mp3_bytes: bytes, s: dict, manage_amp: bool = True) -> bool:
    """Decode MP3 -> PCM via ffmpeg piped directly into aplay (low latency, zero temp WAV files)."""
    if not mp3_bytes:
        return False
    vol_pct = max(5, min(800, int(s.get("volume", "500"))))
    use_bt = s.get("audio_output", "internal") == "bluetooth" and bool(s.get("bt_mac", "").strip())

    def _run_pipe(alsa_dev: str, fmt: str, gain: float) -> bool:
        ff = None
        ap = None
        try:
            ff = subprocess.Popen(
                [
                    "ffmpeg", "-loglevel", "error", "-i", "pipe:0",
                    "-af", f"volume={gain:.2f}",
                    "-ar", "48000", "-ac", "2", "-f", "wav", "-c:a", fmt, "pipe:1",
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            ap = subprocess.Popen(
                ["aplay", "-q", "-D", alsa_dev],
                stdin=ff.stdout,
                stderr=subprocess.DEVNULL,
            )
            ff.stdout.close()  # Allow ffmpeg to receive SIGPIPE if aplay exits early
            try:
                ff.stdin.write(mp3_bytes)
                ff.stdin.close()
            except BrokenPipeError:
                pass
            ff.wait(timeout=30)
            rc = ap.wait(timeout=90)
            return rc == 0
        except Exception:
            for p in (ap, ff):
                if p is not None:
                    try:
                        p.kill()
                    except Exception:
                        pass
            return False

    if use_bt:
        bt_mac = s.get("bt_mac", "").strip()
        bt_gain = (vol_pct / 100.0) if vol_pct <= 100 else 1.0
        for alsa_dev in (f"plug:bluealsa:DEV={bt_mac},PROFILE=a2dp", f"bluealsa:DEV={bt_mac},PROFILE=a2dp"):
            if _run_pipe(alsa_dev, "pcm_s16le", bt_gain):
                return True

    vol_gain = vol_pct / 100.0
    if manage_amp:
        set_amp_power(True)
        time.sleep(0.05)
    try:
        return _run_pipe("plughw:sndrpigooglevoi,0", "pcm_s32le", vol_gain)
    finally:
        if manage_amp:
            set_amp_power(False)


def _clean_tts_text(text: str) -> str:
    return text.replace("*", "").replace("#", "").replace("`", "").strip()


def _stream_tts_gapless(text: str, voice: str, s: dict) -> bool:
    """True gapless streaming: edge-tts audio chunks -> ffmpeg pipe:0 -> aplay (ONE continuous stream, zero pauses!)."""
    vol_pct = max(5, min(800, int(s.get("volume", "500"))))
    use_bt = s.get("audio_output", "internal") == "bluetooth" and bool(s.get("bt_mac", "").strip())

    def _run_stream(alsa_dev: str, fmt: str, gain: float) -> bool:
        ff = None
        ap = None
        try:
            ff = subprocess.Popen(
                [
                    "ffmpeg", "-loglevel", "error", "-i", "pipe:0",
                    "-af", f"volume={gain:.2f}",
                    "-ar", "48000", "-ac", "2", "-f", "wav", "-c:a", fmt, "pipe:1",
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            ap = subprocess.Popen(
                ["aplay", "-q", "-D", alsa_dev],
                stdin=ff.stdout,
                stderr=subprocess.DEVNULL,
            )
            ff.stdout.close()

            async def _pump():
                comm = edge_tts.Communicate(text, voice)
                async for chunk in comm.stream():
                    if chunk["type"] == "audio":
                        try:
                            ff.stdin.write(chunk["data"])
                            ff.stdin.flush()
                        except BrokenPipeError:
                            break
                try:
                    ff.stdin.close()
                except Exception:
                    pass

            asyncio.run(_pump())
            ff.wait(timeout=30)
            rc = ap.wait(timeout=90)
            return rc == 0
        except Exception as e:
            print(f"[TTS] stream error: {e}", flush=True)
            for p in (ap, ff):
                if p is not None:
                    try:
                        p.kill()
                    except Exception:
                        pass
            return False

    if use_bt:
        bt_mac = s.get("bt_mac", "").strip()
        bt_gain = (vol_pct / 100.0) if vol_pct <= 100 else 1.0
        for alsa_dev in (f"plug:bluealsa:DEV={bt_mac},PROFILE=a2dp", f"bluealsa:DEV={bt_mac},PROFILE=a2dp"):
            if _run_stream(alsa_dev, "pcm_s16le", bt_gain):
                return True

    vol_gain = vol_pct / 100.0
    set_amp_power(True)
    time.sleep(0.05)
    try:
        return _run_stream("plughw:sndrpigooglevoi,0", "pcm_s32le", vol_gain)
    finally:
        set_amp_power(False)


def speak_text(text: str):
    def _run():
        global last_speaking_end_ts
        with tts_lock:
            set_ai_state(status="speaking")
            try:
                s = get_settings()
                voice = s.get("voice", "ko-KR-SunHiNeural")
                clean = _clean_tts_text(text)
                if not clean:
                    return
                subprocess.run(["pkill", "-x", "aplay"], stderr=subprocess.DEVNULL)
                _stream_tts_gapless(clean, voice, s)
            except Exception as e:
                set_ai_state(status="error", answer=f"음성 출력 오류: {e}")
                time.sleep(2)
            finally:
                set_amp_power(False)
                last_speaking_end_ts = time.time()
                set_ai_state(status="idle")

    threading.Thread(target=_run, daemon=True).start()


def get_app_version() -> str:
    try:
        if VER_JSON_PATH.exists():
            return json.loads(VER_JSON_PATH.read_text(encoding="utf-8")).get("version", "v1.0.4")
    except Exception:
        pass
    return "v1.0.4"


def get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "192.168.0.59"


def build_system_prompt():
    now = datetime.datetime.now()
    weekdays = ["월", "화", "수", "목", "금", "토", "일"]
    w = fetch_weather()
    events = get_events_summary()
    s = get_settings()
    cur_vol = s.get("volume", "500")
    bot_name = s.get("wakeword_name", "헤이렉스")
    return (
        f"당신은 '{bot_name}'라는 이름의 라즈베리 파이 기반 한국어 AI 탁상시계 비서입니다.\n"
        f"현재 시각: {now.strftime('%Y년 %m월 %d일')} ({weekdays[now.weekday()]}요일) {now.strftime('%H시 %M분')}\n"
        f"현재 날씨({w['city']}): {w['desc']}, {w['temp']}도 (최저 {w['tmin']}도 / 최고 {w['tmax']}도, 습도 {w['humidity']}%)\n"
        f"현재 스피커 볼륨: {cur_vol}%\n"
        f"사용자 일정:\n{events}\n\n"
        f"장치 제어 규칙 (반드시 준수):\n"
        f"1) 음성 질문이 첨부된 경우, 응답 맨 앞에 `[Q:사용자가 말한 한국어 원문]`을 한 번만 적으세요. (예: `[Q:오늘 날씨 어때?] 오늘은 맑습니다.`)\n"
        f"2) 사용자가 볼륨을 올리거나 줄이거나 특정 숫자로 맞춰달라고 하면, 응답 앞부분에 `[ACTION:VOLUME:숫자]`(5~800 사이 정수, 최대 800)를 붙이고 이어서 한국어로 짧게 확인 답변을 하세요. (예: `[ACTION:VOLUME:600] 네, 볼륨을 600퍼센트로 올렸습니다.`)\n\n"
        f"답변 규칙:\n"
        f"- 스피커 음성으로 읽어줄 것이므로 마크다운 기호(*, #, -, 이모지 등)를 쓰지 마세요.\n"
        f"- 1~3문장의 자연스럽고 친절한 한국어 구어체로 간결하게 답하세요."
    )


def _get_gemini_client_and_cfg(s: dict):
    api_key = s.get("gemini_api_key", "").strip()
    if not api_key:
        raise ValueError("Gemini API 키가 설정되지 않았습니다. 리모컨 페이지(/remote)에서 API 키를 입력해 주세요.")
    if genai is None:
        raise RuntimeError("google-genai 패키지가 설치되지 않았습니다.")
    if gemini_client_cache["key"] != api_key or gemini_client_cache["client"] is None:
        gemini_client_cache["client"] = genai.Client(api_key=api_key)
        gemini_client_cache["key"] = api_key
    model = s.get("gemini_model", "gemini-3.5-flash-lite")
    cfg = types.GenerateContentConfig(
        system_instruction=build_system_prompt(),
        temperature=0.6,
    )
    return gemini_client_cache["client"], model, cfg


def ask_gemini_stream_and_speak(prompt_text: str = None, audio_bytes: bytes = None) -> str:
    """Stream Gemini text live to screen, then play entire reply in ONE gapless edge-tts->ffmpeg->aplay stream."""
    global last_speaking_end_ts
    s = get_settings()
    voice = s.get("voice", "ko-KR-SunHiNeural")
    client, model, cfg = _get_gemini_client_and_cfg(s)

    contents = []
    if audio_bytes is not None:
        contents.append(types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav"))
        contents.append("사용자의 한국어 음성 질문에 답해주세요.")
    elif prompt_text:
        contents.append(prompt_text)

    def _strip_tags(txt: str):
        q_val = ""
        qm = re.search(r"\[Q:([^\]]+)\]", txt)
        if qm:
            q_val = qm.group(1).strip()
            txt = re.sub(r"\[Q:[^\]]+\]\s*", "", txt)
        txt = re.sub(r"\[ACTION:VOLUME:\d+\]\s*", "", txt)
        return q_val, txt.strip()

    full_raw = ""
    try:
        stream = client.models.generate_content_stream(model=model, contents=contents, config=cfg)
        for chunk in stream:
            piece = chunk.text or ""
            if not piece:
                continue
            full_raw += piece
            q_txt, display_txt = _strip_tags(full_raw)
            if q_txt:
                set_ai_state(question=q_txt)
            if display_txt:
                set_ai_state(answer=display_txt)
    except Exception:
        resp = client.models.generate_content(model=model, contents=contents, config=cfg)
        full_raw = (resp.text or "").strip()

    vol_m = re.search(r"\[ACTION:VOLUME:(\d+)\]", full_raw)
    if vol_m:
        new_vol = max(5, min(800, int(vol_m.group(1))))
        update_settings({"volume": str(new_vol)})

    q_final, answer = _strip_tags(full_raw)
    if q_final:
        set_ai_state(question=q_final)
    if answer:
        set_ai_state(status="speaking", answer=answer)
        def _speak_now():
            global last_speaking_end_ts
            with tts_lock:
                subprocess.run(["pkill", "-x", "aplay"], stderr=subprocess.DEVNULL)
                try:
                    _stream_tts_gapless(_clean_tts_text(answer), voice, get_settings())
                except Exception as e:
                    set_ai_state(status="error", answer=f"음성 출력 오류: {e}")
                    time.sleep(1.5)
                finally:
                    set_amp_power(False)
                    last_speaking_end_ts = time.time()
                    set_ai_state(status="idle")
        threading.Thread(target=_speak_now, daemon=True).start()
    else:
        set_ai_state(status="idle")

    return answer


def ask_gemini(prompt_text: str = None, audio_bytes: bytes = None) -> str:
    s = get_settings()
    client, model, cfg = _get_gemini_client_and_cfg(s)
    contents = []
    if audio_bytes is not None:
        contents.append(types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav"))
        contents.append("사용자의 한국어 음성 질문에 답해주세요.")
    elif prompt_text:
        contents.append(prompt_text)

    try:
        resp = client.models.generate_content(model=model, contents=contents, config=cfg)
    except Exception:
        resp = client.models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=build_system_prompt(),
                temperature=0.6,
            ),
        )
    raw_text = (resp.text or "").strip()

    # Handle [ACTION:VOLUME:NN]
    vol_m = re.search(r"\[ACTION:VOLUME:(\d+)\]", raw_text)
    if vol_m:
        new_vol = max(5, min(800, int(vol_m.group(1))))
        update_settings({"volume": str(new_vol)})
        raw_text = re.sub(r"\[ACTION:VOLUME:\d+\]\s*", "", raw_text).strip()

    return raw_text


def run_briefing(label: str = "오늘의 브리핑"):
    set_ai_state(status="thinking", question=label, answer="브리핑을 준비하고 있습니다...")
    try:
        s = get_settings()
        if s.get("gemini_api_key", "").strip():
            return ask_gemini_stream_and_speak("오늘 날짜, 날씨, 그리고 일정을 포함해서 짧고 활기차게 브리핑해 줘.")
        else:
            now = datetime.datetime.now()
            w = fetch_weather()
            ev = get_events_summary().replace("\n", " ")
            ans = (
                f"안녕하세요. 현재 시각은 {now.strftime('%H시 %M분')}입니다. "
                f"{w['city']} 날씨는 {w['desc']}, 기온은 {w['temp']}도입니다. {ev}"
            )
            set_ai_state(status="speaking", answer=ans)
            speak_text(ans)
            return ans
    except Exception as e:
        msg = f"브리핑 오류: {e}"
        set_ai_state(status="error", answer=msg)
        return msg


CHIME_WAV_PATH = Path("/tmp/ai_clock_chime_cached.wav")
CHIME_BT_WAV_PATH = Path("/tmp/ai_clock_chime_bt_cached.wav")


def ensure_chime_wav():
    """Pre-generate chime WAV once to avoid ~1s ffmpeg latency on every wake."""
    if not CHIME_WAV_PATH.exists():
        try:
            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-f", "lavfi", "-i", "sine=frequency=880:duration=0.10",
                    "-f", "lavfi", "-i", "sine=frequency=1320:duration=0.14",
                    "-filter_complex", "[0:a][1:a]concat=n=2:v=0:a=1,volume=0.80[out]",
                    "-map", "[out]", "-ar", "48000", "-ac", "2", "-c:a", "pcm_s32le",
                    str(CHIME_WAV_PATH),
                ],
                stderr=subprocess.DEVNULL,
                timeout=10,
            )
        except Exception:
            pass
    if not CHIME_BT_WAV_PATH.exists():
        try:
            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-f", "lavfi", "-i", "sine=frequency=880:duration=0.10",
                    "-f", "lavfi", "-i", "sine=frequency=1320:duration=0.14",
                    "-filter_complex", "[0:a][1:a]concat=n=2:v=0:a=1,volume=0.50[out]",
                    "-map", "[out]", "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
                    str(CHIME_BT_WAV_PATH),
                ],
                stderr=subprocess.DEVNULL,
                timeout=10,
            )
        except Exception:
            pass


def play_chime():
    """Play cached two-tone chime on Bluetooth or I2S speaker with near-zero latency."""
    try:
        ensure_chime_wav()
        s = get_settings()
        if s.get("audio_output", "internal") == "bluetooth" and s.get("bt_mac", "").strip():
            if CHIME_BT_WAV_PATH.exists() and play_bt_wav(CHIME_BT_WAV_PATH, s["bt_mac"].strip(), timeout=5):
                return
        set_amp_power(True)
        time.sleep(0.05)
        subprocess.run(["aplay", "-q", "-D", "plughw:sndrpigooglevoi,0", str(CHIME_WAV_PATH)], stderr=subprocess.DEVNULL, timeout=4)
        time.sleep(0.03)
    except Exception:
        pass
    finally:
        set_amp_power(False)


VOSK_MODEL_DIR = APP_DIR / "vosk-model-small-ko-0.22"
VOSK_MODEL_URL = "https://alphacephei.com/vosk/models/vosk-model-small-ko-0.22.zip"


def ensure_vosk_ready():
    """Auto-install vosk wheel and download 82MB small Korean model once in background."""
    try:
        import vosk  # noqa: F401
    except ImportError:
        set_ai_state(status="idle", answer="헤이렉스 한국어 음성 엔진을 설치하는 중입니다...")
        print("[VOSK] Installing vosk package...", flush=True)
        subprocess.run(
            ["/opt/ai-desk-clock/venv/bin/pip", "install", "--no-cache-dir", "vosk"],
            check=True,
            timeout=180,
        )

    if not VOSK_MODEL_DIR.exists():
        set_ai_state(status="idle", answer="헤이렉스 한국어 모델(83MB)을 다운로드하는 중입니다...")
        zip_path = Path("/tmp/vosk-model-small-ko-0.22.zip")
        print(f"[VOSK] Downloading Korean model from {VOSK_MODEL_URL}...", flush=True)
        r = requests.get(VOSK_MODEL_URL, stream=True, timeout=120)
        r.raise_for_status()
        with open(zip_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=65536):
                if chunk:
                    f.write(chunk)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(APP_DIR)
        zip_path.unlink(missing_ok=True)
        print("[VOSK] Korean model ready!", flush=True)

    import vosk
    vosk.SetLogLevel(-1)
    return vosk


_CHO = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
_JUNG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
_JONG = ["", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ", "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ"]


def _to_jamo(text: str) -> str:
    out = []
    for ch in text:
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7A3:
            idx = code - 0xAC00
            cho = _CHO[idx // 588]
            jung = _JUNG[(idx % 588) // 28]
            jong = _JONG[idx % 28]
            # Normalize indistinguishable vowels (ㅐ/ㅔ -> ㅔ, ㅒ/ㅖ -> ㅖ)
            if jung == "ㅐ":
                jung = "ㅔ"
            elif jung == "ㅒ":
                jung = "ㅖ"
            out.append(cho + jung + jong)
        elif ch.isalnum():
            out.append(ch.lower())
    return "".join(out)


def _edit_dist(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = curr
    return prev[-1]


def _normalize_wake_text(text: str) -> str:
    # Vosk small-ko model often transcribes "헤이"/"에이" as Latin letter "A" (e.g. "A 렉스")
    s = re.sub(r"(?<![a-zA-Z])[aA](?![a-zA-Z])", "에이", text)
    return re.sub(r"\s+", "", s).strip()


def matches_wakeword(recognized_text: str, wake_name: str) -> bool:
    """Strict Korean wake-word matcher using full-vocab STT + Hangul Jamo similarity."""
    clean_wake = _normalize_wake_text(wake_name)
    clean_text = _normalize_wake_text(recognized_text)
    if not clean_wake or not clean_text:
        return False
    # Reject short single-syllable bursts like "야", "이", "코"
    min_len = max(2, len(clean_wake) - 1)
    if len(clean_text) < min_len:
        return False
    if clean_wake in clean_text:
        return True

    target_jamo = _to_jamo(clean_wake)
    if len(target_jamo) < 4:
        return False
    thresh = 0.75 if len(clean_wake) >= 3 else 0.88
    wlen = len(clean_wake)
    win_sizes = [wlen] if wlen <= 2 else [wlen, wlen - 1, wlen + 1]
    for ws in win_sizes:
        if ws < min_len or ws > len(clean_text):
            continue
        for i in range(len(clean_text) - ws + 1):
            cand_jamo = _to_jamo(clean_text[i:i + ws])
            if not cand_jamo:
                continue
            max_l = max(len(target_jamo), len(cand_jamo))
            sim = 1.0 - (_edit_dist(target_jamo, cand_jamo) / max_l)
            if sim >= thresh:
                return True
    return False


def wake_word_loop():
    """Always-on Korean wake word via Vosk with a SINGLE persistent arecord stream (never killed on trigger/TTS)."""
    global wakeword_active
    if np is None:
        return
    try:
        vosk = ensure_vosk_ready()
        model = vosk.Model(str(VOSK_MODEL_DIR))
    except Exception as e:
        print(f"[VOSK] init failed: {e}", flush=True)
        set_ai_state(status="idle", answer=f"호출어 초기화 실패: {e}")
        return

    wakeword_active = True
    chunk_bytes = 3840 * 8  # 80ms @ 48kHz, 2ch, S32_LE
    cur_name = get_settings().get("wakeword_name", "헤이렉스").strip() or "헤이렉스"
    set_ai_state(status="idle", answer=f"'{cur_name}' 대기 중입니다. '{cur_name}!'라고 불러보세요.")
    print(f"Vosk Korean WakeWord listener started (persistent arecord): {cur_name}", flush=True)

    # Fast vectorized DC-offset remover (zero pure-Python loop overhead on RPi 3B+)
    dc_state = {"val": 0.0}

    def to_16k_pcm(raw_bytes):
        arr = np.frombuffer(raw_bytes, dtype=np.int32)[0::2].astype(np.float32) / 65536.0
        avg16k = arr.reshape(-1, 3).mean(axis=1) * 1.5
        chunk_mean = float(avg16k.mean())
        dc_state["val"] = 0.85 * dc_state["val"] + 0.15 * chunk_mean
        return np.clip(avg16k - dc_state["val"], -32768, 32767).astype(np.int16)

    def _build_recognizer(wname: str):
        # Distractor grammar dramatically boosts in-vocab wake word accuracy ("제미나이", "알렉스", etc.)
        # while absorbing common Korean words & noises so they don't force-match the wake word.
        # Avoid distractors that acoustically collide with "제미나이" ("재", "아니", "이", "네", "아")
        distractors = [
            "야", "어", "응", "안녕", "오늘", "날씨", "시간", "시계",
            "엄마", "아빠", "여기", "저기", "뭐야", "있어", "없어", "그래", "좋아", "싫어",
            "해줘", "지금", "내일", "어제", "하나", "둘", "셋", "방송", "뉴스", "음악",
            "소리", "알았어", "잠깐", "진짜", "정말", "우리", "너는", "그래서", "그런데",
            "어때", "맞아", "이거", "저거", "그거", "왜", "뭐", "누구", "어디", "언제",
        ]
        # Only include words in vocab; Vosk safely ignores OOV distractors
        candidates = list(dict.fromkeys([wname, f"{wname}야", f"{wname}아"] + distractors))
        try:
            g = json.dumps(candidates, ensure_ascii=False)
            return vosk.KaldiRecognizer(model, 16000, g)
        except Exception:
            return vosk.KaldiRecognizer(model, 16000)

    def _start_arecord():
        dc_state["val"] = 0.0
        return subprocess.Popen(
            ["arecord", "-q", "-D", "plughw:sndrpigooglevoi,0", "-f", "S32_LE", "-r", "48000", "-c", "2", "-t", "raw"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )

    def _process_question_audio(wav_bytes: bytes, label: str, wname: str):
        set_ai_state(status="thinking", question=label, answer=f"{wname}가 생각하는 중...")
        try:
            ask_gemini_stream_and_speak(audio_bytes=wav_bytes)
        except Exception as e:
            set_ai_state(status="error", answer=f"음성 처리 오류: {e}")
            time.sleep(2.0)
            set_ai_state(status="idle")

    proc = None
    wake_name = cur_name
    rec = _build_recognizer(wake_name)
    mode = "wake"  # wake | chime_drain | record
    max_rec_rms = 0.0
    last_meter_ts = 0.0
    ambient_rms = 180.0  # Continuously tracked quiet room noise floor during idle wake mode
    partial_hits = 0
    drain_chunks = 0
    frames = []
    heard_speech = False
    silent_chunks = 0
    noise_samples = []
    speech_thresh = 450.0
    max_chunks = 62
    rec_idx = 0
    trigger_label = "음성 질문"
    startup_skip = 10  # skip first ~0.8s right after process start to settle INMP441 bias

    while True:
        try:
            if proc is None or proc.poll() is not None:
                proc = _start_arecord()
                startup_skip = 10
                rec = _build_recognizer(wake_name)
                mode = "wake"
                print("[AUDIO] Persistent arecord stream started", flush=True)

            # Always keep reading stdout so arecord NEVER stalls or overruns
            raw = proc.stdout.read(chunk_bytes)
            if not raw or len(raw) < chunk_bytes:
                print("[AUDIO] arecord EOF, restarting stream...", flush=True)
                try:
                    proc.kill()
                except Exception:
                    pass
                proc = None
                time.sleep(0.5)
                continue

            pcm16k = to_16k_pcm(raw)
            if startup_skip > 0:
                startup_skip -= 1
                continue

            # Mode 1: draining during quick chime playback (0.24s)
            if mode == "chime_drain":
                drain_chunks -= 1
                if drain_chunks <= 0:
                    mode = "record"
                    frames = []
                    heard_speech = False
                    silent_chunks = 0
                    # Use pre-calibrated idle ambient floor (never pollute threshold with chime tail or first syllable!)
                    speech_thresh = max(420.0, min(900.0, ambient_rms * 2.2))
                    rec_idx = 0
                    max_rec_rms = 0.0
                    last_meter_ts = 0.0
                    set_ai_state(status="listening", question=trigger_label, answer="👂 듣는 중... 지금 말씀하세요!")
                continue

            # Mode 2: zero-lag real-time recording with pre-calibrated threshold
            if mode == "record":
                frames.append(pcm16k.tobytes())
                c_rms = float(np.sqrt(np.mean(pcm16k.astype(np.float32) ** 2)))
                if c_rms > max_rec_rms:
                    max_rec_rms = c_rms
                rec_idx += 1
                if c_rms >= speech_thresh:
                    heard_speech = True
                    silent_chunks = 0
                elif heard_speech:
                    silent_chunks += 1
                # Smooth live level meter on screen every ~0.24s
                now_t = time.time()
                if now_t - last_meter_ts >= 0.24:
                    last_meter_ts = now_t
                    lvl = max(1, min(6, int(c_rms / max(220.0, speech_thresh * 0.45))))
                    bars = "▮" * lvl + "▯" * (6 - lvl)
                    lbl = f"🔴 말소리 감지 중 {bars} ({rec_idx * 0.08:.1f}초)" if heard_speech else f"👂 듣는 중 {bars} ({rec_idx * 0.08:.1f}초)"
                    set_ai_state(status="listening", answer=lbl)
                if (heard_speech and silent_chunks >= 10) or rec_idx >= max_chunks:
                    mode = "wake"
                    print(f"[REC] chunks={rec_idx} max_rms={max_rec_rms:.0f} thresh={speech_thresh:.0f} amb={ambient_rms:.0f} heard={heard_speech}", flush=True)
                    if frames:
                        buf = io.BytesIO()
                        with wave.open(buf, "wb") as wf:
                            wf.setnchannels(1)
                            wf.setsampwidth(2)
                            wf.setframerate(16000)
                            wf.writeframes(b"".join(frames))
                        wav_bytes = buf.getvalue()
                        threading.Thread(
                            target=_process_question_audio,
                            args=(wav_bytes, trigger_label, wake_name),
                            daemon=True,
                        ).start()
                    else:
                        set_ai_state(status="idle")
                    frames = []
                    rec = _build_recognizer(wake_name)
                    partial_hits = 0
                continue

            # Mode 0: idle wake-word listening (discard audio while thinking/speaking/cooldown)
            with state_lock:
                st = ai_state["status"]
            if st != "idle" or (time.time() - last_speaking_end_ts) < 0.6:
                partial_hits = 0
                continue

            # Track quiet ambient noise floor continuously for instant accurate VAD threshold
            idle_rms = float(np.sqrt(np.mean(pcm16k.astype(np.float32) ** 2)))
            if idle_rms < ambient_rms * 1.8:
                ambient_rms = 0.92 * ambient_rms + 0.08 * idle_rms
            elif idle_rms < 500.0:
                ambient_rms = 0.98 * ambient_rms + 0.02 * idle_rms

            if manual_voice_trigger.is_set():
                manual_voice_trigger.clear()
                s = get_settings()
                max_sec = max(3, min(8, int(s.get("mic_seconds", "5"))))
                max_chunks = int(max_sec / 0.08)
                trigger_label = "버튼 음성 질문"
                set_ai_state(status="listening", question=trigger_label, answer="👂 듣는 중... 지금 말씀하세요!")
                threading.Thread(target=play_chime, daemon=True).start()
                mode = "chime_drain"
                drain_chunks = 2  # ~0.16s fast drain without stopping arecord!
                partial_hits = 0
                continue

            s_cur = get_settings()
            if s_cur.get("wakeword_enabled", "1") != "1" or is_sleep_mode():
                partial_hits = 0
                continue
            new_name = (s_cur.get("wakeword_name") or "헤이렉스").strip() or "헤이렉스"
            if new_name != wake_name:
                wake_name = new_name
                rec = _build_recognizer(wake_name)
                partial_hits = 0
                print(f"[VOSK] Wake word updated to: {wake_name}", flush=True)

            # Check BOTH PartialResult (2-hit instant wake!) and FinalResult with distractor grammar
            if rec.AcceptWaveform(pcm16k.tobytes()):
                res_txt = json.loads(rec.Result()).get("text", "")
                partial_hits = 0
                if res_txt:
                    print(f"[VOSK] heard: '{res_txt}'", flush=True)
                if matches_wakeword(res_txt, wake_name):
                    print(f"[VOSK] Wake word detected (final): '{res_txt}'", flush=True)
                    max_sec = max(3, min(8, int(s_cur.get("mic_seconds", "5"))))
                    max_chunks = int(max_sec / 0.08)
                    trigger_label = f"{wake_name} 호출"
                    set_ai_state(status="listening", question=trigger_label, answer=f"✅ 호출됨: '{res_txt}' — 말씀하세요!")
                    threading.Thread(target=play_chime, daemon=True).start()
                    mode = "chime_drain"
                    drain_chunks = 2
                elif res_txt:
                    set_ai_state(answer=f"👂 대기 인식: '{res_txt}' ('{wake_name}' 호출 대기 중)")
            else:
                p_txt = json.loads(rec.PartialResult()).get("partial", "")
                if matches_wakeword(p_txt, wake_name):
                    partial_hits += 1
                    if partial_hits >= 2:
                        print(f"[VOSK] Wake word detected (partial): '{p_txt}'", flush=True)
                        max_sec = max(3, min(8, int(s_cur.get("mic_seconds", "5"))))
                        max_chunks = int(max_sec / 0.08)
                        trigger_label = f"{wake_name} 호출"
                        set_ai_state(status="listening", question=trigger_label, answer=f"✅ 호출됨: '{p_txt}' — 말씀하세요!")
                        threading.Thread(target=play_chime, daemon=True).start()
                        mode = "chime_drain"
                        drain_chunks = 2
                        partial_hits = 0
                else:
                    partial_hits = 0
                    # Prevent long background chatter from swallowing a subsequent wake word
                    if len(p_txt.split()) >= 5:
                        rec.Reset()
        except Exception as e:
            print(f"WakeWord loop error: {e}", flush=True)
            time.sleep(0.5)


def alarm_scheduler_loop():
    global last_alarm_fired
    while True:
        try:
            now_hm = datetime.datetime.now().strftime("%H:%M")
            today_key = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
            if today_key != last_alarm_fired:
                conn = get_db()
                alarms = conn.execute("SELECT * FROM alarms WHERE enabled = 1 AND time = ?", (now_hm,)).fetchall()
                conn.close()
                if alarms:
                    last_alarm_fired = today_key
                    for a in alarms:
                        if a["briefing"]:
                            threading.Thread(target=run_briefing, args=(f"알람: {a['label']}",), daemon=True).start()
                        else:
                            msg = f"{a['time']} {a['label']} 알람 시간입니다."
                            set_ai_state(status="speaking", question=f"알람: {a['label']}", answer=msg)
                            speak_text(msg)
        except Exception:
            pass
        time.sleep(10)


# --- Routes ---

@app.route("/")
def index():
    return render_template("clock.html")


@app.route("/remote")
def remote():
    return render_template("remote.html")


@app.route("/api/state")
def api_state():
    with state_lock:
        st = dict(ai_state)
    conn = get_db()
    events = [dict(r) for r in conn.execute("SELECT * FROM events ORDER BY date, time").fetchall()]
    alarms = [dict(r) for r in conn.execute("SELECT * FROM alarms ORDER BY time").fetchall()]
    conn.close()
    s = get_settings()
    return jsonify({
        "ai": st,
        "weather": fetch_weather(),
        "events": events,
        "alarms": alarms,
        "has_api_key": bool(s.get("gemini_api_key", "").strip()),
        "display_mode": get_display_mode(),
        "volume": s.get("volume", "300"),
        "local_ip": get_local_ip(),
        "app_version": get_app_version(),
        "city": s.get("city_name", "서울"),
        "server_time": datetime.datetime.now().isoformat(),
    })


@app.route("/api/ask", methods=["POST"])
def api_ask():
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    if not question:
        return jsonify({"ok": False, "error": "질문을 입력해 주세요."}), 400

    set_ai_state(status="thinking", question=question, answer="생각하는 중...")
    try:
        answer = ask_gemini_stream_and_speak(prompt_text=question)
        return jsonify({"ok": True, "answer": answer})
    except Exception as e:
        err = str(e)
        set_ai_state(status="error", answer=err)
        return jsonify({"ok": False, "error": err}), 500


@app.route("/api/ask_voice", methods=["POST"])
def api_ask_voice():
    if wakeword_active:
        manual_voice_trigger.set()
        return jsonify({"ok": True})
    def _voice_job():
        s = get_settings()
        sec = str(s.get("mic_seconds", "5"))
        set_ai_state(status="listening", question="음성 듣는 중...", answer=f"{sec}초 동안 말씀해 주세요.")
        try:
            raw_wav = Path("/tmp/ai_clock_mic_raw.wav")
            proc = subprocess.run(
                ["arecord", "-D", "default", "-f", "S32_LE", "-r", "48000", "-c", "2", "-d", sec, str(raw_wav)],
                capture_output=True,
                text=True,
                timeout=int(sec) + 5,
            )
            if proc.returncode != 0 or not raw_wav.exists():
                set_ai_state(status="error", answer="마이크 녹음 실패. I2S 연결 상태를 확인해 주세요.")
                return
            # Extract Left channel (INMP441 L/R=GND) -> 16kHz mono 16-bit WAV with gentle gain
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(raw_wav), "-af", "pan=mono|c0=c0,volume=3.0", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(MIC_WAV_PATH)],
                capture_output=True,
                timeout=15,
            )
            if not MIC_WAV_PATH.exists():
                set_ai_state(status="error", answer="오디오 변환 실패")
                return
            wav_bytes = MIC_WAV_PATH.read_bytes()
            set_ai_state(status="thinking", question="음성 질문 분석 중...", answer="Gemini가 답변을 생성하고 있습니다...")
            answer = ask_gemini(audio_bytes=wav_bytes)
            set_ai_state(status="speaking", answer=answer)
            speak_text(answer)
        except Exception as e:
            set_ai_state(status="error", answer=f"음성 처리 오류: {e}")

    threading.Thread(target=_voice_job, daemon=True).start()
    return jsonify({"ok": True})


@app.route("/api/briefing", methods=["POST"])
def api_briefing():
    threading.Thread(target=run_briefing, daemon=True).start()
    return jsonify({"ok": True})


@app.route("/api/tts_test", methods=["POST"])
def api_tts_test():
    data = request.get_json(silent=True) or {}
    msg = (data.get("text") or "안녕하세요. 라즈베리 파이 AI 탁상시계 스피커 테스트입니다.").strip()
    set_ai_state(status="speaking", question="스피커 테스트", answer=msg)
    speak_text(msg)
    return jsonify({"ok": True})


@app.route("/api/ota/run", methods=["POST"])
def api_ota_run():
    threading.Thread(
        target=lambda: subprocess.run(["systemctl", "start", "ai-desk-clock-ota.service"], check=False),
        daemon=True,
    ).start()
    return jsonify({"ok": True})


@app.route("/api/system/reboot", methods=["POST"])
def api_system_reboot():
    def _rb():
        time.sleep(1.0)
        subprocess.run(["systemctl", "reboot"], check=False)
    threading.Thread(target=_rb, daemon=True).start()
    return jsonify({"ok": True})


@app.route("/api/bt/status")
def api_bt_status():
    s = get_settings()
    has_btctl = Path("/usr/bin/bluetoothctl").exists()
    has_bluealsa = Path("/usr/bin/bluealsad").exists() or Path("/usr/bin/bluealsa").exists() or Path("/usr/bin/bluealsa-aplay").exists()
    ctrl_ok = bt_has_controller() if has_btctl else False
    bt_mac = s.get("bt_mac", "").strip()
    connected = bt_is_connected(bt_mac) if (ctrl_ok and bt_mac) else False
    return jsonify({
        "installed": has_btctl and has_bluealsa,
        "controller": ctrl_ok,
        "audio_output": s.get("audio_output", "internal"),
        "bt_mac": bt_mac,
        "bt_name": s.get("bt_name", ""),
        "connected": connected,
        "setup_running": bt_setup_state["running"],
        "setup_message": bt_setup_state["message"],
        "needs_reboot": bt_setup_state["needs_reboot"],
    })


@app.route("/api/bt/setup", methods=["POST"])
def api_bt_setup():
    if bt_setup_state["running"]:
        return jsonify({"ok": True, "message": "이미 블루투스 설치가 진행 중입니다."})

    def _setup():
        bt_setup_state["running"] = True
        bt_setup_state["message"] = "블루투스 패키지(bluez, bluez-alsa) 설치 중... (약 1~2분)"
        bt_setup_state["needs_reboot"] = False
        try:
            # 1) Enable Bluetooth in /boot/firmware/config.txt if disabled by DietPi
            cfg_path = Path("/boot/firmware/config.txt")
            if cfg_path.exists():
                txt = cfg_path.read_text(encoding="utf-8", errors="ignore")
                new_lines = []
                changed = False
                for line in txt.splitlines():
                    stripped = line.strip()
                    if stripped.startswith("dtoverlay=disable-bt") or stripped.startswith("dtoverlay=pi3-disable-bt"):
                        new_lines.append("# " + line)
                        changed = True
                    else:
                        new_lines.append(line)
                if changed:
                    cfg_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
                    bt_setup_state["needs_reboot"] = True

            # 2) Install bluez + bluez-alsa-utils
            env = dict(os.environ, DEBIAN_FRONTEND="noninteractive")
            subprocess.run(["apt-get", "update", "-qq"], env=env, check=False, timeout=90)
            subprocess.run(
                ["apt-get", "install", "-y", "-qq", "bluez", "bluez-alsa-utils", "rfkill"],
                env=env,
                check=False,
                timeout=240,
            )
            subprocess.run(["apt-get", "install", "-y", "-qq", "pi-bluetooth"], env=env, check=False, timeout=90)

            # 3) Unblock & start services
            subprocess.run(["rfkill", "unblock", "bluetooth"], check=False, timeout=5)
            for svc in ("hciuart", "bluetooth", "bluealsa", "bluealsad"):
                subprocess.run(["systemctl", "unmask", svc], check=False, timeout=5)
                subprocess.run(["systemctl", "enable", "--now", svc], check=False, timeout=15)
            subprocess.run(["bluetoothctl", "power", "on"], check=False, timeout=5)

            if bt_has_controller():
                bt_setup_state["message"] = "블루투스 준비 완료! 이제 [기기 검색]을 눌러주세요."
            else:
                bt_setup_state["needs_reboot"] = True
                bt_setup_state["message"] = "설치 완료! 블루투스 칩 활성화를 위해 [파이 재부팅]을 1번 눌러주세요."
        except Exception as e:
            bt_setup_state["message"] = f"블루투스 설치 오류: {e}"
        finally:
            bt_setup_state["running"] = False

    threading.Thread(target=_setup, daemon=True).start()
    return jsonify({"ok": True})


@app.route("/api/bt/scan", methods=["POST"])
def api_bt_scan():
    if not Path("/usr/bin/bluetoothctl").exists() or not bt_has_controller():
        return jsonify({"ok": False, "error": "블루투스가 준비되지 않았습니다. 먼저 [블루투스 설치/켜기]를 눌러주세요."}), 400
    with bt_lock:
        try:
            _bt_run(["bluetoothctl", "power", "on"], timeout=5)
            # Scan for 7 seconds
            subprocess.run(["bluetoothctl", "--timeout", "7", "scan", "on"], capture_output=True, text=True, timeout=12)
            all_out = _bt_run(["bluetoothctl", "devices"], timeout=5).stdout or ""
            paired_out = _bt_run(["bluetoothctl", "devices", "Paired"], timeout=5).stdout or ""
            conn_out = _bt_run(["bluetoothctl", "devices", "Connected"], timeout=5).stdout or ""

            paired_macs = set(re.findall(r"Device ([0-9A-Fa-f:]{17})", paired_out))
            conn_macs = set(re.findall(r"Device ([0-9A-Fa-f:]{17})", conn_out))
            devices = []
            for line in all_out.splitlines():
                m = re.match(r"Device ([0-9A-Fa-f:]{17})\s+(.+)", line.strip())
                if not m:
                    continue
                mac, name = m.group(1).upper(), m.group(2).strip()
                # Skip unnamed raw MAC-only beacons unless already paired
                if name.replace("-", ":").upper() == mac and mac not in paired_macs:
                    continue
                devices.append({
                    "mac": mac,
                    "name": name,
                    "paired": mac in paired_macs,
                    "connected": mac in conn_macs,
                })
            devices.sort(key=lambda d: (not d["connected"], not d["paired"], d["name"].lower()))
            return jsonify({"ok": True, "devices": devices})
        except Exception as e:
            return jsonify({"ok": False, "error": f"검색 실패: {e}"}), 500


@app.route("/api/bt/connect", methods=["POST"])
def api_bt_connect():
    data = request.get_json(silent=True) or {}
    mac = (data.get("mac") or "").strip().upper()
    name = (data.get("name") or mac).strip()
    if not MAC_RE.match(mac):
        return jsonify({"ok": False, "error": "올바른 블루투스 MAC 주소가 아닙니다."}), 400
    with bt_lock:
        try:
            for svc in ("bluetooth", "bluealsa", "bluealsad"):
                subprocess.run(["systemctl", "start", svc], check=False, timeout=5)
            script = f"power on\nagent NoInputNoOutput\ndefault-agent\npair {mac}\ntrust {mac}\nconnect {mac}\nquit\n"
            subprocess.run(["bluetoothctl"], input=script, text=True, capture_output=True, timeout=22)
            if not bt_is_connected(mac):
                # Retry connect once after pairing settles
                time.sleep(1.0)
                _bt_run(["bluetoothctl", "connect", mac], timeout=12)
            if bt_is_connected(mac):
                update_settings({"audio_output": "bluetooth", "bt_mac": mac, "bt_name": name})
                return jsonify({"ok": True, "message": f"{name} 연결 완료! 이제 블루투스 스피커로 출력됩니다."})
            return jsonify({"ok": False, "error": "연결 실패: 스피커가 페어링 모드인지 확인 후 다시 시도해 주세요."}), 500
        except Exception as e:
            return jsonify({"ok": False, "error": f"연결 오류: {e}"}), 500


@app.route("/api/bt/disconnect", methods=["POST"])
def api_bt_disconnect():
    s = get_settings()
    mac = (s.get("bt_mac") or "").strip()
    with bt_lock:
        if mac and MAC_RE.match(mac):
            try:
                _bt_run(["bluetoothctl", "disconnect", mac], timeout=8)
            except Exception:
                pass
        update_settings({"audio_output": "internal"})
    return jsonify({"ok": True})


@app.route("/api/events", methods=["POST"])
def api_add_event():
    data = request.get_json(silent=True) or {}
    date = (data.get("date") or "").strip()
    time_str = (data.get("time") or "").strip()
    title = (data.get("title") or "").strip()
    if not date or not title:
        return jsonify({"ok": False, "error": "날짜와 제목을 입력해 주세요."}), 400
    conn = get_db()
    conn.execute("INSERT INTO events (date, time, title) VALUES (?, ?, ?)", (date, time_str, title))
    conn.commit()
    conn.close()
    return jsonify({"ok": True})


@app.route("/api/events/<int:event_id>", methods=["DELETE"])
def api_del_event(event_id):
    conn = get_db()
    conn.execute("DELETE FROM events WHERE id = ?", (event_id,))
    conn.commit()
    conn.close()
    return jsonify({"ok": True})


@app.route("/api/alarms", methods=["POST"])
def api_add_alarm():
    data = request.get_json(silent=True) or {}
    time_str = (data.get("time") or "").strip()
    label = (data.get("label") or "모닝 알람").strip()
    briefing = 1 if data.get("briefing", True) else 0
    if not time_str:
        return jsonify({"ok": False, "error": "알람 시각을 입력해 주세요."}), 400
    conn = get_db()
    conn.execute("INSERT INTO alarms (time, label, briefing, enabled) VALUES (?, ?, ?, 1)", (time_str, label, briefing))
    conn.commit()
    conn.close()
    return jsonify({"ok": True})


@app.route("/api/alarms/<int:alarm_id>/toggle", methods=["POST"])
def api_toggle_alarm(alarm_id):
    conn = get_db()
    conn.execute("UPDATE alarms SET enabled = CASE WHEN enabled = 1 THEN 0 ELSE 1 END WHERE id = ?", (alarm_id,))
    conn.commit()
    conn.close()
    return jsonify({"ok": True})


@app.route("/api/alarms/<int:alarm_id>", methods=["DELETE"])
def api_del_alarm(alarm_id):
    conn = get_db()
    conn.execute("DELETE FROM alarms WHERE id = ?", (alarm_id,))
    conn.commit()
    conn.close()
    return jsonify({"ok": True})


@app.route("/api/settings", methods=["GET", "POST"])
def api_settings():
    if request.method == "GET":
        s = get_settings()
        # Mask API key for display
        masked = ""
        if s.get("gemini_api_key"):
            k = s["gemini_api_key"]
            masked = k[:6] + "..." + k[-4:] if len(k) > 12 else "****"
        return jsonify({
            "has_api_key": bool(s.get("gemini_api_key")),
            "api_key_masked": masked,
            "gemini_model": s.get("gemini_model", "gemini-3.5-flash-lite"),
            "voice": s.get("voice", "ko-KR-SunHiNeural"),
            "city_name": s.get("city_name", "서울"),
            "lat": s.get("lat", "37.5665"),
            "lon": s.get("lon", "126.9780"),
            "mic_seconds": s.get("mic_seconds", "5"),
            "volume": s.get("volume", "500"),
            "wakeword_enabled": s.get("wakeword_enabled", "1") == "1",
            "wakeword_name": s.get("wakeword_name", "헤이렉스"),
            "audio_output": s.get("audio_output", "internal"),
            "bt_mac": s.get("bt_mac", ""),
            "bt_name": s.get("bt_name", ""),
        })
    data = request.get_json(silent=True) or {}
    allowed = ["gemini_api_key", "gemini_model", "voice", "city_name", "lat", "lon", "mic_seconds", "volume", "wakeword_enabled", "wakeword_name", "audio_output", "bt_mac", "bt_name"]
    updates = {}
    for k in allowed:
        if k in data:
            val = str(data[k]).strip()
            if k == "gemini_api_key" and not val:
                continue  # keep existing key if blank
            updates[k] = val
    if updates:
        update_settings(updates)
    return jsonify({"ok": True})


if __name__ == "__main__":
    init_db()
    set_amp_power(False)
    threading.Thread(target=alarm_scheduler_loop, daemon=True).start()
    threading.Thread(target=wake_word_loop, daemon=True).start()
    app.run(host="0.0.0.0", port=8080, threaded=True)
