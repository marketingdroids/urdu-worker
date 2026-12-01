#!/usr/bin/env python3
"""
Urdu Studio worker.

Takes queued links from your dashboard, then for each video:
  1. downloads it (yt-dlp)
  2. transcribes + translates to Urdu with Gemini (free tier)
  3. makes an Urdu voice-over with Microsoft Edge voices (free)
  4. burns English subtitles and your logo onto the video (ffmpeg)
  5. writes separate YouTube and Instagram captions
  6. uploads the result back to the dashboard for your review

Environment variables:
  API_URL         https://yourdomain.com/studio   (no trailing slash)
  WORKER_TOKEN    same value as worker_token in config.php
  GEMINI_API_KEY  free key from https://aistudio.google.com/apikey
  GEMINI_MODEL    optional, default gemini-3.8-flash
  YTDLP_COOKIES   optional, contents of a cookies.txt file (helps with Instagram/Facebook/YouTube blocks)
  MAX_JOBS        optional, how many videos per run (default 10)

Run:  python worker.py --once   (process the queue then exit; used by GitHub Actions)
      python worker.py          (keep running and check every minute; for your own PC)
"""
import argparse
import asyncio
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import requests

# On your own PC you can put the settings in worker/.env instead of environment variables
_env = Path(__file__).with_name(".env")
if _env.exists():
    for _line in _env.read_text(encoding="utf-8").splitlines():
        if "=" in _line and not _line.strip().startswith("#"):
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip().strip('"'))

API_URL = os.environ.get("API_URL", "").rstrip("/")
TOKEN = os.environ.get("WORKER_TOKEN", "")
GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "")
GROQ_KEY = os.environ.get("GROQ_API_KEY", "").strip()
OPENROUTER_KEY = os.environ.get("OPENROUTER_API_KEY", "").strip()
GROQ_TEXT_MODELS = [m.strip() for m in (os.environ.get("GROQ_TEXT_MODELS", "").strip()
                    or "openai/gpt-oss-120b,qwen/qwen3.8-27b").split(",") if m.strip()]
GROQ_WHISPER_MODEL = os.environ.get("GROQ_WHISPER_MODEL", "").strip() or "whisper-large-v3"
OPENROUTER_MODEL = os.environ.get("OPENROUTER_MODEL", "").strip() or "openrouter/free"
LOCAL_WHISPER_MODEL = os.environ.get("LOCAL_WHISPER_MODEL", "").strip() or "small"
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "").strip() or "gemini-3.8-flash"
FALLBACK_MODEL = os.environ.get("GEMINI_FALLBACK_MODEL", "").strip() or "gemini-3.5-flash-lite"
MAX_JOBS = int(os.environ.get("MAX_JOBS", "60"))
MAX_RUN_MINUTES = int(os.environ.get("MAX_RUN_MINUTES", "300"))   # GitHub stops jobs at 330 min
IDLE_MINUTES = float(os.environ.get("IDLE_MINUTES", "4"))          # stay ready this long for new videos before stopping
CLIP_MIN, CLIP_TARGET, CLIP_MAX = 30, 50, 62                         # clip length in seconds (default)
CLIP_LENGTHS = {"short": (15, 25, 32), "medium": (30, 45, 62), "long": (60, 75, 92), "auto": (30, 50, 62)}
CHUNK_BYTES = 8 * 1024 * 1024
AUDIO_PIECE_SECONDS = 600          # long videos are transcribed in 10-minute pieces
SR = 24000                         # sample rate of the dub track
MAX_SPEEDUP = 1.45                 # never speed the Urdu voice up more than this


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- dashboard API
def api(action, job=None, json_body=None, data=None, params=None):
    p = {"action": action}
    if job is not None:
        p["job"] = job
    if params:
        p.update(params)
    headers = {"X-Worker-Token": TOKEN, "User-Agent": "urdu-studio-worker"}
    for attempt in range(4):
        try:
            if json_body is None and data is None:
                r = requests.get(f"{API_URL}/api.php", params=p, headers=headers, timeout=60)
            elif data is not None:
                r = requests.post(f"{API_URL}/api.php", params=p, headers=headers, data=data, timeout=300)
            else:
                r = requests.post(f"{API_URL}/api.php", params=p, headers=headers, json=json_body, timeout=120)
            if r.status_code >= 500:
                raise RuntimeError(f"server error {r.status_code}")
            out = r.json()
            if r.status_code != 200:
                raise RuntimeError(out.get("error", f"HTTP {r.status_code}"))
            return out
        except Exception as e:
            if attempt == 3:
                raise
            log(f"API {action} failed ({e}), retrying")
            time.sleep(5 * (attempt + 1))


def upload_file(job_id, name, path):
    n = 0
    with open(path, "rb") as f:
        while True:
            buf = f.read(CHUNK_BYTES)
            if not buf:
                break
            api("chunk", job_id, data=buf, params={"name": name, "index": n})
            n += 1
    return n


# ---------------------------------------------------------------- media helpers
def run(cmd, cwd=None):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed: {r.stderr[-1500:]}")
    return r.stdout


def probe(path):
    out = run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height:format=duration",
               "-of", "json", str(path)])
    d = json.loads(out)
    v = next((s for s in d.get("streams", []) if s.get("codec_type") == "video"), {})
    has_audio = any(s.get("codec_type") == "audio" for s in d.get("streams", []))
    return {
        "duration": float(d.get("format", {}).get("duration") or 0),
        "width": int(v.get("width") or 0),
        "height": int(v.get("height") or 0),
        "has_audio": has_audio,
    }


def clean_source_title(t):
    """Facebook/Instagram titles often start with '2.1M views · 104K reactions | ' and end with '| Page name'."""
    t = re.sub(r"^\s*[\d.,]+\s*[KMB]?\s*views?\s*[·•-]\s*[\d.,]+\s*[KMB]?\s*reactions?\s*\|\s*", "", t, flags=re.I)
    t = re.sub(r"^\s*[\d.,]+\s*[KMB]?\s*(views?|reactions?|likes?)\s*\|\s*", "", t, flags=re.I)
    return t.strip()


def download(url, work):
    import yt_dlp
    opts = {
        "outtmpl": str(work / "source.%(ext)s"),
        "format": "bv*+ba/b",
        "format_sort": ["res:1440", "fps", "ext:mp4:m4a"],
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "retries": 3,
    }
    cookies = os.environ.get("YTDLP_COOKIES", "").strip()
    if cookies:
        cf = work / "cookies.txt"
        cf.write_text(cookies + "\n")
        opts["cookiefile"] = str(cf)
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
    files = [p for p in work.glob("source.*") if p.suffix not in (".part", ".ytdl")]
    if not files:
        raise RuntimeError("Download finished but no video file was found.")
    # YouTube sometimes only hands a blocked server a 360p copy. Try other YouTube apps for a sharper one.
    got_h = int(info.get("height") or 0)
    if got_h and got_h < 720 and re.search(r"youtu\.?be", url):
        for clients in (["tv", "web_safari"], ["mweb"], ["android_vr", "ios"]):
            try:
                alt = work / "alt"
                alt.mkdir(exist_ok=True)
                o2 = {**opts, "outtmpl": str(alt / "source.%(ext)s"),
                      "extractor_args": {"youtube": {"player_client": clients}}}
                with yt_dlp.YoutubeDL(o2) as ydl:
                    i2 = ydl.extract_info(url, download=True)
                f2 = [p for p in alt.glob("source.*") if p.suffix not in (".part", ".ytdl")]
                if f2 and int(i2.get("height") or 0) > got_h:
                    log(f"Got a sharper copy: {i2.get('height')}p instead of {got_h}p ({'/'.join(clients)})")
                    for f in files:
                        f.unlink(missing_ok=True)
                    files, info, got_h = [f2[0].rename(work / f2[0].name)], i2, int(i2.get("height") or 0)
                    if got_h >= 720:
                        break
                shutil.rmtree(alt, ignore_errors=True)
            except Exception as e:
                log(f"Sharper copy attempt failed ({'/'.join(clients)}): {str(e)[:120]}")
                shutil.rmtree(work / "alt", ignore_errors=True)
    if got_h:
        log(f"Downloaded at {got_h}p")
    return files[0], {
        "title": clean_source_title(info.get("title") or ""),
        "uploader": info.get("uploader") or info.get("channel") or info.get("uploader_id") or "",
        "description": (info.get("description") or "")[:1500],
        "webpage_url": info.get("webpage_url") or url,
    }


def fmt_ts(sec, srt=True):
    sec = max(0.0, sec)
    h = int(sec // 3600)
    m = int(sec % 3600 // 60)
    s = sec % 60
    if srt:
        return f"{h:02d}:{m:02d}:{int(s):02d},{int(round((s - int(s)) * 1000)) % 1000:03d}"
    return f"{h * 60 + m:02d}:{int(s):02d}"


def parse_time(v):
    """Accept 12.5, "12.5", "00:12.5", "1:02:03.4"."""
    if isinstance(v, (int, float)):
        return float(v)
    v = str(v).strip().replace(",", ".")
    if ":" in v:
        total = 0.0
        for part in v.split(":"):
            total = total * 60 + float(part or 0)
        return total
    return float(v)


# ---------------------------------------------------------------- Gemini
def gemini_client():
    if not GEMINI_KEY:
        return None
    from google import genai
    try:                     # never wait more than 2 minutes for one answer (a busy Gemini can hang much longer)
        from google.genai import types
        return genai.Client(api_key=GEMINI_KEY, http_options=types.HttpOptions(timeout=120_000))
    except Exception:
        return genai.Client(api_key=GEMINI_KEY)


# ---------------------------------------------------------------- AI providers with automatic fallback
# Gemini is always tried first. When a service says its limit is reached, it is skipped for the rest
# of this run and the next one is used: Gemini -> Groq -> OpenRouter (text); Gemini -> Groq Whisper ->
# local faster-whisper (transcription).
class LimitReached(Exception):
    pass


EXHAUSTED = set()
USED = {}          # which service did what, for the log


def _is_limit(msg, status=0):
    m = str(msg).lower()
    return status == 429 or "429" in m or "resource_exhausted" in m or "quota" in m or "rate limit" in m \
        or "rate_limit" in m or "limit reached" in m or "exceeded" in m


def _parse_json(text):
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", text)
        if m:
            return json.loads(m.group(1))
        raise


def _note(service, what):
    USED.setdefault(what, service)
    if USED[what] != service:
        USED[what] = service


GEMINI_BUSY_UNTIL = [0.0]   # when Gemini is overloaded, skip it for 10 minutes instead of waiting


def _is_busy(msg):
    m = str(msg).lower()
    return any(k in m for k in ("503", "unavailable", "overloaded", "high demand", "timed out", "timeout",
                                "deadline", "500 internal", "502", "504"))


def gemini_json(client, contents, schema_hint):
    """Gemini call returning JSON. Raises LimitReached when Gemini is out of quota or busy,
    so the caller switches straight to the backup AI (Groq / OpenRouter) instead of waiting."""
    if client is None or "gemini" in EXHAUSTED:
        raise LimitReached("Gemini not available")
    if time.time() < GEMINI_BUSY_UNTIL[0]:
        raise LimitReached("Gemini busy (skipping for a few minutes)")
    from google.genai import types
    last = None
    for attempt, model in enumerate([GEMINI_MODEL, FALLBACK_MODEL, GEMINI_MODEL]):
        try:
            resp = client.models.generate_content(
                model=model, contents=contents,
                config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.4),
            )
            return _parse_json(resp.text)
        except json.JSONDecodeError as e:
            last = e
            log(f"Gemini returned bad JSON, retrying ({schema_hint})")
        except Exception as e:
            last = e
            msg = str(e)
            if _is_limit(msg):                         # free quota used up: no point waiting
                EXHAUSTED.add("gemini")
                log("Gemini limit reached: switching to backup AI for the rest of this run")
                raise LimitReached(msg)
            if _is_busy(msg):
                if model == GEMINI_MODEL and attempt == 0:
                    log(f"Gemini {model} busy; trying {FALLBACK_MODEL}")
                    continue
                GEMINI_BUSY_UNTIL[0] = time.time() + 600
                log("Gemini is overloaded right now: using the backup AI for the next 10 minutes")
                raise LimitReached(msg)
            log(f"Gemini error on {model}: {msg[:200]}; retrying")
            time.sleep(3)
    raise RuntimeError(f"Gemini failed: {last}")

def _openai_chat(name, url, key, model, prompt, extra_headers=None, timeout=180):
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    headers.update(extra_headers or {})
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.4,
            "response_format": {"type": "json_object"}}
    r = requests.post(url, headers=headers, json=body, timeout=timeout)
    if r.status_code == 400 and "response_format" in r.text:
        body.pop("response_format")
        r = requests.post(url, headers=headers, json=body, timeout=timeout)
    if r.status_code != 200:
        raise (LimitReached if _is_limit(r.text, r.status_code) else RuntimeError)(f"{name} {r.status_code}: {r.text[:300]}")
    msg = r.json()["choices"][0]["message"]
    return _parse_json(msg.get("content") or "")


def ai_json(client, prompt, hint):
    """Text-only AI task with JSON output: Gemini first, then Groq, then OpenRouter."""
    errors = []
    if "gemini" not in EXHAUSTED and client is not None:
        try:
            out = gemini_json(client, prompt, hint)
            _note("Gemini", hint)
            return out
        except LimitReached as e:
            errors.append(f"Gemini: limit reached")
        except Exception as e:
            errors.append(f"Gemini: {str(e)[:150]}")
    if GROQ_KEY:
        for model in GROQ_TEXT_MODELS:
            key = "groq:" + model
            if key in EXHAUSTED:
                continue
            for attempt in range(2):
                try:
                    out = _openai_chat("Groq", "https://api.groq.com/openai/v1/chat/completions", GROQ_KEY, model, prompt)
                    _note(f"Groq ({model})", hint)
                    return out
                except LimitReached as e:
                    if attempt == 0 and "per minute" in str(e).lower():
                        time.sleep(20)
                        continue
                    EXHAUSTED.add(key)
                    errors.append(f"Groq {model}: limit reached")
                    log(f"Groq {model} limit reached, trying next")
                    break
                except Exception as e:
                    errors.append(f"Groq {model}: {str(e)[:150]}")
                    break
    if OPENROUTER_KEY and "openrouter" not in EXHAUSTED:
        for attempt in range(3):
            try:
                out = _openai_chat("OpenRouter", "https://openrouter.ai/api/v1/chat/completions", OPENROUTER_KEY,
                                   OPENROUTER_MODEL, prompt, {"X-Title": "Urdu Studio"})
                _note(f"OpenRouter ({OPENROUTER_MODEL})", hint)
                return out
            except LimitReached as e:
                if attempt < 2 and "per minute" in str(e).lower():
                    time.sleep(30)
                    continue
                EXHAUSTED.add("openrouter")
                errors.append("OpenRouter: limit reached")
                break
            except Exception as e:
                errors.append(f"OpenRouter: {str(e)[:150]}")
                time.sleep(5)
    raise RuntimeError("All AI services failed or are at their free limit for today ("
                       + ("; ".join(errors) or "Gemini, Groq and OpenRouter all used up")
                       + "). Add a Groq or OpenRouter key as a backup, or try again tomorrow.")


TRANSCRIBE_PROMPT = """You are a professional subtitler and Urdu dubbing translator.
Listen to this audio clip (it is {clip_len:.0f} seconds long). Transcribe every spoken sentence and translate it.

Return ONLY JSON in this exact shape:
{{"segments": [{{"start": 0.0, "end": 3.2, "en": "English sentence", "ur": "اردو جملہ"}}]}}

Rules:
- "start" and "end" are seconds from the beginning of THIS clip, as numbers.
- One segment = one sentence or short phrase, 1 to 7 seconds long. Segments must not overlap.
- "en": what was said, in English. If the speaker is not speaking English, translate it to English.
- "ur": natural, spoken Pakistani Urdu in Urdu script, suitable for a voice-over. Keep it about as long as
  the original so it can be spoken in the same time. Keep names, brands and technical terms recognisable.
- Skip music, noise and silence. If there is no speech at all, return {{"segments": []}}.
{extra}"""

CAPTIONS_PROMPT = """You write social media copy for a page that {about}.
Your job is to make each post rank well in search and get clicks.

Original title: {title}
Original creator: {uploader}
Format: {fmt}
What the video says (English):
{transcript}
{extra}
LANGUAGE: {lang}

Rules:
- Write like a real Pakistani creator talking to friends, NOT like an AI or an ad. Plain, specific, a bit of personality.
- BANNED words and phrases (they sound like AI): epic, legendary, ultimate, unleash, unleashes, showcases, hilarious,
  "you won't believe", "get ready", "witness", "dive into", "jaw-dropping", "mind-blowing", "insane", "in this video",
  "this iconic scene", "masterpiece", "a must-watch", "buckle up". No more than 2 emojis in the whole Instagram caption.
- Do not copy the original title word for word. Write a fresh, curiosity-driven title about the specific moment.
- Put the strongest search keywords (the topic, people, places, brands) early in the title and the first line of the description.
- {urdu_rule}
- {short_rules}
{style_examples}Return ONLY JSON:
{{
  "yt_title": "YouTube title, max {title_max} characters, no emoji at the start",
  "yt_description": "YouTube description: first line is a keyword-rich summary, then 1-2 short paragraphs, then 3-5 hashtags on the last line",
  "yt_tags": ["12-18 search tags: specific topic keywords first, then broader ones, plus Urdu-related ones like 'urdu', 'in urdu'"],
  "ig_caption": "Instagram Reel caption: a short hook line, 1-3 short lines, a simple call to action, then 8-12 hashtags",
  "score": "virality score 0-99: how likely this short is to perform (hook strength, pacing, emotion, clarity, trend fit). Be honest; most videos are 40-75",
  "tip": "one short, specific suggestion to make it perform better",
  "keywords": ["up to 8 important words from the speech to highlight in the captions (names, numbers, strong words)"],
  "hook": "text shown on screen in the first 3 seconds to stop people scrolling: max 7 words, Roman Urdu (Latin letters) or simple English, curiosity or surprise, no hashtags, no emojis"
}}"""

CAPTION_LANG = {
    "en": "Write everything in English. Hashtags in English (you may add #urdu).",
    "both": "Write in English, then add ONE short Urdu line (Urdu script) after the first line of the description and after the hook of the Instagram caption. Title and tags in English.",
    "ur": "Write in Urdu script. A few English keywords are fine for search, and tags should mix Urdu and English.",
}


URDU_PROMPT = """Translate each English line into natural, spoken Pakistani Urdu (Urdu script) for a voice-over.
Keep each line about as long as the original so it can be spoken in the same time. Keep names and brands recognisable.
{extra}
Return ONLY JSON: {{"ur": ["...", "..."]}} with exactly {n} items, in the same order.

Lines:
{lines}"""


def translate_lines(client, lines, note):
    """English lines -> Urdu lines (used when the transcript came from Whisper)."""
    extra = f"The page owner asked: {note}" if note else ""
    out = []
    for i in range(0, len(lines), 40):
        batch = lines[i:i + 40]
        data = ai_json(client, URDU_PROMPT.format(extra=extra, n=len(batch),
                                                  lines="\n".join(f"{k + 1}. {t}" for k, t in enumerate(batch))), "Urdu translation")
        ur = data.get("ur", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
        ur = [str(x).strip() for x in ur][:len(batch)]
        out += ur + [""] * (len(batch) - len(ur))
    return out


def _gemini_piece(client, piece, clip_len, extra):
    f = client.files.upload(file=str(piece), config={"mime_type": "audio/mpeg"})
    for _ in range(60):
        if "PROCESSING" not in str(getattr(f, "state", "") or ""):
            break
        time.sleep(2)
        f = client.files.get(name=f.name)
    try:
        data = gemini_json(client, [f, TRANSCRIBE_PROMPT.format(clip_len=clip_len, extra=extra)], "transcript")
    finally:
        try:
            client.files.delete(name=f.name)
        except Exception:
            pass
    out = []
    for s in data.get("segments", []) if isinstance(data, dict) else []:
        try:
            st, en = parse_time(s["start"]), parse_time(s["end"])
        except (KeyError, ValueError, TypeError):
            continue
        out.append({"start": st, "end": en, "en": str(s.get("en", "")).strip(), "ur": str(s.get("ur", "")).strip()})
    return out


def _groq_piece(piece):
    """Groq Whisper: speech in any language -> English segments with timestamps (free tier)."""
    if not GROQ_KEY or "groq-whisper" in EXHAUSTED:
        raise LimitReached("Groq Whisper not available")
    for attempt in range(3):
        with open(piece, "rb") as fh:
            r = requests.post("https://api.groq.com/openai/v1/audio/translations",
                              headers={"Authorization": f"Bearer {GROQ_KEY}"},
                              files={"file": (piece.name, fh, "audio/mpeg")},
                              data={"model": GROQ_WHISPER_MODEL, "response_format": "verbose_json", "temperature": "0"},
                              timeout=300)
        if r.status_code == 200:
            return [{"start": float(sg["start"]), "end": float(sg["end"]), "en": sg["text"].strip(), "ur": ""}
                    for sg in r.json().get("segments", []) if sg.get("text", "").strip()]
        if _is_limit(r.text, r.status_code):
            if attempt == 0 and "hour" not in r.text.lower() and "day" not in r.text.lower():
                time.sleep(30)
                continue
            EXHAUSTED.add("groq-whisper")
            raise LimitReached(f"Groq Whisper: {r.text[:200]}")
        raise RuntimeError(f"Groq Whisper {r.status_code}: {r.text[:200]}")
    EXHAUSTED.add("groq-whisper")
    raise LimitReached("Groq Whisper busy")


_LOCAL_WHISPER = None


def _local_piece(piece):
    """faster-whisper on the worker itself: no limits, slower."""
    global _LOCAL_WHISPER
    if _LOCAL_WHISPER is None:
        try:
            from faster_whisper import WhisperModel
        except ImportError:
            log("Installing local speech recognition (first time only)")
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "faster-whisper"], check=True)
            import importlib
            importlib.invalidate_caches()
            from faster_whisper import WhisperModel
        log(f"Loading local Whisper model '{LOCAL_WHISPER_MODEL}'")
        _LOCAL_WHISPER = WhisperModel(LOCAL_WHISPER_MODEL, device="cpu", compute_type="int8")
    segs, _info = _LOCAL_WHISPER.transcribe(str(piece), task="translate", vad_filter=True, beam_size=3)
    return [{"start": float(sg.start), "end": float(sg.end), "en": sg.text.strip(), "ur": ""} for sg in segs if sg.text.strip()]


def transcribe(client, audio_path, duration, work, note):
    extra = f"- The page owner asked for this change last time, apply it: {note}" if note else ""
    segments = []
    pieces = max(1, int(np.ceil(duration / AUDIO_PIECE_SECONDS)))
    for i in range(pieces):
        offset = i * AUDIO_PIECE_SECONDS
        clip_len = min(AUDIO_PIECE_SECONDS, duration - offset)
        if clip_len < 1:
            break
        piece = work / f"piece{i}.mp3"
        run(["ffmpeg", "-y", "-v", "error", "-ss", str(offset), "-t", str(clip_len), "-i", str(audio_path),
             "-ac", "1", "-ar", "16000", "-b:a", "48k", str(piece)])
        log(f"Transcribing piece {i + 1}/{pieces}")
        got, source = None, ""
        if client is not None and "gemini" not in EXHAUSTED:
            try:
                got, source = _gemini_piece(client, piece, clip_len, extra), "Gemini"
            except LimitReached:
                pass
            except Exception as e:
                log(f"Gemini transcription failed ({str(e)[:150]}), trying backup")
        if got is None:
            try:
                got, source = _groq_piece(piece), "Groq Whisper"
            except LimitReached:
                pass
            except Exception as e:
                log(f"Groq Whisper failed ({str(e)[:150]}), trying local")
        if got is None:
            got, source = _local_piece(piece), f"local Whisper ({LOCAL_WHISPER_MODEL})"
        _note(source, "transcription")
        log(f"Piece {i + 1}: {len(got)} lines via {source}")
        if got and not any(s["ur"] for s in got):
            urdu = translate_lines(client, [s["en"] for s in got], note)
            for s, u in zip(got, urdu):
                s["ur"] = u
        for s in got:
            if not s["ur"] and not s["en"]:
                continue
            st, en = min(s["start"], clip_len), min(max(s["end"], s["start"] + 0.5), clip_len)
            segments.append({"start": st + offset, "end": en + offset, "en": s["en"], "ur": s["ur"]})
    segments.sort(key=lambda s: s["start"])
    for a, b in zip(segments, segments[1:]):
        if a["end"] > b["start"]:
            a["end"] = max(a["start"] + 0.3, b["start"])
    return segments


GENERIC_TITLE = re.compile(r"^(whatsapp|wa\d|vid[-_ ]|img[-_ ]|video[-_ ]?\d|pxl[-_]|mov[-_]|screen ?record|snaptik|ssstik|"
                           r"\d{6,}|[0-9a-f]{12,}|untitled|new video|download|reel|clip)", re.I)


def is_generic_title(title):
    """Phone / app file names ("WhatsApp Video 2026-11-29 at ...", "VID_2026...") say nothing about the video."""
    t = re.sub(r"\.(mp4|mov|mkv|webm|avi)$", "", (title or "").strip(), flags=re.I)
    return not t or bool(GENERIC_TITLE.match(t)) or len(re.sub(r"[\W\d_]+", "", t)) < 4


def describe_video(client, src, duration, work):
    """Let the AI LOOK at the video (6 frames) so captions are about what is actually in it."""
    frames = []
    for k in range(6):
        t = duration * (k + 0.5) / 6
        out = work / f"look{k}.jpg"
        try:
            run(["ffmpeg", "-y", "-v", "error", "-ss", f"{t:.2f}", "-i", str(src), "-frames:v", "1",
                 "-vf", "scale=512:-2", "-q:v", "4", str(out)])
            frames.append(out.read_bytes())
        except Exception:
            pass
    if not frames:
        return ""
    prompt = ("These are frames from a short video, in order. Describe it for a social media writer. "
              "Return ONLY JSON: {\"what\": \"1-2 sentences: what happens\", \"who\": \"characters or people, with names "
              "if they are famous (anime, film, cartoon, sport, celebrity); otherwise describe them\", \"from\": \"the "
              "anime / film / show / game it is from, or 'unknown'\", \"mood\": \"funny / epic / sad / romantic / scary / ...\"}")
    try:
        from google.genai import types
        parts = [types.Part.from_bytes(data=b, mime_type="image/jpeg") for b in frames] + [prompt]
        d = gemini_json(client, parts, "video look")
        _note("Gemini", "video look")
    except Exception as e:
        d = None
        key = os.environ.get("GROQ_API_KEY", "").strip()
        if key:                                     # backup: a Groq vision model
            try:
                import base64
                content = [{"type": "text", "text": prompt}] + [
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b).decode()}}
                    for b in frames[:5]]
                r = requests.post("https://api.groq.com/openai/v1/chat/completions", timeout=90,
                                  headers={"Authorization": f"Bearer {key}"},
                                  json={"model": "meta-llama/llama-4-scout-17b-16e-instruct", "temperature": 0.3,
                                        "messages": [{"role": "user", "content": content}],
                                        "response_format": {"type": "json_object"}})
                if r.status_code == 200:
                    d = _parse_json(r.json()["choices"][0]["message"]["content"])
                    _note("Groq", "video look")
            except Exception:
                d = None
        if d is None:
            log(f"Couldn't look at the video frames ({str(e)[:120]}); captions use the title and speech only")
            return ""
    if not isinstance(d, dict):
        return ""
    bits = [f"What happens: {d.get('what', '')}", f"Who: {d.get('who', '')}"]
    if str(d.get("from", "")).strip().lower() not in ("", "unknown", "none"):
        bits.append(f"From: {d['from']}")
    if d.get("mood"):
        bits.append(f"Mood: {d['mood']}")
    desc = " | ".join(b for b in bits if not b.endswith(": "))
    log(f"Video look: {desc[:200]}")
    return desc


def _title_ok(title):
    core = re.sub(r"#\w+", "", title or "").strip(" -|:")
    return len(core) >= 12 and len(core.split()) >= 3


def make_captions(client, meta, segments, settings, note, is_short=False, context="", dubbed=True, music_credit="",
                  music_on_ig=True):
    transcript = " ".join(s["en"] for s in segments)[:6000] or "(no speech: write from what is seen in the video)"
    extra = f"\nThe page owner asked for this change: {note}\n" if note else ""
    if meta.get("look"):
        extra += f"\nWHAT IS IN THE VIDEO (from looking at it; base the title and captions on this): {meta['look']}\n"
    title_in = meta["title"]
    if is_generic_title(title_in):
        title_in = "(unknown: the file name says nothing. Ignore it completely; never mention WhatsApp, file names or dates)"
    if context:
        extra += f"\n{context}\n"
    lang = settings.get("caption_language") or "en"
    data = ai_json(client, CAPTIONS_PROMPT.format(
        title=title_in, uploader=meta["uploader"] or "unknown", transcript=transcript, extra=extra,
        lang=CAPTION_LANG.get(lang, CAPTION_LANG["en"]),
        fmt="YouTube Short / vertical Reel (under 3 minutes)" if is_short else "regular YouTube video",
        short_rules=("This is a YouTube Short: keep the title short and punchy (under 60 characters) and include "
                     "#Shorts in the description hashtags." if is_short else
                     "This is a regular YouTube video: the title can be descriptive."),
        title_max=60 if is_short else 90,
        style_examples=(f"- Match the tone and style of these captions the page owner wrote themselves "
                        f"(style only; don't copy their topics):\n{settings['caption_style'][:1500]}\n"
                        if (settings.get("caption_style") or "").strip() else ""),
        about=("posts Urdu-dubbed versions of videos for viewers in Pakistan and the Urdu-speaking world" if dubbed
               else "posts entertaining videos for viewers in Pakistan and worldwide"),
        urdu_rule=('Mention naturally that this is in Urdu (e.g. "in Urdu", "Urdu dubbed"), because people search for that.'
                   if dubbed else "Do NOT say the video is dubbed or in Urdu; describe it as it is.")), "captions")
    if not isinstance(data, dict):
        data = {}
    tags = data.get("yt_tags") or []
    if isinstance(tags, str):
        tags = [t.strip() for t in tags.split(",")]
    yt_desc = str(data.get("yt_description", "")).strip()
    ig = str(data.get("ig_caption", "")).strip()

    title = str(data.get("yt_title", "")).strip()
    if not _title_ok(title):                      # one word / only hashtags: ask once more for a proper title
        try:
            again = ai_json(client, "Write ONE YouTube title (3-9 words, under 60 characters, no hashtags) for this video. "
                                    f"Video: {meta.get('look') or title_in}. Spoken: {transcript[:500]}. {context[:400]} "
                                    'Return ONLY JSON: {"yt_title": "..."}', "title")
            t2 = str((again or {}).get("yt_title", "")).strip() if isinstance(again, dict) else ""
            if _title_ok(t2):
                title = t2
        except Exception:
            pass
    if not _title_ok(title):
        first = re.sub(r"#\w+", "", ig.split("\n")[0] if ig else "").strip()
        title = first[:70] if len(first) >= 12 else (title if title.strip() else meta["title"])
    if is_short:
        if "#shorts" not in title.lower() and len(title) <= 91:
            title = f"{title} #Shorts"
        if "#shorts" not in yt_desc.lower():
            yt_desc = (yt_desc + " #Shorts").strip()
        if "shorts" not in [str(t).strip().lower().lstrip("#") for t in tags]:
            tags = list(tags) + ["shorts"]

    credit = ""
    if settings.get("credit_original") and meta["uploader"]:
        credit = (f"🎬 Original: {meta['uploader']}" if lang == "en"
                  else f"🎬 اصل ویڈیو / Original: {meta['uploader']}")
    footer = (settings.get("caption_footer") or "").strip()
    music_line = f"🎵 Music: {music_credit}" if music_credit else ""
    yt_tail = [x for x in [credit + (f"\n{meta['webpage_url']}" if credit and meta.get("webpage_url") else ""),
                           music_line, footer] if x]
    ig_tail = [x for x in [credit, music_line if music_on_ig else "", footer] if x]
    if yt_tail:
        yt_desc = (yt_desc + "\n\n" + "\n".join(yt_tail)).strip()
    if ig_tail:
        ig = (ig + "\n\n" + "\n".join(ig_tail)).strip()

    return {
        "yt_title": title[:100],
        "yt_description": yt_desc,
        "yt_tags": ", ".join(str(t).strip().lstrip("#") for t in tags if str(t).strip()),
        "ig_caption": ig[:2200],
        "hook": re.sub(r"[#@]\w+", "", str(data.get("hook", ""))).strip()[:60],
        "keywords": [str(k).strip() for k in (data.get("keywords") or []) if str(k).strip()][:10]
                    if isinstance(data.get("keywords"), list) else [],
        "virality": max(0, min(99, int(float(data.get("score") or 0)))) if str(data.get("score") or "").replace(".", "", 1).isdigit() else None,
        "virality_tip": str(data.get("tip") or "").strip()[:300],
    }


# ---------------------------------------------------------------- dub script (adapted, not word-for-word)
CHARS_PER_SEC = 12.0     # how much Urdu the voice says per second at a natural pace

DUB_PROMPT_CHARACTERS = """You are a professional Pakistani dubbing writer. Rewrite these lines as an Urdu DUB SCRIPT
for a Pakistani audience. This is not a translation exercise: write what a good Pakistani dubbing artist or
YouTuber would actually SAY.

Video: {title}
{extra}
Story notes (who is who, tone, terms; follow them):
{notes}

Style rules:
{style_rules}
- Keep the meaning, attitude, emotion and jokes. Adapt jokes and idioms to Pakistani equivalents. Insults stay clean but punchy.
- Keep character names, attack names and catchphrases (e.g. Kamehameha, Final Flash), but WRITE THEM IN URDU SCRIPT
  the way they sound: "Steve Rogers" -> "اسٹیو راجرز", "Avengers" -> "ایوینجرز", "Thanos" -> "تھانوس",
  "Kamehameha" -> "کامے ہامے ہا", "plan" -> "پلان".
- NEVER use English letters anywhere in "ur": the Urdu voice cannot read mixed English and Urdu letters.
- Short shouts stay short ("Kya?!", "Nahin!", "Ruko!", "Chalo!"). Write sounds and exclamations in Urdu script
  ("Uh-oh" -> "اوہو", "Wow" -> "واہ", "Hmm" -> "ہمم"), never as English letters.
- Urdu verbs and adjectives follow gender: a woman says "main gayi / thak gayi hoon", a man "main gaya". Match the
  speaker's gender AND the gender of who they talk about or to. Use the genders in the story notes.
- Every line must sound like it was first written in Urdu. If a native Pakistani wouldn't say it that way, rewrite it.
- LENGTH IS CRITICAL: each line has a time limit; never go over its "max" characters. Shorter is better than longer.
- Write in Urdu script.

For every line also say who speaks:
- "spk": a letter for the character (A, B, C...). The same character always gets the same letter, across all lines.
- "g": "m" (man), "f" (woman) or "c" (child / small high voice).
- "emo": one of neutral, happy, excited, angry, shouting, sad, scared, whisper, sarcastic, calm.

Return ONLY JSON: {{"lines": [{{"i": 1, "ur": "...", "spk": "A", "g": "m", "emo": "angry"}}]}} with one item per input line.

Lines (i | seconds | max characters | English):
{lines}"""

DUB_PROMPT_NARRATOR = """You are a popular Pakistani storytelling/recap YouTuber. Write an Urdu NARRATION over this video,
in your own words, like the best Urdu recap channels: tell the viewer what is happening and why it matters,
add short reactions and commentary ("aur yahan se kahani palat jaati hai...", "socho zara...", "ab dekho kya hota hai").
This must feel like YOUR content, not a translation of the dialogue.

Video: {title}
{extra}
Story notes: {notes}

Rules:
{style_rules}
- Warm and engaging, never bookish or formal. Normal English words are fine.
- Third person ("Goku ab apni poori power laga deta hai"), present tense, short sentences.
- One narration line per input line, written for that moment. LENGTH IS CRITICAL: never go over its "max" characters.
- Leave "ur" EMPTY ("") for 1-3 iconic moments where viewers should hear the original line (a famous shout, attack name or punchline).
- Keep names and attack names, but write them in Urdu script the way they sound ("Goku" -> "گوکو", "Avengers" -> "ایوینجرز").
  NEVER use English letters: the Urdu voice cannot read them.

Return ONLY JSON: {{"lines": [{{"i": 1, "ur": "...", "emo": "excited"}}]}} with one item per input line.
"emo" is one of neutral, happy, excited, angry, sad, scared, whisper, sarcastic, calm (the narrator's tone).

Lines (i | seconds | max characters | what is said in the original):
{lines}"""


URDU_STYLES = {
    "casual": """- Everyday spoken Urdu (bol-chaal), the way people talk in Karachi/Lahore. NEVER bookish, formal or news-style Urdu
  (avoid words like "nihayat", "lihaza", "bilkul durust", "is amr", "mohtaram").
- Use the English words Pakistanis normally mix in (power, level, fight, plan, sorry, okay, please, seriously, boss).
- "tum"/"tu" between friends, rivals and enemies; "aap" only for real respect.""",
    "drama": """- Clean, natural standard Urdu like Pakistani TV dramas and the classic Urdu-dubbed cartoons on Pakistani TV:
  correct and expressive, but still SPOKEN, never newspaper or bookish. Only a few English words.
- "aap" for elders and respect, "tum" between friends and rivals.""",
    "mixed": """- Urdu mixed with a lot of everyday English, the way young Pakistanis talk online ("Bro ye literally impossible hai",
  "Scene hi khatam ho gaya"). Keep the sentence grammar Urdu.
- "tum"/"tu" mostly; "aap" only for real respect.""",
}

NOTES_PROMPT = """Read this video's dialogue and prepare STORY NOTES for an Urdu dubbing writer.
Video: {title}
{look}
Return ONLY JSON:
{{"summary": "2-3 sentences: what happens",
  "genre_tone": "e.g. anime action, comedy, drama, documentary; the mood",
  "characters": [{{"name": "...", "gender": "male/female/child", "speaks_like": "e.g. arrogant villain, calm teacher, hyper kid"}}],
  "relationships": "who are friends / enemies / family, so the writer picks tum / aap / tu correctly",
  "terms": [{{"en": "a name, attack, place or special word", "ur": "how it is written in URDU SCRIPT in the dub, the way it sounds (e.g. Avengers = ایوینجرز)"}}]}}

Dialogue (English, with times):
{dialogue}"""

REVIEW_PROMPT = """You are the senior editor of a Pakistani dubbing studio. Below is an Urdu dub script draft.
Fix every line that sounds translated, unnatural, too formal (for the chosen style), has the wrong gender
(verbs/adjectives must match the speaker's gender and the gender of who they talk about), uses the wrong tum/aap/tu,
loses the joke or the emotion, or is longer than its max characters. Keep lines that are already good EXACTLY as they are.
Keep names and terms consistent with the story notes.

Style:
{style_rules}

Story notes: {notes}

Return ONLY JSON: {{"lines": [{{"i": 1, "ur": "..."}}]}} with ONLY the lines you changed (an empty list if all are good).

Script (i | speaker | gender | max characters | English | Urdu draft):
{lines}"""


def story_notes(client, segments, title, look=""):
    """One look at the whole dialogue first: plot, characters with genders, relationships, terms."""
    dialogue = "\n".join(f"[{sg['start']:.0f}s] {sg.get('en') or sg.get('ur')}" for sg in segments)[:12000]
    try:
        d = ai_json(client, NOTES_PROMPT.format(title=title, look=f"What is seen: {look}" if look else "",
                                                dialogue=dialogue), "story notes")
    except Exception as e:
        log(f"Story notes skipped ({str(e)[:120]})")
        return ""
    if not isinstance(d, dict):
        return ""
    parts = [f"Summary: {d.get('summary', '')}", f"Genre/tone: {d.get('genre_tone', '')}"]
    chars = d.get("characters") or []
    if isinstance(chars, list) and chars:
        parts.append("Characters: " + "; ".join(
            f"{c.get('name', '?')} ({c.get('gender', '?')}, {c.get('speaks_like', '')})" for c in chars if isinstance(c, dict)))
    if d.get("relationships"):
        parts.append(f"Relationships: {d['relationships']}")
    terms = d.get("terms") or []
    if isinstance(terms, list) and terms:
        parts.append("Terms: " + "; ".join(f"{t.get('en')} = {t.get('ur')}" for t in terms if isinstance(t, dict)))
    notes = "\n".join(parts)
    log("Story notes: " + notes[:200].replace("\n", " | "))
    return notes


def review_script(client, segments, duration, notes, style_rules):
    """Second pass by an 'editor': fix literal, unnatural or wrong-gender lines."""
    changed = 0
    for k in range(0, len(segments), 60):
        batch = segments[k:k + 60]
        rows = []
        for n, sg in enumerate(batch):
            if not sg.get("ur"):
                continue
            nxt = segments[k + n + 1]["start"] if k + n + 1 < len(segments) else duration
            mx = max(6, int(max(0.6, min(nxt, sg["end"] + 1.2) - sg["start"]) * CHARS_PER_SEC))
            g = {"m": "man", "f": "woman", "c": "child"}.get(sg.get("g"), "?")
            rows.append(f"{n + 1} | {sg.get('spk', '?')} | {g} | max {mx} | {sg.get('en', '')} | {sg['ur']}")
        if not rows:
            continue
        try:
            d = ai_json(client, REVIEW_PROMPT.format(style_rules=style_rules, notes=notes or "(none)", lines="\n".join(rows)),
                        "script review")
        except Exception as e:
            log(f"Script review skipped ({str(e)[:120]})")
            continue
        items = d.get("lines", []) if isinstance(d, dict) else (d if isinstance(d, list) else [])
        for it in items:
            try:
                i = int(it.get("i")) - 1
                ur = str(it.get("ur", "")).strip()
            except Exception:
                continue
            if 0 <= i < len(batch) and ur and batch[i].get("ur") and ur != batch[i]["ur"]:
                batch[i]["ur"] = ur
                changed += 1
    log(f"Script review: {changed} lines improved")
    return segments


def adapt_script(client, segments, duration, title, style, note, settings=None, look=""):
    """Rewrite the Urdu lines as a natural, time-fitted dub script and tag speaker / gender / emotion."""
    if not segments:
        return segments
    extra = f"The page owner asked: {note}" if note else ""
    prompt_t = DUB_PROMPT_NARRATOR if style == "narrator" else DUB_PROMPT_CHARACTERS
    style_rules = URDU_STYLES.get((settings or {}).get("urdu_style") or "casual", URDU_STYLES["casual"])
    notes = story_notes(client, segments, title, look)
    for k in range(0, len(segments), 50):
        batch = segments[k:k + 50]
        rows = []
        for n, sg in enumerate(batch):
            nxt = segments[k + n + 1]["start"] if k + n + 1 < len(segments) else duration
            slot = max(0.6, min(nxt, sg["end"] + 1.2) - sg["start"])   # it may run a little into the pause after
            sg["_max"] = max(6, int(slot * CHARS_PER_SEC))
            rows.append(f"{n + 1} | {slot:.1f}s | max {sg['_max']} | {sg['en'] or sg['ur']}")
        try:
            data = ai_json(client, prompt_t.format(title=title, extra=extra, lines="\n".join(rows),
                                                   notes=notes or "(none)", style_rules=style_rules), "dub script")
        except Exception as e:
            log(f"Dub script rewrite failed ({str(e)[:150]}), using the plain translation")
            continue
        items = data.get("lines", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
        by_i = {}
        for pos, it in enumerate(items):
            if isinstance(it, dict):
                try:
                    by_i[int(it.get("i", pos + 1))] = it
                except (TypeError, ValueError):
                    pass
        for n, sg in enumerate(batch):
            it = by_i.get(n + 1)
            if not it:
                continue
            ur = str(it.get("ur", "")).strip()
            if ur or style == "narrator":
                sg["ur"] = ur
            sg["spk"] = "N" if style == "narrator" else (str(it.get("spk") or "A").strip()[:3].upper() or "A")
            sg["g"] = str(it.get("g") or "m").strip().lower()[:1]
            sg["emo"] = str(it.get("emo") or "neutral").strip().lower()
    for sg in segments:
        sg.pop("_max", None)
    if style != "narrator" and any(sg.get("ur") for sg in segments):
        segments = review_script(client, segments, duration, notes, style_rules)
    return segments


# ---------------------------------------------------------------- Urdu voices
URDU_VOICES = {"m": ["ur-PK-AsadNeural", "ur-IN-SalmanNeural"], "f": ["ur-PK-UzmaNeural", "ur-IN-GulNeural"]}
# rate %, pitch Hz, volume %  (edge-tts prosody per emotion)
EMOTION_PROSODY = {      # gentle: stronger changes make the voice sound bent and unnatural
    "neutral": (0, 0, 0), "calm": (-4, -1, -3), "happy": (3, 2, 3), "excited": (5, 3, 6),
    "angry": (3, -2, 8), "shouting": (4, 1, 14), "sad": (-6, -3, -6), "scared": (4, 3, -3),
    "whisper": (-4, -1, -20), "sarcastic": (-2, 1, 0),
}
PITCH_VARIANTS = [0, -8, 9, -14, 14]
MAX_TTS_RATE = 30            # % faster at most when a line has to fit its time (more sounds rushed)


def assign_voices(segments, settings):
    """One consistent voice per character: (voice, base pitch Hz). Different characters sound different."""
    main = settings.get("voice") or "ur-PK-AsadNeural"
    female = settings.get("voice_female") or "ur-PK-UzmaNeural"
    order = {"m": [main] + [v for v in URDU_VOICES["m"] if v != main],
             "f": [female] + [v for v in URDU_VOICES["f"] if v != female]}
    if main in URDU_VOICES["f"]:
        order["m"] = URDU_VOICES["m"]
    used = {"m": 0, "f": 0, "c": 0}
    voices = {}
    for sg in segments:
        spk = sg.get("spk") or "A"
        if spk in voices:
            continue
        if spk == "N":                                   # narrator: the voice chosen in Settings
            voices[spk] = (main, 0)
            continue
        g = sg.get("g") if sg.get("g") in ("m", "f", "c") else "m"
        n = used[g]
        used[g] += 1
        if g == "c":
            voices[spk] = (order["f"][n % 2], 22 + 6 * (n // 2))
        else:
            lst = order[g]
            voices[spk] = (lst[n % len(lst)], PITCH_VARIANTS[(n // len(lst)) % len(PITCH_VARIANTS)])
    return voices


def _fmt_prosody(rate, pitch, vol):
    return f"{int(rate):+d}%", f"{int(pitch):+d}Hz", f"{int(max(-90, min(90, vol))):+d}%"


ROMAN_FIX_PROMPT = """These Urdu dub lines contain English letters (Roman Urdu, English words or names). Rewrite each one
COMPLETELY in URDU SCRIPT so an Urdu text-to-speech voice can read it smoothly. Keep the meaning and the casual tone.
Write names and English words the way they sound in Urdu script: "Steve Rogers" -> "اسٹیو راجرز", "Avengers" -> "ایوینجرز",
"plan" -> "پلان". Sounds: "Uh-oh" -> "اوہو", "Wow" -> "واہ". The result must contain NO English letters at all.
Return ONLY JSON: {{"lines": [{{"i": 1, "ur": "..."}}]}}

Lines:
{lines}"""


def _is_roman(t):
    """True when a line has English letters in it: the Urdu voice stumbles over mixed scripts."""
    return len(re.findall(r"[A-Za-z]", t or "")) >= 2


def fix_roman_lines(client, segments):
    """Convert Roman-Urdu / English lines to Urdu script before they are spoken (also fixes old saved scripts)."""
    bad = [(k, sg) for k, sg in enumerate(segments) if sg.get("ur") and _is_roman(sg["ur"])]
    if not bad or client is None:
        return segments
    rows = "\n".join(f"{n + 1} | {sg['ur']}" for n, (_, sg) in enumerate(bad))
    try:
        d = ai_json(client, ROMAN_FIX_PROMPT.format(lines=rows), "Urdu script fix")
        items = d.get("lines", []) if isinstance(d, dict) else []
        fixed = 0
        for it in items:
            try:
                n = int(it.get("i")) - 1
                ur = str(it.get("ur", "")).strip()
            except Exception:
                continue
            if 0 <= n < len(bad) and ur and not _is_roman(ur):
                bad[n][1]["ur"] = ur
                fixed += 1
        log(f"Converted {fixed} of {len(bad)} lines from English letters to Urdu script")
    except Exception as e:
        log(f"Couldn't convert lines written in English letters ({str(e)[:120]})")
    return segments


def clean_tts_text(t):
    """Make a line safe for the voice: drop symbols it can't say; '' if nothing speakable is left."""
    t = re.sub(r"[\*_#~`<>\[\]{}|^=+]", " ", str(t or ""))
    t = re.sub(r"\s+", " ", t).strip()
    return t if re.search(r"\w", t) else ""


async def _tts_one(text, voice, rate, pitch, vol, out, attempts=4):
    import edge_tts
    r, p, v = _fmt_prosody(rate, pitch, vol)
    for attempt in range(attempts):
        try:
            await edge_tts.Communicate(text, voice, rate=r, pitch=p, volume=v).save(str(out))
            if out.exists() and out.stat().st_size > 0:
                return
        except Exception as e:
            log(f"TTS retry: {e}")
            await asyncio.sleep(3 * (attempt + 1))
    raise RuntimeError(f"Urdu voice failed for: {text[:40]}")


def audio_len(path):
    return len(decode_pcm(path)) / SR


async def _tts_all(segments, voices, duration, work):
    """Speak every line with its character's voice and emotion; re-speak faster (naturally) if it doesn't fit."""
    sem = asyncio.Semaphore(4)

    async def one(i, sg):
        voice, base_pitch = voices.get(sg.get("spk") or "A", (voices.get("A") or ("ur-PK-AsadNeural", 0)))
        rate, dp, vol = EMOTION_PROSODY.get(sg.get("emo") or "neutral", (0, 0, 0))
        out = work / f"tts{i}.mp3"
        nxt = segments[i + 1]["start"] if i + 1 < len(segments) else duration
        slot = max(0.5, min(nxt, sg["end"] + 1.2) - sg["start"])
        text = clean_tts_text(sg["ur"])
        if not text:                                   # only punctuation / symbols: nothing to say
            sg["ur"] = ""
            return
        async with sem:
            # One line that can't be voiced must never stop the whole video:
            # try this voice, then another Urdu voice, then plain settings; if all fail, keep the original voice there
            tries = [(voice, rate, base_pitch + dp, vol)]
            alt = {"ur-PK-AsadNeural": "ur-IN-SalmanNeural", "ur-IN-SalmanNeural": "ur-PK-AsadNeural",
                   "ur-PK-UzmaNeural": "ur-IN-GulNeural", "ur-IN-GulNeural": "ur-PK-UzmaNeural"}.get(voice)
            if alt:
                tries.append((alt, rate, dp, vol))
            tries.append((voice, 0, 0, 0))
            if len(re.findall(r"[A-Za-z]", text)) > 2 * len(re.findall(r"[\u0600-\u06FF]", text)):
                # still mostly English letters: an Indian-English voice can read Roman Urdu acceptably
                g = "f" if voice in ("ur-PK-UzmaNeural", "ur-IN-GulNeural") else "m"
                tries.append(("en-IN-NeerjaNeural" if g == "f" else "en-IN-PrabhatNeural", rate, 0, vol))
            ok = False
            for v_, r_, p_, vol_ in tries:
                try:
                    await _tts_one(text, v_, r_, p_, vol_, out, attempts=2)
                    voice, rate, base_pitch, dp, vol = v_, r_, p_, 0, vol_
                    ok = True
                    break
                except Exception:
                    continue
            if not ok:
                log(f"Skipped one line the Urdu voice couldn't say ({sg['ur'][:40]!r}); the original voice stays there")
                sg["ur"] = ""
                return
            length = await asyncio.to_thread(audio_len, out)
            if length > slot * 1.03 and rate < MAX_TTS_RATE:
                need = (100 + rate) * length / slot - 100
                rate2 = int(min(MAX_TTS_RATE, need + 3))
                if rate2 > rate:
                    try:
                        await _tts_one(text, voice, rate2, base_pitch + dp, vol, out, attempts=2)
                    except Exception:
                        await _tts_one(text, voice, rate, base_pitch + dp, vol, out, attempts=2)
        sg["_slot"] = slot

    await asyncio.gather(*(one(i, sg) for i, sg in enumerate(segments) if sg["ur"]))


def decode_pcm(path, tempo=1.0):
    filters = []
    t = tempo
    while t > 2.0:
        filters.append("atempo=2.0")
        t /= 2.0
    if abs(t - 1.0) > 0.01:
        filters.append(f"atempo={t:.3f}")
    cmd = ["ffmpeg", "-v", "error", "-i", str(path)]
    if filters:
        cmd += ["-filter:a", ",".join(filters)]
    cmd += ["-f", "s16le", "-ac", "1", "-ar", str(SR), "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def write_wav(path, pcm, sr=SR):
    import wave
    pcm = np.clip(pcm, -1, 1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((pcm * 32767).astype(np.int16).tobytes())


# ---------------------------------------------------------------- voice matching (OpenVoice V2, MIT licence)
_VC = None


def get_voice_converter():
    """Loads OpenVoice V2 (via coqui-tts) once. Returns None if it isn't available."""
    global _VC
    if _VC is None:
        try:
            from TTS.api import TTS
            _VC = TTS("voice_conversion_models/multilingual/multi-dataset/openvoice_v2")
            log("Voice matching ready (OpenVoice V2)")
        except Exception as e:
            log(f"Voice matching not available ({str(e)[:200]}); using normal Urdu voices")
            _VC = False
    return _VC or None


def match_voices(segments, vocals_wav, work, music_wav=None):
    """Make each character's Urdu lines sound like that character's original voice."""
    vc = get_voice_converter()
    if not vc or vocals_wav is None:
        return 0
    vocals = decode_pcm(vocals_wav)
    music = None
    if music_wav is not None:
        try:
            music = decode_pcm(music_wav)
        except Exception:
            music = None
    refs = {}
    for sg in segments:
        spk = sg.get("spk")
        if not spk or spk == "N":
            continue
        a, b = int(sg["start"] * SR), int(min(sg["end"], sg["start"] + 8) * SR)
        piece = vocals[a:b]
        if not piece.size:
            continue
        v_rms = float(np.sqrt(np.mean(piece ** 2)))
        m_rms = float(np.sqrt(np.mean(music[a:b] ** 2))) if music is not None and music[a:b].size else 0.0
        # only copy a voice from clean speech: loud enough, and clearly louder than the music behind it
        if v_rms > 0.02 and (music is None or v_rms > 2.0 * m_rms):
            refs.setdefault(spk, []).append(piece)
    done = 0
    for spk, pieces in refs.items():
        ref = np.concatenate(pieces)[: SR * 25]
        if len(ref) < SR * 3:                    # under 3 seconds of clean voice: not enough to copy reliably
            continue
        peak = float(np.max(np.abs(ref))) or 1.0
        ref_path = work / f"ref_{spk}.wav"
        write_wav(ref_path, ref * (0.9 / peak))
        for i, sg in enumerate(segments):
            src = work / f"tts{i}.mp3"
            if sg.get("spk") != spk or not sg["ur"] or not src.exists():
                continue
            out = work / f"vc{i}.wav"
            try:
                vc.voice_conversion_to_file(source_wav=str(src), target_wav=str(ref_path), file_path=str(out))
                pcm = decode_pcm(out)
                rms = float(np.sqrt(np.mean(pcm ** 2))) if pcm.size else 0
                if pcm.size and np.isfinite(rms) and rms > 0.005:
                    sg["_vc"] = out
                    done += 1
            except Exception as e:
                log(f"Voice matching skipped a line: {str(e)[:120]}")
    return done


# ---------------------------------------------------------------- build the dub track
TTS_BASE_PITCH = {"ur-PK-AsadNeural": 120, "ur-IN-SalmanNeural": 115, "ur-PK-UzmaNeural": 215, "ur-IN-GulNeural": 220}


def match_pitch(voices, segments, vocals_wav):
    """Move each character's Urdu voice towards the original actor's pitch (deeper / higher), within limits."""
    try:
        vocals = decode_pcm(vocals_wav)
    except Exception:
        return voices
    out = dict(voices)
    for spk, (voice, base) in voices.items():
        if spk == "N":
            continue
        pieces = [vocals[int(sg["start"] * SR):int(sg["end"] * SR)] for sg in segments if sg.get("spk") == spk]
        f0 = _median_pitch(np.concatenate(pieces)) if pieces else None
        if not f0:
            continue
        target = TTS_BASE_PITCH.get(voice, 150)
        shift = int(max(-12, min(12, (f0 - target) * 0.4)))      # a gentle nudge only: big shifts sound robotic
        out[spk] = (voice, base + shift)
        log(f"Voice for {spk}: original {f0:.0f} Hz, Urdu voice {target} Hz, pitch {shift:+d} Hz")
    return out


def build_dub(segments, settings, duration, work, vocals_wav=None, style="characters", music_wav=None):
    voices = assign_voices(segments, settings)
    if vocals_wav is not None and style != "narrator":
        voices = match_pitch(voices, segments, vocals_wav)
    asyncio.run(_tts_all(segments, voices, duration, work))
    if style != "narrator" and settings.get("voice_match", True) and vocals_wav is not None:
        n = match_voices(segments, vocals_wav, work, music_wav)
        log(f"Voice matching: {n} lines now sound like the original characters")

    track = np.zeros(int((duration + 30) * SR), dtype=np.float32)
    spoken = np.zeros_like(track, dtype=bool)          # where the Urdu voice is talking
    cursor = 0.0
    for i, s in enumerate(segments):
        p = s.get("_vc") or (work / f"tts{i}.mp3")
        if not s["ur"] or not Path(p).exists():
            continue
        pcm = decode_pcm(p)
        length = len(pcm) / SR
        start = max(s["start"], cursor)
        nxt = segments[i + 1]["start"] if i + 1 < len(segments) else duration + 5
        slot = max(0.4, nxt - start)
        if length > slot * 1.02:                       # still too long: small extra speed-up, then allow a slight overlap
            tempo = min(1.2, length / slot)
            pcm = decode_pcm(p, tempo)
            length = len(pcm) / SR
        fade = min(len(pcm) // 4, int(0.015 * SR))
        if fade > 0:
            pcm[:fade] *= np.linspace(0, 1, fade)
            pcm[-fade:] *= np.linspace(1, 0, fade)
        a = int(start * SR)
        b = min(len(track), a + len(pcm))
        track[a:b] += pcm[: b - a]
        spoken[max(0, int((s["start"] - 0.08) * SR)): min(len(track), max(b, int((s["end"] + 0.08) * SR)))] = True
        cursor = start + length + 0.06

    # Keep the original non-speech voice sounds (shouts, laughs, screams, breaths) where nobody is dubbed.
    # Narrator style: the original voices stay quietly under the narration, and at full volume in the moments left undubbed.
    if vocals_wav is not None:
        try:
            vox = decode_pcm(vocals_wav)[: len(track)]
            gain = np.where(spoken[: len(vox)], 0.12 if style == "narrator" else 0.0,
                            1.0 if style == "narrator" else 0.85).astype(np.float32)
            k = int(0.06 * SR)                                       # smooth the on/off edges
            gain = np.convolve(gain, np.ones(k, dtype=np.float32) / k, mode="same")
            track[: len(vox)] += vox * gain
        except Exception as e:
            log(f"Couldn't keep the original voice sounds: {str(e)[:120]}")

    track = track[: int(max(duration, cursor) * SR)]
    raw = work / "dub_raw.wav"
    write_wav(raw, track / max(1.0, float(np.max(np.abs(track))) / 0.98) if track.size else track)
    # Light polish so it sounds like a studio dub: rumble cut, gentle compression, clarity, steady loudness
    out = work / "dub.wav"
    try:
        run(["ffmpeg", "-y", "-v", "error", "-i", str(raw), "-af",
             "highpass=f=70,acompressor=threshold=-20dB:ratio=3:attack=8:release=180:makeup=2,"
             "equalizer=f=3000:t=q:w=1.2:g=2.5,alimiter=limit=0.95", "-ar", str(SR), str(out)])
    except Exception:
        shutil.copy(raw, out)
    return out


# ---------------------------------------------------------------- remove the original voice
def ensure_demucs():
    try:
        import demucs  # noqa: F401
        return True
    except ImportError:
        log("Installing the voice remover (first time only)")
        cmds = [[sys.executable, "-m", "pip", "install", "-q", "torch", "--index-url",
                 "https://download.pytorch.org/whl/cpu"],
                [sys.executable, "-m", "pip", "install", "-q", "demucs"]]
        for c in cmds:
            if subprocess.run(c).returncode != 0:
                return False
        return True


def remove_voice(src, work):
    """Return a WAV of the original music and sound effects with the voice removed, or None."""
    stems = separate_stems(src, work)
    return stems[1] if stems else None


def separate_stems(src, work):
    """Split the soundtrack into (voices.wav, music_and_effects.wav), or None if it fails."""
    if not ensure_demucs():
        return None
    orig = work / "orig.wav"
    run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn", "-ac", "2", "-ar", "44100", str(orig)])
    log("Removing the original voice (keeps music and effects)")
    r = subprocess.run([sys.executable, "-m", "demucs", "-n", "htdemucs", "--two-stems", "vocals",
                        "-o", str(work / "sep"), "-j", str(max(2, os.cpu_count() or 2)), str(orig)], capture_output=True, text=True)
    base = work / "sep" / "htdemucs" / "orig"
    if r.returncode != 0 or not (base / "no_vocals.wav").exists() or not (base / "vocals.wav").exists():
        log("Voice/music separation failed:", (r.stderr or "")[-500:])
        return None
    return base / "vocals.wav", base / "no_vocals.wav"


# ---------------------------------------------------------------- final video
def write_srt(segments, path):
    lines = []
    n = 0
    for s in segments:
        if not s["en"]:
            continue
        n += 1
        lines += [str(n), f"{fmt_ts(s['start'])} --> {fmt_ts(s['end'])}", s["en"], ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return n > 0


# Encoder settings: (x264 preset, CRF). Lower CRF = better quality; 17 is visually lossless for most videos.
# "medium" gives the same visible quality as "slow" for phone videos at about half the time
QUALITY = {"high": ("medium", 17), "balanced": ("fast", 19), "fast": ("veryfast", 21)}


WM_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def wm_from_settings(settings):
    """Older dashboards only send the plain settings."""
    pos = settings.get("watermark_position") or "center"
    return {"on": settings.get("watermark_mode") == "text", "text": settings.get("watermark_text") or "",
            "pos": "center" if pos == "moving" else pos, "anim": "drift" if pos == "moving" else "still",
            "op": float(settings.get("logo_opacity") or 0.75) * 100, "size": settings.get("watermark_size_pct") or 3.6,
            "hex": "#ffffff", "style": "shadow"}


def wm_filter(wm, w, h):
    """ffmpeg drawtext for your channel name: place, opacity, colour, look and animation."""
    if not wm or not wm.get("on"):
        return None
    text = str(wm.get("text") or "").strip()
    if not text:
        return None
    op = min(1.0, max(0.05, float(wm.get("op") or 35) / 100))
    size = max(16, int(min(w, h) * min(10.0, max(1.5, float(wm.get("size") or 3.6))) / 100))
    m = max(12, int(min(w, h) * 0.04))
    pos, anim = wm.get("pos") or "center", wm.get("anim") or "still"
    spots = {
        "center": ("(w-tw)/2", "(h-th)/2"),
        "upper": ("(w-tw)/2", "h*0.22-th/2"),
        "lower": ("(w-tw)/2", "h*0.84-th/2"),
        "mid-left": (f"{m}", "(h-th)/2"), "mid-right": (f"w-tw-{m}", "(h-th)/2"),
        "top-left": (f"{m}", f"{m}"), "top-right": (f"w-tw-{m}", f"{m}"),
        "bottom-left": (f"{m}", f"h-th-{m}"), "bottom-right": (f"w-tw-{m}", f"h-th-{m}"),
    }
    x, y = spots.get(pos, spots["center"])
    alpha = f"{op:.3f}"
    PI = "3.14159"
    if anim == "breathe":                 # slow fade between 35% and 100% of your opacity
        alpha = f"{op:.3f}*(0.675+0.325*sin(2*{PI}*t/4))"
    elif anim == "float":                 # gentle bob
        y = f"{y}+h*0.018*sin(2*{PI}*t/3.5)"
    elif anim == "drift":                 # wanders around the picture
        x = f"(w-tw)/2+(w-tw)*0.42*sin(t/6.5)"
        y = f"(h-th)/2+(h-th)*0.30*sin(t/9.3+1.2)"
    elif anim == "sweep":                 # glides side to side
        x = f"(w-tw)/2+(w-tw-2*{m})/2*sin(2*{PI}*t/12)"
    elif anim == "hop":                   # fades out, reappears at the next spot, every 6 s
        k = "mod(floor(t/6),4)"
        x = f"if(eq({k},0),{m},if(eq({k},1),w-tw-{m},if(eq({k},2),w-tw-{m},{m})))"
        y = f"if(eq({k},0),h*0.18,if(eq({k},1),h*0.18,if(eq({k},2),h*0.66,h*0.66)))"
        p = "mod(t,6)"
        alpha = f"{op:.3f}*min(1,min({p}/0.6,(6-{p})/0.6))"
    elif anim == "flash":                 # 3 s on, 5 s off, with soft fades
        p = "mod(t,8)"
        alpha = f"{op:.3f}*if(lt({p},3),min(1,min({p}/0.4,(3-{p})/0.4)),0)"
    elif anim == "pulse":                 # softly grows and shrinks (size changes each frame)
        size = f"{size}*(1+0.08*sin(2*{PI}*t/2.5))"
    hexc = str(wm.get("hex") or "#ffffff").lstrip("#")
    hexc = hexc if len(hexc) == 6 and all(c in "0123456789abcdefABCDEF" for c in hexc) else "ffffff"
    dark = "white" if hexc.lower() in ("111111", "000000") else "black"
    style = wm.get("style") or "shadow"
    look = {"shadow": f":shadowcolor={dark}@0.55:shadowx=2:shadowy=2",
            "outline": f":borderw={max(2, int(min(w, h) * 0.003))}:bordercolor={dark}@0.75",
            "box": f":box=1:boxcolor={dark}@{0.4 * op:.2f}:boxborderw={max(8, int(min(w, h) * 0.012))}",
            "plain": ""}.get(style, "")
    txt = text.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\u2019").replace("%", "\\%")
    return (f"drawtext=fontfile={WM_FONT}:text='{txt}':fontsize='{size}':fontcolor=0x{hexc}{look}"
            f":alpha='{alpha}':x='{x}':y='{y}'")


def render(src, info, dub, has_subs, logo, settings, work, music=None, make_vertical=False,
           voices=None, new_music=None, subs_file="subs.srt", progress=False):
    w, h = info["width"] or 1280, info["height"] or 720
    inputs = ["-i", str(src)]
    idx = 1
    dub_idx = logo_idx = music_idx = voices_idx = newmusic_idx = None
    if new_music:
        if voices:
            inputs += ["-i", str(voices)]
            voices_idx = idx
            idx += 1
        inputs += ["-stream_loop", "-1", "-i", str(new_music)]
        newmusic_idx = idx
        idx += 1
    if dub:
        inputs += ["-i", str(dub)]
        dub_idx = idx
        idx += 1
    if dub and music:
        inputs += ["-i", str(music)]
        music_idx = idx
        idx += 1
    if logo:
        inputs += ["-loop", "1", "-i", str(logo)]
        logo_idx = idx
        idx += 1

    fc = []
    v = "[0:v]"
    if make_vertical:
        # 1080x1920: blurred, zoomed copy fills the background, the full video sits in the middle
        fc.append("[0:v]split=2[vbg][vfg]")
        fc.append("[vbg]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,"
                  "gblur=sigma=40,eq=brightness=-0.06:saturation=1.15[vbg2]")
        sharpen = ",unsharp=5:5:0.5:5:5:0.0" if w < 1000 else ""     # gently sharpen upscaled low-res video
        fc.append(f"[vfg]scale=1080:-2:flags=lanczos{sharpen}[vfg2]")
        fc.append("[vbg2][vfg2]overlay=(W-w)/2:(H-h)/2,setsar=1[vv]")
        v = "[vv]"
        w, h = 1080, 1920
    else:
        # Quality boost: bring low-res video up to 1080p (vertical: 1080 wide), optional 1440p for regular videos
        tw = th = None
        if h >= w:
            if w < 1080:
                tw, th = 1080, int(round(h * 1080 / w / 2)) * 2
        else:
            target = 1440 if str(settings.get("upscale_1440")) in ("1", "True", "true") and h < 1440 else 1080
            if h < target:
                tw, th = int(round(w * target / h / 2)) * 2, target
        if tw:
            sharpen = ",unsharp=5:5:0.5:5:5:0.0" if th / max(h, 1) > 1.25 or tw / max(w, 1) > 1.25 else ""
            fc.append(f"{v}scale={tw}:{th}:flags=lanczos{sharpen}[vu]")
            v = "[vu]"
            w, h = tw, th
    if has_subs:
        size = int(settings.get("subtitle_size") or 14)
        align = 6 if settings.get("subtitle_position") == "top" else 2  # SSA numbering: 6 = top centre
        fdir = settings.get("_fontsdir")
        fdo = f":fontsdir={fdir}" if fdir else ""
        style = (f"FontName={settings.get('_capfont') if fdir else 'DejaVu Sans'},Fontsize={size},PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,"
                 f"BackColour=&H80000000,BorderStyle=1,Outline=2,Shadow=0,MarginV=28,Alignment={align}")
        if subs_file.endswith(".ass"):          # reel captions carry their own styling
            fc.append(f"{v}subtitles={subs_file}{fdo}[vs]")
        else:
            fc.append(f"{v}subtitles=subs.srt{fdo}:force_style='{style}'[vs]")
        v = "[vs]"
    if progress and info["duration"] > 3:      # thin progress bar along the bottom
        fc.append(f"{v}drawbox=x=0:y=ih-10:w='iw*t/{info['duration']:.3f}':h=10:color=0x7C5CFF@0.95:t=fill[vp]")
        v = "[vp]"
    if logo_idx is not None:
        lw = max(24, int(w * float(settings.get("logo_size_pct") or 12) / 100)) // 2 * 2
        op = min(1.0, max(0.1, float(settings.get("logo_opacity") or 0.9)))
        m = max(10, int(min(w, h) * 0.03))
        pos = settings.get("logo_position") or "top-right"
        x = f"{m}" if "left" in pos else f"W-w-{m}"
        y = f"{m}" if "top" in pos else f"H-h-{m}"
        fc.append(f"[{logo_idx}:v]scale={lw}:-1:flags=lanczos,format=rgba,colorchannelmixer=aa={op:.2f}[lg]")
        fc.append(f"{v}[lg]overlay={x}:{y}:shortest=1[vl]")
        v = "[vl]"
    # Your channel name as text (e.g. "@YourChannel"), still or animated
    wmf = wm_filter(settings.get("_wm") or wm_from_settings(settings), w, h)
    if wmf:
        fc.append(f"{v}{wmf}[vw]")
        v = "[vw]"
    if v == "[0:v]":
        fc.append("[0:v]null[vout]")
    else:
        fc[-1] = fc[-1].rsplit("[", 1)[0] + "[vout]"

    bg = float(settings.get("bg_volume") or 0)
    dur = info["duration"]
    if newmusic_idx is not None:
        nv = min(1.0, max(0.05, float(settings.get("new_music_volume") or 0.3)))
        fade = f",afade=t=in:d=1,afade=t=out:st={max(0.0, dur - 2.5):.2f}:d=2.5" if dur > 6 else ""
        fc.append(f"[{newmusic_idx}:a]atrim=0:{dur:.3f},asetpts=PTS-STARTPTS,volume={nv if voices_idx is not None else 0.9:.3f}{fade}[nm]")
        if voices_idx is not None:
            # the new music dips a little whenever someone speaks, so the dialogue stays clear
            fmt = "aformat=sample_rates=48000:channel_layouts=stereo"
            fc.append(f"[{voices_idx}:a]{fmt},volume=1.15,asplit=2[vo][vk]")
            fc.append(f"[nm]{fmt}[nmf]")
            fc.append("[nmf][vk]sidechaincompress=threshold=0.12:ratio=2:attack=60:release=900:makeup=1[nmd]")
            fc.append("[vo][nmd]amix=inputs=2:duration=first:normalize=0[aout]")
        else:
            fc.append("[nm]anull[aout]")
        amap = "[aout]"
    elif music_idx is not None:
        mv = min(1.0, max(0.05, float(settings.get("music_volume") or 0.5)))
        # The music & effects dip a little whenever the Urdu voice speaks (like a real dub mix)
        fmt = "aformat=sample_rates=48000:channel_layouts=stereo"
        fc.append(f"[{music_idx}:a]{fmt},volume={mv:.3f}[bg]")
        fc.append(f"[{dub_idx}:a]{fmt},asplit=2[dv][dk]")
        fc.append("[bg][dk]sidechaincompress=threshold=0.12:ratio=2:attack=60:release=900:makeup=1[bgd]")
        fc.append("[bgd][dv]amix=inputs=2:duration=first:normalize=0[aout]")
        amap = "[aout]"
    elif dub_idx is not None and settings.get("bg_mode") == "faint" and info["has_audio"] and bg > 0:
        fc.append(f"[0:a]volume={bg:.3f}[bg]")
        fc.append(f"[bg][{dub_idx}:a]amix=inputs=2:duration=first:normalize=0[aout]")
        amap = "[aout]"
    elif dub_idx is not None:
        fc.append(f"[{dub_idx}:a]apad[aout]")
        amap = "[aout]"
    elif info["has_audio"]:
        amap = "0:a"
    else:
        amap = None

    out = work / "final.mp4"
    cmd = ["ffmpeg", "-y", "-v", "error"] + inputs + ["-filter_complex", ";".join(fc), "-map", "[vout]"]
    if amap:
        cmd += ["-map", amap, "-c:a", "aac", "-b:a", "256k", "-ar", "48000"]
    preset, crf = QUALITY.get(settings.get("video_quality") or "high", QUALITY["high"])
    # Ceiling so grainy footage doesn't make huge files (above YouTube's recommended upload bitrates)
    maxrate = 24 if min(w, h) > 1080 else 16
    cmd += ["-t", f"{info['duration']:.3f}", "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
            "-maxrate", f"{maxrate}M", "-bufsize", f"{maxrate * 2}M",
            "-profile:v", "high", "-pix_fmt", "yuv420p", "-fpsmax", "60", "-movflags", "+faststart", "final.mp4"]
    run(cmd, cwd=work)

    thumb = work / "thumb.jpg"
    run(["ffmpeg", "-y", "-v", "error", "-ss", f"{min(2.0, info['duration'] / 3):.2f}", "-i", "final.mp4",
         "-frames:v", "1", "-vf", "scale=480:-2", "thumb.jpg"], cwd=work)
    return out, thumb


# ---------------------------------------------------------------- one job
# ---------------------------------------------------------------- sources (downloaded once per run)
RUN_DIR = None
SOURCE_CACHE = {}


def get_source(job):
    """Download the job's video once per run; clips of the same episode reuse it."""
    url = job["url"]
    if url in SOURCE_CACHE and SOURCE_CACHE[url][0].exists():
        return SOURCE_CACHE[url]
    d = Path(tempfile.mkdtemp(prefix="src_", dir=RUN_DIR))
    uploads_prefix = API_URL + "/storage/uploads/"
    if url.startswith(uploads_prefix):
        # A file uploaded through the dashboard
        dest = d / ("source" + (Path(url).suffix or ".mp4"))
        with requests.get(url, stream=True, timeout=120, headers={"User-Agent": "urdu-studio-worker"}) as r:
            if r.status_code == 404:
                raise RuntimeError("The uploaded file is no longer on the server (it is removed 14 days after "
                                   "upload or once everything is published). Upload it again.")
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_content(1024 * 1024):
                    f.write(chunk)
        meta = {"title": job.get("source_title") or "Video", "uploader": job.get("source_uploader") or "",
                "description": "", "webpage_url": ""}
    else:
        dest, meta = download(url, d)
        if job.get("source_title") and job.get("kind") == "clip":
            meta["title"] = job["source_title"]
    SOURCE_CACHE[url] = (dest, meta)
    return dest, meta


def segments_in(segments, start, end):
    """Segments overlapping [start, end], with times shifted so the clip starts at 0."""
    out = []
    for sg in segments:
        if sg["end"] <= start or sg["start"] >= end:
            continue
        out.append({"start": max(0.0, sg["start"] - start), "end": min(end, sg["end"]) - start,
                    "en": sg["en"], "ur": sg["ur"]})
    return out


def extract_audio(src, work):
    audio = work / "audio.mp3"
    run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000", "-b:a", "64k", str(audio)])
    return audio


# ---------------------------------------------------------------- episode -> clips
PICK_PROMPT = """You are a short-form video editor. Below is the numbered transcript of a full episode
({duration:.0f} seconds long). Pick the best moments to post as separate YouTube Shorts / Instagram Reels.

Each clip must:
- be a complete, self-contained moment that makes sense on its own (setup + payoff, a joke, a reveal, a fight, an emotional beat)
- open with a strong hook in its first line
- be between {cmin} and {cmax} seconds long (use the timestamps)
- start at the beginning of a line and end at the end of a line
- not overlap any other clip

Pick as many genuinely good clips as the episode has, usually 4 to 10 (at most 15). Quality over quantity.
Return ONLY JSON, clips in time order:
{{"clips": [{{"first_line": 12, "last_line": 19, "title": "short description of the moment"}}]}}

Transcript (line number, start-end in seconds, text):
{lines}"""


def snap_clip(segments, i, j, duration):
    """Turn a line range into clip times within the allowed length."""
    i, j = max(0, i), min(len(segments) - 1, j)
    while j > i and segments[j]["end"] - segments[i]["start"] > CLIP_MAX + 3:
        j -= 1
    while j + 1 < len(segments) and segments[j]["end"] - segments[i]["start"] < CLIP_MIN:
        if segments[j + 1]["end"] - segments[i]["start"] > CLIP_MAX + 3:
            break
        j += 1
    start = max(0.0, segments[i]["start"] - 0.3)
    end = min(duration, segments[j]["end"] + 0.5)
    return start, end


def pick_clips_ai(client, segments, duration, note="", focus=""):
    lines = "\n".join(f"{n} [{sg['start']:.1f}-{sg['end']:.1f}] {sg['en']}" for n, sg in enumerate(segments))
    prompt = PICK_PROMPT.format(duration=duration, cmin=CLIP_MIN, cmax=CLIP_MAX, lines=lines[:180000])
    if focus:
        prompt += f"\n\nONLY pick moments about this (the page owner asked): {focus}"
    if note:
        prompt += f"\n\nThe page owner asked: {note}"
    data = ai_json(client, prompt, "clip picking")
    picked = []
    for c in (data.get("clips", []) if isinstance(data, dict) else []):
        try:
            i, j = int(c["first_line"]), int(c["last_line"])
        except (KeyError, ValueError, TypeError):
            continue
        if not (0 <= i < len(segments)) or j < i:
            continue
        start, end = snap_clip(segments, i, j, duration)
        if end - start < 15:
            continue
        if any(start < p["end"] and end > p["start"] for p in picked):
            continue
        picked.append({"start": start, "end": end, "title": str(c.get("title", "")).strip()})
    picked.sort(key=lambda c: c["start"])
    return picked[:15]


def split_parts(segments, duration):
    """Cut the whole episode into consecutive ~50s parts, cutting between sentences."""
    if not segments:
        n = max(1, round(duration / CLIP_TARGET))
        step = duration / n
        return [{"start": k * step, "end": min(duration, (k + 1) * step), "title": f"Part {k + 1}"} for k in range(n)]
    cuts = [0.0]
    for a, b in zip(segments, segments[1:]):
        boundary = (a["end"] + b["start"]) / 2
        if boundary - cuts[-1] >= CLIP_TARGET - 5:
            cuts.append(boundary)
        elif boundary - cuts[-1] > CLIP_MAX:
            cuts.append(boundary)
    if duration - cuts[-1] < 20 and len(cuts) > 1:
        cuts.pop()          # merge a tiny last piece into the previous part
    cuts.append(duration)
    # very long stretches without speech: cut them by time as well
    fixed = [cuts[0]]
    for c in cuts[1:]:
        while c - fixed[-1] > CLIP_MAX * 1.6:
            fixed.append(fixed[-1] + CLIP_TARGET)
        fixed.append(c)
    return [{"start": a, "end": b, "title": f"Part {k + 1}"} for k, (a, b) in enumerate(zip(fixed, fixed[1:]))]


def process_episode(job, settings):
    work = Path(tempfile.mkdtemp(prefix=f"ep{job['id']}_", dir=RUN_DIR))
    try:
        log(f"Episode {job['id']}: getting the video")
        src, meta = get_source(job)
        info = probe(src)
        log(f"Episode: {meta['title'][:60]!r} {info['duration'] / 60:.1f} min")
        client = gemini_client()
        segments = transcribe(client, extract_audio(src, work), info["duration"], work, None) if info["has_audio"] else []
        log(f"{len(segments)} spoken lines in the episode")

        mode = job.get("clip_mode") or "ai"
        global CLIP_MIN, CLIP_TARGET, CLIP_MAX
        CLIP_MIN, CLIP_TARGET, CLIP_MAX = CLIP_LENGTHS.get(job.get("clip_len") or "auto", CLIP_LENGTHS["auto"])
        clips = pick_clips_ai(client, segments, info["duration"], job.get("note"), job.get("clip_focus") or "") \
            if (mode == "ai" and segments) else []
        if mode == "ai" and not clips:
            log("AI found no clips, falling back to parts in order")
            mode = "parts"
        if mode == "parts":
            clips = split_parts(segments, info["duration"])
        log(f"Making {len(clips)} clips ({'best moments' if mode == 'ai' else 'parts in order'})")

        payload = [{"start": round(c["start"], 2), "end": round(c["end"], 2), "title": c["title"],
                    "segments": segments_in(segments, c["start"], c["end"])} for c in clips]
        transcript = "\n".join(f"[{fmt_ts(sg['start'], False)}] {sg['en']}" for sg in segments)
        api("clips", job["id"], json_body={
            "clips": payload, "source_title": meta["title"], "source_uploader": meta["uploader"],
            "duration": int(info["duration"]), "transcript": transcript[:200000],
        })
        log(f"Episode {job['id']}: {len(clips)} clips queued")
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ---------------------------------------------------------------- one video or clip
def save_checkpoint(job_id, stage, segments, duration):
    """Save progress on the server so "Continue" can skip work that already succeeded."""
    try:
        clean = [{k: v for k, v in sg.items() if not str(k).startswith("_")} for sg in segments]
        api("checkpoint", job=job_id, json_body={"stage": stage, "duration": duration, "segments": clean})
    except Exception as e:
        log(f"Couldn't save progress ({str(e)[:120]})")


# ---------------------------------------------------------------- who is speaking (ideas from open-dubbing, Apache-2.0)
def _diarize(vocals_wav):
    """Speaker turns from the voice track with pyannote (needs a free HF_TOKEN). Returns [(start, end, label)] or None."""
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        return None
    try:
        import torch
        from pyannote.audio import Pipeline
    except Exception:
        log("Speaker detection (pyannote) is not installed; using the AI's speaker guesses")
        return None
    pipe = None
    for name in ("pyannote/speaker-diarization-community-1", "pyannote/speaker-diarization-3.1"):
        for kw in ("token", "use_auth_token"):
            try:
                pipe = Pipeline.from_pretrained(name, **{kw: token})
                if pipe is not None:
                    break
            except TypeError:
                continue
            except Exception as e:
                log(f"pyannote {name}: {str(e)[:150]}")
                break
        if pipe is not None:
            break
    if pipe is None:
        log("Speaker detection unavailable (accept the pyannote model terms on huggingface.co with the account of your HF_TOKEN)")
        return None
    pcm = decode_pcm(vocals_wav)
    out = pipe({"waveform": torch.from_numpy(pcm).unsqueeze(0), "sample_rate": SR})
    ann = getattr(out, "speaker_diarization", out)
    return [(float(t.start), float(t.end), str(lbl)) for t, _, lbl in ann.itertracks(yield_label=True)]


def _median_pitch(pcm):
    """Median voice pitch in Hz of a piece of the voice track (None if there isn't enough voice)."""
    try:
        import librosa
        if len(pcm) < SR * 0.4:
            return None
        f0 = librosa.yin(pcm, fmin=65, fmax=500, sr=SR, frame_length=2048)
        rms = librosa.feature.rms(y=pcm, frame_length=2048, hop_length=512)[0][: len(f0)]
        voiced = f0[: len(rms)][rms > max(0.02, float(np.percentile(rms, 60)))]
        return float(np.median(voiced)) if voiced.size >= 8 else None
    except Exception:
        return None


def refine_speakers(segments, vocals_wav):
    """Use the actual audio to tell speakers apart (pyannote) and, where the AI didn't say, man vs woman (pitch)."""
    try:
        turns = _diarize(vocals_wav)
        if turns:
            names = {}
            for sg in segments:
                best, best_ov = None, 0.0
                for a, b, lbl in turns:
                    ov = min(b, sg["end"]) - max(a, sg["start"])
                    if ov > best_ov:
                        best, best_ov = lbl, ov
                if best is not None and best_ov > 0.2:
                    names.setdefault(best, "S" + str(len(names) + 1))
                    sg["spk"] = names[best]
            log(f"Speaker detection: {len(names)} different voices found")
        # one gender per speaker: the AI's majority vote; if the AI gave none, the voice pitch decides
        vocals = None
        by_spk = {}
        for sg in segments:
            by_spk.setdefault(sg.get("spk") or "A", []).append(sg)
        for spk, lines in by_spk.items():
            votes = [l.get("g") for l in lines if l.get("g") in ("m", "f", "c")]
            if votes:
                g = max(set(votes), key=votes.count)
            else:
                if vocals is None:
                    vocals = decode_pcm(vocals_wav)
                pieces = [vocals[int(l["start"] * SR):int(l["end"] * SR)] for l in lines]
                f0 = _median_pitch(np.concatenate(pieces)) if pieces else None
                g = "m" if (f0 is None or f0 < 165) else "f"
            for l in lines:
                l["g"] = g
    except Exception as e:
        log(f"Speaker refinement skipped ({str(e)[:150]})")
    return segments


MOOD_WORDS = {
    "epic": ["epic", "powerful", "intense", "heroic", "battle", "fight", "hype", "action"],
    "action": ["action", "fight", "battle", "fast", "chase"],
    "sad": ["sad", "emotional", "tragic", "melancholy", "loss", "grief", "touching"],
    "funny": ["funny", "comedy", "comic", "humor", "humour", "silly", "playful"],
    "happy": ["happy", "joy", "cheerful", "uplifting", "fun", "wholesome"],
    "calm": ["calm", "peaceful", "relaxed", "chill", "quiet"],
    "suspense": ["suspense", "tense", "scary", "dark", "mysterious", "horror", "thriller"],
    "romantic": ["romantic", "love", "tender"],
}


def choose_track(tracks, look=""):
    """Pick the library track whose mood fits the scene (tracks arrive least-recently-used first)."""
    if not tracks:
        return None
    if len(tracks) == 1 or not look:
        return tracks[0]
    m = re.search(r"Mood:\s*([^|]+)", look)
    mood_text = (m.group(1) if m else look).lower()
    wanted = [mood for mood, words in MOOD_WORDS.items() if any(w in mood_text for w in words)]
    for t in tracks:
        if (t.get("mood") or "") in wanted:
            log(f"Music matched to the {t['mood']} mood: {t['name']}")
            return t
    for t in tracks:
        if (t.get("mood") or "any") == "any":
            return t
    return tracks[0]


class LogoFound(RuntimeError):
    pass


def inspect_and_clean(src, info, settings, work):
    """Logo check and removal of a talking person / reaction cam. Returns (src, info, warning, changed)."""
    check = settings.get("logo_check") or "stop"
    clean = settings.get("remove_talking", True)
    if (check == "off" and not clean) or info["duration"] < 2:
        return src, info, "", False
    try:
        import scene_tools as ST
        warning = ""
        times, frames, size = ST.sample_frames(src, info["duration"])
        if check != "off":
            lg = ST.find_logo(frames)
            if lg:
                msg = f"Original creator's logo or watermark found ({lg['where']} of the video)."
                if check == "stop":
                    raise LogoFound(msg + " The video wasn't processed. Use a version without a logo, or change "
                                          "Settings → Video & voice → Logo check to 'Warn only'.")
                warning = msg + " Check it before publishing. Auto-publish is off for this video."
                log(warning)
        del frames
        if clean:
            t2, f2, _ = ST.sample_frames(src, info["duration"], width=960, max_frames=120)
            plan = ST.find_talking(t2, f2, size, allow_cut=bool(settings.get("cut_talking")))
            del f2
            out = ST.apply_cleanup(src, info, plan, work / "cleaned.mkv")
            if out:
                what = []
                if plan.get("crop"):
                    what.append("cropped to the scene")
                if plan.get("cut"):
                    what.append(f"cut {sum(b - a for a, b in plan['cut']):.0f}s of talking")
                log(f"Found {plan['why']}: " + ", ".join(what))
                return out, probe(out), warning, True
        return src, info, warning, False
    except LogoFound:
        raise
    except Exception as e:
        log(f"Video check skipped ({str(e)[:200]})")
        return src, info, "", False


def remove_pauses(src, info, work, min_pause=0.7):
    """Cut out long silent pauses (Opus-style speech cleanup). Keeps a short natural gap."""
    if not info.get("has_audio") or info["duration"] < 5:
        return None
    r = subprocess.run(["ffmpeg", "-v", "info", "-i", str(src), "-af", f"silencedetect=noise=-38dB:d={min_pause}",
                        "-f", "null", "-"], capture_output=True, text=True)
    starts = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", r.stderr)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", r.stderr)]
    cuts = []
    for a, b in zip(starts, ends):
        if a < 0.3 or b > info["duration"] - 0.3:
            continue                                  # leave the very start and end alone
        if b - a >= min_pause:
            cuts.append((a + 0.2, b - 0.2))
    if sum(b - a for a, b in cuts) < 1.0:
        return None
    import scene_tools as ST
    out = ST.apply_cleanup(src, info, {"cut": cuts}, work / "nopauses.mkv")
    if out:
        log(f"Removed {len(cuts)} pauses ({sum(b - a for a, b in cuts):.1f}s)")
    return out


def make_cinematic_edit(src, info, settings, work):
    """Beat-synced edit: best moments cut on the music's beats, punch-in zooms, flashes, cinematic colour."""
    import scene_tools as ST
    tracks = settings.get("music") or []
    if not tracks:
        raise RuntimeError("Cinematic edit needs music. Add tracks in Music → Your library.")
    track = choose_track(tracks, settings.get("_look", ""))
    settings["_music_file"] = track.get("file", "")
    r = requests.get(track["url"], timeout=120)
    r.raise_for_status()
    music = work / ("editmusic" + (Path(track["url"]).suffix or ".mp3"))
    music.write_bytes(r.content)
    log(f"Cinematic edit with: {track['name']}")
    beats, tempo, mlen = ST.beat_times(music)
    mt, mv = ST.motion_curve(src, info["duration"])
    cuts = ST.scene_cuts(src)
    target = float(settings.get("edit_length") or 30)
    t0, plan = ST.plan_edit(info["duration"], mt, mv, cuts, beats, tempo, mlen, target)
    if not plan:
        raise RuntimeError("This video is too short for a cinematic edit with that track. Use a longer video.")
    w, h = info["width"], info["height"]
    if min(w, h) > 1080:                       # keep the edit fast: max 1080p before the final render
        k = 1080 / min(w, h)
        w, h = int(w * k) // 2 * 2, int(h * k) // 2 * 2
    fps = 30 if (info.get("fps") or 30) <= 31 else 60
    edit = ST.render_edit(src, plan, (w, h), fps, work)
    total = sum(d for _, d in plan)
    trimmed = work / "edit_music.wav"
    run(["ffmpeg", "-y", "-v", "error", "-ss", f"{t0:.3f}", "-i", str(music), "-t", f"{total:.3f}",
         "-af", f"afade=t=out:st={max(0.0, total - 1.5):.2f}:d=1.5", "-ac", "2", "-ar", "48000", str(trimmed)])
    log(f"Edit: {len(plan)} shots, {total:.0f}s, {tempo:.0f} BPM")
    return edit, probe(edit), trimmed, track.get("credit") or ""


def process(job, settings):
    kind = job.get("kind") or "video"
    if kind == "episode":
        return process_episode(job, settings)

    work = Path(tempfile.mkdtemp(prefix=f"job{job['id']}_", dir=RUN_DIR))
    try:
        log(f"Job {job['id']} ({kind}): getting {job['url']}")
        src, meta = get_source(job)
        client = gemini_client()
        context = ""

        if kind == "clip":
            start, end = float(job["clip_start"]), float(job["clip_end"])
            clip = work / "clip.mkv"     # near-lossless temporary cut, so the clip is only really compressed once
            run(["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.3f}", "-i", str(src), "-t", f"{end - start:.3f}",
                 "-map", "0:v:0", "-map", "0:a:0?", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "8",
                 "-c:a", "pcm_s16le", str(clip)])
            src = clip
            hint = job.get("clip_hint") or ""
            context = (f"This is clip {job.get('clip_index')} cut from the full episode \"{meta['title']}\". "
                       f"Give it its own title about this moment, not the whole episode. "
                       + (f"The moment: {hint}." if hint and not hint.startswith("Part ") else
                          f"It is {hint} of the episode; you may include \"{hint}\" in the title." if hint else ""))

        info = probe(src)
        log(f"Video: {meta['title'][:60]!r} {info['width']}x{info['height']} {info['duration']:.0f}s")
        pmode = job.get("process_mode") or "dub"

        # Someone else's logo? Reaction cam / talking person? (OpenCV + PySceneDetect)
        warning, changed = "", False
        chosen_music = ""
        orig_short_side = min(info["width"], info["height"])            # size as received, before any cropping
        if job.get("mirror"):              # left <-> right, before any text is drawn (so text stays readable)
            mirrored = work / "mirrored.mkv"
            run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vf", "hflip", "-map", "0:v:0", "-map", "0:a:0?",
                 "-c:v", "libx264", "-preset", "ultrafast", "-crf", "8", "-c:a", "copy", str(mirrored)])
            src, info = mirrored, probe(mirrored)
            log("Mirrored the video (left and right swapped)")
        src, info, warning, changed = inspect_and_clean(src, info, settings, work)
        if 0 < orig_short_side < 600:
            uploaded = "/storage/uploads/" in job["url"]
            if uploaded:
                low = (f"Low quality source ({orig_short_side}p): the uploaded file itself is only {orig_short_side}p, "
                       f"so the result will look soft. Upload a 720p or 1080p copy for a sharp video.")
            else:
                low = (f"Low quality source ({orig_short_side}p): the site only gave the worker a small copy, so the result "
                       f"will look soft. For full quality, download the video yourself and upload the file on Add videos.")
            warning = (warning + " " + low).strip() if warning else low
            log(low)

        # YouTube Shorts rule: Shorts over 1 minute with ANY copyright claim are blocked worldwide.
        # The original music stays in "Urdu dub" and "As it is", so keep those Shorts under 60 seconds.
        shape = job.get("shape") or "auto"
        will_be_short = info["duration"] <= 180 and (info["height"] >= info["width"] or kind == "clip" or shape == "vertical"
                                                    or (shape == "auto" and (settings.get("shorts_mode") or "vertical") == "vertical"))
        if (settings.get("shorts_limit_60", True) and pmode in ("dub", "asis") and will_be_short
                and info["duration"] > 59.5):
            log(f"Trimming to 59 seconds (YouTube Shorts music rule; the original was {info['duration']:.0f}s)")
            cut = work / "under60.mkv"
            run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-t", "59", "-map", "0:v:0", "-map", "0:a:0?",
                 "-c:v", "libx264", "-preset", "ultrafast", "-crf", "8", "-c:a", "pcm_s16le", str(cut)])
            src, info, changed = cut, probe(cut), True

        # Opus-style speech cleanup: cut long silent pauses (same result every try, so "Continue" still matches)
        if settings.get("remove_pauses") and pmode in ("dub", "asis", "music"):
            np_ = remove_pauses(src, info, work)
            if np_:
                src, info, changed = np_, probe(np_), True

        # "Continue": reuse the transcript / dub script saved by the last try, so no AI work is repeated
        ck = job.get("checkpoint") or {}
        use_ck = (pmode != "edit" and not job.get("note") and isinstance(ck.get("segments"), list)
                  and abs(float(ck.get("duration") or 0) - info["duration"]) < 1.0)
        if pmode == "edit":
            segments = []                     # an edit is set to music: no dialogue needed
        elif use_ck:
            segments = ck["segments"]
            log(f"Continuing from the last try: reusing its {'dub script' if ck.get('stage') == 'script' else 'transcript'}")
        elif kind == "clip" and job.get("segments") is not None and not job.get("note") and not changed:
            segments = job["segments"]       # already transcribed with the episode
        elif info["has_audio"]:
            segments = transcribe(client, extract_audio(src, work), info["duration"], work, job.get("note"))
            save_checkpoint(job["id"], "transcript", segments, info["duration"])
        else:
            segments = []
        log(f"{len(segments)} spoken lines")
        dub = music = voices = new_music = None
        music_credit = ""
        has_subs = False
        look = job.get("look") or {}
        wants_caps = (look.get("cap") != "off") if look else bool(job.get("subtitles", True))
        cap_style = look.get("cap") or ("clean" if settings.get("reel_captions") == "clean" else "bold")
        if cap_style not in ("off", "bold", "clean"):           # a Google font look: download it once
            try:
                import scene_tools as ST
                fd = ST.fetch_fonts(Path.home() / ".cache" / "urdu-fonts")
                if fd:
                    settings = dict(settings, _fontsdir=fd, _capfont=ST.CAP_STYLES[cap_style]["font"])
                else:
                    log("Caption font couldn't be downloaded; using the standard font")
            except Exception as e:
                log(f"Caption font skipped ({str(e)[:120]})")
        if pmode == "dub":
            style = settings.get("dub_style") or "characters"
            if any(sg["ur"] or sg["en"] for sg in segments) and not (use_ck and ck.get("stage") == "script"):
                segments = adapt_script(client, segments, info["duration"], meta["title"], style, job.get("note"), settings)
                save_checkpoint(job["id"], "script", segments, info["duration"])
            stems = None
            if info["has_audio"] and any(sg["ur"] for sg in segments):
                stems = separate_stems(src, work)          # (voices, music & effects)
            if stems and style != "narrator":
                segments = refine_speakers(segments, stems[0])
            segments = fix_roman_lines(client, segments)
            if any(sg["ur"] for sg in segments):
                dub = build_dub(segments, settings, info["duration"], work,
                                vocals_wav=stems[0] if stems else None, style=style,
                                music_wav=stems[1] if stems else None)
            has_subs = write_srt(segments, work / "subs.srt") if wants_caps else False
            if dub and stems and (settings.get("bg_mode") or "music") == "music":
                music = stems[1]
        elif pmode == "edit":
            if len(settings.get("music") or []) > 1 and not meta.get("look"):
                meta = {**meta, "look": describe_video(client, src, info["duration"], work)}
            settings = {**settings, "_look": meta.get("look", "")}
            src, info, new_music, music_credit = make_cinematic_edit(src, info, settings, work)
            chosen_music = settings.get("_music_file", "")
            context = (context + " This is a cinematic fan EDIT set to music (no dialogue). Title style: a short, punchy "
                       "Roman Urdu / Hinglish meme line like Pakistani edit pages use (e.g. \"Futtt Lo Yaha Se 😂\", "
                       "\"Bhai ne mood bana diya\"), then the character or movie names. Never a single word. Add #edit to the hashtags.").strip()
        elif pmode in ("music", "song"):
            tracks = settings.get("music") or []
            if pmode == "music" and not tracks:
                raise RuntimeError("Your music library is empty. Add tracks in Music → Your library.")
            if pmode == "song" and info["has_audio"]:
                stems = separate_stems(src, work)
                if not stems:
                    raise RuntimeError("Couldn't separate the dialogue from the music. Click Retry, or use 'Publish as it is'.")
                voices = stems[0]
            if not tracks:      # song mode without a library: YouTube gets the dialogue only
                track = None
            else:
                if len(tracks) > 1 and not meta.get("look"):          # look first, so the music fits the mood
                    meta = {**meta, "look": describe_video(client, src, info["duration"], work)}
                track = choose_track(tracks, meta.get("look", ""))
                chosen_music = track.get("file", "")
        if pmode in ("music", "song") and track:
            log(f"New background music: {track['name']}")
            r = requests.get(track["url"], timeout=120)
            r.raise_for_status()
            new_music = work / ("newmusic" + (Path(track["url"]).suffix or ".mp3"))
            new_music.write_bytes(r.content)
            music_credit = track.get("credit") or ""
        if pmode == "song" and not new_music and voices:
            dub = voices                                   # no library track: YouTube gets the dialogue only
            settings = {**settings, "bg_mode": "none"}
        # New background music: keep the dialogue (voices) and replace only the old music
        if pmode == "music" and info["has_audio"] and voices is None:
            stems = separate_stems(src, work)
            if not stems:
                raise RuntimeError("Couldn't separate the voices from the old music, so the music wasn't changed "
                                   "(the dialogue would have been lost). Click Continue, or use 'Publish as it is'.")
            voices = stems[0]
            log("Dialogue kept; old music replaced")

        logo = None
        want_logo = bool(look.get("logo")) if "logo" in look else settings.get("watermark_mode") in ("logo", "both")
        if settings.get("logo_url") and want_logo:
            r = requests.get(settings["logo_url"], timeout=60)
            r.raise_for_status()
            logo = work / ("logo" + Path(settings["logo_url"]).suffix)
            logo.write_bytes(r.content)

        short_len = 0 < info["duration"] <= 180
        tall = info["height"] >= info["width"] > 0
        # Clips from an episode are always made vertical: they exist to be Shorts / Reels
        # Video shape: "keep" = leave the original shape (landscape stays a normal video), "vertical" = always a Short
        shape = job.get("shape") or "auto"
        want_vertical = kind == "clip" or shape == "vertical" or (shape == "auto" and (settings.get("shorts_mode") or "vertical") == "vertical")
        make_vertical = short_len and not tall and want_vertical
        is_short = short_len and (tall or make_vertical)

        log("Writing captions")
        if pmode == "edit":
            settings = {**settings, "caption_language": settings.get("caption_language") or "en"}
        # Let the AI look at the video when the words alone don't say what it is about
        spoken_words = sum(len((sg.get("en") or "").split()) for sg in segments)
        if (pmode in ("edit", "music", "song", "asis") or spoken_words < 40 or is_generic_title(meta["title"])) \
                and not meta.get("look"):
            meta = {**meta, "look": describe_video(client, src, info["duration"], work)}
        caps = make_captions(client, meta, segments, settings, job.get("note"), is_short, context,
                             dubbed=(pmode == "dub"), music_credit=music_credit, music_on_ig=(pmode != "song"))
        hook = caps.pop("hook", "")
        keywords = caps.pop("keywords", [])

        # Smart reel (ideas from OpenShorts): follow the subject instead of a blurred background,
        # word-by-word captions and a hook line at the top
        reel = is_short and (settings.get("reel_style") or "smart") == "smart"
        if reel and make_vertical and pmode != "edit":
            try:
                import scene_tools as ST
                pieces = ST.plan_reframe(src, info["duration"], (info["width"], info["height"]), ST.scene_cuts(src),
                                         follow_action=(settings.get("reel_wide") == "follow"))
                if pieces:
                    log(f"Smart reframe: {len(pieces)} shots, {sum(1 for p in pieces if p[2] == 'blur')} kept wide")
                    src = ST.render_reframe(src, info, pieces, work / "reframed.mkv")
                    info = probe(src)
                    make_vertical = False
            except Exception as e:
                log(f"Smart reframe skipped ({str(e)[:200]}); using the blurred background")
        subs_file = "subs.srt"
        if reel:
            import scene_tools as ST
            want_hook = bool(look.get("hook", settings.get("reel_hook", True))) and bool(hook)
            if not want_hook:
                log("Hook text box: off for this video")
            if ST.write_reel_ass(segments, work / "subs.ass", hook if want_hook else "", info["duration"],
                                 hook_full=bool(look.get("hook_full", settings.get("reel_hook_full"))),
                                 captions=wants_caps and any(sg.get("en") for sg in segments),
                                 highlight=(pmode != "dub"), keywords=keywords,
                                 clean=(cap_style == "clean"), cap_style=cap_style,
                                 cap_pos=look.get("cap_pos") or "lower", hook_style=look.get("hook_style") or "box"):
                has_subs, subs_file = True, "subs.ass"

        log("Rendering video" + (" (converting to vertical for Shorts)" if make_vertical else ""))
        if job.get("wm"):
            settings = dict(settings, _wm=job["wm"])
        final, thumb = render(src, info, dub, has_subs, logo, settings, work, music, make_vertical,
                              voices=voices, new_music=new_music, subs_file=subs_file,
                              progress=reel and settings.get("reel_progress", True))

        # Song on Instagram: Instagram gets the same picture with dialogue only (the song is attached by Instagram)
        igfile = None
        if pmode == "song":
            igfile = work / "instagram.mp4"
            cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(final)]
            if voices:
                cmd += ["-i", str(voices), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-shortest"]
            else:
                cmd += ["-map", "0:v:0", "-an"]
            cmd += ["-c:v", "copy", "-movflags", "+faststart", str(igfile)]
            run(cmd)

        log(f"Uploading {final.stat().st_size / 1e6:.1f} MB")
        vchunks = upload_file(job["id"], "video", final)
        igchunks = upload_file(job["id"], "igvideo", igfile) if igfile else 0
        tchunks = upload_file(job["id"], "thumb", thumb)
        transcript = "\n".join(f"[{fmt_ts(sg['start'], False)}] {sg['en']}\n        {sg['ur']}" for sg in segments)
        api("finish", job["id"], json_body={
            "video_chunks": vchunks, "thumb_chunks": tchunks,
            "source_title": meta["title"], "source_uploader": meta["uploader"],
            "duration": int(info["duration"]), "transcript": transcript, "is_short": is_short, "igvideo_chunks": igchunks,
            "warning": warning, "music_file": chosen_music, **caps,
        })
        log(f"Job {job['id']}: ready for review. AI used: " + ", ".join(f"{k}: {v}" for k, v in USED.items()))
    finally:
        shutil.rmtree(work, ignore_errors=True)


def friendly_error(e):
    msg = str(e)
    if "Sign in to confirm" in msg or "bot" in msg.lower():
        return ("YouTube asked for a sign-in, so the link couldn't be downloaded. Use 'upload a video file' on the "
                "dashboard instead (works every time), or refresh the YTDLP_COOKIES secret. Details: " + msg[-300:])
    if "login" in msg.lower() and ("instagram" in msg.lower() or "facebook" in msg.lower()):
        return "Instagram/Facebook needs a login for this video. Add YTDLP_COOKIES. Details: " + msg[-300:]
    return msg[-1500:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true", help="process the queue then exit")
    args = ap.parse_args()
    missing = [k for k, v in {"API_URL": API_URL, "WORKER_TOKEN": TOKEN}.items() if not v]
    if not (GEMINI_KEY or GROQ_KEY or OPENROUTER_KEY):
        missing.append("GEMINI_API_KEY (or GROQ_API_KEY / OPENROUTER_API_KEY)")
    if missing:
        sys.exit("Missing settings: " + ", ".join(missing))
    log("AI services: " + ", ".join(n for n, k in [("Gemini", GEMINI_KEY), ("Groq", GROQ_KEY), ("OpenRouter", OPENROUTER_KEY)] if k)
        + " + local Whisper backup")

    global RUN_DIR
    RUN_DIR = tempfile.mkdtemp(prefix="urdu_run_")
    started = time.time()
    try:
        _loop(args, started)
    finally:
        shutil.rmtree(RUN_DIR, ignore_errors=True)


def fetch_music(mf):
    """Download the audio from a link (YouTube, SoundCloud, direct MP3) into your music library."""
    work = Path(tempfile.mkdtemp(prefix="music_", dir=RUN_DIR))
    try:
        url = mf["url"]
        title = "Track"
        if re.search(r"\.(mp3|m4a|wav|ogg|flac|aac)(\?|$)", url, re.I):
            r = requests.get(url, timeout=180, headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            src = work / ("in" + Path(url.split("?")[0]).suffix)
            src.write_bytes(r.content)
            title = Path(url.split("?")[0]).stem.replace("_", " ").replace("-", " ")[:120]
        else:
            import yt_dlp
            opts = {"outtmpl": str(work / "in.%(ext)s"), "format": "bestaudio/best", "noplaylist": True,
                    "quiet": True, "no_warnings": True, "retries": 3}
            cookies = os.environ.get("YTDLP_COOKIES", "").strip()
            if cookies:
                (work / "cookies.txt").write_text(cookies + "\n")
                opts["cookiefile"] = str(work / "cookies.txt")
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=True)
            title = (info.get("title") or "Track")[:120]
            files = [f for f in work.glob("in.*") if f.suffix not in (".part", ".ytdl")]
            if not files:
                raise RuntimeError("nothing was downloaded")
            src = files[0]
        out = work / "track.mp3"
        run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn", "-t", "600", "-ac", "2", "-ar", "44100",
             "-b:a", "192k", str(out)])
        api("music_done", params={"fid": mf["id"], "title": title}, data=out.read_bytes())
        log(f"Music added to your library: {title}")
    except Exception as e:
        log(f"Music download failed: {e}")
        try:
            api("music_done", params={"fid": mf["id"], "error": friendly_error(e)[:250]})
        except Exception:
            pass
    finally:
        shutil.rmtree(work, ignore_errors=True)


def apply_color_filter(job, settings):
    """Re-colour the finished video with the filter you chose on the review page (the original is kept)."""
    f = job["filter"]
    work = Path(tempfile.mkdtemp(prefix=f"filter{job['id']}_", dir=RUN_DIR))
    try:
        log(f"Job {job['id']}: adding the '{f['name']}' colour filter")
        preset, crf = QUALITY.get(settings.get("video_quality") or "high", QUALITY["high"])
        counts = {}
        for key, url in (("social", f.get("video_url")), ("socialig", f.get("ig_url"))):
            if not url:
                continue
            src = work / f"{key}_in.mp4"
            r = requests.get(url, timeout=600)
            r.raise_for_status()
            src.write_bytes(r.content)
            out = work / f"{key}.mp4"
            # one or more filters in a row; each one blended with the picture by its strength
            chain = f.get("chain") or ([[f["ffmpeg"], 100]] if f.get("ffmpeg") else [])
            fc, cur = ["[0:v]format=yuv420p[c0]"], "c0"
            for i, (flt, strength) in enumerate(chain):
                nxt = f"c{i + 1}"
                if int(strength) >= 100:
                    fc.append(f"[{cur}]{flt},format=yuv420p[{nxt}]")
                else:
                    fc.append(f"[{cur}]split=2[a{i}][b{i}]")
                    fc.append(f"[b{i}]{flt},format=yuv420p[f{i}]")
                    fc.append(f"[a{i}][f{i}]blend=all_mode=normal:all_opacity={int(strength) / 100:.2f},format=yuv420p[{nxt}]")
                cur = nxt
            run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-filter_complex", ";".join(fc), "-map", f"[{cur}]",
                 "-map", "0:a?", "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-c:a", "copy",
                 "-movflags", "+faststart", str(out)])
            counts[f"{key}_chunks"] = upload_file(job["id"], key, out)
        api("filter_done", job["id"], json_body=counts)
        log(f"Job {job['id']}: filter added")
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _loop(args, started):
    done = 0
    idle_since = None
    slot = int(os.environ.get("WORKER_SLOT", "1") or 1)
    if slot > 1:
        time.sleep(8 * (slot - 1))       # parallel workers start a few seconds apart
    while True:
        if args.once and (time.time() - started) / 60 > MAX_RUN_MINUTES:
            log("Time limit for this run reached; the dashboard will start the worker again for the rest")
            return
        res = api("next")
        if res.get("music_fetch"):
            fetch_music(res["music_fetch"])
            idle_since = None
            continue
        job = res.get("job")
        if not job:
            if args.once:
                # stay ready a few minutes: a video added now starts at once, without setting up again
                idle_since = idle_since or time.time()
                if (time.time() - idle_since) / 60 >= IDLE_MINUTES:
                    log("Queue empty, exiting")
                    return
                time.sleep(20)
                continue
            time.sleep(60)
            continue
        idle_since = None
        try:
            if job.get("filter"):
                apply_color_filter(job, res.get("settings") or {})
                done += 1
                continue
            process(job, res.get("settings") or {})
        except Exception as e:
            traceback.print_exc()
            try:
                api("fail", job["id"], json_body={"error": friendly_error(e)})
            except Exception:
                pass
        done += 1
        if args.once and done >= MAX_JOBS:
            log(f"Processed {done} videos, stopping for this run")
            return


if __name__ == "__main__":
    main()
