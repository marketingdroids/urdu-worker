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
CLIP_MIN, CLIP_TARGET, CLIP_MAX = 30, 50, 62                         # clip length in seconds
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
    return files[0], {
        "title": info.get("title") or "",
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


def gemini_json(client, contents, schema_hint):
    """Gemini call returning JSON. Raises LimitReached when the free limit is used up."""
    if client is None or "gemini" in EXHAUSTED:
        raise LimitReached("Gemini not available")
    from google.genai import types
    last, limits = None, 0
    for attempt in range(5):
        model = GEMINI_MODEL if attempt < 3 else FALLBACK_MODEL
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
            if _is_limit(msg):
                limits += 1
                if limits >= 2:
                    EXHAUSTED.add("gemini")
                    log("Gemini limit reached: switching to backup AI for the rest of this run")
                    raise LimitReached(msg)
                log(f"Gemini busy ({msg[:120]}); waiting 25s")
                time.sleep(25)
            else:
                log(f"Gemini error on {model}: {msg[:200]}; retrying")
                time.sleep(8)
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
- Do not copy the original title word for word. Write a fresh, curiosity-driven title.
- Put the strongest search keywords (the topic, people, places, brands) early in the title and the first line of the description.
- {urdu_rule}
- {short_rules}
Return ONLY JSON:
{{
  "yt_title": "YouTube title, max {title_max} characters, no emoji at the start",
  "yt_description": "YouTube description: first line is a keyword-rich summary, then 1-2 short paragraphs, then 3-5 hashtags on the last line",
  "yt_tags": ["12-18 search tags: specific topic keywords first, then broader ones, plus Urdu-related ones like 'urdu', 'in urdu'"],
  "ig_caption": "Instagram Reel caption: a strong hook line, 2-4 short lines, a call to action (follow/save/share), a few emojis, then 10-15 hashtags"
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


def make_captions(client, meta, segments, settings, note, is_short=False, context="", dubbed=True, music_credit="",
                  music_on_ig=True):
    transcript = " ".join(s["en"] for s in segments)[:6000] or "(no speech, use the title)"
    extra = f"\nThe page owner asked for this change: {note}\n" if note else ""
    if context:
        extra += f"\n{context}\n"
    lang = settings.get("caption_language") or "en"
    data = ai_json(client, CAPTIONS_PROMPT.format(
        title=meta["title"], uploader=meta["uploader"] or "unknown", transcript=transcript, extra=extra,
        lang=CAPTION_LANG.get(lang, CAPTION_LANG["en"]),
        fmt="YouTube Short / vertical Reel (under 3 minutes)" if is_short else "regular YouTube video",
        short_rules=("This is a YouTube Short: keep the title short and punchy (under 60 characters) and include "
                     "#Shorts in the description hashtags." if is_short else
                     "This is a regular YouTube video: the title can be descriptive."),
        title_max=60 if is_short else 90,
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

    title = str(data.get("yt_title", "")).strip() or meta["title"]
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
    }


# ---------------------------------------------------------------- Urdu voice
async def _tts_all(segments, voice, work):
    import edge_tts
    sem = asyncio.Semaphore(4)

    async def one(i, text):
        out = work / f"tts{i}.mp3"
        async with sem:
            for attempt in range(4):
                try:
                    await edge_tts.Communicate(text, voice).save(str(out))
                    if out.exists() and out.stat().st_size > 0:
                        return
                except Exception as e:
                    log(f"TTS retry {i}: {e}")
                    await asyncio.sleep(3 * (attempt + 1))
        raise RuntimeError(f"Urdu voice failed for line {i + 1}")

    await asyncio.gather(*(one(i, s["ur"]) for i, s in enumerate(segments) if s["ur"]))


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


def build_dub(segments, voice, duration, work):
    asyncio.run(_tts_all(segments, voice, work))
    track = np.zeros(int((duration + 30) * SR), dtype=np.float32)
    cursor = 0.0  # where the previous line finished
    for i, s in enumerate(segments):
        p = work / f"tts{i}.mp3"
        if not s["ur"] or not p.exists():
            continue
        pcm = decode_pcm(p)
        length = len(pcm) / SR
        next_start = segments[i + 1]["start"] if i + 1 < len(segments) else duration
        start = max(s["start"], cursor)
        slot = max(0.4, next_start - start)
        if length > slot:
            tempo = min(MAX_SPEEDUP, length / slot)
            pcm = decode_pcm(p, tempo)
            length = len(pcm) / SR
        a = int(start * SR)
        b = min(len(track), a + len(pcm))
        track[a:b] += pcm[: b - a]
        cursor = start + length + 0.05
    track = track[: int(max(duration, cursor) * SR)]
    peak = float(np.max(np.abs(track))) if track.size else 0
    if peak > 0.98:
        track *= 0.98 / peak
    out = work / "dub.wav"
    import wave
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((track * 32767).astype(np.int16).tobytes())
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
                        "-o", str(work / "sep"), "-j", "2", str(orig)], capture_output=True, text=True)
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
QUALITY = {"high": ("slow", 17), "balanced": ("medium", 19), "fast": ("veryfast", 21)}


def render(src, info, dub, has_subs, logo, settings, work, music=None, make_vertical=False,
           voices=None, new_music=None):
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
                  "boxblur=20:2,eq=brightness=-0.08[vbg2]")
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
        style = (f"FontName=DejaVu Sans,Fontsize={size},PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,"
                 f"BackColour=&H80000000,BorderStyle=1,Outline=2,Shadow=0,MarginV=28,Alignment={align}")
        fc.append(f"{v}subtitles=subs.srt:force_style='{style}'[vs]")
        v = "[vs]"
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
            fc.append(f"[{voices_idx}:a]volume=1.0[vo]")
            fc.append("[vo][nm]amix=inputs=2:duration=first:normalize=0[aout]")
        else:
            fc.append("[nm]anull[aout]")
        amap = "[aout]"
    elif music_idx is not None:
        mv = min(1.0, max(0.05, float(settings.get("music_volume") or 0.5)))
        fc.append(f"[{music_idx}:a]volume={mv:.3f}[bg]")
        fc.append(f"[bg][{dub_idx}:a]amix=inputs=2:duration=first:normalize=0[aout]")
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


def pick_clips_ai(client, segments, duration, note=""):
    lines = "\n".join(f"{n} [{sg['start']:.1f}-{sg['end']:.1f}] {sg['en']}" for n, sg in enumerate(segments))
    prompt = PICK_PROMPT.format(duration=duration, cmin=CLIP_MIN, cmax=CLIP_MAX, lines=lines[:180000])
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
        clips = pick_clips_ai(client, segments, info["duration"], job.get("note")) if (mode == "ai" and segments) else []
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

        if kind == "clip" and job.get("segments") is not None and not job.get("note"):
            segments = job["segments"]       # already transcribed with the episode
        elif info["has_audio"]:
            segments = transcribe(client, extract_audio(src, work), info["duration"], work, job.get("note"))
        else:
            segments = []
        log(f"{len(segments)} spoken lines")

        pmode = job.get("process_mode") or "dub"
        dub = music = voices = new_music = None
        music_credit = ""
        has_subs = False
        if pmode == "dub":
            dub = build_dub(segments, settings.get("voice") or "ur-PK-AsadNeural", info["duration"], work) \
                if any(sg["ur"] for sg in segments) else None
            has_subs = write_srt(segments, work / "subs.srt") if job.get("subtitles", True) else False
            if dub and info["has_audio"] and (settings.get("bg_mode") or "music") == "music":
                music = remove_voice(src, work)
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
                track = random.choice(tracks)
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
            if info["has_audio"] and voices is None:
                stems = separate_stems(src, work)
                if not stems:
                    raise RuntimeError("Couldn't separate the voices from the old music, so the music wasn't changed. "
                                       "Click Retry, or use 'Publish as it is'.")
                voices = stems[0]

        logo = None
        if settings.get("logo_url"):
            r = requests.get(settings["logo_url"], timeout=60)
            r.raise_for_status()
            logo = work / ("logo" + Path(settings["logo_url"]).suffix)
            logo.write_bytes(r.content)

        short_len = 0 < info["duration"] <= 180
        tall = info["height"] >= info["width"] > 0
        # Clips from an episode are always made vertical: they exist to be Shorts / Reels
        want_vertical = kind == "clip" or (settings.get("shorts_mode") or "vertical") == "vertical"
        make_vertical = short_len and not tall and want_vertical
        is_short = short_len and (tall or make_vertical)

        log("Rendering video" + (" (converting to vertical for Shorts)" if make_vertical else ""))
        final, thumb = render(src, info, dub, has_subs, logo, settings, work, music, make_vertical,
                              voices=voices, new_music=new_music)

        log("Writing captions")
        caps = make_captions(client, meta, segments, settings, job.get("note"), is_short, context,
                             dubbed=(pmode == "dub"), music_credit=music_credit, music_on_ig=(pmode != "song"))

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
            "duration": int(info["duration"]), "transcript": transcript, "is_short": is_short, "igvideo_chunks": igchunks, **caps,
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


def _loop(args, started):
    done = 0
    while True:
        if args.once and (time.time() - started) / 60 > MAX_RUN_MINUTES:
            log("Time limit for this run reached; the dashboard will start the worker again for the rest")
            return
        res = api("next")
        job = res.get("job")
        if not job:
            if args.once:
                log("Queue empty, exiting")
                return
            time.sleep(60)
            continue
        try:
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
