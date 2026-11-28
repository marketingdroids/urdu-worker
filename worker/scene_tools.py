"""Video analysis helpers for the worker.

Built on open-source libraries:
  - OpenCV (Apache-2.0): face detection, edge maps
  - PySceneDetect (BSD-3): scene cut detection
  - librosa (ISC): music beat tracking
All functions fail safe: if something can't be analysed they return None / empty results.
"""
import subprocess
from pathlib import Path

import numpy as np


def log(*a):
    import time
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- frames
def sample_frames(src, duration, width=480, max_frames=360, fps=2.0):
    """Grey frames sampled evenly through the video: (times, frames[N,h,w] uint8)."""
    fps = min(fps, max_frames / max(duration, 1))
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                        "-of", "csv=p=0", str(src)], capture_output=True, text=True)
    w0, h0 = [int(x) for x in r.stdout.strip().split(",")[:2]]
    h = int(round(h0 * width / w0 / 2) * 2)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), "-vf", f"fps={fps:.4f},scale={width}:{h}",
                          "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
    n = len(raw) // (width * h)
    frames = np.frombuffer(raw[: n * width * h], dtype=np.uint8).reshape(n, h, width)
    times = (np.arange(n) + 0.5) / fps
    return times, frames, (w0, h0)


# ---------------------------------------------------------------- someone else's logo / watermark
def find_logo(frames):
    """Look for a static logo or watermark: edges that stay in the same place while the picture changes.

    Returns {"where": "top-right", "box": (x, y, w, h) as fractions} or None."""
    import cv2
    if frames is None or len(frames) < 8:
        return None
    n, H, W = frames.shape
    motion = float(np.median(np.std(frames.astype(np.float32), axis=0)))
    if motion < 6:                       # almost a still picture: everything is static, can't tell
        return None
    edges = np.stack([cv2.Canny(cv2.GaussianBlur(f, (3, 3), 0), 70, 170) > 0 for f in frames])
    persist = edges.mean(axis=0)
    mask = (persist >= 0.8).astype(np.uint8)
    # ignore the outermost pixels (letterbox / pillarbox borders)
    mask[:2, :] = mask[-2:, :] = 0
    mask[:, :2] = mask[:, -2:] = 0
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    best = None
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if w < 10 or h < 8:                               # thin lines (borders of a blurred frame, split lines)
            continue
        if w > 0.5 * W or h > 0.4 * H or w * h > 0.12 * W * H:
            continue
        pixels = int(((labels[y:y + h, x:x + w] == i) & (persist[y:y + h, x:x + w] >= 0.8)).sum())
        if pixels < 40:
            continue
        fill = pixels / float(w * h)
        if fill < 0.04:                                   # a box outline only
            continue
        cx, cy = (x + w / 2) / W, (y + h / 2) / H
        near_edge = cx < 0.3 or cx > 0.7 or cy < 0.22 or cy > 0.78
        if not near_edge:
            continue
        # the picture around it must really be moving, otherwise it's just a static scene
        pad = 12
        ring = frames[:, max(0, y - pad):min(H, y + h + pad), max(0, x - pad):min(W, x + w + pad)].astype(np.float32)
        if float(np.median(np.std(ring, axis=0))) < 4:
            continue
        score = pixels * fill
        if not best or score > best[0]:
            best = (score, x, y, w, h, cx, cy)
    if not best:
        return None
    _, x, y, w, h, cx, cy = best
    vert = "top" if cy < 0.5 else "bottom"
    horiz = "left" if cx < 0.4 else "right" if cx > 0.6 else "centre"
    return {"where": f"{vert}-{horiz}" if horiz != "centre" else vert,
            "box": (x / W, y / H, w / W, h / H)}


# ---------------------------------------------------------------- talking person / reaction cam
def find_talking(times, frames, size):
    """Find a person talking to the camera (reaction cam, split screen, or full-screen talking parts).

    Returns {"crop": (x, y, w, h) in source pixels or None, "cut": [(start, end), ...]}."""
    import cv2
    result = {"crop": None, "cut": [], "why": ""}
    if frames is None or len(frames) < 6:
        return result
    n, H, W = frames.shape
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = []                                            # per frame: list of (cx, cy, w, h) as fractions
    for f in frames:
        found = cascade.detectMultiScale(f, scaleFactor=1.1, minNeighbors=6, minSize=(max(20, int(min(W, H) * 0.04)),) * 2)
        faces.append([((x + w / 2) / W, (y + h / 2) / H, w / W, h / H) for (x, y, w, h) in found])
    allf = [(i, fc) for i, lst in enumerate(faces) for fc in lst]
    if not allf:
        return result
    # The same face in the same place in many frames = a person on camera (not moving film characters)
    best = []
    for _, ref in allf:
        members = sorted({i for i, fc in allf if abs(fc[0] - ref[0]) < 0.07 and abs(fc[1] - ref[1]) < 0.07
                          and 0.65 < fc[2] / ref[2] < 1.5})
        if len(members) > len(best):
            best, anchor = members, ref
    share = len(best) / n
    if share < 0.15:
        return result
    cx, cy, fw, fh = np.median([fc for i, fc in allf if i in best and abs(fc[0] - anchor[0]) < 0.07
                                and abs(fc[1] - anchor[1]) < 0.07], axis=0)
    w0, h0 = size

    # 1) The person is on screen most of the time in one part of the frame -> keep the other part (the scene)
    if share >= 0.5 and fw < 0.45:
        split = _split_line(frames, horizontal=True) if (cy > 0.58 or cy < 0.42) else None
        if split is None and (cx > 0.58 or cx < 0.42):
            vsplit = _split_line(frames, horizontal=False)
        else:
            vsplit = None
        if split is not None:                                     # stacked: scene above / person below (or reverse)
            y = int(split * h0) // 2 * 2
            crop = (0, 0, w0, y) if cy > split else (0, y, w0, h0 - y)
        elif vsplit is not None:                                  # side by side
            x = int(vsplit * w0) // 2 * 2
            crop = (0, 0, x, h0) if cx > vsplit else (x, 0, w0 - x, h0)
        else:                                                     # small webcam box in a corner
            bx0, bx1 = max(0.0, cx - fw * 1.6), min(1.0, cx + fw * 1.6)
            by0, by1 = max(0.0, cy - fh * 1.4), min(1.0, cy + fh * 2.2)
            options = []
            if bx0 > 0.5:
                options.append((0, 0, int(bx0 * w0), h0))
            if bx1 < 0.5:
                options.append((int(bx1 * w0), 0, w0 - int(bx1 * w0), h0))
            if by0 > 0.5:
                options.append((0, 0, w0, int(by0 * h0)))
            if by1 < 0.5:
                options.append((0, int(by1 * h0), w0, h0 - int(by1 * h0)))
            crop = max(options, key=lambda c: c[2] * c[3]) if options else None
        if crop and crop[2] * crop[3] >= 0.3 * w0 * h0:
            x, y, w, h = [int(v) // 2 * 2 for v in crop]
            result["crop"] = (x, y, w, h)
            result["why"] = "a person on camera next to the scene"
            return result

    # 2) The person fills the screen some of the time (talking between clips) -> cut those parts out
    if fw >= 0.08 and share < 0.9:
        step = float(times[1] - times[0]) if len(times) > 1 else 0.5
        hit = np.zeros(n, dtype=bool)
        hit[best] = True
        # bridge single missed detections
        for i in range(1, n - 1):
            if not hit[i] and hit[i - 1] and hit[i + 1]:
                hit[i] = True
        ranges, start = [], None
        for i in range(n + 1):
            on = i < n and hit[i]
            if on and start is None:
                start = i
            elif not on and start is not None:
                a, b = times[start] - step / 2, times[i - 1] + step / 2
                if b - a >= 1.5:
                    ranges.append((max(0.0, a), b))
                start = None
        if ranges:
            result["cut"] = ranges
            result["why"] = "a person talking to the camera between the scenes"
    return result


def _split_line(frames, horizontal=True):
    """Position (0..1) of a straight split line between two stacked videos, or None."""
    H, W = frames.shape[1:]
    acc = np.zeros(H if horizontal else W, dtype=np.float32)
    for f in frames[:: max(1, len(frames) // 30)]:
        diff = np.abs(np.diff(f.astype(np.float32), axis=0 if horizontal else 1))
        acc[1:] += diff.mean(axis=1 if horizontal else 0)
    lo, hi = int(len(acc) * 0.25), int(len(acc) * 0.75)
    seg = acc[lo:hi]
    if seg.size == 0:
        return None
    k = int(np.argmax(seg))
    if seg[k] < 3 * (np.median(acc) + 1e-6):
        return None
    return (lo + k) / len(acc)


def apply_cleanup(src, info, plan, out):
    """Crop away the person / cut out the talking parts. Returns the new file or None if nothing to do."""
    if not plan or (not plan.get("crop") and not plan.get("cut")):
        return None
    dur = info["duration"]
    vf = []
    if plan.get("crop"):
        x, y, w, h = plan["crop"]
        vf.append(f"crop={w}:{h}:{x}:{y}")
    keep = [(0.0, dur)]
    for a, b in plan.get("cut") or []:
        nxt = []
        for s, e in keep:
            if b <= s or a >= e:
                nxt.append((s, e))
                continue
            if a > s:
                nxt.append((s, a))
            if b < e:
                nxt.append((b, e))
        keep = nxt
    keep = [(s, e) for s, e in keep if e - s >= 0.8]
    if not keep or sum(e - s for s, e in keep) < min(5.0, dur * 0.3):
        return None                                               # would remove almost everything: leave it alone
    sel = "+".join(f"between(t,{s:.3f},{e:.3f})" for s, e in keep)
    if plan.get("cut"):
        vf = [f"select='{sel}',setpts=N/FRAME_RATE/TB"] + vf
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src)]
    filters = ["-vf", ",".join(vf)] if vf else []
    if plan.get("cut") and info.get("has_audio"):
        filters += ["-af", f"aselect='{sel}',asetpts=N/SR/TB"]
    cmd += filters + ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "8"]
    cmd += (["-c:a", "pcm_s16le"] if info.get("has_audio") else ["-an"]) + [str(out)]
    subprocess.run(cmd, check=True, capture_output=True)
    return out


# ---------------------------------------------------------------- cinematic edit (beat-synced)
def scene_cuts(src):
    """Scene cut times in seconds (PySceneDetect)."""
    try:
        from scenedetect import detect, ContentDetector
        return [s[0].get_seconds() for s in detect(str(src), ContentDetector(threshold=27.0))][1:]
    except Exception as e:
        log(f"Scene detection unavailable ({str(e)[:120]})")
        return []


def motion_curve(src, duration, fps=4.0):
    """How much is happening on screen over time: (times, score)."""
    times, frames, _ = sample_frames(src, duration, width=160, max_frames=int(duration * fps) + 2, fps=fps)
    f = frames.astype(np.float32)
    d = np.abs(np.diff(f, axis=0)).mean(axis=(1, 2))
    d = np.concatenate([[d[0] if d.size else 0], d])
    return times, d


def beat_times(music_path, max_seconds=120):
    """Beat times (seconds) of a music track (librosa)."""
    import librosa
    y, sr = librosa.load(str(music_path), sr=22050, mono=True, duration=max_seconds)
    tempo, frames = librosa.beat.beat_track(y=y, sr=sr, trim=False)
    beats = librosa.frames_to_time(frames, sr=sr)
    tempo = float(np.atleast_1d(tempo)[0]) if np.size(tempo) else 0.0
    return beats, tempo, len(y) / sr


def plan_edit(src_duration, motion_t, motion, cuts, beats, tempo, music_len, target_len):
    """Choose shots from the video that land on the music's beats, in story order, favouring action."""
    if len(beats) < 4:
        beats = np.arange(0.5, music_len, 0.5)
    t0 = float(beats[0])
    step = 4 if tempo >= 125 else 2                       # cut every 2 or 4 beats (about 1-2 s per shot)
    marks = [b - t0 for b in beats[::step]]
    length = min(target_len, music_len - t0, src_duration * 0.95)
    marks = [m for m in marks if m <= length] or [0.0]
    if marks[-1] < length - 0.4:
        marks.append(length)
    shots = [(marks[i], marks[i + 1] - marks[i]) for i in range(len(marks) - 1) if marks[i + 1] - marks[i] > 0.25]
    if not shots:
        return t0, []
    need = sum(d for _, d in shots)
    if need > src_duration * 0.95:
        return t0, []
    bins = np.linspace(0, src_duration, len(shots) + 1)
    plan, prev_end = [], 0.0
    cuts = np.array(cuts or [])
    for k, (_, d) in enumerate(shots):
        lo, hi = max(bins[k], prev_end), max(bins[k + 1], prev_end + d)
        best, best_score = lo, -1.0
        for s in np.arange(lo, max(lo, hi - d) + 0.01, 0.25):
            if s + d > src_duration:
                break
            m = (motion_t >= s) & (motion_t <= s + d)
            score = float(motion[m].mean()) if m.any() else 0.0
            if cuts.size and np.any((cuts > s + 0.15) & (cuts < s + d - 0.15)):
                score *= 0.6                               # prefer shots that don't jump mid-shot
            if score > best_score:
                best, best_score = s, score
        plan.append((float(best), float(d)))
        prev_end = best + d
    return t0, plan


def render_edit(src, plan, size, fps, work):
    """Render the chosen shots with punch-in zooms, white flashes and a cinematic grade, joined into one silent video."""
    w, h = size
    w, h = w // 2 * 2, h // 2 * 2
    parts = []
    for i, (s, d) in enumerate(plan):
        out = Path(work) / f"shot{i:03d}.mp4"
        zoom = (f"zoompan=z='if(lt(in_time,0.35),1.14-0.4*in_time,1)':d=1:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
                f":s={w}x{h}:fps={fps}")
        vf = [zoom, "eq=contrast=1.08:saturation=1.18:gamma=0.97", "unsharp=5:5:0.5:5:5:0.0"]
        if i % 2 == 0 and i > 0:
            vf.append("fade=t=in:st=0:d=0.12:color=white")
        if i == len(plan) - 1:
            vf.append(f"fade=t=out:st={max(0.0, d - 0.4):.2f}:d=0.4")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{s:.3f}", "-i", str(src), "-t", f"{d:.3f}", "-an",
                        "-vf", ",".join(vf), "-c:v", "libx264", "-preset", "veryfast", "-crf", "12",
                        "-pix_fmt", "yuv420p", str(out)], check=True, capture_output=True)
        parts.append(out)
    lst = Path(work) / "shots.txt"
    lst.write_text("".join(f"file '{p.name}'\n" for p in parts))
    joined = Path(work) / "edit.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst.name, "-c", "copy", joined.name],
                   check=True, capture_output=True, cwd=str(work))
    return joined
