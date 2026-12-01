"""Video analysis helpers for the worker.

Built on open-source libraries:
  - OpenCV (Apache-2.0): face detection, edge maps
  - PySceneDetect (BSD-3): scene cut detection
  - librosa (ISC): music beat tracking
All functions fail safe: if something can't be analysed they return None / empty results.
"""
import re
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
def find_talking(times, frames, size, allow_cut=False):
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
    members_fc = np.array([fc for i, fc in allf if i in best and abs(fc[0] - anchor[0]) < 0.07
                           and abs(fc[1] - anchor[1]) < 0.07])
    cx, cy, fw, fh = np.median(members_fc, axis=0)
    still = float(np.std(members_fc[:, 0]) + np.std(members_fc[:, 1]))      # a webcam doesn't move; film actors do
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
        elif fw < 0.16 and still < 0.012 and (cx < 0.3 or cx > 0.7) and (cy < 0.35 or cy > 0.65):
            # small, perfectly still webcam box in a corner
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
        else:
            crop = None                                           # probably a film shot: leave the picture alone
        if crop and crop[2] * crop[3] >= 0.3 * w0 * h0:
            x, y, w, h = [int(v) // 2 * 2 for v in crop]
            result["crop"] = (x, y, w, h)
            result["why"] = "a person on camera next to the scene"
            return result

    # 2) The person fills the screen some of the time (talking between clips) -> cut those parts out
    if allow_cut and fw >= 0.08 and share < 0.9 and still < 0.02:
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
    """Position (0..1) of a straight split line between two stacked videos, or None.

    A real split screen has a break that runs across the WHOLE width (or height) in every frame,
    near the middle. Edges inside a film picture don't."""
    H, W = frames.shape[1:]
    n_lines = H if horizontal else W
    lo, hi = int(n_lines * 0.42), int(n_lines * 0.58)
    cover = np.zeros(n_lines, dtype=np.float32)
    sample = frames[:: max(1, len(frames) // 30)]
    for f in sample:
        g = f.astype(np.int16)
        d = np.abs(np.diff(g, axis=0 if horizontal else 1)) > 18          # strong jump between neighbour lines
        cover[1:] += d.mean(axis=1 if horizontal else 0)
    cover /= max(1, len(sample))
    k = lo + int(np.argmax(cover[lo:hi]))
    return k / n_lines if cover[k] >= 0.6 else None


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


# ---------------------------------------------------------------- smart reframe (ideas from OpenShorts / Autocrop-vertical, MIT)
def plan_reframe(src, duration, size, cuts=None, follow_action=False):
    """Plan a 9:16 crop that follows the subject in each shot.

    Returns [(start, end, mode, x0, x1)]: mode "crop" pans the crop window from x0 to x1 (source pixels, left edge),
    mode "blur" keeps the whole picture on a blurred background (e.g. two people far apart). None if not useful."""
    import cv2
    w0, h0 = size
    cw0 = int(h0 * 9 / 16) // 2 * 2
    if cw0 >= w0 * 0.9:                        # already nearly vertical
        return None
    times, frames, _ = sample_frames(src, duration, width=480, max_frames=int(duration * 4) + 2, fps=4.0)
    n, H, W = frames.shape
    cw = int(W * cw0 / w0)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    # faces are found on sharper frames (960 px wide, 2 per second), then lined up with the 4-per-second samples
    ft, ff, _ = sample_frames(src, duration, width=960, max_frames=int(duration * 2) + 2, fps=2.0)
    fscale = W / ff.shape[2]
    f_x, f_sp = [], []
    for f in ff:
        faces = cascade.detectMultiScale(f, scaleFactor=1.12, minNeighbors=5, minSize=(max(24, int(ff.shape[1] * 0.05)),) * 2)
        if len(faces):
            big = max(faces, key=lambda r: r[2] * r[3])
            fx = [x + fw / 2 for (x, y, fw, fh) in faces if fw * fh > 0.3 * big[2] * big[3]]
            f_x.append(float(big[0] + big[2] / 2) * fscale - cw / 2)
            f_sp.append((max(fx) - min(fx)) * fscale if len(fx) > 1 else 0.0)
        else:
            f_x.append(np.nan)
            f_sp.append(0.0)
    f_x, f_sp = np.array(f_x), np.array(f_sp)
    nearest = np.clip(np.searchsorted(ft, times), 0, len(ft) - 1)
    face_x, spread, sal_x = list(f_x[nearest]), list(f_sp[nearest]), []
    prev = frames[0].astype(np.float32)
    for k, f in enumerate(frames):
        cur = f.astype(np.float32)
        # where is the action? motion + detail: the crop-wide window holding the most of it
        motion = np.abs(cur - prev).sum(axis=0)
        edges = (cv2.Canny(f, 80, 180) > 0).sum(axis=0).astype(np.float32)
        prof = motion / (motion.max() + 1e-6) + 0.35 * edges / (edges.max() + 1e-6)
        win = np.convolve(prof, np.ones(cw), mode="valid")
        centre_bias = 1 - 0.15 * np.abs(np.arange(len(win)) - (W - cw) / 2) / max(1, (W - cw) / 2)
        sal_x.append(float(np.argmax(win * centre_bias)))
        prev = cur
    face_x, sal_x, spread = np.array(face_x), np.array(sal_x), np.array(spread)
    bounds = [0.0] + sorted(c for c in (cuts or []) if 0.3 < c < duration - 0.3) + [duration]
    pieces = []
    scale = w0 / W
    for a, b in zip(bounds[:-1], bounds[1:]):
        m = (times >= a) & (times < b)
        if not m.any():
            m = np.abs(times - (a + b) / 2) == np.min(np.abs(times - (a + b) / 2))
        fx, ss = face_x[m], spread[m]
        has_face = ~np.isnan(fx)
        if has_face.mean() >= 0.3:                          # a person in this shot: follow the face only
            if np.median(ss[has_face]) > cw * 0.85:          # two people far apart: show both
                pieces.append((a, b, "blur", 0, 0))
                continue
            idx = np.arange(len(fx))
            sx = np.interp(idx, idx[has_face], fx[has_face])
        elif not follow_action:                           # wide shot without a person: show it all (Opus style)
            pieces.append((a, b, "blur", 0, 0))
            continue
        else:
            sx = sal_x[m]
        sx = np.clip(sx, 0, W - cw)
        # smooth, then pan in steps of up to ~2.5 s (static when the subject barely moves)
        k = max(1, min(len(sx), 5))
        smooth = np.convolve(np.pad(sx, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")
        if np.ptp(smooth) < W * 0.06:
            x = float(np.median(smooth)) * scale
            pieces.append((a, b, "crop", x, x))
            continue
        steps = max(1, int(np.ceil((b - a) / 2.5)))
        edges_t = np.linspace(a, b, steps + 1)
        tm = times[m]
        val = lambda t: float(np.interp(t, tm, smooth)) * scale if tm.size > 1 else float(smooth[0]) * scale
        for s, e in zip(edges_t[:-1], edges_t[1:]):
            pieces.append((float(s), float(e), "crop", val(s), val(e)))
    maxx = w0 - cw0
    return [(a, b, mode, float(np.clip(x0, 0, maxx)), float(np.clip(x1, 0, maxx))) for a, b, mode, x0, x1 in pieces]


def render_reframe(src, info, pieces, out):
    """Render the reframe plan as a 1080x1920 video (audio copied unchanged)."""
    w0, h0 = info["width"], info["height"]
    cw0 = int(h0 * 9 / 16) // 2 * 2
    n = len(pieces)
    fc = [f"[0:v]split={n}" + "".join(f"[p{i}]" for i in range(n))] if n > 1 else ["[0:v]null[p0]"]
    for i, (a, b, mode, x0, x1) in enumerate(pieces):
        d = max(0.04, b - a)
        trim = f"[p{i}]trim=start={a:.3f}:end={b:.3f},setpts=PTS-STARTPTS"
        if mode == "blur":
            fc.append(f"{trim},split=2[b{i}][f{i}]")
            fc.append(f"[b{i}]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,gblur=sigma=40,eq=brightness=-0.06:saturation=1.15[bb{i}]")
            fc.append(f"[f{i}]scale=1080:-2:flags=lanczos[ff{i}]")
            fc.append(f"[bb{i}][ff{i}]overlay=(W-w)/2:(H-h)/2,setsar=1[o{i}]")
        else:
            x = f"{x0:.1f}" if abs(x1 - x0) < 1 else f"'{x0:.1f}+({x1 - x0:.1f})*min(1,t/{d:.3f})'"
            fc.append(f"{trim},crop={cw0}:{h0}:{x}:0,scale=1080:1920:flags=lanczos,setsar=1[o{i}]")
    fc.append("".join(f"[o{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=0[v]")
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-filter_complex", ";".join(fc), "-map", "[v]"]
    if info.get("has_audio"):
        cmd += ["-map", "0:a:0", "-c:a", "pcm_s16le"]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "12", "-pix_fmt", "yuv420p", str(out)]
    subprocess.run(cmd, check=True, capture_output=True)
    return out


# ---------------------------------------------------------------- reel captions (word by word) + hook
def _ass_time(t):
    t = max(0.0, t)
    return f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}"


def _ass_text(s):
    return s.replace("\\", "").replace("{", "(").replace("}", ")").replace("\n", " ")


# Caption looks: font, size, bold, outline width, spacing, uppercase, highlight colour, base colour, box?
CAP_STYLES = {
    "bold":    dict(font="DejaVu Sans", size=78, bold=-1, outline=6, spacing=0, upper=True),
    "anton":   dict(font="Anton", size=112, bold=0, outline=6, spacing=1, upper=True),
    "bebas":   dict(font="Bebas Neue", size=118, bold=0, outline=5, spacing=3, upper=True),
    "bangers": dict(font="Bangers", size=104, bold=0, outline=7, spacing=3, upper=True),
    "archivo": dict(font="Archivo Black", size=80, bold=0, outline=6, spacing=0, upper=True),
    "boxed":   dict(font="Poppins", size=70, bold=-1, outline=16, spacing=0, upper=False, box=True),
    "neon":    dict(font="Poppins", size=78, bold=-1, outline=4, spacing=1, upper=True, neon=True),
}
CAP_FONT_FILES = {"Anton": "ofl/anton/Anton-Regular.ttf", "Bebas Neue": "ofl/bebasneue/BebasNeue-Regular.ttf",
                  "Bangers": "ofl/bangers/Bangers-Regular.ttf", "Archivo Black": "ofl/archivoblack/ArchivoBlack-Regular.ttf",
                  "Poppins": "ofl/poppins/Poppins-Bold.ttf"}
HOOK_LOOKS = {   # text colour, box/outline colour, border style, outline width, shadow
    "box":    ("&H00101010", "&H00FFFFFF", 3, 20, 0),
    "yellow": ("&H00101010", "&H003FD2FF", 3, 20, 0),
    "black":  ("&H00FFFFFF", "&H28000000", 3, 20, 0),
    "text":   ("&H00FFFFFF", "&H00000000", 1, 6, 2),
}


def fetch_fonts(folder):
    """Free Google Fonts (OFL) for the caption looks, downloaded once. Returns the folder or None."""
    import subprocess, shutil, urllib.request
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    need = [f for f in CAP_FONT_FILES.values() if not (folder / Path(f).name).exists()]
    for f in need:                         # 1) direct download: 5 small files, a couple of seconds
        dest = folder / Path(f).name
        try:
            urllib.request.urlretrieve("https://github.com/google/fonts/raw/main/" + f, dest)
            if dest.stat().st_size < 10000:
                dest.unlink()
        except Exception:
            dest.unlink(missing_ok=True)
    need = [f for f in CAP_FONT_FILES.values() if not (folder / Path(f).name).exists()]
    if need:                               # 2) slower fallback, only if the direct download failed
        tmp = folder / "_gf"
        try:
            shutil.rmtree(tmp, ignore_errors=True)
            subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--no-checkout",
                            "https://github.com/google/fonts", str(tmp)], check=True, timeout=90)
            subprocess.run(["git", "-C", str(tmp), "sparse-checkout", "set", "--no-cone", *need], check=True, timeout=60)
            subprocess.run(["git", "-C", str(tmp), "checkout", "-q"], check=True, timeout=90)
            for f in need:
                if (tmp / f).exists():
                    shutil.copy(tmp / f, folder / Path(f).name)
        except Exception:
            pass
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return str(folder) if any(folder.glob("*.ttf")) else None


def write_reel_ass(segments, path, hook="", duration=0.0, hook_full=False, words=True, captions=True, highlight=True,
                   keywords=None, clean=False, cap_style="bold", cap_pos="lower", hook_style="box"):
    """Big captions, 3 words at a time, the spoken word highlighted; optional hook line at the top."""
    if cap_style == "clean":
        clean = True
    cs_ = CAP_STYLES.get(cap_style) or CAP_STYLES["bold"]
    align, mv = {"middle": (5, 0), "bottom": (2, 300)}.get(cap_pos, (2, 560))
    calign, cmv = {"middle": (5, 0), "bottom": (2, 260)}.get(cap_pos, (2, 430))
    if cs_.get("box"):
        cap_line = (f"Style: Cap,{cs_['font']},{cs_['size']},&H00FFFFFF,&H00FFFFFF,&H40000000,&H40000000,{cs_['bold']},0,0,0,"
                    f"100,100,{cs_['spacing']},0,3,{cs_['outline']},0,{align},70,70,{mv},1")
    elif cs_.get("neon"):
        cap_line = (f"Style: Cap,{cs_['font']},{cs_['size']},&H00FFFFFF,&H00FFFFFF,&H00FFE329,&H00FFE329,{cs_['bold']},0,0,0,"
                    f"100,100,{cs_['spacing']},0,1,{cs_['outline']},0,{align},70,70,{mv},1")
    else:
        cap_line = (f"Style: Cap,{cs_['font']},{cs_['size']},&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,{cs_['bold']},0,0,0,"
                    f"100,100,{cs_['spacing']},0,1,{cs_['outline']},2,{align},70,70,{mv},1")
    hc, hb, hbs, ho, hs = HOOK_LOOKS.get(hook_style) or HOOK_LOOKS["box"]
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
{cap_line}
Style: Clean,DejaVu Sans,54,&H00FFFFFF,&H00FFFFFF,&H00000000,&H96000000,0,0,0,0,100,100,0,0,1,2.2,3,{calign},90,90,{cmv},1
Style: Hook,DejaVu Sans,62,{hc},{hc},{hb},{hb},-1,0,0,0,100,100,0,0,{hbs},{ho},{hs},8,90,90,230,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    ev = []
    kw = {re.sub(r"[^\w']", "", k.lower()) for k in (keywords or []) for k in k.split()} - {""}
    is_kw = lambda wd: re.sub(r"[^\w']", "", wd.lower()) in kw
    GREEN = "{\\c&H0066E62E&}"          # keyword: green
    WHITE = "{\\c&H00FFFFFF&}"
    if hook:
        h = _ass_text(hook.strip())
        if len(h) > 20 and " " in h:                     # two balanced lines
            mid = len(h) // 2
            cut = min((i for i, c in enumerate(h) if c == " "), key=lambda i: abs(i - mid))
            h = h[:cut] + "\\N" + h[cut + 1:]
        if hook_full and duration > 4:
            # pops in, then stays on screen until the end
            ev.append(f"Dialogue: 1,{_ass_time(0.15)},{_ass_time(duration)},Hook,,0,0,0,,"
                      f"{{\\fad(180,0)\\fscx70\\fscy70\\t(0,220,\\fscx108\\fscy108)\\t(220,380,\\fscx100\\fscy100)}}{h}")
        else:
            end = min(3.6, duration or 3.6)
            ev.append(f"Dialogue: 1,{_ass_time(0.15)},{_ass_time(end)},Hook,,0,0,0,,{{\\fad(180,250)}}{h}")
    if captions and clean:
        # clean subtitles: the whole sentence, plain white with a soft shadow (like hand-edited channels)
        for sg in segments:
            text = (sg.get("en") or "").strip()
            if text and float(sg["end"]) - float(sg["start"]) >= 0.2:
                ev.append(f"Dialogue: 0,{_ass_time(float(sg['start']))},{_ass_time(float(sg['end']))},Clean,,0,0,0,,"
                          f"{{\\fad(120,120)}}{_ass_text(text)}")
        captions = False
    if captions:
        for sg in segments:
            text = (sg.get("en") or "").strip()
            if not text:
                continue
            ws = text.split()
            a, b = float(sg["start"]), float(sg["end"])
            if b - a < 0.2:
                continue
            weights = np.array([len(w) + 2 for w in ws], dtype=float)
            bounds = a + np.concatenate([[0], np.cumsum(weights)]) / weights.sum() * (b - a)
            for c in range(0, len(ws), 3):
                chunk = ws[c:c + 3]
                cs, ce = bounds[c], bounds[min(c + 3, len(ws))]
                pop = "{\\fscx112\\fscy112\\t(0,90,\\fscx100\\fscy100)}"
                nb = "{\\blur3}" if cs_.get("neon") else ""
                if words and highlight:
                    for j in range(len(chunk)):
                        parts = []
                        for q, wd in enumerate(chunk):
                            up = _ass_text(wd.upper() if cs_["upper"] else wd)
                            if q == j:
                                parts.append("{\\c&H0000D7FF&}" + up + WHITE)
                            elif is_kw(wd):
                                parts.append(GREEN + up + WHITE)
                            else:
                                parts.append(up)
                        ws_t, we_t = bounds[c + j], bounds[c + j + 1]
                        ev.append(f"Dialogue: 0,{_ass_time(ws_t)},{_ass_time(we_t)},Cap,,0,0,0,,{nb}{pop if j == 0 else ''}{' '.join(parts)}")
                else:
                    cv = (lambda x: x.upper()) if cs_["upper"] else (lambda x: x)
                    txt = " ".join(GREEN + _ass_text(cv(wd)) + WHITE if is_kw(wd) else _ass_text(cv(wd)) for wd in chunk)
                    ev.append(f"Dialogue: 0,{_ass_time(cs)},{_ass_time(ce)},Cap,,0,0,0,,{nb}{pop}{txt}")
    Path(path).write_text(head + "\n".join(ev) + "\n", encoding="utf-8")
    return bool(ev)
