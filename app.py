"""Humaniti AI class-quality assessor.

Run with: python app.py

The app extracts inspectable evidence and delegates the final class-quality
judgment to a local Llama 3.2 model after all prerequisites are ready.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import urllib.parse
import urllib.request
import wave
from pathlib import Path
from typing import Any

# Hugging Face ZeroGPU requires at least one function bound to a Gradio event
# to carry @spaces.GPU. The decorator is harmless outside ZeroGPU, so keep a
# local fallback for Windows/CPU development.
try:
    import spaces

    GPU_HANDLER = spaces.GPU(duration=120)
except ImportError:
    def GPU_HANDLER(function):
        return function

import numpy as np

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Keep Gradio's uploaded-media cache inside the writable project directory.
# This avoids Windows temp-folder ACL issues when Gradio serves a video preview.
APP_DIR = Path(__file__).resolve().parent
GRADIO_TEMP_DIR = APP_DIR / ".gradio_tmp"
GRADIO_TEMP_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("GRADIO_TEMP_DIR", str(GRADIO_TEMP_DIR))


LABELS = ["Poor", "Average", "Good", "Excellent"]
RUNTIME: dict[str, Any] = {"ready": False, "errors": [], "whisper_model": None, "ocr_reader": None, "emotion_model": None}


def ollama_host() -> str:
    """Choose a reachable Ollama endpoint for local and Hugging Face runs."""
    configured = os.getenv("OLLAMA_HOST", "").strip()
    on_huggingface = bool(os.getenv("SPACE_ID"))
    local_hosts = {"", "http://127.0.0.1:11434", "http://localhost:11434"}
    if on_huggingface and configured.rstrip("/") in local_hosts:
        return "https://ollama.com"
    return (configured or "http://127.0.0.1:11434").rstrip("/")


def ffmpeg_command() -> str | None:
    """Find FFmpeg even when winget installed it but the parent shell has stale PATH."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    roots = [Path.home() / "AppData" / "Local"]
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        roots.insert(0, Path(local_app_data))
    for root in roots:
        packages = root / "Microsoft" / "WinGet" / "Packages"
        if packages.exists():
            matches = list(packages.glob("Gyan.FFmpeg.Shared_*/*/bin/ffmpeg.exe"))
            if matches:
                return str(matches[0])
    return None


def _optional_import(name: str):
    try:
        return __import__(name)
    except Exception:
        return None


def _run(cmd: list[str]) -> tuple[bool, str]:
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        return result.returncode == 0, (result.stdout + result.stderr).strip()
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)


def _download_video(url: str, workdir: str) -> str:
    """Download a direct HTTP(S) video URL into the temporary work directory."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("Video URL must be a direct http:// or https:// link.")
    drive_id = None
    is_drive = parsed.netloc.lower().endswith("drive.google.com")
    if is_drive:
        if "/folders/" in parsed.path:
            raise ValueError("This is a Google Drive folder link. Paste a link to one video file, not the folder.")
        match = re.search(r"/file/d/([^/]+)", parsed.path)
        if match:
            drive_id = match.group(1)
        drive_id = drive_id or urllib.parse.parse_qs(parsed.query).get("id", [None])[0]
        if drive_id:
            url = f"https://drive.google.com/uc?export=download&id={urllib.parse.quote(drive_id)}"
            parsed = urllib.parse.urlparse(url)
    suffix = Path(parsed.path).suffix.lower()
    if suffix not in {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".mpeg", ".mpg"}:
        suffix = ".mp4"
    target = Path(workdir) / f"remote-video{suffix}"
    if is_drive and drive_id:
        gdown = _optional_import("gdown")
        if gdown is None:
            raise ValueError("Google Drive support is not installed. Run setup.ps1, then restart the app.")
        downloaded = gdown.download(id=drive_id, output=str(target), quiet=True)
        if not downloaded or not target.exists() or target.stat().st_size < 1024:
            raise ValueError("Google Drive did not return a readable video file. Check that the file is shared and accessible.")
        if target.stat().st_size > 500 * 1024 * 1024:
            raise ValueError("Video URL is larger than the 500 MB limit.")
        return str(target)
    request = urllib.request.Request(url, headers={"User-Agent": "HumanitiAI-ClassAssessor/1.0"})
    max_bytes = 500 * 1024 * 1024
    with urllib.request.urlopen(request, timeout=60) as response:
        advertised = int(response.headers.get("Content-Length", "0") or 0)
        if advertised > max_bytes:
            raise ValueError("Video URL is larger than the 500 MB limit.")
        content_type = response.headers.get("Content-Type", "").lower()
        first_chunk = response.read(4096)
        looks_like_html = "text/html" in content_type or first_chunk.lstrip().lower().startswith((b"<!doctype html", b"<html"))
        if looks_like_html:
            raise ValueError("The URL returned a webpage instead of video data. Use a direct video link or a Google Drive file link.")
        total = 0
        with target.open("wb") as output:
            output.write(first_chunk)
            total += len(first_chunk)
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError("Video URL is larger than the 500 MB limit.")
                output.write(chunk)
    if target.stat().st_size < 1024:
        raise ValueError("The URL returned an empty or incomplete video file.")
    return str(target)


def extract_media(video_path: str, workdir: str) -> dict[str, Any]:
    """Extract a mono WAV and representative frames with FFmpeg when available."""
    ffmpeg = ffmpeg_command() or "ffmpeg"
    audio_path = str(Path(workdir) / "audio.wav")
    ok, log = _run([ffmpeg, "-y", "-i", video_path, "-vn", "-ac", "1", "-ar", "16000", audio_path])
    frames_dir = Path(workdir) / "frames"
    frames_dir.mkdir(exist_ok=True)
    frame_ok, frame_log = _run([
        ffmpeg, "-y", "-i", video_path, "-vf", "fps=1/15,scale=640:-1",
        str(frames_dir / "frame-%03d.jpg"),
    ])
    return {
        "audio_path": audio_path if ok else None,
        "frame_paths": sorted(str(p) for p in frames_dir.glob("*.jpg")) if frame_ok else [],
        "ffmpeg_available": bool(ffmpeg_command()) and (ok or "FileNotFoundError" not in log),
        "media_log": log if not ok else frame_log if not frame_ok else "",
    }


def audio_features(audio_path: str | None) -> dict[str, Any]:
    if not audio_path or not Path(audio_path).exists():
        return {"duration_sec": None, "speech_ratio": None, "rms_db": None}
    try:
        with wave.open(audio_path, "rb") as wav:
            rate, frames = wav.getframerate(), wav.readframes(wav.getnframes())
            samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        duration = len(samples) / rate if rate else 0
        rms = float(np.sqrt(np.mean(samples * samples) + 1e-12))
        # Lightweight VAD fallback: 25ms windows above -40 dBFS.
        window = max(1, int(rate * 0.025))
        chunks = samples[: len(samples) - len(samples) % window].reshape(-1, window)
        levels = np.sqrt(np.mean(chunks * chunks, axis=1) + 1e-12) if len(chunks) else np.array([])
        speech_ratio = float(np.mean(20 * np.log10(levels + 1e-8) > -40)) if len(levels) else 0.0
        features: dict[str, Any] = {"duration_sec": round(duration, 1), "speech_ratio": round(speech_ratio, 3), "rms_db": round(20 * math.log10(rms + 1e-8), 1)}
        librosa = _optional_import("librosa")
        if librosa is not None and len(samples) > rate:
            sample = samples[: min(len(samples), rate * 120)]
            rms_curve = librosa.feature.rms(y=sample)[0]
            centroid = librosa.feature.spectral_centroid(y=sample, sr=rate)[0]
            zcr = librosa.feature.zero_crossing_rate(sample)[0]
            features["tone_prosody"] = {
                "energy_mean": round(float(np.mean(rms_curve)), 4),
                "energy_variability": round(float(np.std(rms_curve)), 4),
                "spectral_centroid_mean": round(float(np.mean(centroid)), 1),
                "voice_texture_variability": round(float(np.std(zcr)), 4),
            }
        return features
    except Exception as exc:
        return {"duration_sec": None, "speech_ratio": None, "rms_db": None, "error": str(exc)}


def video_features(frame_paths: list[str]) -> dict[str, Any]:
    cv2 = _optional_import("cv2")
    if not cv2 or not frame_paths:
        return {"frames_sampled": len(frame_paths), "brightness_mean": None, "scene_change_mean": None}
    brightness, changes = [], []
    previous = None
    for path in frame_paths:
        image = cv2.imread(path)
        if image is None:
            continue
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        brightness.append(float(np.mean(gray)))
        if previous is not None:
            changes.append(float(np.mean(cv2.absdiff(gray, previous))))
        previous = gray
    return {
        "frames_sampled": len(brightness),
        "brightness_mean": round(float(np.mean(brightness)), 1) if brightness else None,
        "scene_change_mean": round(float(np.mean(changes)), 1) if changes else None,
    }


def facial_emotion_features(frame_paths: list[str]) -> dict[str, Any]:
    """Estimate visible facial-expression evidence; Llama interprets it cautiously."""
    model = RUNTIME.get("emotion_model")
    cv2 = _optional_import("cv2")
    if model is None or cv2 is None or not frame_paths:
        return {"faces_detected": 0, "emotion_observations": [], "limitation": "No local facial-emotion model was available."}
    try:
        from PIL import Image
        cascade = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"))
        observations = []
        for path in frame_paths[:12]:
            image = cv2.imread(path)
            if image is None:
                continue
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
            for x, y, w, h in faces[:8]:
                crop = Image.fromarray(cv2.cvtColor(image[y:y + h, x:x + w], cv2.COLOR_BGR2RGB))
                predictions = model(crop, top_k=3)
                observations.append({"top_emotions": [{"label": p["label"], "confidence": round(float(p["score"]), 3)} for p in predictions]})
        return {"faces_detected": len(observations), "emotion_observations": observations[:30], "limitation": "Expression classifiers are uncertain and cannot reliably identify a person's true mood."}
    except Exception as exc:
        return {"faces_detected": 0, "emotion_observations": [], "limitation": f"Facial-emotion analysis failed: {exc}"}


def interaction_features(transcript: str) -> dict[str, Any]:
    questions = re.findall(r"[^.!?]*\?", transcript)
    response_cues = re.findall(r"\b(yes|no|correct|right|good|okay|why|how|what|can you|do you|tell me)\b", transcript.lower())
    turns = len(re.findall(r"\b(hello|hi|good morning|good evening|okay|yes|no|thank you|well done)\b", transcript.lower()))
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", transcript) if s.strip()]
    question_response_windows = []
    for index, sentence in enumerate(sentences):
        if "?" in sentence and index + 1 < len(sentences):
            question_response_windows.append({"question": sentence[:240], "following_candidate_response": sentences[index + 1][:360]})
    return {"question_count_estimate": len(questions), "response_cue_count": len(response_cues),
            "turn_taking_cue_count": turns, "question_response_windows": question_response_windows[:12]}


def preflight() -> tuple[bool, list[str]]:
    """Verify all software, downloaded models, and the Llama judge before analysis."""
    errors: list[str] = []
    if ffmpeg_command() is None:
        errors.append("FFmpeg is not installed or is not on PATH.")
    whisper_model = None
    try:
        from faster_whisper import WhisperModel
        whisper_model = WhisperModel(os.getenv("WHISPER_MODEL", "tiny"), device="cpu", compute_type="int8")
    except Exception as exc:
        errors.append(f"Faster-Whisper model is not ready: {exc}")
    ocr_reader = None
    try:
        import easyocr
        ocr_reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    except Exception as exc:
        errors.append(f"EasyOCR model is not ready: {exc}")
    emotion_model = None
    try:
        from transformers import pipeline
        emotion_model = pipeline("image-classification", model=os.getenv("EMOTION_MODEL", "dima806/facial_emotions_image_detection"), device=-1)
    except Exception as exc:
        errors.append(f"Facial-emotion model is not ready: {exc}")
    host = ollama_host()
    try:
        headers = {}
        api_key = os.getenv("OLLAMA_API_KEY", "").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        request = urllib.request.Request(f"{host}/api/tags", headers=headers)
        with urllib.request.urlopen(request, timeout=5) as response:
            models = json.loads(response.read().decode()).get("models", [])
        model_name = os.getenv("OLLAMA_MODEL", "llama3.2")
        if not any(str(model.get("name", "")).split(":")[0] == model_name.split(":")[0] for model in models):
            if host == "https://ollama.com":
                errors.append(
                    f"Ollama Cloud does not provide '{model_name}' for this account. "
                    "Use a reachable Ollama server where the model is installed, or set "
                    "OLLAMA_MODEL to a model listed by Ollama Cloud."
                )
            else:
                errors.append(f"Ollama model '{model_name}' is not installed. Run: ollama pull {model_name}")
    except Exception as exc:
        errors.append(f"Ollama is not ready at {host}: {exc}")
    RUNTIME.update({"ready": not errors, "errors": errors, "whisper_model": whisper_model, "ocr_reader": ocr_reader, "emotion_model": emotion_model})
    return not errors, errors


def transcribe(audio_path: str | None) -> tuple[str, str]:
    if not audio_path:
        return "", "Audio extraction unavailable; transcription skipped."
    model = RUNTIME.get("whisper_model")
    if model is None:
        return "", "Faster-Whisper is not ready; run setup before analysis."
    try:
        with wave.open(audio_path, "rb") as wav:
            duration = wav.getnframes() / max(1, wav.getframerate())
        max_seconds = int(os.getenv("MAX_TRANSCRIPTION_SECONDS", "600"))
        chunk_seconds = int(os.getenv("TRANSCRIPTION_CHUNK_SECONDS", "180"))
        sources = [(audio_path, 0.0)]
        if duration > max_seconds:
            starts = [0.0, max(0.0, duration / 2 - chunk_seconds / 2), max(0.0, duration - chunk_seconds)]
            starts = list(dict.fromkeys(round(x, 1) for x in starts))
            sources = []
            chunk_dir = Path(audio_path).parent / "transcription_chunks"
            chunk_dir.mkdir(exist_ok=True)
            ffmpeg = ffmpeg_command() or "ffmpeg"
            for index, start in enumerate(starts):
                chunk_path = chunk_dir / f"chunk-{index}.wav"
                ok, _ = _run([ffmpeg, "-y", "-ss", str(start), "-t", str(chunk_seconds), "-i", audio_path, str(chunk_path)])
                if ok:
                    sources.append((str(chunk_path), start))
        if not sources:
            return "", "Transcription sampling failed; no audio chunks were created."
        excerpts = []
        for source, start in sources:
            segments, _ = model.transcribe(source, vad_filter=True, beam_size=1, condition_on_previous_text=False)
            text = " ".join(segment.text.strip() for segment in segments).strip()
            if text:
                excerpts.append(f"[audio sample starting at {int(start)}s] {text}")
        status = "Transcribed with Faster-Whisper." if len(sources) == 1 else f"Transcribed {len(sources)} representative audio samples from a {duration / 60:.1f}-minute recording."
        return " ".join(excerpts).strip(), status
    except Exception as exc:
        return "", f"Transcription failed: {exc}"


def ocr_frames(frame_paths: list[str]) -> list[str]:
    reader = RUNTIME.get("ocr_reader")
    if reader is None:
        return []
    try:
        found = []
        for path in frame_paths[:8]:
            found.extend(reader.readtext(path, detail=0, paragraph=True))
        return [x.strip() for x in found if x.strip()]
    except Exception:
        return []


def judge_with_ollama(features: dict[str, Any], transcript: str, ocr_text: list[str]) -> dict[str, Any]:
    """Ask local Ollama/Llama 3.2 to make the final evidence-based judgment."""
    try:
        response_schema = {
            "type": "object",
            "properties": {
                "label": {"type": "string", "enum": LABELS},
                "score": {"type": "integer", "minimum": 0, "maximum": 100},
                "category_scores": {"type": "object", "properties": {
                    "teaching_quality": {"type": "integer", "minimum": 0, "maximum": 100},
                    "teacher_responsiveness": {"type": "integer", "minimum": 0, "maximum": 100},
                    "teacher_tone": {"type": "integer", "minimum": 0, "maximum": 100},
                    "teacher_mood": {"type": "integer", "minimum": 0, "maximum": 100},
                    "audio_quality": {"type": "integer", "minimum": 0, "maximum": 100},
                    "visual_activity": {"type": "integer", "minimum": 0, "maximum": 100},
                    "children_expression_cues": {"type": "integer", "minimum": 0, "maximum": 100},
                }, "required": ["teaching_quality", "teacher_responsiveness", "teacher_tone", "teacher_mood", "audio_quality", "visual_activity", "children_expression_cues"]},
                "teacher_tone": {"type": "object", "properties": {"observation": {"type": "string"}, "confidence": {"type": "string", "enum": ["low", "medium", "high"]}}, "required": ["observation", "confidence"]},
                "teacher_mood": {"type": "object", "properties": {"observation": {"type": "string"}, "confidence": {"type": "string", "enum": ["low", "medium", "high"]}}, "required": ["observation", "confidence"]},
                "student_responsiveness": {"type": "object", "properties": {"observation": {"type": "string"}, "confidence": {"type": "string", "enum": ["low", "medium", "high"]}}, "required": ["observation", "confidence"]},
                "children_expression_cues": {"type": "object", "properties": {"observation": {"type": "string"}, "confidence": {"type": "string", "enum": ["low", "medium", "high"]}}, "required": ["observation", "confidence"]},
                "rationale": {"type": "array", "items": {"type": "string"}},
                "improvements": {"type": "array", "items": {"type": "string"}},
                "limitations": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["label", "score", "category_scores", "teacher_tone", "teacher_mood", "student_responsiveness", "children_expression_cues", "rationale", "improvements", "limitations"],
        }
        prompt = f"""You are the final judge for an online children's class recording.
Use only the supplied evidence. Do not invent events, teaching behaviors, or transcript content.
Classify the new class as exactly one of Poor, Average, Good, Excellent. Also assess teacher tone, teacher mood cues, responsiveness to students, and visible child-expression cues.
Score seven categories from 0 to 100: teaching quality, teacher responsiveness, teacher tone, teacher mood, audio quality, visual activity, and children’s visible expression cues. Give every category exactly equal weight. The overall score must be the arithmetic mean of those seven category scores; no category is primary or secondary. Use low confidence for uncertain expression evidence, but do not change its weight. A higher score must mean better observed class quality, and the numeric score must be consistent with the chosen rank.
Do not claim that a facial expression proves a child's internal mood. Do not assign a speaker as teacher or student unless the evidence supports it; this prototype has no reliable speaker diarization. If speaker identity is uncertain, call the windows candidate interactions and lower confidence.
Return ONLY JSON matching the supplied response schema. Choose the label and score from the evidence for this recording; do not copy a fixed example, repeat a previous score, or use a default score. Include 2-4 concrete improvements based on observed weaknesses.

Extracted measurements: {json.dumps(features)}
Transcript excerpt: {transcript[:5000]}
OCR snippets: {json.dumps(ocr_text[:20])}
Make the judgment from the evidence above. Cite concrete measurements or transcript observations in the rationale. If evidence is missing, ambiguous, or conflicting, lower the score and confidence rather than guessing or defaulting to Excellent."""
        payload = json.dumps({"model": os.getenv("OLLAMA_MODEL", "llama3.2"), "prompt": prompt, "stream": False, "format": response_schema, "options": {"temperature": 0, "seed": 42, "num_ctx": 8192}}).encode()
        host = ollama_host()
        headers = {"Content-Type": "application/json"}
        api_key = os.getenv("OLLAMA_API_KEY", "").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(f"{host}/api/generate", data=payload, headers=headers)
        with urllib.request.urlopen(req, timeout=60) as response:
            body = json.loads(response.read().decode())
        raw = str(body.get("response", "")).strip()
        try:
            result = json.loads(raw)
        except json.JSONDecodeError:
            # Some local model builds still wrap JSON in Markdown or add a short prefix.
            cleaned = raw.replace("```json", "").replace("```", "").strip()
            match = re.search(r"\{.*\}", cleaned, re.DOTALL)
            if not match:
                raise RuntimeError(f"Model returned non-JSON text: {raw[:500]}")
            result = json.loads(match.group(0))
        if not isinstance(result, dict):
            raise RuntimeError("Model returned JSON that was not an object.")
        label = str(result.get("label", "")).strip().title()
        score_raw = result.get("score")
        if score_raw is None:
            raise RuntimeError("Model JSON did not include a score.")
        score_value = int(max(0, min(100, float(score_raw))))
        if label not in LABELS:
            raise RuntimeError(f"Model returned invalid label: {label!r}")
        category_scores = result.get("category_scores")
        category_names = ["teaching_quality", "teacher_responsiveness", "teacher_tone", "teacher_mood", "audio_quality", "visual_activity", "children_expression_cues"]
        if not isinstance(category_scores, dict) or any(name not in category_scores for name in category_names):
            raise RuntimeError("Model returned incomplete equal-weight category scores.")
        category_scores = {name: int(max(0, min(100, float(category_scores[name])))) for name in category_names}
        score_value = round(sum(category_scores.values()) / len(category_names))
        if score_value == 0 and label != "Poor":
            raise RuntimeError(f"Model returned an inconsistent label/score pair: {label} with {score_value}/100.")
        required_sections = ["teacher_tone", "teacher_mood", "student_responsiveness", "children_expression_cues"]
        for section_name in required_sections:
            section = result.get(section_name)
            if not isinstance(section, dict) or not str(section.get("observation", "")).strip():
                raise RuntimeError(f"Model returned incomplete {section_name} evidence.")
        rationale = result.get("rationale", [])
        if isinstance(rationale, str):
            rationale = [rationale]
        improvements = result.get("improvements", [])
        if isinstance(improvements, str):
            improvements = [improvements]
        return {"label": label, "score": score_value, "category_scores": category_scores,
                "teacher_tone": result.get("teacher_tone", {}),
                "teacher_mood": result.get("teacher_mood", {}),
                "student_responsiveness": result.get("student_responsiveness", {}),
                "children_expression_cues": result.get("children_expression_cues", {}),
                "rationale": [str(x) for x in rationale[:5]],
                "improvements": [str(x) for x in improvements[:5]],
                "limitations": [str(x) for x in result.get("limitations", [])][:5]}
    except Exception as exc:
        raise RuntimeError(f"Llama 3.2 could not return a valid judgment: {exc}") from exc


def assess(video_path: str | None, video_url: str | None):
    if not RUNTIME.get("ready"):
        return "Analysis is disabled until setup is complete.", {"preflight_errors": RUNTIME.get("errors", [])}, ""
    if not video_path and not (video_url or "").strip():
        return "Upload a class recording or enter a direct video URL to begin.", {}, ""
    with tempfile.TemporaryDirectory(prefix="humaniti-assess-") as workdir:
        try:
            source_path = video_path or _download_video(video_url.strip(), workdir)
        except Exception as exc:
            return f"Could not read the video source: {exc}", {"error": str(exc)}, ""
        media = extract_media(source_path, workdir)
        if not media["audio_path"] or not media["frame_paths"]:
            return "Video analysis could not extract audio and frames. Check FFmpeg and the video source.", {"media": media}, ""
        audio = audio_features(media["audio_path"])
        video = video_features(media["frame_paths"])
        transcript, transcript_status = transcribe(media["audio_path"])
        ocr_text = ocr_frames(media["frame_paths"])
        features = {**audio, **video,
                    "interaction_signals": interaction_features(transcript),
                    "facial_expression_evidence": facial_emotion_features(media["frame_paths"])}
        if not transcript.strip():
            return "Analysis incomplete: the class transcript could not be produced, so no reliable rank was assigned.", {
                "features": features,
                "status": [transcript_status, media.get("media_log", "")],
                "next_step": "Rerun setup.ps1 to install the compatible PyAV version, then restart the app.",
            }, ""
        try:
            llm = judge_with_ollama(features, transcript, ocr_text)
        except Exception as exc:
            return f"Llama 3.2 could not judge this class: {exc}", {"error": str(exc), "features": features}, transcript
        label, points = llm["label"], llm["score"]
        report_sections = [
            "**Equal-weight category scores:**\n" + "\n".join(f"- {name.replace('_', ' ').title()}: {value}/100" for name, value in llm["category_scores"].items()),
            f"**Teacher tone:** {llm['teacher_tone'].get('observation', 'Not provided')}",
            f"**Teacher mood cues:** {llm['teacher_mood'].get('observation', 'Not provided')}",
            f"**Responsiveness to students:** {llm['student_responsiveness'].get('observation', 'Not provided')}",
            f"**Children's visible expression cues:** {llm['children_expression_cues'].get('observation', 'Not provided')}",
            "**Evidence and caveats:**\n" + "\n".join(f"- {x}" for x in llm["rationale"]),
        ]
        if llm["limitations"]:
            report_sections.append("**Limitations:**\n" + "\n".join(f"- {x}" for x in llm["limitations"]))
        if llm["improvements"]:
            report_sections.append("**How to improve this class:**\n" + "\n".join(f"- {x}" for x in llm["improvements"]))
        report = "\n\n".join(report_sections)
        details = {"classification": label, "score": points, "features": features,
                   "ocr_preview": ocr_text[:10],
                   "status": [transcript_status, media.get("media_log", "")],
                   "judge": "llama3.2",
                   "optional_components": {"opencv": bool(_optional_import("cv2")), "faster_whisper": True, "easyocr": True, "ollama": True}}
        return f"## {label} — {points}/100\n\n{report}", details, transcript


@GPU_HANDLER
def assess_ui(video_path: str | None, video_url: str | None):
    """UI adapter: keep transcript internal and expose only answer/evidence."""
    answer, details, _ = assess(video_path, video_url)
    return answer, details


def build_demo():
    import gradio as gr
    css = """
    body { background: #ffffff !important; }
    .gradio-container { max-width: 100% !important; width: 100% !important; margin: 0 !important; padding: 12px 36px 12px 12px !important; box-sizing: border-box; }
    #app-shell { border: 2px solid #111827; border-radius: 20px; padding: 24px 30px 30px; margin: 0; width: 100%; min-height: calc(100vh - 24px); box-sizing: border-box; background: white; }
    #app-title { text-align: center; margin: 0 0 12px; color: #111827; }
    #upload-box, #url-box, #analyse-button { border: 2px solid #111827 !important; border-radius: 12px !important; }
    #upload-box { min-height: 74px; }
    #url-box input { text-align: center; }
    #analyse-button { height: 48px; background: white !important; color: #111827 !important; font-size: 18px; }
    #output-row { gap: 18px; margin-top: 18px; }
    #answer-panel, #evidence-panel { border: 2px solid #111827; border-radius: 14px; min-height: 420px; padding: 16px; }
    #answer-panel { flex: 2; }
    #evidence-panel { flex: 1; }
    #status { font-size: 12px; color: #4b5563; margin: 8px 0; }
    """
    ready, errors = preflight()
    with gr.Blocks(title="Humaniti AI Class Assessor") as demo:
        status = "✅ Setup complete. Llama 3.2 is ready to judge recordings." if ready else "⚠️ Setup incomplete — analysis is disabled until the listed setup steps are completed.\n\n" + "\n".join(f"- {error}" for error in errors)
        with gr.Column(elem_id="app-shell"):
            gr.Markdown("## Class quality assessor", elem_id="app-title")
            # Use File instead of Video so Gradio does not stream the temporary
            # upload for a browser preview on Windows.
            video = gr.File(
                label="upload video",
                file_count="single",
                file_types=[".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".mpeg", ".mpg"],
                type="filepath",
                elem_id="upload-box",
            )
            video_url = gr.Textbox(label="upload url", placeholder="https://example.com/class-recording.mp4", elem_id="url-box")
            assess_button = gr.Button("Analyse Video", variant="secondary", elem_id="analyse-button")
            gr.Markdown(status, elem_id="status")
            with gr.Row(elem_id="output-row"):
                with gr.Column(elem_id="answer-panel"):
                    gr.Markdown("### Answer")
                    result = gr.Markdown()
                with gr.Column(elem_id="evidence-panel"):
                    gr.Markdown("### Technical Evidence")
                    details = gr.JSON(show_label=False)
            assess_button.click(assess_ui, inputs=[video, video_url], outputs=[result, details])
    return demo, css


if __name__ == "__main__":
    demo, css = build_demo()
    demo.launch(
        css=css,
        # Hugging Face needs all interfaces; local Windows runs are clearer
        # when Gradio reports the browser address directly.
        server_name="0.0.0.0" if os.getenv("SPACE_ID") else "127.0.0.1",
        server_port=int(os.getenv("PORT", "7860")),
        show_error=True,
    )
