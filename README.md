---
title: Humaniti AI Class Quality Assessor
emoji: 🎓
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.30.0
python_version: '3.12'
hardware: cpu-basic
app_file: app.py
pinned: false
---

# Humaniti AI — Class Quality Assessor

Class quality assessor is an local Gradio prototype app. It accepts an uploaded class recording or a direct HTTP(S) video URL, extracts audio and representative frames, measures speech activity and audio level, optionally transcribes speech with Faster-Whisper, optionally reads slide text with EasyOCR, and returns an inspectable Poor/Average/Good/Excellent classification.

This Space is intended to run on CPU Basic. The judge uses the configured external Ollama endpoint, so the app does not require a module-level `@spaces.GPU` function and should not be configured as a ZeroGPU Space.

## Run

1. Install FFmpeg and add it to `PATH`.
2. Run the one-time setup script. It installs Python packages and downloads all models before analysis:

   ```powershell
   .\setup.ps1
   ```

If an earlier run installed PyAV 19 or OpenCV 5, rerun the setup script; the requirements pin compatible versions for Faster-Whisper transcription and OpenCV face detection.

3. Start the app:

   ```powershell
   python app.py
   ```

The app reads Ollama settings from `.env`: `OLLAMA_HOST`, `OLLAMA_MODEL`, and optional `OLLAMA_API_KEY`. Local Ollama does not normally require a key; the key is supported for hosted or authenticated Ollama-compatible proxies. Copy `.env.example` when setting up a fresh machine.

## Hugging Face Spaces

This repository includes `packages.txt` for FFmpeg and the Gradio Space metadata above. In the Space Settings → Variables and secrets, add:

```text
OLLAMA_HOST=https://ollama.com
OLLAMA_MODEL=llama3.2
OLLAMA_API_KEY=your-secret-key
```

Do not put the API key in GitHub or `README.md`. A Hugging Face Space cannot access Ollama running only on your local computer; the endpoint must be reachable from the Space. If `OLLAMA_HOST` is omitted on Hugging Face and `OLLAMA_API_KEY` is present, the app automatically uses `https://ollama.com`. The Space downloads the speech, OCR, and facial-expression models during startup before enabling analysis.

`llama3.2` must be installed on the configured Ollama server. Ollama Cloud may expose a different set of cloud models, so keep `OLLAMA_MODEL=llama3.2` only when using a reachable self-hosted Ollama endpoint with that model; otherwise choose an available cloud model in the Space secret.

At startup, the app verifies FFmpeg, Faster-Whisper, EasyOCR, the facial-expression model, Ollama, and Llama 3.2. It refuses to analyze a recording until all prerequisites and model downloads are ready. Llama 3.2 makes the Poor/Average/Good/Excellent judgment and separately reports teacher tone, mood cues, responsiveness, and children's visible expression cues. Facial expressions are only weak evidence of mood; the app reports uncertainty and must not be treated as a reliable assessment of a child's internal emotional state.

For speed, recordings longer than `MAX_TRANSCRIPTION_SECONDS` are transcribed from representative start, middle, and end samples. The full recording is still used for duration, audio-level, and sampled-frame measurements. Adjust `MAX_TRANSCRIPTION_SECONDS` and `TRANSCRIPTION_CHUNK_SECONDS` in `.env` if needed.

Install and start the local judge before running assessments:

```powershell
ollama pull llama3.2
```

Llama 3.2 receives the extracted measurements, transcript excerpt, and OCR snippets, then returns the final label, score, and rationale as JSON. Direct video URLs are downloaded into a temporary directory and are limited to 500 MB. When `OLLAMA_HOST` points to a hosted endpoint, only the extracted evidence is sent there; configure that endpoint according to your data-handling requirements.

## Design notes

The app extracts dialogue, voice activity, audio level, representative frames, and OCR snippets. Llama 3.2 receives those observations and returns the class rank, numeric score, and evidence-based rationale. The displayed measurements and rationale make the judgment auditable without embedding quality thresholds in the application.

## Data handling

Recordings are processed in a temporary local directory and are not committed or uploaded by this app.

Space configuration reference: https://huggingface.co/docs/hub/spaces-config-reference
