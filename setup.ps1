$ErrorActionPreference = "Stop"

Write-Host "Installing Python dependencies..."
python -m pip install -r requirements.txt

$ffmpeg = Get-Command ffmpeg -ErrorAction SilentlyContinue
if (-not $ffmpeg) {
    $ffmpegRoots = @("$env:LOCALAPPDATA\Microsoft\WinGet\Packages", "$HOME\AppData\Local\Microsoft\WinGet\Packages") | Select-Object -Unique
    $wingetFfmpeg = $null
    foreach ($root in $ffmpegRoots) {
        if (Test-Path $root) {
            $wingetFfmpeg = Get-ChildItem -LiteralPath $root -Filter ffmpeg.exe -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($wingetFfmpeg) { break }
        }
    }
    if ($wingetFfmpeg) {
        $env:Path = "$($wingetFfmpeg.DirectoryName);$env:Path"
        Write-Host "Using FFmpeg at $($wingetFfmpeg.FullName)"
    } else {
        throw "FFmpeg is required. Install it and add it to PATH."
    }
}

if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    throw "Ollama is required. Install Ollama, start it, and run this setup again."
}

Write-Host "Downloading the Llama 3.2 model..."
ollama pull llama3.2

Write-Host "Downloading/loading the Faster-Whisper model before analysis..."
python -c "from faster_whisper import WhisperModel; WhisperModel('tiny', device='cpu', compute_type='int8'); print('Faster-Whisper ready')"

Write-Host "Downloading/loading EasyOCR models before analysis..."
python -c "import easyocr; easyocr.Reader(['en'], gpu=False, verbose=False); print('EasyOCR ready')"

Write-Host "Downloading/loading the facial-expression model before analysis..."
python -c "from transformers import pipeline; pipeline('image-classification', model='dima806/facial_emotions_image_detection', device=-1); print('Facial-expression model ready')"

Write-Host "Setup complete. Run: python app.py"
