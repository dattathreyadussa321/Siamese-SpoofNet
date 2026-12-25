$ErrorActionPreference = 'Stop'
Set-Location "$PSScriptRoot\.."
$env:PYTHONPATH="$pwd\.local\runtime"
if (!(Test-Path frontend/dist/index.html)) {
    npm.cmd --prefix frontend run build
    if ($LASTEXITCODE) {throw 'Build failed'}
}
if (!(Test-Path storage/checkpoints/ssn.pt)) {
    py -m training.initialize
    if ($LASTEXITCODE) {throw 'Initialization failed'}
}
py -m uvicorn backend.main:app --host 127.0.0.1 --port 8080
