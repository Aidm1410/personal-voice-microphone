param([string]$Compiler = '', [string]$EffectsVerifier = '')
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$projectPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $projectPython)) { throw 'Run install-deps.ps1 first.' }
$version, $appUserModelId = & $projectPython -c 'from voice_isolation import __version__; from voice_isolation.settings import APP_USER_MODEL_ID; print(__version__); print(APP_USER_MODEL_ID)'
if ($LASTEXITCODE -ne 0) { throw 'Could not read the project metadata.' }
$icon = Join-Path $PSScriptRoot 'build\PersonalVoiceMicrophone.ico'
New-Item -Type Directory -Path (Split-Path -Parent $icon) -Force | Out-Null
& $projectPython -m voice_isolation.icons $icon
if ($LASTEXITCODE -ne 0) { throw 'Could not create the application icon.' }
$readme = Join-Path $PSScriptRoot 'README.md'
$licenses = Join-Path $PSScriptRoot 'licenses'
$runtimeFolder = Join-Path $PSScriptRoot '.venv\Lib\site-packages\onnxruntime'
$licenseArgs = @()
foreach ($notice in @('LICENSE', 'ThirdPartyNotices.txt')) {
    $path = Join-Path $runtimeFolder $notice
    if (Test-Path -LiteralPath $path) { $licenseArgs += @('--add-data', "$path;licenses/onnxruntime") }
}
$models = @('wesep-separator.onnx', 'wesep-speaker.onnx', 'wesep-quant.onnx', 'vad.onnx', 'segmentation.onnx')
$modelArgs = @()
if ($EffectsVerifier) {
    $verifier = Get-Item -LiteralPath $EffectsVerifier
    if ($verifier.Name -cne 'effects-verifier.txt' -or
        (Get-Content -LiteralPath $verifier.FullName -Raw).Trim() -cnotmatch '^[0-9a-f]{96}$') {
        throw 'Pass the generated effects-verifier.txt file.'
    }
    $modelArgs += @('--add-data', "$($verifier.FullName);.")
}
foreach ($name in $models) {
    $path = Join-Path $PSScriptRoot "build\models\$name"
    if (-not (Test-Path -LiteralPath $path)) { throw 'Run prepare-wesep.ps1 first.' }
    $modelArgs += @('--add-data', "$path;models")
}
& $projectPython -m PyInstaller --noconfirm --windowed --onedir `
    --name 'PersonalVoiceMicrophone' --icon $icon --paths $PSScriptRoot --specpath build --workpath build/pyinstaller `
    --add-data "$readme;." --add-data "$licenses;licenses" --collect-data _sounddevice_data `
    --collect-data _soundfile_data --hidden-import _cffi_backend --exclude-module torch `
    --exclude-module torchaudio --exclude-module onnx --exclude-module onnxruntime.quantization `
    --exclude-module huggingface_hub --exclude-module pytest @licenseArgs @modelArgs scripts/entrypoint.py
if ($LASTEXITCODE -ne 0) { throw 'EXE build failed.' }

if (-not $Compiler) {
    $known = @(
        (Join-Path $PSScriptRoot 'build\inno\ISCC.exe'),
        (Join-Path ${env:ProgramFiles(x86)} 'Inno Setup 6\ISCC.exe'),
        (Join-Path $env:LOCALAPPDATA 'Programs\Inno Setup 6\ISCC.exe')
    )
    $Compiler = $known | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
    if (-not $Compiler) {
        $command = Get-Command ISCC.exe -ErrorAction SilentlyContinue
        if ($command) { $Compiler = $command.Source }
    }
}
if (-not $Compiler) { throw 'EXE is ready. Install Inno Setup 6 or pass -Compiler to build the Windows installer.' }
& $Compiler "/DAppVersion=$version" "/DAppUserModelID=$appUserModelId" 'installer\setup.iss'
if ($LASTEXITCODE -ne 0) { throw 'Installer build failed.' }
