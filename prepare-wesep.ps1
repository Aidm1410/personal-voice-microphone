param([string]$Directory = '')
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$projectPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $projectPython)) { throw 'Run install-deps.ps1 first.' }
if (-not $Directory) { $Directory = Join-Path $PSScriptRoot 'build\models' }
$converter = Join-Path $PSScriptRoot 'build\wesep-converter\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $converter)) {
    & $projectPython -m venv build/wesep-converter
    if ($LASTEXITCODE -ne 0) { throw 'Failed to set up the model conversion environment.' }
}
& $converter -m pip install torch==2.9.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cpu
if ($LASTEXITCODE -ne 0) { throw 'PyTorch installation failed.' }
& $converter -m pip install 'onnx>=1.18,<2' 'pyyaml>=6,<7' 'onnxruntime>=1.21,<2'
if ($LASTEXITCODE -ne 0) { throw 'Model conversion dependencies could not be installed.' }

function Get-VerifiedFile($Url, $Path, $Expected) {
    if ((Test-Path -LiteralPath $Path) -and (Get-FileHash -LiteralPath $Path).Hash -eq $Expected) { return }
    curl.exe -fL --retry 3 --connect-timeout 30 --max-time 900 $Url -o $Path
    if ($LASTEXITCODE -ne 0 -or (Get-FileHash -LiteralPath $Path).Hash -ne $Expected) { throw "Download verification failed for $Path." }
}

$pinnedWeSep = '4c899c49c300a83f9cfd0d06a4acde7894abae0c'
$pinnedWeSpeaker = '820acb41d3ea1ffe2c465375189d7578f4553996'
Get-VerifiedFile "https://codeload.github.com/wenet-e2e/wesep/zip/$pinnedWeSep" 'build/wesep-source.zip' 'C8BC252BACEC5E03D7651975610EE4CA0185CD9604B789B85C1677637E1F41BC'
Get-VerifiedFile "https://codeload.github.com/wenet-e2e/wespeaker/zip/$pinnedWeSpeaker" 'build/wespeaker-source.zip' '7AC5A9F47499DE102793651B358EC746E7EFD869D52202714F1A12334CAC1F28'
Get-VerifiedFile 'https://www.modelscope.cn/datasets/wenet/wesep_pretrained_models/resolve/b77ec86561b647a08717d4c27c9e0c971d694252/bsrnn_ecapa_vox1.tar.gz' 'build/wesep.tar.gz' 'A129B8247E47A2A2FE7407768C69A55C0F97433BA1016C943E9AFA1AD2414FFB'
Expand-Archive -LiteralPath build/wesep-source.zip -DestinationPath build/upstream -Force
Expand-Archive -LiteralPath build/wespeaker-source.zip -DestinationPath build/upstream -Force
New-Item -ItemType Directory -Force build/wesep-weights | Out-Null
tar.exe -xzf build/wesep.tar.gz -C build/wesep-weights ./avg_model.pt ./config.yaml
if ($LASTEXITCODE -ne 0) { throw 'Model archive extraction failed.' }
& $converter scripts/export-wesep.py build/wesep-weights $Directory --wesep "build/upstream/wesep-$pinnedWeSep" --wespeaker "build/upstream/wespeaker-$pinnedWeSpeaker"
if ($LASTEXITCODE -ne 0) { throw 'WeSep export failed.' }
& $projectPython -m voice_isolation.tools download --precision wesep --directory $Directory
exit $LASTEXITCODE
