param([switch]$CpuOnly)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

$projectPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $projectPython)) {
    python -c "import sys, struct; assert (3, 11) <= sys.version_info < (3, 15) and struct.calcsize('P') == 8"
    if ($LASTEXITCODE -ne 0) { throw 'Install 64-bit Python 3.11-3.14.' }
    python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the virtual environment.' }
}

$runtime = if ($CpuOnly) { 'cpu' } else { 'gpu' }
$obsolete = if ($CpuOnly) { 'onnxruntime-directml' } else { 'onnxruntime' }
$probe = & $projectPython -m pip list --format=json | ConvertFrom-Json
if ($probe.name -contains $obsolete) {
    & $projectPython -m pip uninstall -y $obsolete
    if ($LASTEXITCODE -ne 0) { throw 'Could not switch the ONNX Runtime package.' }
    $desired = if ($CpuOnly) { 'onnxruntime>=1.21,<2' } else { 'onnxruntime-directml>=1.21,<2' }
    & $projectPython -m pip install --force-reinstall --no-deps $desired
    if ($LASTEXITCODE -ne 0) { throw 'Could not install the selected ONNX Runtime package.' }
}
& $projectPython -m pip install -e ".[dev,$runtime]"
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
