param(
    [ValidateSet('wesep', 'int8', 'fp32', 'all')][string]$Precision = 'int8',
    [string]$Directory = ''
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$projectPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $projectPython)) { throw 'Run install-deps.ps1 first.' }
$options = @('-m','voice_isolation.tools','download','--precision',$Precision)
if ($Directory) { $options += @('--directory',$Directory) }
& $projectPython @options
exit $LASTEXITCODE
