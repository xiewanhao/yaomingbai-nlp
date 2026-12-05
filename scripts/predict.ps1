param(
    [Parameter(Mandatory=$true)][string]$Text,
    [ValidateSet('cpu','cuda')][string]$Device = 'cpu',
    [string]$Model = 'models/yaomingbai-ner-v1/best',
    [switch]$Traditional
)
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
Push-Location $taskRoot
$previousOutputEncoding = [Console]::OutputEncoding
try {
    [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
    $options = @('--model',$Model,'--text',$Text,'--device',$Device)
    if ($Traditional) { $options += '--normalize-traditional' }
    & '.\.venv\Scripts\python.exe' -X utf8 -m yaomingbai.predict @options
    if ($LASTEXITCODE -ne 0) { throw "Prediction exited with code $LASTEXITCODE" }
} finally {
    [Console]::OutputEncoding = $previousOutputEncoding
    Pop-Location
}
