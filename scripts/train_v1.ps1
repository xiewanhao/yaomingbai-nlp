param(
    [string]$OutputDir = 'models/yaomingbai-ner-v1',
    [int]$Epochs = 5,
    [int]$BatchSize = 32
)
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
Push-Location $taskRoot
try {
    & '.\.venv\Scripts\python.exe' -m yaomingbai.train --data-dir 'data/processed/v1' --base-model 'models/base/bert-base-chinese' --output-dir $OutputDir --decoder crf --epochs $Epochs --batch-size $BatchSize
    if ($LASTEXITCODE -ne 0) { throw "Training exited with code $LASTEXITCODE" }
} finally {
    Pop-Location
}
