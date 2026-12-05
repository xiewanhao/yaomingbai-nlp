param([Parameter(Mandatory=$true)][int]$WaitForProcessId)
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
$taskPython = Join-Path $taskRoot '.venv\Scripts\python.exe'
Set-Location -LiteralPath $taskRoot
function Invoke-TaskPython([string[]]$TaskArgs) {
    & $taskPython -X utf8 @TaskArgs
    if ($LASTEXITCODE -ne 0) { throw "Python task failed with exit code $LASTEXITCODE" }
}
$taskProcess = Get-CimInstance Win32_Process -Filter "ProcessId=$WaitForProcessId"
if ($taskProcess) {
    if ($taskProcess.CommandLine -notlike '*yaomingbai.train*--output-dir models/yaomingbai-ner-v2-silver-dev-b8*') {
        throw 'The process does not match this project training run'
    }
    Write-Output 'Waiting for the verified CRF training process'
    try { Wait-Process -Id $WaitForProcessId -ErrorAction Stop } catch {
        if (Get-Process -Id $WaitForProcessId -ErrorAction SilentlyContinue) { throw }
    }
}
if (-not (Test-Path -LiteralPath 'models/yaomingbai-ner-v2-silver-dev-b8/validation_selection.json')) {
    throw 'CRF run did not finish successfully; no follow-on experiments launched'
}
Invoke-TaskPython @('-m','yaomingbai.train','--data-dir','data/processed/v1',
 '--base-model','models/base/bert-base-chinese','--output-dir','models/yaomingbai-softmax-round2-b8',
 '--decoder','softmax','--epochs','5','--batch-size','8','--eval-batch-size','8',
 '--lr','3e-5','--head-lr','1e-4','--seed','42','--validation-only','--log-every','200')
Invoke-TaskPython @('scripts/select_round2.py')
$taskSelection = Get-Content -LiteralPath 'reports/round2/frozen_selection.json' -Raw -Encoding utf8 | ConvertFrom-Json
$taskProtocol = Get-Content -LiteralPath 'reports/round2/experiment_protocol.json' -Raw -Encoding utf8 | ConvertFrom-Json
Invoke-TaskPython @('scripts/evaluate_checkpoint.py','--model',$taskSelection.selected_crf.model,
 '--input','data/processed/v1/test.jsonl','--output','reports/round2/crf_test','--batch-size','8',
 '--expected-input-sha256',$taskProtocol.data_hashes.test)
Invoke-TaskPython @('scripts/evaluate_checkpoint.py','--model',$taskSelection.softmax_control.model,
 '--input','data/processed/v1/test.jsonl','--output','reports/round2/softmax_test','--batch-size','8',
 '--expected-input-sha256',$taskProtocol.data_hashes.test)
Invoke-TaskPython @('scripts/compare_local.py','--a','reports/round2/crf_test',
 '--b','reports/round2/softmax_test','--output','reports/round2/paired_comparison.json')
Invoke-TaskPython @('scripts/write_round2_results.py')
Write-Output 'ROUND2_LOCAL_TRAINING_AND_EVALUATION_COMPLETE'
