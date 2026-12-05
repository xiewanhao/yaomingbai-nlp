param(
    [Parameter(Mandatory=$true)][ValidateSet('deepseek','doubao')][string]$Provider,
    [Parameter(Mandatory=$true)][string]$Model,
    [ValidateRange(1,3600)][int]$Limit = 1,
    [ValidateRange(1,64)][int]$Workers = 1,
    [string]$OutputDir = '',
    [ValidateSet('chinese','english')][string]$Dataset = 'chinese',
    [switch]$Resume,
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$pythonExe = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) { throw 'Project Python environment not found.' }
if (-not $OutputDir) {
    $OutputDir = Join-Path $projectRoot ('reports\api_runs\' + $Provider + '_' + (Get-Date -Format 'yyyyMMdd_HHmmss'))
}
$bundle = if ($Dataset -eq 'english') { 'data/benchmarks/english_silver' } else { 'data/benchmarks/round2_silver' }
$reference = if ($Dataset -eq 'english') { 'data/processed/english_v2/test.jsonl' } else { 'data/processed/v1/test.jsonl' }
$keyName = if ($Provider -eq 'deepseek') { 'DEEPSEEK_API_KEY' } else { 'ARK_API_KEY' }
$temporaryKey = $false
Push-Location -LiteralPath $projectRoot
try {
    if (-not $DryRun -and [string]::IsNullOrWhiteSpace([Environment]::GetEnvironmentVariable($keyName,'Process'))) {
        $localKey = Join-Path $env:LOCALAPPDATA "Yaomingbai\$Provider-key.dpapi"
        if (Test-Path -LiteralPath $localKey -PathType Leaf) {
            $secureKey = ConvertTo-SecureString ([IO.File]::ReadAllText($localKey))
        } else {
            $secureKey = Read-Host "Enter $keyName (hidden; kept only for this run)" -AsSecureString
        }
        $keyPointer = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secureKey)
        try {
            [Environment]::SetEnvironmentVariable($keyName, [Runtime.InteropServices.Marshal]::PtrToStringBSTR($keyPointer), 'Process')
            $temporaryKey = $true
        } finally {
            [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($keyPointer)
            $secureKey.Dispose()
        }
    }
    $runnerArgs = @('-X','utf8','-m','yaomingbai.api_benchmark','--provider',$Provider,'--model',$Model,
                    '--workers',"$Workers",'--bundle',$bundle,'--limit',"$Limit",'--output',$OutputDir)
    if ($Resume) { $runnerArgs += '--resume' }
    if ($DryRun) { $runnerArgs += '--dry-run' }
    & $pythonExe @runnerArgs
    $runExit = $LASTEXITCODE
    if ($runExit -ne 0) { throw "API run exited with code $runExit" }
    if (-not $DryRun) {
        $metadataPath = Join-Path $OutputDir 'run_metadata.json'
        $runMetadata = Get-Content -LiteralPath $metadataPath -Encoding UTF8 -Raw | ConvertFrom-Json
        if ($runMetadata.full_coverage) {
            & $pythonExe -X utf8 -m yaomingbai.external_eval --bundle $bundle --references $reference --responses (Join-Path $OutputDir 'responses.jsonl') --run-metadata $metadataPath --output (Join-Path $OutputDir 'evaluation')
            if ($LASTEXITCODE -ne 0) { throw 'Evaluation failed; raw API outputs are preserved.' }
        } else {
            Write-Host 'Partial connectivity run saved. No full-test score produced. Use the same OutputDir and dataset with -Resume and the full sample count to continue.'
        }
    }
} finally {
    if ($temporaryKey) { [Environment]::SetEnvironmentVariable($keyName, $null, 'Process') }
    Pop-Location
}
