param(
    [Parameter(Mandatory=$true)][ValidateSet('deepseek','doubao')][string]$Provider,
    [switch]$FromClipboard
)
$ErrorActionPreference = 'Stop'
$folder = Join-Path $env:LOCALAPPDATA 'Yaomingbai'
$destination = Join-Path $folder ("$Provider-key.dpapi")
if ($FromClipboard) {
    $value = (Get-Clipboard -Raw -ErrorAction Stop)
    $pattern = if ($Provider -eq 'deepseek') { '^sk-[A-Za-z0-9_-]{16,}$' } else { '^[A-Za-z0-9._-]{16,}$' }
    if (-not $value -or $value.Trim() -cnotmatch $pattern) {
        throw "Copy the full $Provider API key before importing."
    }
    $key = ConvertTo-SecureString $value.Trim() -AsPlainText -Force
} else {
    $key = Read-Host "$Provider API key" -AsSecureString
}
try {
    if ($key.Length -lt 16) { throw 'API key is incomplete.' }
    [IO.Directory]::CreateDirectory($folder) | Out-Null
    $tempPath = Join-Path $folder ([IO.Path]::GetRandomFileName())
    try {
        [IO.File]::WriteAllText($tempPath, (ConvertFrom-SecureString $key))
        if ([IO.File]::Exists($destination)) {
            [IO.File]::Replace($tempPath, $destination, [System.Management.Automation.Language.NullString]::Value)
        } else {
            [IO.File]::Move($tempPath, $destination)
        }
    } finally {
        if ([IO.File]::Exists($tempPath)) { [IO.File]::Delete($tempPath) }
    }
    if ($FromClipboard -and (Get-Clipboard -Raw) -ceq $value) { Set-Clipboard -Value '' }
    Write-Output "$Provider credential saved for the current Windows user."
} finally {
    $key.Dispose()
    $value = $null
}
