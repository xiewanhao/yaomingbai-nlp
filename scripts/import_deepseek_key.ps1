param([switch]$FromClipboard)
& (Join-Path $PSScriptRoot 'import_api_key.ps1') -Provider deepseek -FromClipboard:$FromClipboard
