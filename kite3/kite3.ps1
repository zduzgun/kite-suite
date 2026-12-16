#!/usr/bin/env pwsh
$ErrorActionPreference = "Stop"
$ScriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Definition
$CliScript = Join-Path $ScriptRoot "launcher\kite3_cli.py"

if ($env:KITE3_PYTHON) {
    & $env:KITE3_PYTHON $CliScript @args
    exit $LASTEXITCODE
}

if (Get-Command python -ErrorAction SilentlyContinue) {
    & python $CliScript @args
    exit $LASTEXITCODE
}

& py -3 $CliScript @args
exit $LASTEXITCODE
