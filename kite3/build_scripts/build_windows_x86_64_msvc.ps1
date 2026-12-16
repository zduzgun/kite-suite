<#
.SYNOPSIS
    KITE3 v1.1.0-bfhc01 — Native Windows x86_64 (MSVC or GNU) Build Script
.DESCRIPTION
    Builds kite3_c1.exe, kite3_arm_a.exe, and optionally bfhc01_rust_nms_helper.exe
    from the frozen crates under ..\engines\ using a native Windows Rust toolchain.
    Note: The official frozen release binaries (kite3_c1.exe and kite3_arm_a.exe)
    were cross-compiled with target x86_64-pc-windows-gnu (rustc 1.99.1, LLVM 23.1.1,
    linked via zig cc). No MSVC compilation or numerical/functional validation was
    performed; this script is provided only as an unvalidated custom source-build
    alternative requiring separate user validation, not established equivalence.
#>
param(
    [string]$TargetTriple = "x86_64-pc-windows-msvc",
    [string]$OutBinDir = ""
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = (Resolve-Path (Join-Path $ScriptDir "..")).Path
$EnginesDir = Join-Path $RepoRoot "engines"

if ([string]::IsNullOrWhiteSpace($OutBinDir)) {
    $OutBinDir = Join-Path $RepoRoot "bin\windows-x86_64"
}
New-Item -ItemType Directory -Force -Path $OutBinDir | Out-Null

Write-Host "[KITE3 Windows Build] Repository root : $RepoRoot"
Write-Host "[KITE3 Windows Build] Target triple   : $TargetTriple"
Write-Host "[KITE3 Windows Build] Output bin dir  : $OutBinDir"
& rustc --version
& cargo --version

Push-Location (Join-Path $EnginesDir "c1_windows_port")
try {
    Write-Host "[1/2] Building C1 engine (engines/c1_windows_port)..."
    & cargo build --release --locked --target $TargetTriple
    if ($LASTEXITCODE -ne 0) { throw "Cargo build failed for c1_windows_port" }
    Copy-Item -Force "target\$TargetTriple\release\kite3.exe" (Join-Path $OutBinDir "kite3_c1.exe")
} finally {
    Pop-Location
}

Push-Location (Join-Path $EnginesDir "arm_a_windows_port")
try {
    Write-Host "[2/2] Building Arm A engine (engines/arm_a_windows_port)..."
    & cargo build --release --locked --target $TargetTriple
    if ($LASTEXITCODE -ne 0) { throw "Cargo build failed for arm_a_windows_port" }
    Copy-Item -Force "target\$TargetTriple\release\kite3.exe" (Join-Path $OutBinDir "kite3_arm_a.exe")
} finally {
    Pop-Location
}

Get-FileHash -Algorithm SHA256 (Join-Path $OutBinDir "kite3_c1.exe"), (Join-Path $OutBinDir "kite3_arm_a.exe") | Format-List
