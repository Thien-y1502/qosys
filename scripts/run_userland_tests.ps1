$ErrorActionPreference = 'Stop'

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$userland = Join-Path $repoRoot 'userland'
$toolRoot = Join-Path $env:LOCALAPPDATA 'QOSys\llvm-mingw-20261104-ucrt-x86_64'
$bin = Join-Path $toolRoot 'bin'
$linker = Join-Path $bin 'x86_64-w64-mingw32-clang.exe'

if (-not (Test-Path -LiteralPath $linker -PathType Leaf)) {
    throw "Required LLVM-MinGW linker missing: $linker"
}

$oldPath = $env:PATH
$oldCargoLinker = $env:CARGO_TARGET_X86_64_PC_WINDOWS_GNULLVM_LINKER
try {
    $env:PATH = "$bin;$oldPath"
    $env:CARGO_TARGET_X86_64_PC_WINDOWS_GNULLVM_LINKER = $linker
    Push-Location $userland
    try {
        & cargo test --workspace --target x86_64-pc-windows-gnullvm
        if ($LASTEXITCODE -ne 0) {
            throw "Userland host unit tests failed with exit code $LASTEXITCODE"
        }
    }
    finally {
        Pop-Location
    }
}
finally {
    $env:PATH = $oldPath
    if ($null -eq $oldCargoLinker) {
        Remove-Item Env:CARGO_TARGET_X86_64_PC_WINDOWS_GNULLVM_LINKER -ErrorAction SilentlyContinue
    } else {
        $env:CARGO_TARGET_X86_64_PC_WINDOWS_GNULLVM_LINKER = $oldCargoLinker
    }
}
