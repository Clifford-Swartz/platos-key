$ErrorActionPreference = 'Stop'
$Root = $PSScriptRoot
$Runtime = 'E:\SpeedTest-Inkling\runtime'
$RefBuild = 'E:\SpeedTest-Inkling\trait-build'
$BuildDir = Join-Path $Root 'build'
New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null

# Copy public headers & import libs (read-only from trait-build, never modifying trait-build!)
foreach ($f in @('llama.h','ggml.h','ggml-cpu.h','ggml-backend.h','ggml-alloc.h','ggml-opt.h','gguf.h','json.hpp','llama.lib','ggml.lib','ggml-base.lib')) {
    Copy-Item -LiteralPath (Join-Path $RefBuild $f) -Destination (Join-Path $BuildDir $f) -Force
}

$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw 'Visual Studio x64 C++ build tools are required.' }
$vcvars = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
$msvc = & $env:ComSpec /d /c "call `"$vcvars`" >nul && set"
if ($LASTEXITCODE) { throw 'MSVC environment init failed.' }
foreach ($line in $msvc) {
    if ($line -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], 'Process') }
}

Push-Location $BuildDir
try {
    & cl.exe /nologo /std:c++17 /EHsc /MD /O2 /utf-8 /I. (Join-Path $Root 'plato-engine.cpp') llama.lib ggml.lib ggml-base.lib "/Fe:$(Join-Path $Root 'plato-engine.exe')"
    if ($LASTEXITCODE) { throw 'plato-engine compile failed' }
    Write-Host "BUILT OK: $(Join-Path $Root 'plato-engine.exe')"
} finally {
    Pop-Location
}
