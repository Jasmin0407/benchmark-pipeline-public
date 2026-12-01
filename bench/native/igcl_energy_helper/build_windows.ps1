[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$IgclRoot,
    [ValidateSet('Release','Debug')][string]$Configuration = 'Release',
    [string]$Generator = 'Visual Studio 18 2026'
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath $IgclRoot).Path
if (-not (Test-Path -LiteralPath (Join-Path $root 'include\igcl_api.h'))) {
    throw "IGCL SDK header is missing under $root"
}
if (-not (Test-Path -LiteralPath (Join-Path $root 'Source\cApiWrapper.cpp'))) {
    throw "IGCL SDK wrapper is missing under $root"
}
$here = $PSScriptRoot
$build = Join-Path $here 'build'
cmake -S $here -B $build -G $Generator -A x64 "-DIGCL_ROOT=$root"
if ($LASTEXITCODE -ne 0) { throw 'CMake configure failed' }
cmake --build $build --config $Configuration --parallel
if ($LASTEXITCODE -ne 0) { throw 'Build failed' }
ctest --test-dir $build -C $Configuration --output-on-failure
if ($LASTEXITCODE -ne 0) { throw 'Native protocol tests failed' }
$exe = Join-Path $build "$Configuration\igcl_energy_helper.exe"
if (-not (Test-Path $exe)) { throw "Build result missing: $exe" }
Write-Host "Built: $exe"
Get-FileHash -Algorithm SHA256 -LiteralPath $exe | Format-List
