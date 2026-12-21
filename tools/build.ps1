# Serialized build helper (see docs/project/PROJECT_LAYOUT.md).
#
# Concurrent builds write into shared output directories, and simultaneous
# /t:Rebuild invocations delete each other's files. This wrapper takes an
# exclusive workspace lock around the build and stages the final library
# artifacts into build\artifacts\<cfg>\ so hardware runs never race with builds.
#
# Usage:
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools\build.ps1 [-Config Debug|Release] [-Rebuild] [-Target Build] [-VglCompat]
#
# Default is the PURE sgxl build (SGXL_OPTION_VGL_COMPAT undefined): the library has no vgl* APIs or
# helpers, and the solution builds only sgxl plus the pure tests. Pass -VglCompat to build the
# library with SGXL_OPTION_VGL_COMPAT defined (via the SGXL_VGL_COMPAT MSBuild property, which
# appends that macro to the project's direct preprocessor definitions) and also build the VitaGL
# compatibility test apps (they are excluded from the default solution build in sgxl.sln; the VGL
# test projects define SGXL_OPTION_VGL_COMPAT directly).
param(
	[ValidateSet('Debug', 'Release')]
	[string]$Config = 'Release',
	[switch]$Rebuild,
	[switch]$DryRun,
	[switch]$VglCompat,
	[string]$Target = 'Build',
	[string]$Solution = '',
	[int]$LockTimeoutSec = 900
)

$ErrorActionPreference = 'Stop'

$msbuild = 'C:\Program Files (x86)\Microsoft Visual Studio\2017\Community\MSBuild\15.0\Bin\MSBuild.exe'
if (-not (Test-Path $msbuild)) { throw "MSBuild not found: $msbuild" }

$root = Split-Path $PSScriptRoot -Parent
$defaultSolution = Join-Path $root 'sgxl.sln'
if ($Solution -eq '') { $Solution = $defaultSolution }
if ($Rebuild) { $Target = 'Rebuild' }
$vglValue = if ($VglCompat) { 'true' } else { 'false' }
$vglTestProjects = @(
	'tests\sgxl_smoke\sgxl_smoke.vcxproj',
	'tests\shader_probe\shader_probe.vcxproj',
	'tests\gl1_test\gl1_test.vcxproj',
	'tests\gl2_test\gl2_test.vcxproj',
	'tests\clear_test\clear_test.vcxproj',
	'tests\multi_program_test\multi_program_test.vcxproj',
	'tests\texture_test\texture_test.vcxproj',
	'tests\vitaGL_samples\vitaGL_samples.vcxproj'
)

$lockPath = Join-Path $root '.build.lock'
$artifactDir = Join-Path $root "build\artifacts\$Config"
New-Item -ItemType Directory -Force -Path $artifactDir | Out-Null

$deadline = (Get-Date).AddSeconds($LockTimeoutSec)
$lock = $null
while (-not $lock) {
	try {
		$lock = [System.IO.File]::Open($lockPath, [System.IO.FileMode]::CreateNew,
			[System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None)
	}
	catch {
		if ((Get-Date) -gt $deadline) { throw "build lock timeout: $lockPath" }
		Start-Sleep -Milliseconds 700
	}
}

try {
	Write-Host "build lock acquired: $Solution ($Config|PSVita /t:$Target) dryRun=$DryRun vglCompat=$VglCompat"
	$msbuildArgs = @($Solution, "/p:Configuration=$Config", '/p:Platform=PSVita',
		"/p:SGXL_VGL_COMPAT=$vglValue", "/t:$Target", '/nologo', '/v:minimal')
	if ($DryRun) { $msbuildArgs += '/p:SGXL_KICK_DRY_RUN=true' }
	& $msbuild @msbuildArgs
	$code = $LASTEXITCODE
	if ($code -ne 0) {
		Write-Host "BUILD FAILED (exit $code)"
		exit $code
	}

	# Solution builds put OutDir under the solution root ($root\PSVita_<cfg>); project-
	# only builds put it under the project directory ($root\sgxl\PSVita_<cfg>). Prefer
	# the solution-root output (fresh) and fail loudly when neither exists instead of
	# silently reporting success with stale/missing staged artifacts.
	$prxCandidates = @(
		(Join-Path $root "PSVita_$Config\sgxl.suprx"),
		(Join-Path $root "sgxl\PSVita_$Config\sgxl.suprx")
	)
	$stubCandidates = @(
		(Join-Path $root "PSVita_$Config\sgxl_stub.a"),
		(Join-Path $root "sgxl\PSVita_$Config\sgxl_stub.a")
	)
	$prx = $prxCandidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
	$stub = $stubCandidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
	if (-not $prx) { throw "built sgxl.suprx not found (looked in: $($prxCandidates -join ', '))" }
	if ($DryRun) {
		# Dry-run binaries are staged separately so they never overwrite a live build.
		$artifactDir = Join-Path $root "build\artifacts\dryrun\$Config"
		New-Item -ItemType Directory -Force -Path $artifactDir | Out-Null
		Copy-Item -LiteralPath $prx -Destination (Join-Path $artifactDir 'sgxl.suprx') -Force
		Write-Host "dry-run build staged in $artifactDir (never calls SGXKickTA)"
	} else {
		if (-not $stub) { throw "built sgxl_stub.a not found (looked in: $($stubCandidates -join ', '))" }
		Copy-Item -LiteralPath $prx -Destination (Join-Path $artifactDir 'sgxl.suprx') -Force
		Copy-Item -LiteralPath $stub -Destination (Join-Path $artifactDir 'sgxl_stub.a') -Force
	}
	# The VitaGL compatibility test apps are excluded from the default solution build so a
	# pure sgxl build never fails on vgl* link errors. Build them explicitly only in
	# -VglCompat mode, after the compat stub has been staged above.
	if ($VglCompat -and -not $DryRun) {
		foreach ($rel in $vglTestProjects) {
			$proj = Join-Path $root $rel
			if (-not (Test-Path -LiteralPath $proj)) { throw "missing vgl test project: $proj" }
			Write-Host "building vgl-compat test: $rel"
			& $msbuild $proj "/p:Configuration=$Config" '/p:Platform=PSVita' "/p:SolutionDir=$root\" "/p:SGXLStubPath=$(Join-Path $artifactDir 'sgxl_stub.a')" /t:Build /nologo /v:minimal
			if ($LASTEXITCODE -ne 0) {
				Write-Host "VGL TEST BUILD FAILED (exit $LASTEXITCODE): $rel"
				exit $LASTEXITCODE
			}
		}
	}
	Get-ChildItem -LiteralPath $artifactDir -File | Select-Object Name, Length, LastWriteTime | Format-Table -AutoSize
	Write-Host "build ok; artifacts staged in $artifactDir ($(if ($VglCompat) { 'vgl-compat' } else { 'pure sgxl' }))"
	exit 0
}
finally {
	if ($lock) { $lock.Close(); $lock.Dispose() }
	Remove-Item -LiteralPath $lockPath -ErrorAction SilentlyContinue
}
