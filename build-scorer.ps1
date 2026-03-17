$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$PythonBin = if ($env:PYTHON_BIN) { $env:PYTHON_BIN } else { Join-Path $RootDir ".venv\Scripts\python.exe" }
$DistDir = if ($env:DIST_DIR) { $env:DIST_DIR } else { Join-Path $RootDir "dist" }
$BinName = if ($env:BIN_NAME) { $env:BIN_NAME } else { "fini-ml-scorer.exe" }
$Backend = if ($env:SCORER_BACKEND) { $env:SCORER_BACKEND } else { "sklearn" }

if (-not (Test-Path $PythonBin)) {
    throw "python executable not found: $PythonBin"
}

$ExcludeModules = @(
    "boto3",
    "botocore",
    "s3transfer",
    "jmespath",
    "pytest",
    "IPython",
    "tkinter",
    "PIL",
    "plotly",
    "matplotlib",
    "pandas"
)

if ($Backend -eq "sklearn") {
    $ExcludeModules += "catboost"
}

Push-Location $RootDir
try {
    & $PythonBin -m pip install -e '.[train,bundle]'

    $PyInstallerArgs = @(
        "-m", "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--strip",
        "--optimize", "2",
        "--name", $BinName,
        "--distpath", $DistDir,
        "--hidden-import", "sklearn",
        "--hidden-import", "scipy",
        "--collect-submodules", "sklearn",
        "--collect-submodules", "scipy",
        (Join-Path $RootDir "src\fini_ml\score_cli.py")
    )

    foreach ($Module in $ExcludeModules) {
        $PyInstallerArgs += @( "--exclude-module", $Module )
    }

    & $PythonBin @PyInstallerArgs
    Write-Host "built executable: $(Join-Path $DistDir $BinName)"
} finally {
    Pop-Location
}