$ErrorActionPreference = "Stop"
$env:DOTNET_ROOT="$PWD\data\compiler\dotnet7"
$env:NNCASE_PLUGIN_PATH="$PWD\.venv\Lib\site-packages\nncase\modules\kpu"
$env:Path="$env:DOTNET_ROOT;$PWD\.venv\Lib\site-packages;$env:Path"
$env:PYTHONUTF8="1"
$env:OMP_NUM_THREADS="1"
$env:OPENBLAS_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$py = ".venv/Scripts/python.exe"
& $py -u -m pc.lamp_train
if ($LASTEXITCODE -ne 0) {throw "Tail training failed"}
& $py -u -m pc.compile_kmodel --nncase-version 2.10.0 --samples 64 --model results/lamp/candidate/tomato.onnx --output results/lamp/quantized
if ($LASTEXITCODE -ne 0) {throw "Compiler failed"}
& $py -u -m pc.lamp_sim quantized --jobs 8
if ($LASTEXITCODE -ne 0) {throw "Simulation failed"}
