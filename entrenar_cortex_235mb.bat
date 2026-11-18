@echo off
rem ==========================================================================
rem  Logos-Cortex: entrena el cerebro completo (235 MB, semilla 1) con el
rem  Cortex Latente en la GPU y las tablas en la CPU, y lo evalua.
rem  Necesita una GPU NVIDIA con CUDA 12-13 (probado en una RTX 3070),
rem  ~10 GB de RAM y ~18 GB libres en disco.
rem  - Guarda checkpoints\logos_brain.bin cada 10 minutos.
rem  - Ctrl+C guarda lo aprendido.
rem  - Al final deja la evaluacion en checkpoints\evaluacion_cortex_235mb.txt
rem ==========================================================================
chcp 65001 >nul
pushd "%~dp0"

if exist checkpoints\logos_brain.bin (
  echo Ya hay un cerebro en checkpoints\logos_brain.bin.
  echo Este script entrena uno nuevo desde cero y lo sustituye.
  choice /C SN /M "Seguir"
  if errorlevel 2 goto fin
)

echo Compilando con GPU...
cargo build --release --features gpu --target-dir target-gpu --quiet
if errorlevel 1 goto error

echo Inicio del entrenamiento: %date% %time%
target-gpu\release\logos.exe entrenar --cortex --desde-cero --bytes 235000000 --semilla 1 --telemetria 20000000
if errorlevel 1 goto error
echo Fin del entrenamiento: %date% %time%

echo Evaluando...
target-gpu\release\logos.exe evaluar --muestras 30 --semilla 1 > checkpoints\evaluacion_cortex_235mb.txt 2>&1
type checkpoints\evaluacion_cortex_235mb.txt
echo.
echo Evaluacion guardada en checkpoints\evaluacion_cortex_235mb.txt
goto fin

:error
echo Termino con un error (mira los mensajes de arriba).

:fin
popd
pause
