@echo off
setlocal enabledelayedexpansion

cd /d "%~dp0"

set "GCC_EXE="
where gcc >nul 2>nul
if %errorlevel%==0 (
    for /f "delims=" %%i in ('where gcc') do (
        set "GCC_EXE=%%i"
        goto :encontrado
    )
)

if exist "C:\Program Files (x86)\Simply Fortran 3\mingw-w64\bin\gcc.exe" (
    set "GCC_EXE=C:\Program Files (x86)\Simply Fortran 3\mingw-w64\bin\gcc.exe"
    goto :encontrado
)

set "WINGET_DIR=%LOCALAPPDATA%\Microsoft\WinGet\Packages"
if exist "%WINGET_DIR%" (
    for /d %%d in ("%WINGET_DIR%\*WinLibs*") do (
        if exist "%%d\mingw64\bin\gcc.exe" (
            set "GCC_EXE=%%d\mingw64\bin\gcc.exe"
            goto :encontrado
        )
    )
)

echo Error: no se encontro gcc en PATH, Simply Fortran ni WinLibs.
exit /b 1

:encontrado
for %%i in ("%GCC_EXE%") do set "GCC_DIR=%%~dpi"
set "PATH=%GCC_DIR%;%PATH%"
echo Usando gcc: %GCC_EXE%

if not exist "build" mkdir "build"

gcc -O2 -fopenmp -Wall -Wextra -std=c99 -shared -static-libgcc -DTOPK_BUILD_DLL topk.c topk_modelo.c -o build\topk.dll -lm
if errorlevel 1 exit /b 1

gcc -O2 -fopenmp -Wall -Wextra -std=c99 -static topk_cli.c topk.c topk_modelo.c -o build\topk.exe -lm
if errorlevel 1 exit /b 1

gcc -O3 -fopenmp -Wall -Wextra -std=c99 topk_omp.c -o build\topk_omp.exe -lm
if errorlevel 1 exit /b 1

for %%f in (libgomp-1.dll libgcc_s_seh-1.dll libwinpthread-1.dll) do (
    if exist "%GCC_DIR%%%f" copy /y "%GCC_DIR%%%f" "build\" >nul
)

echo Compilacion completada: c\build\topk.dll, c\build\topk.exe y c\build\topk_omp.exe
exit /b 0
