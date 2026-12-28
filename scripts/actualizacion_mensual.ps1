<#
.SYNOPSIS
    Job mensual: ingesta automática + limpieza + scoring + monitoreo, con log por ejecución.

.DESCRIPTION
    Pensado para el Programador de tareas de Windows. Corre desde la raíz del repo, usa el venv
    del proyecto y deja un log en logs/. Devuelve el código del pipeline (0 = ok) para que la
    tarea programada registre los fallos.

    Registrar (una vez, PowerShell como tu usuario; el día 5 da margen a registros tardíos):
        .\scripts\actualizacion_mensual.ps1 -Registrar

    Ejecutar a mano:
        .\scripts\actualizacion_mensual.ps1
#>
[CmdletBinding()]
param(
    [switch]$Registrar,
    [int]$RetencionLogs = 12
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repo '.venv\Scripts\python.exe'

if ($Registrar) {
    $accion = New-ScheduledTaskAction -Execute 'powershell.exe' `
        -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$PSCommandPath`"" `
        -WorkingDirectory $repo
    # Día 5 de cada mes a las 03:00 (trigger mensual vía CIM: New-ScheduledTaskTrigger no lo ofrece).
    $clase = Get-CimClass -Namespace ROOT\Microsoft\Windows\TaskScheduler `
        -ClassName MSFT_TaskMonthlyTrigger
    $trigger = New-CimInstance -CimClass $clase -ClientOnly -Property @{
        DaysOfMonth = 16      # bitmask: bit 4 = día 5
        MonthsOfYear = 4095   # los 12 meses
        StartBoundary = (Get-Date -Day 5 -Hour 3 -Minute 0 -Second 0).ToString('s')
        Enabled = $true
    }
    $config = New-ScheduledTaskSettingsSet -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Hours 4) `
        -RestartCount 2 -RestartInterval (New-TimeSpan -Minutes 30)
    Register-ScheduledTask -TaskName 'RiesgoContratos-Mensual' -Action $accion -Trigger $trigger `
        -Settings $config -Description 'Pipeline mensual SECOP II (riesgo-contratos)' -Force | Out-Null
    Write-Host "Tarea 'RiesgoContratos-Mensual' registrada (día 5, 03:00; corre al encender si se perdió)."
    exit 0
}

if (-not (Test-Path $python)) { throw "No existe el venv: $python" }

$logs = Join-Path $repo 'logs'
New-Item -ItemType Directory -Force -Path $logs | Out-Null
$log = Join-Path $logs ("pipeline_{0:yyyyMMdd_HHmmss}.log" -f (Get-Date))

Push-Location $repo
try {
    # Python escribe sus logs en stderr. Con 'Stop', Windows PowerShell 5.1 toma la primera línea
    # como error y aborta; el resultado real lo da el código de salida.
    $ErrorActionPreference = 'Continue'
    & $python -m riesgo_contratos.pipeline --actualizar 2>&1 | ForEach-Object { "$_" } |
        Tee-Object -FilePath $log
    $codigo = $LASTEXITCODE
} finally {
    $ErrorActionPreference = 'Stop'
    Pop-Location
}

Get-ChildItem $logs -Filter 'pipeline_*.log' | Sort-Object Name -Descending |
    Select-Object -Skip $RetencionLogs | Remove-Item -Force

Write-Host "Pipeline terminó con código $codigo. Log: $log"
exit $codigo
