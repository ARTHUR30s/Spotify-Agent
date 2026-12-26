param(
    [string]$TaskName = "SpotifyGenreAgent",
    [string]$RepoRoot = (Split-Path -Parent $PSScriptRoot)
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path $RepoRoot).Path
$PythonwPath = Join-Path $RepoRoot ".venv\Scripts\pythonw.exe"
$EntryScript = Join-Path $RepoRoot "main.py"

if (-not (Test-Path $PythonwPath)) {
    throw "Virtual environment pythonw.exe not found at: $PythonwPath"
}
if (-not (Test-Path $EntryScript)) {
    throw "Entry script not found at: $EntryScript"
}

$Action = New-ScheduledTaskAction `
    -Execute $PythonwPath `
    -Argument "main.py" `
    -WorkingDirectory $RepoRoot

$Trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME

$Settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -RestartCount 3 `
    -RestartInterval (New-TimeSpan -Minutes 1) `
    -ExecutionTimeLimit (New-TimeSpan -Days 0)

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $Action `
    -Trigger $Trigger `
    -Settings $Settings `
    -Description "Runs the Spotify multi-genre auto-playlist agent silently in the background." `
    -Force | Out-Null

Write-Host "Registered Windows Scheduled Task '$TaskName'." -ForegroundColor Green
Write-Host "  Executable : $PythonwPath"
Write-Host "  Script     : $EntryScript"
Write-Host "  WorkDir    : $RepoRoot"
Write-Host ""
Write-Host "Helpful commands:" -ForegroundColor Cyan
Write-Host "  Start now  : Start-ScheduledTask -TaskName '$TaskName'"
Write-Host "  Status     : Get-ScheduledTask -TaskName '$TaskName' | Select-Object TaskName, State"
Write-Host "  Stop       : Stop-ScheduledTask -TaskName '$TaskName'"
Write-Host "  Disable    : Disable-ScheduledTask -TaskName '$TaskName'"
Write-Host "  Remove     : Unregister-ScheduledTask -TaskName '$TaskName' -Confirm:`$false"
Write-Host ""
Write-Host "Logs are written to: $(Join-Path $RepoRoot 'agent.log')"
