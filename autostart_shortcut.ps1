# ===========================================================================
#  autostart_shortcut.ps1
#  Installs (or removes) a shortcut in your personal Startup folder so the
#  brightness controller launches hidden at every logon. This needs NO admin
#  rights (unlike a scheduled task in the root folder, which Windows blocks
#  for non-elevated users on this machine).
#
#      powershell -File autostart_shortcut.ps1            # install
#      powershell -File autostart_shortcut.ps1 -Remove    # uninstall
#
#  Called by install_autostart.bat / uninstall_autostart.bat. It figures out
#  its own location, so the project folder can live anywhere.
# ===========================================================================
param([switch]$Remove)
$ErrorActionPreference = 'Stop'

$root    = $PSScriptRoot
$startup = [Environment]::GetFolderPath('Startup')
$lnkPath = Join-Path $startup 'FingerBrightness.lnk'

if ($Remove) {
    if (Test-Path $lnkPath) {
        Remove-Item $lnkPath -Force
        Write-Host "Removed auto-start shortcut: $lnkPath"
    } else {
        Write-Host "No auto-start shortcut was installed. Nothing to remove."
    }
    return
}

$pyw    = Join-Path $root '.venv\Scripts\pythonw.exe'
$script = Join-Path $root 'main.py'
if (-not (Test-Path $pyw))    { Write-Error ".venv not found at `"$pyw`". Run setup.bat first."; exit 1 }
if (-not (Test-Path $script)) { Write-Error "main.py not found at `"$script`"."; exit 1 }

# pythonw.exe has no console, so the app starts with no window and no taskbar
# flash. The shortcut just records what to run and where.
$ws  = New-Object -ComObject WScript.Shell
$lnk = $ws.CreateShortcut($lnkPath)
$lnk.TargetPath       = $pyw
$lnk.Arguments        = '"{0}" --background' -f $script
$lnk.WorkingDirectory = $root
$lnk.WindowStyle      = 7   # minimized (irrelevant for pythonw, harmless)
$lnk.Description      = 'Finger-gesture brightness controller (hidden background)'
$lnk.Save()

Write-Host "Installed auto-start shortcut: $lnkPath"
Write-Host "  target : $pyw"
Write-Host "  args   : `"$script`" --background"
Write-Host "  workdir: $root"
