# Moves the Ubuntu mpv window onto the glasses (the first non-primary monitor).
# Needed because Windows ignores the position Linux asks for and draws WSL windows
# on the laptop screen. Called from glasses_test.sh; you can also run it by hand.
param([string]$Title = 'theraphono', [int]$WaitSeconds = 10)

Add-Type @"
using System;
using System.Text;
using System.Runtime.InteropServices;
public class TpWin {
  [DllImport("user32.dll")] public static extern bool SetProcessDpiAwarenessContext(IntPtr v);
  public delegate bool EnumProc(IntPtr h, IntPtr l);
  [DllImport("user32.dll")] public static extern bool EnumWindows(EnumProc cb, IntPtr l);
  [DllImport("user32.dll")] public static extern bool IsWindowVisible(IntPtr h);
  [DllImport("user32.dll", CharSet=CharSet.Unicode)] public static extern int GetWindowText(IntPtr h, StringBuilder s, int n);
  [DllImport("user32.dll")] public static extern bool SetWindowPos(IntPtr h, IntPtr after, int x, int y, int w, int hh, uint f);
  [StructLayout(LayoutKind.Sequential)] public struct RECT { public int L, T, R, B; }
  [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr h, out RECT r);
}
"@
[TpWin]::SetProcessDpiAwarenessContext([IntPtr]-4) | Out-Null   # work in real pixels

Add-Type -AssemblyName System.Windows.Forms
$glasses = [System.Windows.Forms.Screen]::AllScreens | Where-Object { -not $_.Primary } | Select-Object -First 1
if (-not $glasses) { Write-Host "No second screen. Are the glasses plugged in and set to Extend (Win+P)?"; exit 1 }
$b = $glasses.Bounds

$deadline = (Get-Date).AddSeconds($WaitSeconds)
$hwnd = [IntPtr]::Zero
while ($hwnd -eq [IntPtr]::Zero -and (Get-Date) -lt $deadline) {
  [TpWin]::EnumWindows({ param($h, $l)
    if ([TpWin]::IsWindowVisible($h)) {
      $sb = New-Object Text.StringBuilder 256
      [TpWin]::GetWindowText($h, $sb, 256) | Out-Null
      if ($sb.ToString() -like "*$Title*") { $script:hwnd = $h; return $false }
    }
    $true }, [IntPtr]::Zero) | Out-Null
  if ($hwnd -eq [IntPtr]::Zero) { Start-Sleep -Milliseconds 200 }
}
if ($hwnd -eq [IntPtr]::Zero) { Write-Host "Couldn't find a window with '$Title' in its title."; exit 1 }

# HWND_TOPMOST, SWP_SHOWWINDOW
[TpWin]::SetWindowPos($hwnd, [IntPtr]-1, $b.X, $b.Y, $b.Width, $b.Height, 0x0040) | Out-Null
$r = New-Object TpWin+RECT
[TpWin]::GetWindowRect($hwnd, [ref]$r) | Out-Null
Write-Host ("Moved window to glasses: L={0} T={1} R={2} B={3}" -f $r.L, $r.T, $r.R, $r.B)
