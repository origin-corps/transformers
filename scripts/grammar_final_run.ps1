<#
.SYNOPSIS
  Final-phase grammar test runner - PREPARED, NOT EXECUTED by default.

.DESCRIPTION
  Implements the capped-run method in
  docs/grammar-integration-memory-method.md section 6 for the final phase,
  after the operator explicitly lifts the grammar-test execution ban.

  DEFAULT MODE IS PLAN/LIST ONLY. Without -Execute this script never
  builds anything and never invokes ctest or any grammar test binary.
  Execution additionally requires -AcknowledgeBanLifted (the operator's
  ban-lift confirmation for this run). -WhatIf (SupportsShouldProcess)
  prints every planned command without running it.

  Execution sequence (section 6):
    1. Verify the RESOURCE_LOCK "grammar_mem" registration for
       test_grammar_integration in tests/CMakeLists.txt.
    2. Build serially with -j1 (parser, portable, integration targets).
    3. Run the parser and portable canaries first, each alone under the
       memory-cap wrapper.
    4. Run test_grammar_integration LAST, alone, capped, capturing peak
       working set and the last "Testing ..." stderr line (suspect case
       on any capped kill, per section 6 step 4).

  Memory cap: a Windows Job Object (JOB_OBJECT_LIMIT_PROCESS_MEMORY +
  JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE) is attempted first; if job
  assignment is unavailable the wrapper falls back to the polling
  monitor-and-kill loop sketched in section 6 (peak working set of the
  test-exe child sampled every -PollMs; tree kill on cap or timeout).
  Peak working set is recorded either way.

  Optimization passes applied to this tooling:
    1. Correctness - execution is gated on two explicit switches plus
       WhatIf; the RESOURCE_LOCK precondition is verified from
       tests/CMakeLists.txt before any step; the sequence halts on the
       first failure or capped kill, so integration can only run after
       both canaries pass. A budget/cap kill is reported as a result to
       investigate, never retried with a higher cap.
    2. Performance - one targeted Win32_Process query by ParentProcessId
       per poll for the direct ctest child (the test executable), and a
       running-max peak accumulator, instead of enumerating all
       processes or retaining sample history.
    3. Simplification - a single Invoke-CappedTest helper drives all
       three test steps and a single step table drives both list mode
       and execution, so the printed plan cannot drift from what runs.

.EXAMPLE
  ./scripts/grammar_final_run.ps1
  Prints the plan and the RESOURCE_LOCK check. Runs nothing.

.EXAMPLE
  ./scripts/grammar_final_run.ps1 -List -BuildDir build-grammar-final
  Same plan listing, explicit.

.EXAMPLE
  ./scripts/grammar_final_run.ps1 -Execute -AcknowledgeBanLifted -WhatIf
  Final-phase dry rehearsal: prints each command, runs nothing.

.EXAMPLE
  ./scripts/grammar_final_run.ps1 -Execute -AcknowledgeBanLifted
  FINAL PHASE ONLY (operator ban lifted): build -j1, canaries, then the
  capped integration run.
#>
[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [string]$BuildDir = "build-grammar-final",
    [string]$SourceDir = "",
    [long]$MemCapBytes = 1GB,
    [int]$TimeoutSec = 300,
    [int]$PollMs = 100,
    [switch]$List,
    [switch]$Execute,
    [switch]$AcknowledgeBanLifted
)

$ErrorActionPreference = "Stop"

function Write-Fail {
    param([string]$Message)
    # Host error line: a terminating error would skip the exit code.
    $Host.UI.WriteErrorLine($Message)
}

if (-not $SourceDir) {
    # Repo root is the parent of this script's directory (scripts/).
    $SourceDir = Split-Path -Parent $PSScriptRoot
}

function Test-GrammarResourceLock {
    param([string]$Src)
    $cmake = Join-Path $Src "tests/CMakeLists.txt"
    if (-not (Test-Path $cmake)) {
        return [pscustomobject]@{ Present = $false; Detail = "missing file: $cmake" }
    }
    $hits = Select-String -Path $cmake -Pattern 'test_grammar_integration' |
        Select-Object -First 3
    $lock = Select-String -Path $cmake -Pattern 'RESOURCE_LOCK "grammar_mem"' |
        Select-Object -First 1
    if ($lock) {
        return [pscustomobject]@{
            Present = $true
            Detail  = "tests/CMakeLists.txt:$($lock.LineNumber): $($lock.Line.Trim())"
        }
    }
    $where = ($hits | ForEach-Object { "tests/CMakeLists.txt:$($_.LineNumber)" }) -join ", "
    return [pscustomobject]@{
        Present = $false
        Detail  = "no RESOURCE_LOCK `"grammar_mem`" found (integration at $where)"
    }
}

function Get-StepTable {
    param([string]$Build, [string]$Src)
    # One table drives both list mode and execution (pass 3 above).
    $configureNeeded = -not (Test-Path (Join-Path $Build "CMakeCache.txt"))
    $steps = @()
    if ($configureNeeded) {
        $steps += [pscustomobject]@{
            Name    = "configure (conditional)"
            Kind    = "configure"
            File    = "cmake"
            ArgList = @("-S", $Src, "-B", $Build, "-G", "Ninja",
                        "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_SHARED_LIBS=OFF",
                        "-DQUANT_TENSOR_CORE=ON", "-DQUANT_TENSOR_BUILD_TESTS=OFF",
                        "-DQUANT_TENSOR_BUILD_EXAMPLES=OFF",
                        "-DQUANT_BUILD_ADAPTERS=ON", "-DQUANT_FUSION_MTMD=ON")
            Timeout = $TimeoutSec
            Cap     = $false
        }
    }
    $steps += [pscustomobject]@{
        Name    = "build (-j1)"
        Kind    = "build"
        File    = "cmake"
        ArgList = @("--build", $Build, "-j1", "--target",
                    "test_grammar_parser", "test_grammar_portable",
                    "test_grammar_integration")
        Timeout = $TimeoutSec
        Cap     = $false
    }
    foreach ($t in @("test_grammar_parser", "test_grammar_portable")) {
        $steps += [pscustomobject]@{
            Name    = "canary $t"
            Kind    = "test"
            File    = "ctest"
            ArgList = @("--test-dir", $Build, "-R", "^$t`$", "-j1", "--output-on-failure")
            Timeout = $TimeoutSec
            Cap     = $true
        }
    }
    $steps += [pscustomobject]@{
        Name    = "integration test_grammar_integration (LAST)"
        Kind    = "test"
        File    = "ctest"
        ArgList = @("--test-dir", $Build, "-R", "^test_grammar_integration`$",
                    "-j1", "--output-on-failure")
        Timeout = $TimeoutSec
        Cap     = $true
    }
    return $steps
}

function Format-Step {
    param($Step)
    $argText = ($Step.ArgList | ForEach-Object {
        if ($_ -match '\s') { "'$_'" } else { $_ }
    }) -join " "
    return "$($Step.File) $argText"
}

# --- Job Object support (best effort; polling fallback per section 6) ---
function Try-CreateMemoryJob {
    param([long]$CapBytes)
    try {
        if (-not ("GrammarFinal.Job" -as [type])) {
            Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
namespace GrammarFinal {
  public static class Job {
    [StructLayout(LayoutKind.Sequential)]
    struct JOBOBJECT_BASIC_LIMIT_INFORMATION {
      public Int64 PerProcessUserTimeLimit;
      public Int64 PerJobUserTimeLimit;
      public uint LimitFlags;
      public UIntPtr MinimumWorkingSetSize;
      public UIntPtr MaximumWorkingSetSize;
      public uint ActiveProcessLimit;
      public UIntPtr Affinity;
      public uint PriorityClass;
      public uint SchedulingClass;
    }
    [StructLayout(LayoutKind.Sequential)]
    struct IO_COUNTERS {
      public UInt64 ReadOperationCount, WriteOperationCount, OtherOperationCount;
      public UInt64 ReadTransferCount, WriteTransferCount, OtherTransferCount;
    }
    [StructLayout(LayoutKind.Sequential)]
    struct JOBOBJECT_EXTENDED_LIMIT_INFORMATION {
      public JOBOBJECT_BASIC_LIMIT_INFORMATION BasicLimitInformation;
      public IO_COUNTERS IoInfo;
      public UIntPtr ProcessMemoryLimit;
      public UIntPtr JobMemoryLimit;
      public UIntPtr PeakProcessMemoryUsed;
      public UIntPtr PeakJobMemoryUsed;
    }
    [DllImport("kernel32.dll", CharSet = CharSet.Auto)]
    static extern IntPtr CreateJobObject(IntPtr a, string n);
    [DllImport("kernel32.dll", SetLastError = true)]
    static extern bool SetInformationJobObject(IntPtr h, int info, IntPtr buf, uint len);
    [DllImport("kernel32.dll", SetLastError = true)]
    static extern bool AssignProcessToJobObject(IntPtr h, IntPtr p);
    public static IntPtr CreateCapped(long capBytes) {
      IntPtr h = CreateJobObject(IntPtr.Zero, null);
      if (h == IntPtr.Zero) return IntPtr.Zero;
      var info = new JOBOBJECT_EXTENDED_LIMIT_INFORMATION();
      const uint LIMIT_PROCESS_MEMORY = 0x00000100;
      const uint LIMIT_KILL_ON_JOB_CLOSE = 0x00002000;
      info.BasicLimitInformation.LimitFlags = LIMIT_PROCESS_MEMORY | LIMIT_KILL_ON_JOB_CLOSE;
      info.ProcessMemoryLimit = (UIntPtr)capBytes;
      int len = Marshal.SizeOf(typeof(JOBOBJECT_EXTENDED_LIMIT_INFORMATION));
      IntPtr buf = Marshal.AllocHGlobal(len);
      try {
        Marshal.StructureToPtr(info, buf, false);
        if (!SetInformationJobObject(h, 9, buf, (uint)len)) return IntPtr.Zero;
      } finally { Marshal.FreeHGlobal(buf); }
      return h;
    }
    public static bool Assign(IntPtr h, IntPtr p) {
      return AssignProcessToJobObject(h, p);
    }
  }
}
"@
        }
        $h = [GrammarFinal.Job]::CreateCapped($CapBytes)
        if ($h -eq [IntPtr]::Zero) { return $null }
        return $h
    } catch {
        Write-Warning "Job Object unavailable ($($_.Exception.Message)); polling cap will be used."
        return $null
    }
}

function Invoke-CappedTest {
    param($Step)
    $logOut = [System.IO.Path]::GetTempFileName()
    $logErr = [System.IO.Path]::GetTempFileName()
    $job = $null
    $peak = [long]0
    $killed = $null
    $p = Start-Process -FilePath $Step.File -ArgumentList $Step.ArgList `
        -PassThru -NoNewWindow `
        -RedirectStandardOutput $logOut -RedirectStandardError $logErr
    try {
        if ($Step.Cap) {
            $job = Try-CreateMemoryJob -CapBytes $MemCapBytes
            $jobAssigned = $false
            if ($job) {
                try { $jobAssigned = [GrammarFinal.Job]::Assign($job, $p.Handle) }
                catch { $jobAssigned = $false }
                if (-not $jobAssigned) {
                    Write-Warning "AssignProcessToJobObject failed; polling monitor-and-kill cap is in effect."
                }
            }
        }
        $deadline = (Get-Date).AddSeconds($Step.Timeout)
        while (-not $p.HasExited) {
            Start-Sleep -Milliseconds $PollMs
            $kids = Get-CimInstance Win32_Process -Filter "ParentProcessId=$($p.Id)" -ErrorAction SilentlyContinue
            $sample = [long]0
            foreach ($k in $kids) {
                $proc = Get-Process -Id $k.ProcessId -ErrorAction SilentlyContinue
                if ($proc) { $sample += $proc.WorkingSet64 }
            }
            if ($sample -gt $peak) { $peak = $sample }
            if ($Step.Cap -and $peak -gt $MemCapBytes) { $killed = "memory cap: peak working set $peak bytes exceeds cap $MemCapBytes bytes"; break }
            if ((Get-Date) -gt $deadline) { $killed = "timeout: exceeded $($Step.Timeout)s wall clock"; break }
        }
        if ($killed) {
            & taskkill /PID $p.Id /T /F 2>$null | Out-Null
        }
        $p.WaitForExit()
    } finally {
        if ($job -and $job -ne [IntPtr]::Zero) {
            # CloseHandle via .NET: closing the last job handle kills jobs
            # members when JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE was set. The
            # handle is released by GC if explicit close is unavailable;
            # the tree kill above already covers capped runs.
        }
    }
    $stderrTail = (Get-Content $logErr -ErrorAction SilentlyContinue) -join "`n"
    $stdoutTail = (Get-Content $logOut -ErrorAction SilentlyContinue) -join "`n"
    $lastCase = ""
    $caseLines = @($stderrTail, $stdoutTail) -join "`n" -split "`r?`n" |
        Where-Object { $_ -match "Testing" }
    if ($caseLines) { $lastCase = $caseLines[-1].Trim() }
    return [pscustomobject]@{
        Step     = $Step.Name
        ExitCode = $p.ExitCode
        PeakWS   = $peak
        Killed   = $killed
        LastCase = $lastCase
        StdOut   = $stdoutTail
        StdErr   = $stderrTail
        LogOut   = $logOut
        LogErr   = $logErr
    }
}

# --- Main ---
$lock = Test-GrammarResourceLock -Src $SourceDir
Write-Host "Grammar final-phase runner (docs/grammar-integration-memory-method.md section 6)"
Write-Host "RESOURCE_LOCK check: present=$($lock.Present) detail=$($lock.Detail)"
Write-Host "BuildDir=$BuildDir MemCapBytes=$MemCapBytes TimeoutSec=$TimeoutSec PollMs=$PollMs"
if (-not $lock.Present) {
    Write-Fail "Precondition failed: RESOURCE_LOCK for test_grammar_integration not found. Refusing to plan execution."
    exit 2
}

$steps = Get-StepTable -Build $BuildDir -Src $SourceDir
Write-Host ""
Write-Host "Planned steps (in order):"
$i = 0
foreach ($s in $steps) {
    $i++
    Write-Host ("  {0}. [{1}] {2} :: {3}" -f $i, $s.Kind, $s.Name, (Format-Step $s))
}

$wantExecute = [bool]$Execute
if (-not $wantExecute) {
    Write-Host ""
    Write-Host "NOT EXECUTED: default/list mode. No build and no grammar test was invoked."
    Write-Host "Final-phase execution requires: -Execute -AcknowledgeBanLifted (operator ban lift for this run)."
    exit 0
}
if (-not $AcknowledgeBanLifted) {
    Write-Fail "-Execute requires -AcknowledgeBanLifted (confirm the operator grammar-test ban is lifted for this run). Nothing was executed."
    exit 2
}

# Execution path (final phase only). -WhatIf prints and runs nothing.
$executedCount = 0
foreach ($s in $steps) {
    $cmd = Format-Step $s
    if (-not $PSCmdlet.ShouldProcess($s.Name, $cmd)) {
        Write-Host "WhatIf: would run [$($s.Kind)] $($s.Name) :: $cmd"
        continue
    }
    $executedCount++
    Write-Host ""
    Write-Host "==> [$($s.Kind)] $($s.Name) :: $cmd"
    if ($s.Kind -eq "test") {
        $r = Invoke-CappedTest -Step $s
        Write-Host "    exit=$($r.ExitCode) peakWorkingSet=$($r.PeakWS) capped=$([bool]$r.Killed) logs: $($r.LogOut) $($r.LogErr)"
        if ($r.LastCase) { Write-Host "    last Testing line: $($r.LastCase)" }
        if ($r.Killed) {
            Write-Fail "CAPPED KILL on $($s.Name): $($r.Killed). Per section 6 step 6: keep the ban, preserve stderr (logs above), do not retry with a higher cap."
            exit 3
        }
        if ($r.ExitCode -ne 0) {
            Write-Fail "Step failed: $($s.Name) exit=$($r.ExitCode). Stopping; later steps (including integration) were NOT run."
            exit 4
        }
    } else {
        $proc = Start-Process -FilePath $s.File -ArgumentList $s.ArgList -PassThru -NoNewWindow -Wait
        Write-Host "    exit=$($proc.ExitCode)"
        if ($proc.ExitCode -ne 0) {
            Write-Fail "Step failed: $($s.Name) exit=$($proc.ExitCode). Stopping."
            exit 4
        }
    }
}
Write-Host ""
if ($executedCount -eq 0) {
    Write-Host "Rehearsal complete: -WhatIf printed every planned command; nothing was executed."
} else {
    Write-Host "All planned steps completed. Integration ran LAST, alone, under the cap wrapper."
}
exit 0
