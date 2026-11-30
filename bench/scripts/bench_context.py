"""Run conditions shared by run_suite.py and run_studies.py.

- ``DEFAULT_PLACES``: the published CPU placement, one thread on each of the
  core complexes 1-8 (``OMP_PLACES='{8}:8:8'``, ``OMP_PROC_BIND=true``).
- ``cpu_gate()``: busy fraction of every core complex (L3 domain) the places
  touch, over a few seconds; a complex above 10% fails the gate.
- ``gpu_gate()``: utilisation and compute processes of the visible GPU; any
  other compute process or utilisation above 5% fails the gate.
- ``source_tree_sha256()``: hash of the tracked and untracked files under
  ``lib/``, ``include/`` and ``bench/`` (without ``bench/results/``), as they
  are on disk: two runs with the same hash ran the same sources.

Both gates return ``(ok, text)``; the runners record the text in the result
context and refuse to start when a gate fails (``--ignore-gate`` overrides).
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_PLACES = "{8}:8:8"
CPU_BUSY_LIMIT = 10.0  # percent, per core complex
GPU_BUSY_LIMIT = 5.0  # percent utilisation
HASHED_PATHS = ("lib", "include", "bench")
UNHASHED_PREFIXES = ("bench/results/",)


def _int_set(text: str) -> list[int]:
    """CPUs of one OpenMP place body: "8", "8,9" or "8:4[:stride]" items."""
    cpus: list[int] = []
    for item in text.split(","):
        nums = [int(v) for v in item.split(":")]
        start, length, stride = [*nums, 1, 1][:3] if len(nums) > 1 else (nums[0], 1, 1)
        cpus += [start + k * stride for k in range(length)]
    return cpus


def places_cpus(spec: str) -> list[int] | None:
    """CPU ids an explicit OMP_PLACES list names, or None (abstract names).

    Handles ``{8}:8:8`` (8 places from CPU 8, stride 8), ``{8}:8`` and
    explicit ``{0,1},{2:2}`` lists.
    """
    spec = spec.strip()
    if not spec.startswith("{"):
        return None  # cores, threads, sockets, ...
    cpus: list[int] = []
    for m in re.finditer(r"\{([^}]*)\}((?::-?\d+){0,2})", spec):
        base = _int_set(m.group(1))
        rep = [int(v) for v in m.group(2).split(":")[1:]]
        count = rep[0] if rep else 1
        stride = rep[1] if len(rep) > 1 else 1  # OpenMP: unit stride
        for k in range(count):
            cpus += [c + k * stride for c in base]
    return sorted(set(cpus))


def _cpu_list(text: str) -> list[int]:
    """Parse a sysfs CPU list such as "8-15,200-207"."""
    out: list[int] = []
    for part in text.strip().split(","):
        if "-" in part:
            lo, hi = part.split("-")
            out += range(int(lo), int(hi) + 1)
        elif part:
            out.append(int(part))
    return out


def l3_domain(cpu: int) -> list[int]:
    """CPUs sharing `cpu`'s last-level cache (its core complex), SMT included."""
    base = Path(f"/sys/devices/system/cpu/cpu{cpu}")
    for path in (base / "cache/index3/shared_cpu_list",
                 base / "topology/thread_siblings_list"):  # fmt: skip
        if path.is_file():
            return _cpu_list(path.read_text())
    return [cpu]


def _proc_stat() -> dict[int, tuple[int, int]]:
    out = {}
    for line in Path("/proc/stat").read_text().splitlines():
        if line.startswith("cpu") and line[3].isdigit():
            fields = line.split()
            vals = [int(v) for v in fields[1:]]
            out[int(fields[0][3:])] = (sum(vals), vals[3] + vals[4])
    return out


def cpu_gate(places: str, seconds: float = 3.0) -> tuple[bool, str]:
    """Busy % of each core complex the places use, measured over `seconds`."""
    cpus = places_cpus(places)
    if cpus is None or not Path("/proc/stat").is_file():
        return True, f"not checked (OMP_PLACES {places!r})"
    domains = sorted({tuple(l3_domain(c)) for c in cpus})
    a = _proc_stat()
    time.sleep(seconds)
    b = _proc_stat()

    def busy(c: int) -> float:
        total = b[c][0] - a[c][0]
        idle = b[c][1] - a[c][1]
        return 0.0 if total <= 0 else 100.0 * (total - idle) / total

    loads = [
        sum(busy(c) for c in d) / len(d) for d in domains if all(c in b for c in d)
    ]
    worst = max(loads, default=0.0)
    ok = worst <= CPU_BUSY_LIMIT
    text = (
        f"{'idle' if ok else 'BUSY'}: max {worst:.1f}% busy over the "
        f"{len(loads)} core complexes of OMP_PLACES {places} ({seconds:g} s)"
    )
    return ok, text


def gpu_gate(samples: int = 3) -> tuple[bool, str]:
    """Utilisation and other compute processes on the visible NVIDIA GPU."""
    if shutil.which("nvidia-smi") is None:
        return True, "not checked (no nvidia-smi)"
    dev = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip() or "0"

    def query(*args: str) -> str:
        try:
            return subprocess.run(  # noqa: S603 - fixed local tool
                ["nvidia-smi", "-i", dev, *args, "--format=csv,noheader,nounits"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""

    util = []
    for _ in range(samples):
        out = query("--query-gpu=utilization.gpu")
        if out:
            util.append(float(out.splitlines()[0]))
        time.sleep(0.5)
    apps = [
        ln for ln in query("--query-compute-apps=pid,used_memory").splitlines() if ln
    ]
    if not util:
        return True, f"not checked (nvidia-smi -i {dev} gave no answer)"
    ok = max(util) <= GPU_BUSY_LIMIT and not apps
    text = (
        f"{'idle' if ok else 'BUSY'}: GPU {dev} max {max(util):.0f}% utilisation, "
        f"{len(apps)} other compute process(es)"
    )
    return ok, text


def source_tree_sha256() -> str:
    """SHA-256 of lib/, include/ and bench/ (minus results) as on disk."""
    try:
        listed = subprocess.run(  # noqa: S603 - fixed local tool
            ["git", "ls-files", "-co", "--exclude-standard", "-z", "--", *HASHED_PATHS],
            check=True,
            capture_output=True,
            cwd=REPO,
        ).stdout.decode()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    h = hashlib.sha256()
    for rel in sorted(p for p in listed.split("\0") if p):
        if rel.startswith(UNHASHED_PREFIXES) or "__pycache__" in rel:
            continue
        path = REPO / rel
        if path.is_file():
            h.update(rel.encode() + b"\0" + path.read_bytes() + b"\0")
    return h.hexdigest()
