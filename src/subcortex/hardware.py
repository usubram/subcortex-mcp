"""Local GPU/VRAM and host memory hardware discovery with graceful fallbacks."""

from __future__ import annotations

import json
import os
import platform
import shutil
import socket
import subprocess
import urllib.parse

from subcortex.models import GPUInfo, HardwareInfo

_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0", ""})


def is_local_backend_url(backend_url: str) -> bool:
    """Return True if backend_url targets the local machine."""
    try:
        parsed = urllib.parse.urlparse(backend_url)
        host = (parsed.hostname or "").strip().lower()
    except ValueError:
        return True
    if host in _LOCAL_HOSTS:
        return True
    try:
        local_name = socket.gethostname().strip().lower()
        if host == local_name or host == f"{local_name}.local":
            return True
    except OSError:
        pass
    return False


def _read_linux_meminfo() -> tuple[int | None, int | None]:
    meminfo = "/proc/meminfo"
    if not os.path.isfile(meminfo):
        return None, None
    total_kb: int | None = None
    avail_kb: int | None = None
    try:
        with open(meminfo, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        total_kb = int(parts[1])
                elif line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        avail_kb = int(parts[1])
    except (OSError, ValueError):
        return None, None
    return (
        total_kb // 1024 if total_kb is not None else None,
        avail_kb // 1024 if avail_kb is not None else None,
    )


def _read_darwin_mem_mb() -> int | None:
    try:
        out = subprocess.check_output(
            ["sysctl", "-n", "hw.memsize"],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
            text=True,
        ).strip()
        return int(out) // (1024 * 1024)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _parse_int_or_none(value: str) -> int | None:
    cleaned = value.strip()
    if not cleaned or cleaned.lower() in {"n/a", "[n/a]", "[not supported]"}:
        return None
    try:
        return int(float(cleaned))
    except ValueError:
        return None


def _discover_nvidia_gpus() -> list[GPUInfo]:
    if not shutil.which("nvidia-smi"):
        return []
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=2.5,
            text=True,
        )
    except (OSError, subprocess.SubprocessError):
        return []

    gpus: list[GPUInfo] = []
    for idx, raw_line in enumerate(out.splitlines()):
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        gpu_index = _parse_int_or_none(parts[0])
        name = parts[1]
        vram_total = _parse_int_or_none(parts[2])
        vram_used = _parse_int_or_none(parts[3])
        vram_free = _parse_int_or_none(parts[4])
        util = _parse_int_or_none(parts[5]) if len(parts) > 5 else None
        gpus.append(
            GPUInfo(
                index=gpu_index if gpu_index is not None else idx,
                name=name,
                vendor="nvidia",
                vram_total_mb=vram_total,
                vram_used_mb=vram_used,
                vram_free_mb=vram_free,
                utilization_pct=util,
            )
        )
    return gpus


def _discover_rocm_gpus() -> list[GPUInfo]:
    if not shutil.which("rocm-smi"):
        return []
    try:
        out = subprocess.check_output(
            ["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--json"],
            stderr=subprocess.DEVNULL,
            timeout=2.5,
            text=True,
        )
        data = json.loads(out)
    except (OSError, ValueError, subprocess.SubprocessError):
        return []

    if not isinstance(data, dict):
        return []

    gpus: list[GPUInfo] = []
    for idx, (card_key, card_info) in enumerate(data.items()):
        if not isinstance(card_info, dict):
            continue
        name = str(
            card_info.get("Card series")
            or card_info.get("Card Series")
            or card_info.get("Card model")
            or card_key
        )
        total_b = _parse_int_or_none(str(card_info.get("VRAM Total Memory (B)", "")))
        used_b = _parse_int_or_none(str(card_info.get("VRAM Total Used Memory (B)", "")))
        total_mb = total_b // (1024 * 1024) if total_b is not None else None
        used_mb = used_b // (1024 * 1024) if used_b is not None else None
        free_mb = (total_mb - used_mb) if (total_mb is not None and used_mb is not None) else None
        gpus.append(
            GPUInfo(
                index=idx,
                name=name,
                vendor="amd",
                vram_total_mb=total_mb,
                vram_used_mb=used_mb,
                vram_free_mb=free_mb,
            )
        )
    return gpus


def _discover_apple_silicon(ram_total_mb: int | None) -> list[GPUInfo]:
    if platform.system() != "Darwin" or platform.machine().lower() not in {"arm64", "aarch64"}:
        return []
    chip_name = "Apple Silicon Unified GPU"
    try:
        brand = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
            text=True,
        ).strip()
        if brand:
            chip_name = f"{brand} (Unified Memory)"
    except (OSError, subprocess.SubprocessError):
        pass
    return [
        GPUInfo(
            index=0,
            name=chip_name,
            vendor="apple",
            vram_total_mb=ram_total_mb,
        )
    ]


def discover_hardware(backend_url: str) -> HardwareInfo:
    """Discover GPU/VRAM and RAM when targeting localhost, or report remote scope cleanly."""
    plat = f"{platform.system()} {platform.machine()}".strip()
    if not is_local_backend_url(backend_url):
        return HardwareInfo(
            host_scope="remote_uninspected",
            platform=plat,
            notes=[
                "Inference backend points to a remote host; local GPU/RAM metrics are omitted. "
                "Per-model VRAM usage is still reported when exposed by the backend."
            ],
        )

    ram_total_mb: int | None = None
    ram_avail_mb: int | None = None
    sys_name = platform.system()
    if sys_name == "Linux":
        ram_total_mb, ram_avail_mb = _read_linux_meminfo()
    elif sys_name == "Darwin":
        ram_total_mb = _read_darwin_mem_mb()

    gpus = _discover_nvidia_gpus()
    if not gpus:
        gpus = _discover_rocm_gpus()
    if not gpus:
        gpus = _discover_apple_silicon(ram_total_mb)

    notes: list[str] = []
    if not gpus:
        notes.append("No dedicated GPU detected via nvidia-smi/rocm-smi; inference may run on CPU.")

    return HardwareInfo(
        host_scope="local",
        platform=plat,
        cpu_count=os.cpu_count(),
        ram_total_mb=ram_total_mb,
        ram_available_mb=ram_avail_mb,
        gpus=gpus,
        notes=notes,
    )
