from __future__ import annotations
"""Monitorizacao leve de recursos, compativel com Termux e biblioteca padrao."""
from dataclasses import dataclass, asdict
import os
import shutil


def _read_meminfo():
    values = {}
    try:
        with open('/proc/meminfo', 'r', encoding='ascii') as handle:
            for line in handle:
                key, raw = line.split(':', 1)
                parts = raw.strip().split()
                if parts and parts[0].isdigit():
                    values[key] = int(parts[0])  # kB
    except (OSError, ValueError):
        pass
    total = values.get('MemTotal', 0)
    available = values.get('MemAvailable', values.get('MemFree', 0))
    return total, available


def _process_rss_mb():
    try:
        with open('/proc/self/status', 'r', encoding='ascii') as handle:
            for line in handle:
                if line.startswith('VmRSS:'):
                    return int(line.split()[1]) / 1024.0
    except (OSError, ValueError, IndexError):
        pass
    return None


@dataclass(frozen=True)
class ResourceSnapshot:
    cpu_load_per_core: float | None
    memory_percent: float | None
    memory_available_mb: float | None
    process_rss_mb: float | None
    disk_free_mb: float | None
    cpu_count: int
    source: str = 'procfs+stdlib'

    def to_dict(self):
        return asdict(self)


class ResourceMonitor:
    """Leitura pontual; nao cria threads nem depende de psutil."""
    def __init__(self, path='.'):
        self.path = path

    def snapshot(self):
        cores = max(1, os.cpu_count() or 1)
        try:
            load = os.getloadavg()[0] / cores
        except (AttributeError, OSError):
            load = None
        total, available = _read_meminfo()
        memory_percent = (100.0 * (total - available) / total) if total > 0 else None
        try:
            free = shutil.disk_usage(self.path).free / (1024.0 * 1024.0)
        except OSError:
            free = None
        return ResourceSnapshot(
            cpu_load_per_core=load,
            memory_percent=memory_percent,
            memory_available_mb=(available / 1024.0) if total else None,
            process_rss_mb=_process_rss_mb(),
            disk_free_mb=free,
            cpu_count=cores,
        )
