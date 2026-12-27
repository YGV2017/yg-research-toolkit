"""Read Windows CPU-set topology and select one logical CPU per performance core."""

from __future__ import annotations

import ctypes
import os
import struct
from ctypes import wintypes
from typing import Any

import psutil


def parse_cpu_sets(data: bytes) -> list[dict[str, int]]:
    """Parse a raw GetSystemCpuSetInformation buffer into CPU-set records. Only type-0 (CpuSetInformation) records are returned. Raises ValueError on a truncated or invalid buffer."""
    records, offset = [], 0
    while offset < len(data):
        if len(data) - offset < 8:
            raise ValueError("Truncated CPU-set header")
        size, kind = struct.unpack_from("<II", data, offset)
        if size < 8 or offset + size > len(data):
            raise ValueError("Invalid CPU-set record size")
        if kind == 0:
            if size < 32:
                raise ValueError("Truncated CPU-set record")
            values = struct.unpack_from("<IHBBBBBB", data, offset + 8)
            records.append(dict(zip(("cpu_set_id", "group", "logical_cpu", "physical_core", "cache", "numa",
                                     "efficiency_class", "flags"), values, strict=True)))
        offset += size
    return records


def select_performance_cpus(records: list[dict[str, int]], allowed: list[int], workers: int) -> list[dict[str, int]]:
    """Choose one logical CPU per distinct highest-efficiency-class physical core (group 0, allowed, not reserved for another process; unparked preferred). Raises ValueError if one efficiency class is exposed or too few cores qualify."""
    if workers < 1 or not records:
        raise ValueError("A positive worker count and CPU-set topology are required")
    classes = {r["efficiency_class"] for r in records}
    if len(classes) < 2:
        raise ValueError("Windows does not distinguish performance cores on this system; do not guess an affinity map")
    highest = max(classes)
    cores: dict[tuple[int, int], list[dict[str, int]]] = {}
    for record in records:
        if record["efficiency_class"] != highest or record["group"] != 0 or record["logical_cpu"] not in allowed:
            continue
        if record["flags"] & 2 and not record["flags"] & 4:
            continue  # Reserved for another process.
        cores.setdefault((record["group"], record["physical_core"]), []).append(record)
    if len(cores) < workers:
        raise ValueError(f"Only {len(cores)} distinct available performance cores for {workers} requested workers")
    return [min(cores[key], key=lambda r: (bool(r["flags"] & 1), r["logical_cpu"]))
            for key in sorted(cores)[:workers]]


def windows_topology(workers: int) -> dict[str, Any]:
    """Query live Windows CPU-set topology via GetSystemCpuSetInformation and select performance-core slots. Returns records, allowed affinity, slots, and counts. Raises ValueError off Windows or on homogeneous systems."""
    if os.name != "nt":
        raise ValueError("Automatic performance-core detection requires Windows CPU-set metadata")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    query = kernel.GetSystemCpuSetInformation
    query.argtypes = [ctypes.c_void_p, wintypes.ULONG, ctypes.POINTER(wintypes.ULONG), wintypes.HANDLE, wintypes.ULONG]
    query.restype = wintypes.BOOL
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    length = wintypes.ULONG()
    query(None, 0, ctypes.byref(length), kernel.GetCurrentProcess(), 0)
    if not length.value:
        raise ctypes.WinError(ctypes.get_last_error())
    buffer = ctypes.create_string_buffer(length.value)
    if not query(buffer, length.value, ctypes.byref(length), kernel.GetCurrentProcess(), 0):
        raise ctypes.WinError(ctypes.get_last_error())
    records = parse_cpu_sets(buffer.raw[:length.value])
    allowed = psutil.Process().cpu_affinity()
    return {"api": "GetSystemCpuSetInformation", "records": records, "allowed_affinity": allowed,
            "slots": select_performance_cpus(records, allowed, workers),
            "class_rule": "Higher Windows EfficiencyClass denotes faster, less power-efficient processors",
            "documentation": "https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-system_cpu_set_information",
            "logical_processors": psutil.cpu_count(), "physical_cores": psutil.cpu_count(logical=False)}
