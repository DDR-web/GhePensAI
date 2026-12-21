"""Inventario Windows prima di installare torch. Solo libreria standard."""

from __future__ import annotations

import ctypes as c
import re
from dataclasses import dataclass
from uuid import UUID


@dataclass(frozen=True)
class GPU:
    name: str
    vendor: int
    device: int
    memory: int
    driver: tuple[int, ...] = ()


def key(name: str) -> str:
    return name.rstrip("\0").strip().casefold()


def _drivers():
    import winreg

    drivers = {}
    path = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as root:
        for i in range(winreg.QueryInfoKey(root)[0]):
            sub = winreg.EnumKey(root, i)
            if not sub.isdigit():
                continue
            try:
                with winreg.OpenKey(root, sub) as entry:
                    name = winreg.QueryValueEx(entry, "DriverDesc")[0]
                    version = winreg.QueryValueEx(entry, "DriverVersion")[0]
                    drivers[key(name)] = tuple(map(int, version.split(".")))
            except (OSError, ValueError):
                continue
    return drivers


class _Desc(c.Structure):
    # DXGI_ADAPTER_DESC1
    _fields_ = [
        ("name", c.c_wchar * 128),
        ("vendor", c.c_uint),
        ("device", c.c_uint),
        ("subsystem", c.c_uint),
        ("revision", c.c_uint),
        ("memory", c.c_size_t),
        ("system", c.c_size_t),
        ("shared", c.c_size_t),
        ("luid", c.c_uint * 2),
        ("flags", c.c_uint),
    ]


def _call(obj, slot, *args):
    table = c.cast(obj, c.POINTER(c.POINTER(c.c_void_p))).contents
    method = c.WINFUNCTYPE(c.c_int32, c.c_void_p, *map(type, args))(table[slot])
    return method(obj, *args)


def inventory() -> list[GPU]:
    """IDXGIFactory1::EnumAdapters1, memoria dedicata a 64 bit, escluso WARP."""
    try:
        drivers = _drivers()
    except OSError:
        drivers = {}
    iid = UUID("770aae78-f26f-4dba-a829-253c83d1b387").bytes_le
    factory = c.c_void_p()
    c.OleDLL("dxgi.dll").CreateDXGIFactory1(iid, c.byref(factory))
    result = []
    try:
        while True:
            adapter = c.c_void_p()
            status = _call(factory, 12, c.c_uint(len(result)), c.pointer(adapter))
            if status & 0xFFFFFFFF == 0x887A0002:  # DXGI_ERROR_NOT_FOUND
                break
            if status < 0:
                raise OSError("Enumerazione DXGI fallita")
            try:
                desc = _Desc()
                if _call(adapter, 10, c.pointer(desc)) < 0:
                    raise OSError("Lettura scheda DXGI fallita")
                result.append(
                    None
                    if desc.flags & 2
                    else GPU(
                        desc.name,
                        desc.vendor,
                        desc.device,
                        desc.memory,
                        drivers.get(key(desc.name), ()),
                    )
                )
            finally:
                _call(adapter, 2)
    finally:
        _call(factory, 2)
    return sorted(filter(None, result), key=lambda gpu: gpu.memory, reverse=True)


def directml_device(dml):
    """Gli indici DirectML possono differire da quelli DXGI."""
    try:
        sizes = {key(g.name): g.memory for g in inventory()}
    except (OSError, ImportError, AttributeError):
        sizes = {}
    names = [dml.device_name(i).rstrip("\0").strip() for i in range(dml.device_count())]
    index = max(
        range(len(names)),
        key=lambda i: (
            sizes.get(key(names[i]), 0),
            bool(re.search(r"\b(RX|RTX|GTX|Arc)\b", names[i], re.I)),
        ),
    )
    name = names[index]
    return dml.device(index), name, round(sizes.get(key(name), 0) / 2**30, 1)
