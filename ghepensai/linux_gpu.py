"""Nomi delle schede AMD da sysfs e dal database PCI locale di libdrm."""

from pathlib import Path


def amd_label(card, database=Path("/usr/share/libdrm/amdgpu.ids")):
    # Navi 32 condivide il PCI ID tra 7700 XT e 7800 XT. Serve anche la revisione.
    try:
        device = int((card / "device").read_text(), 16)
        revision = int((card / "revision").read_text(), 16)
        for line in database.read_text().splitlines():
            fields = line.split(",", 2)
            if (
                len(fields) == 3
                and fields[0].strip().upper() == f"{device:04X}"
                and fields[1].strip().upper() == f"{revision:02X}"
            ):
                return fields[2].strip()
    except (OSError, ValueError):
        pass
    return ""


def rocm_name(props, fallback):
    try:
        slot = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
    except (AttributeError, TypeError, ValueError):
        return fallback
    return amd_label(Path("/sys/bus/pci/devices") / slot) or fallback
