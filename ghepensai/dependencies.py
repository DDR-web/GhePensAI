"""Verifica offline delle dipendenze nell'interprete di destinazione."""

from __future__ import annotations

import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from packaging.requirements import Requirement

try:
    import tomllib
except ImportError:
    import tomli as tomllib


def applies(spec: str, environment: dict[str, str] | None = None) -> bool:
    marker = Requirement(spec).marker
    return marker is None or marker.evaluate(environment)


def satisfied(spec: str) -> bool:
    req = Requirement(spec)
    if req.url or req.extras:
        return False
    try:
        return req.specifier.contains(version(req.name), prereleases=True)
    except PackageNotFoundError:
        return False


def required(path: Path, directml=False, environment=None) -> list[str]:
    with path.open("rb") as f:
        project = tomllib.load(f)["project"]
    specs = list(project["dependencies"])
    if directml:
        specs.extend(project["optional-dependencies"]["directml"])
    return [s for s in specs if applies(s, environment)]


def check(pins: list[str]) -> bool:
    specs = required(Path("pyproject.toml"), any(p.startswith("torch-directml") for p in pins))
    # The GPU probe separately checks the actual ROCm target and driver.
    for pin in pins:
        if "==" in pin:
            req = Requirement(pin)
            specs.append(req.name + str(req.specifier))
    return all(satisfied(spec) for spec in specs) and satisfied("ghepensai")


if __name__ == "__main__":
    sys.exit(0 if check(sys.argv[1:]) else 1)
