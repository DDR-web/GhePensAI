"""Esegui dalla radice con Python 3.12 e uv sul sistema di destinazione."""

import plistlib
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import tomllib

BUILD = Path("build/desktop").resolve()
DIST = Path("dist").resolve()
VERSION = tomllib.loads(Path("pyproject.toml").read_text())["project"]["version"]
NAME = f"GhePensAI-{VERSION}"


def run(*args):
    subprocess.run(args, check=True)


def payload(dest, target="linux-x86_64-gnu"):
    dest.mkdir(parents=True)
    runtime = BUILD / "managed" / target
    run(
        "uv", "python", "install", f"cpython-3.12.15-{target}", "--install-dir", runtime, "--no-bin"
    )
    source = next(runtime.glob("cpython-3.12.15-*"))
    shutil.copytree(source, dest / "runtime", symlinks=sys.platform != "win32")
    shutil.copy("desktop/launcher.py", dest)
    shutil.copy("desktop/installer_ui.py", dest)
    shutil.copy("desktop/studio.png", dest / "logo.png")
    files = (
        subprocess.check_output(
            [
                "git",
                "ls-files",
                "-z",
                "--",
                "ghepensai",
                "frontend/dist",
                "pyproject.toml",
                "LICENSE",
                "THIRD_PARTY_NOTICES.md",
                "README.md",
                "assets/logo.png",
                "assets/logo.svg",
                "AVVIA.sh",
                "AVVIA.bat",
                "INSTALLA.sh",
                "INSTALLA.bat",
                "run_studio.sh",
                "run_studio.ps1",
            ]
        )
        .decode()
        .split("\0")
    )
    assert "frontend/dist/index.html" in files
    with zipfile.ZipFile(dest / "studio.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name in ("window.py", "studio.png", "lucide-LICENSE.txt"):
            archive.write(Path("desktop") / name)
        if target.startswith("linux"):
            xcb = BUILD / "xcb"
            xcb.mkdir()
            subprocess.run(["apt-get", "download", "libxcb-cursor0"], cwd=xcb, check=True)
            run("dpkg-deb", "-x", next(xcb.glob("*.deb")), xcb)
            archive.write(
                xcb / "usr/lib/x86_64-linux-gnu/libxcb-cursor.so.0", "desktop/libxcb-cursor.so.0"
            )
            archive.write(xcb / "usr/share/doc/libxcb-cursor0/copyright", "desktop/xcb-LICENSE.txt")
        for path in filter(None, files):
            archive.write(path)


def entry(path, script):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "#!/bin/sh\nset -eu\n"
        + script
        + '\nexec "$base/runtime/bin/python3" -IB "$base/launcher.py"\n'
    )
    path.chmod(0o755)


def linux():
    app = BUILD / "AppDir"
    payload(app)
    entry(app / "AppRun", 'base=$(dirname "$(readlink -f "$0")")')
    shutil.copy("desktop/studio.png", app / "ghepensai.png")
    desktop = app / "ghepensai.desktop"
    desktop.write_text("""[Desktop Entry]
Type=Application
Name=GhePensAI Studio
Exec=/opt/ghepensai/AppRun
Icon=ghepensai
Categories=AudioVideo;Audio;Music;
Terminal=false
StartupWMClass=GhePensAI
""")
    deb = BUILD / "deb"
    for folder in (
        "DEBIAN",
        "usr/share/applications",
        "usr/share/icons/hicolor/256x256/apps",
        "usr/bin",
    ):
        (deb / folder).mkdir(parents=True)
    (deb / "DEBIAN/control").write_text(f"""Package: ghepensai
Version: {VERSION.replace("b", "~beta")}
Architecture: amd64
Maintainer: GhePensAI Team <noreply@github.com>
Depends: libc6, libx11-6, libxext6, libxrender1, libxft2, libfontconfig1, libgomp1, xdg-utils, ca-certificates
Description: GhePensAI Studio per mixer, canzonieri e spartiti locali
""")
    shutil.copy(desktop, deb / "usr/share/applications/io.github.ddr_web.GhePensAI.desktop")
    shutil.copy(app / "ghepensai.png", deb / "usr/share/icons/hicolor/256x256/apps")
    shutil.copytree(app, deb / "opt/ghepensai", symlinks=True)
    (deb / "usr/bin/ghepensai").symlink_to("/opt/ghepensai/AppRun")
    run("dpkg-deb", "--root-owner-group", "-Zxz", "-z4", "--build", deb, DIST / f"{NAME}-amd64.deb")
    run(
        "build/appimagetool",
        "--appimage-extract-and-run",
        "--runtime-file",
        "build/runtime-x86_64",
        app,
        DIST / f"{NAME}-x86_64.AppImage",
    )


def mac():
    volume = BUILD / "volume"
    app = volume / "GhePensAI.app/Contents"
    payload(app / "Resources", "macos-aarch64-none")
    shutil.copy("desktop/studio.icns", app / "Resources")
    entry(app / "MacOS/GhePensAI", 'base="$(dirname "$0")/../Resources"')
    (app / "Info.plist").write_bytes(
        plistlib.dumps(
            dict(
                CFBundleExecutable="GhePensAI",
                CFBundleIconFile="studio.icns",
                CFBundleName="GhePensAI",
                CFBundleIdentifier="io.github.ddr-web.ghepensai",
                CFBundlePackageType="APPL",
                CFBundleShortVersionString=VERSION.split("b")[0],
                CFBundleVersion=VERSION.split("b")[0],
            )
        )
    )
    if sys.platform != "darwin":
        subprocess.run(
            ["zip", "-qry", DIST / f"{NAME}-arm64.app.zip", "GhePensAI.app"], cwd=volume, check=True
        )
        return
    (volume / "Applications").symlink_to("/Applications")
    run(
        "hdiutil",
        "create",
        "-ov",
        "-srcfolder",
        volume,
        "-volname",
        "GhePensAI",
        DIST / f"{NAME}-arm64.dmg",
    )


if __name__ == "__main__":
    if BUILD.exists():
        shutil.rmtree(BUILD)
    DIST.mkdir(exist_ok=True)
    target = sys.argv[1] if len(sys.argv) > 1 else sys.platform
    if target == "linux":
        linux()
    elif target == "darwin":
        mac()
    elif target == "win32":
        payload(BUILD / "windows", "windows-x86_64-none")
        flag = "/" if sys.platform == "win32" else "-"
        run("makensis", f"{flag}DAppVersion={VERSION}", "desktop/windows.nsi")
    else:
        raise SystemExit("Sistemi supportati: linux, win32, darwin")
