# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_all

vosk_datas, vosk_binaries, vosk_hiddenimports = collect_all("vosk")
fw_datas, fw_binaries, fw_hiddenimports = collect_all("faster_whisper")
ct2_datas, ct2_binaries, ct2_hiddenimports = collect_all("ctranslate2")

datas = [
    ("config", "config"),
    ("src/ui/styles.qss", "src/ui"),
] + vosk_datas + fw_datas + ct2_datas

binaries = vosk_binaries + fw_binaries + ct2_binaries

hiddenimports = [
    "sounddevice",
    "scipy.signal",
    "scipy.special",
    "pynput.keyboard._win32",
    "pynput.mouse._win32",
    "pycaw",
    "comtypes",
    "pyaudiowpatch",
] + vosk_hiddenimports + fw_hiddenimports + ct2_hiddenimports

a = Analysis(
    ["main.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "PIL"],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ChildSafeAudioCensor",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="ChildSafeAudioCensor",
)
