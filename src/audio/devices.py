"""Audio device discovery and VB-Cable auto-detection."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import sounddevice as sd


@dataclass(frozen=True)
class AudioDeviceInfo:
    index: int
    name: str
    max_input_channels: int
    max_output_channels: int
    default_samplerate: float
    hostapi_name: str


def list_audio_devices() -> List[AudioDeviceInfo]:
    """Return all available PortAudio devices."""
    devices: List[AudioDeviceInfo] = []
    hostapis = sd.query_hostapis()
    for idx, dev in enumerate(sd.query_devices()):
        hostapi_idx = dev.get("hostapi", 0)
        hostapi_name = (
            hostapis[hostapi_idx]["name"]
            if 0 <= hostapi_idx < len(hostapis)
            else "Unknown"
        )
        devices.append(
            AudioDeviceInfo(
                index=idx,
                name=str(dev["name"]),
                max_input_channels=int(dev["max_input_channels"]),
                max_output_channels=int(dev["max_output_channels"]),
                default_samplerate=float(dev["default_samplerate"]),
                hostapi_name=str(hostapi_name),
            )
        )
    return devices


def list_input_devices() -> List[AudioDeviceInfo]:
    """Return input devices, preferring WASAPI on Windows."""
    all_inputs = [d for d in list_audio_devices() if d.max_input_channels > 0]
    wasapi = [d for d in all_inputs if "WASAPI" in d.hostapi_name.upper()]
    return wasapi if wasapi else all_inputs


def list_output_devices() -> List[AudioDeviceInfo]:
    """Return output devices, preferring WASAPI on Windows."""
    all_outputs = [d for d in list_audio_devices() if d.max_output_channels > 0]
    wasapi = [d for d in all_outputs if "WASAPI" in d.hostapi_name.upper()]
    return wasapi if wasapi else all_outputs


def find_vbcable_capture_device() -> Optional[AudioDeviceInfo]:
    """Find 'CABLE Output (VB-Audio Virtual Cable)' recording endpoint."""
    for dev in list_input_devices():
        name_l = dev.name.lower()
        if "cable output" in name_l and ("vb-audio" in name_l or "virtual" in name_l or "cable" in name_l):
            return dev
    return None


def find_default_speakers_excluding_vbcable() -> Optional[AudioDeviceInfo]:
    """Return default physical speakers/headphones (excluding VB-Cable Input)."""
    outputs = list_output_devices()
    try:
        default_out_idx = sd.default.device[1]
        if default_out_idx is not None and default_out_idx >= 0:
            for dev in outputs:
                if dev.index == default_out_idx and "cable input" not in dev.name.lower():
                    return dev
    except Exception:
        pass

    for dev in outputs:
        if "cable input" not in dev.name.lower():
            return dev
    return outputs[0] if outputs else None


def find_device_by_name(name: str, *, is_input: bool) -> Optional[AudioDeviceInfo]:
    """Find a device by exact or partial name."""
    if not name:
        return None
    devices = list_input_devices() if is_input else list_output_devices()
    for dev in devices:
        if dev.name == name:
            return dev
    name_l = name.lower()
    for dev in devices:
        if name_l in dev.name.lower():
            return dev
    return None
