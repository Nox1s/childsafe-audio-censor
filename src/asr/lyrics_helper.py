"""Windows 11 Now-Playing detector + LRCLIB.net free lyrics pre-scanner for song profanity boosting."""
from __future__ import annotations

import json
import logging
import re
import subprocess
import sys
import threading
import urllib.parse
import urllib.request
from typing import Callable, List, Optional, Tuple

from src.filter.profanity_filter import ProfanityFilter, normalize_word

logger = logging.getLogger(__name__)

_LRC_TAG_RE = re.compile(r"\[[^\]]*\]")
_CLEAN_TITLE_RE = re.compile(r"\((official|lyrics|audio|video|clip|prod|feat)[^)]*\)", re.IGNORECASE)

_GSMTC_POWERSHELL = r"""
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]
function Await($WinRtTask, $ResultType) {
    $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(1500) | Out-Null
    return $netTask.Result
}
$mgr = Await ([Windows.Media.Control.GlobalSystemMediaTransportControlsSessionManager,Windows.Media.Control,ContentType=WindowsRuntime]::RequestAsync()) ([Windows.Media.Control.GlobalSystemMediaTransportControlsSessionManager])
$session = $mgr.GetCurrentSession()
if ($null -eq $session) { Write-Output "{}"; exit 0 }
$props = Await ($session.TryGetMediaPropertiesAsync()) ([Windows.Media.Control.GlobalSystemMediaTransportControlsSessionMediaProperties])
$obj = @{ artist = $props.Artist; title = $props.Title }
$obj | ConvertTo-Json -Compress
"""


def query_windows_now_playing() -> Optional[Tuple[str, str]]:
    """Query Windows 11 Global System Media Transport Controls (GSMTC) for (artist, title)."""
    if sys.platform != "win32":
        return None
    try:
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", _GSMTC_POWERSHELL],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="ignore",
            timeout=2.5,
            creationflags=creationflags,
        )
        raw = (proc.stdout or "").strip()
        if not raw or not raw.startswith("{"):
            return None
        data = json.loads(raw)
        artist = str(data.get("artist") or "").strip()
        title = str(data.get("title") or "").strip()
        if not title:
            return None
        return artist, title
    except Exception:
        return None


def fetch_lrclib_lyrics(artist: str, title: str) -> str:
    """Fetch plain or synced song lyrics from the free open LRCLIB.net API (no API key needed)."""
    clean_title = _CLEAN_TITLE_RE.sub("", title).strip(" -—")
    query = f"{artist} {clean_title}".strip()
    if not query:
        return ""

    url = f"https://lrclib.net/api/search?q={urllib.parse.quote(query)}"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "ChildSafeAudioCensor/2.0 (https://github.com/Nox1s/childsafe-audio-censor)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=4.0) as resp:
            items = json.loads(resp.read().decode("utf-8", errors="ignore"))
            if not isinstance(items, list) or not items:
                return ""
            best = items[0]
            lyrics = str(best.get("plainLyrics") or best.get("syncedLyrics") or "")
            return _LRC_TAG_RE.sub(" ", lyrics)
    except Exception as exc:
        logger.debug("LRCLIB lookup failed for '%s': %s", query, exc)
        return ""


class LyricsAssistWorker:
    """
    Watches the currently playing track in Windows 11 (Spotify, Yandex Music, VK, YouTube, etc.),
    fetches its lyrics from LRCLIB.net, extracts exact profane word forms present in the song,
    and feeds them as priority hotwords into Faster-Whisper.
    """

    def __init__(
        self,
        profanity_filter: ProfanityFilter,
        on_song_hotwords: Callable[[List[str], str], None],
    ) -> None:
        self.profanity_filter = profanity_filter
        self.on_song_hotwords = on_song_hotwords
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_track_key: Tuple[str, str] = ("", "")

    def start(self) -> None:
        if sys.platform != "win32":
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="LyricsAssistWorker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            track = query_windows_now_playing()
            if track is not None and track != self._last_track_key:
                self._last_track_key = track
                artist, title = track
                display_name = f"{artist} — {title}" if artist else title
                lyrics = fetch_lrclib_lyrics(artist, title)
                if lyrics:
                    found_swears: List[str] = []
                    seen: set[str] = set()
                    for raw_tok in lyrics.split():
                        norm = normalize_word(raw_tok)
                        if norm and norm not in seen and self.profanity_filter.is_profane(norm):
                            seen.add(norm)
                            found_swears.append(norm)
                    info_msg = (
                        f"🎵 Трек: {display_name} | Матерных форм в тексте LRCLIB: {len(found_swears)}"
                    )
                    self.on_song_hotwords(found_swears, info_msg)
                else:
                    self.on_song_hotwords([], f"🎵 Трек: {display_name} (слушаю вокал напрямую)")

            self._stop_event.wait(4.5)
