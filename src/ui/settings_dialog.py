"""Settings dialog with live ASR monitor, dictionary folder access, and audio test."""
from __future__ import annotations

import os
import subprocess
import sys
import webbrowser
from copy import deepcopy

import numpy as np
import sounddevice as sd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from src.audio.devices import (
    find_device_by_name,
    find_vbcable_capture_device,
    list_input_devices,
    list_output_devices,
)
from src.audio.dsp import apply_censor_with_crossfade
from src.core.config import AppConfig, get_resource_path


class SettingsDialog(QDialog):
    """Configuration dialog with live speech recognition monitor."""

    def __init__(self, config: AppConfig, parent=None) -> None:
        super().__init__(parent)
        self._config = deepcopy(config)
        self.setWindowTitle("Настройки и монитор — ChildSafe Audio Censor")
        self.setMinimumWidth(560)
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowStaysOnTopHint)

        self._build_ui()
        self._populate_devices()
        self._load_values()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        # Live ASR monitor box at the top so the user can see what Vosk hears in real time
        self.live_monitor_label = QLabel("Слушаю эфир: (включите защиту и запустите видео/песню)")
        self.live_monitor_label.setWordWrap(True)
        self.live_monitor_label.setStyleSheet(
            "background-color: #14171F; color: #A7F3D0; border: 1px solid #2D3748; "
            "border-radius: 8px; padding: 8px 10px; font-size: 12px;"
        )
        layout.addWidget(self.live_monitor_label)

        tabs = QTabWidget(self)
        layout.addWidget(tabs)

        # --- Tab 1: Audio & Mode ---
        audio_tab = QWidget()
        audio_form = QFormLayout(audio_tab)
        audio_form.setSpacing(10)

        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Точный режим (VB-Cable + буфер задержки)", "lookahead")
        self.mode_combo.addItem("Быстрый режим (WASAPI Loopback, без драйверов)", "fallback")
        audio_form.addRow("Режим работы:", self.mode_combo)

        vbcable_row = QHBoxLayout()
        self.vbcable_status = QLabel()
        self.download_vbcable_btn = QPushButton("Скачать VB-Cable")
        self.download_vbcable_btn.clicked.connect(
            lambda: webbrowser.open("https://vb-audio.com/Cable/")
        )
        vbcable_row.addWidget(self.vbcable_status, stretch=1)
        vbcable_row.addWidget(self.download_vbcable_btn)
        audio_form.addRow("Статус VB-Cable:", vbcable_row)

        self.input_combo = QComboBox()
        audio_form.addRow("Устройство захвата:", self.input_combo)

        self.output_combo = QComboBox()
        audio_form.addRow("Устройство вывода:", self.output_combo)

        refresh_btn = QPushButton("Обновить список устройств")
        refresh_btn.clicked.connect(self._populate_devices)
        audio_form.addRow("", refresh_btn)

        delay_row = QHBoxLayout()
        self.delay_slider = QSlider(Qt.Orientation.Horizontal)
        self.delay_slider.setRange(8, 30)  # 0.8s .. 3.0s
        self.delay_label = QLabel("1.6 с")
        self.delay_slider.valueChanged.connect(
            lambda v: self.delay_label.setText(f"{v / 10.0:.1f} с")
        )
        delay_row.addWidget(self.delay_slider, stretch=1)
        delay_row.addWidget(self.delay_label)
        audio_form.addRow("Задержка буфера:", delay_row)

        self.music_mode_cb = QCheckBox(
            "Режим музыки (выделение центрального вокала 250–3800 Гц)"
        )
        audio_form.addRow("", self.music_mode_cb)

        tabs.addTab(audio_tab, "Аудио и режим")

        # --- Tab 2: Censorship & Dictionaries ---
        censor_tab = QWidget()
        censor_form = QFormLayout(censor_tab)
        censor_form.setSpacing(10)

        self.censor_type_combo = QComboBox()
        self.censor_type_combo.addItem("Сигнал «Бип» (1000 Гц)", "beep")
        self.censor_type_combo.addItem("Тишина (Mute)", "mute")
        censor_form.addRow("Эффект цензуры:", self.censor_type_combo)

        vol_row = QHBoxLayout()
        self.vol_slider = QSlider(Qt.Orientation.Horizontal)
        self.vol_slider.setRange(5, 100)
        self.vol_label = QLabel("35%")
        self.vol_slider.valueChanged.connect(lambda v: self.vol_label.setText(f"{v}%"))
        vol_row.addWidget(self.vol_slider, stretch=1)
        vol_row.addWidget(self.vol_label)
        censor_form.addRow("Громкость бипа:", vol_row)

        self.freq_spin = QSpinBox()
        self.freq_spin.setRange(300, 3000)
        self.freq_spin.setSingleStep(50)
        self.freq_spin.setSuffix(" Гц")
        censor_form.addRow("Частота бипа:", self.freq_spin)

        btn_tools_row = QHBoxLayout()
        test_beep_btn = QPushButton("Тест запикивания (Бип)")
        test_beep_btn.clicked.connect(self._play_test_beep)
        open_dict_btn = QPushButton("Открыть папку словарей (JSON)")
        open_dict_btn.clicked.connect(self._open_dict_folder)
        btn_tools_row.addWidget(test_beep_btn)
        btn_tools_row.addWidget(open_dict_btn)
        censor_form.addRow("", btn_tools_row)

        self.lang_combo = QComboBox()
        self.lang_combo.addItem("Русский (vosk-model-small-ru)", "ru")
        self.lang_combo.addItem("English (vosk-model-small-en)", "en")
        censor_form.addRow("Язык речи (ASR):", self.lang_combo)

        self.blacklist_edit = QPlainTextEdit()
        self.blacklist_edit.setPlaceholderText("Свои запрещённые слова (по одному на строку, например: блин)")
        self.blacklist_edit.setMaximumHeight(85)
        censor_form.addRow("Свой чёрный список:", self.blacklist_edit)

        self.whitelist_edit = QPlainTextEdit()
        self.whitelist_edit.setPlaceholderText("Слова-исключения (не запикивать, по одному на строку)")
        self.whitelist_edit.setMaximumHeight(85)
        censor_form.addRow("Свой белый список:", self.whitelist_edit)

        tabs.addTab(censor_tab, "Цензура и словари")

        # --- Buttons ---
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        cancel_btn = QPushButton("Отмена")
        cancel_btn.clicked.connect(self.reject)
        save_btn = QPushButton("Сохранить")
        save_btn.setObjectName("PrimaryBtn")
        save_btn.clicked.connect(self._on_save)
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(save_btn)
        layout.addLayout(btn_row)

    def update_live_transcript(self, text: str) -> None:
        snippet = text[-95:] if len(text) > 95 else text
        self.live_monitor_label.setText(f"Что слышит нейросеть: {snippet}")

    def notify_censored_word(self, word: str) -> None:
        masked = word[0] + "***" if len(word) > 1 else "***"
        self.live_monitor_label.setText(f"ЗАПИКАНО: [{masked}]")

    def _open_dict_folder(self) -> None:
        cfg_dir = get_resource_path("config")
        try:
            if sys.platform == "win32":
                os.startfile(str(cfg_dir))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(cfg_dir)])
            else:
                subprocess.Popen(["xdg-open", str(cfg_dir)])
        except Exception as exc:
            QMessageBox.information(self, "Путь к словарям", f"Словари находятся в папке:\n{cfg_dir}\n({exc})")

    def _populate_devices(self) -> None:
        vbc = find_vbcable_capture_device()
        if vbc is not None:
            self.vbcable_status.setText(f"Обнаружен: {vbc.name}")
            self.vbcable_status.setStyleSheet("color: #22C55E;")
        else:
            self.vbcable_status.setText("Не обнаружен (работает Быстрый режим или скачайте VB-Cable)")
            self.vbcable_status.setStyleSheet("color: #F59E0B;")

        self.input_combo.clear()
        self.input_combo.addItem("Авто (VB-Cable Output)", "")
        for dev in list_input_devices():
            self.input_combo.addItem(f"{dev.name} [{dev.hostapi_name}]", dev.name)

        self.output_combo.clear()
        self.output_combo.addItem("Авто (Колонки / Наушники по умолчанию)", "")
        for dev in list_output_devices():
            self.output_combo.addItem(f"{dev.name} [{dev.hostapi_name}]", dev.name)

    def _load_values(self) -> None:
        self._select_combo_data(self.mode_combo, self._config.mode)
        self._select_combo_data(self.input_combo, self._config.input_device)
        self._select_combo_data(self.output_combo, self._config.output_device)
        self._select_combo_data(self.censor_type_combo, self._config.censor_type)
        self._select_combo_data(self.lang_combo, self._config.language)

        self.delay_slider.setValue(int(round(self._config.delay_sec * 10)))
        self.music_mode_cb.setChecked(self._config.music_mode)
        self.vol_slider.setValue(int(round(self._config.beep_volume * 100)))
        self.freq_spin.setValue(int(self._config.beep_freq_hz))
        self.blacklist_edit.setPlainText("\n".join(self._config.custom_blacklist))
        self.whitelist_edit.setPlainText("\n".join(self._config.custom_whitelist))

    @staticmethod
    def _select_combo_data(combo: QComboBox, value: str) -> None:
        idx = combo.findData(value)
        if idx >= 0:
            combo.setCurrentIndex(idx)

    def _play_test_beep(self) -> None:
        try:
            sr = 48000
            frames = int(sr * 0.45)
            silent = np.zeros((frames, 2), dtype=np.float32)
            beep, _ = apply_censor_with_crossfade(
                silent,
                mode="beep",
                sample_rate=sr,
                freq_hz=float(self.freq_spin.value()),
                volume=self.vol_slider.value() / 100.0,
                fade_ms=15.0,
            )
            out_name = self.output_combo.currentData()
            dev = find_device_by_name(out_name, is_input=False) if out_name else None
            sd.play(beep, samplerate=sr, device=dev.index if dev else None, blocking=False)
        except Exception as exc:
            QMessageBox.warning(self, "Ошибка теста", f"Не удалось воспроизвести тестовый сигнал:\n{exc}")

    def _on_save(self) -> None:
        self._config.mode = str(self.mode_combo.currentData())
        self._config.input_device = str(self.input_combo.currentData() or "")
        self._config.output_device = str(self.output_combo.currentData() or "")
        self._config.delay_sec = self.delay_slider.value() / 10.0
        self._config.music_mode = self.music_mode_cb.isChecked()
        self._config.censor_type = str(self.censor_type_combo.currentData())
        self._config.beep_volume = self.vol_slider.value() / 100.0
        self._config.beep_freq_hz = int(self.freq_spin.value())
        self._config.language = str(self.lang_combo.currentData())
        self._config.custom_blacklist = [
            line.strip()
            for line in self.blacklist_edit.toPlainText().splitlines()
            if line.strip()
        ]
        self._config.custom_whitelist = [
            line.strip()
            for line in self.whitelist_edit.toPlainText().splitlines()
            if line.strip()
        ]
        self._config.clamp()
        self.accept()

    def get_config(self) -> AppConfig:
        return self._config
