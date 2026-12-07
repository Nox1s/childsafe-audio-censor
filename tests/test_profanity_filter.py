"""Unit tests for ProfanityFilter (RU/EN profanity detection + false-positive whitelist)."""
from __future__ import annotations

import pytest

from src.filter.profanity_filter import ProfanityFilter, collapse_repeats, normalize_word


@pytest.fixture
def pf() -> ProfanityFilter:
    return ProfanityFilter(languages=("ru", "en"))


@pytest.mark.parametrize(
    "word",
    [
        "бля",
        "блять",
        "блядь",
        "бляяяядь",
        "блядский",
        "выблядок",
        "хуй",
        "хуя",
        "нахуй",
        "похуй",
        "охуеть",
        "нихуя",
        "пизда",
        "пиздец",
        "пиздеть",
        "ебать",
        "ебаный",
        "ёбаный",
        "заебал",
        "выёбываться",
        "съебаться",
        "долбоёб",
        "мудак",
        "мудила",
        "гандон",
        "гондон",
        "пидорас",
        "шлюха",
        "сучка",
        "сука",
        "нахер",
        "похер",
        "херня",
        "залупа",
        "дрочить",
        "fuck",
        "fucking",
        "shit",
        "bullshit",
        "bitch",
        "asshole",
        "motherfucker",
    ],
)
def test_detects_profanity(pf: ProfanityFilter, word: str) -> None:
    assert pf.is_profane(word) is True, f"Expected profanity to be detected: {word}"


@pytest.mark.parametrize(
    "safe_word",
    [
        "корабль",
        "корабля",
        "кораблик",
        "ансамбля",
        "стебля",
        "рубля",
        "употреблять",
        "оскорблять",
        "расслабляться",
        "истреблять",
        "усугублять",
        "приспособлять",
        "сабля",
        "грабли",
        "таблица",
        "республика",
        "библиотека",
        "облако",
        "страховать",
        "застраховать",
        "подстраховать",
        "подстрахуй",
        "застрахует",
        "перестрахуемся",
        "хлеб",
        "хлебом",
        "хребет",
        "художник",
        "худеть",
        "хурма",
        "хулиган",
        "ребёнок",
        "ребенок",
        "ребята",
        "тебе",
        "тебя",
        "себе",
        "себя",
        "волшебник",
        "волшебный",
        "судебный",
        "служебный",
        "целебный",
        "враждебный",
        "особенно",
        "требует",
        "потребуется",
        "истребитель",
        "учебник",
        "учебники",
        "погреб",
        "небо",
        "небом",
        "мебель",
        "мебели",
        "лебедь",
        "скипидар",
        "мандарин",
        "команда",
        "мудрый",
        "мудрость",
        "мудрить",
        "талмуд",
        "сувенир",
        "сутки",
        "суп",
        "сукно",
        "пистолет",
        "капитан",
        "список",
        "влюбляться",
        "classic",
        "assistant",
        "compass",
        "scunthorpe",
        "привет",
        "музыка",
        "видео",
    ],
)
def test_does_not_flag_safe_words(pf: ProfanityFilter, safe_word: str) -> None:
    assert pf.is_profane(safe_word) is False, f"False positive on safe word: {safe_word}"


def test_custom_blacklist_and_whitelist() -> None:
    pf = ProfanityFilter(
        languages=("ru", "en"),
        custom_blacklist=["редиска"],
        custom_whitelist=["сука"],
    )
    assert pf.is_profane("редиска") is True
    assert pf.is_profane("сука") is False


def test_find_profanity_in_vosk_words(pf: ProfanityFilter) -> None:
    words = [
        {"word": "привет", "start": 0.1, "end": 0.4},
        {"word": "корабль", "start": 0.5, "end": 0.9},
        {"word": "пиздец", "start": 1.0, "end": 1.5},
        {"word": "волшебник", "start": 1.6, "end": 2.0},
    ]
    found = pf.find_profanity_in_vosk_words(words)
    assert len(found) == 1
    assert found[0]["word"] == "пиздец"


def test_normalization_helpers() -> None:
    assert normalize_word("Ёлка!") == "елка"
    assert collapse_repeats("бляяяять") == "блять"
