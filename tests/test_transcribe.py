import json

import pytest

from minuteforge.config import HF_TOKEN_ENV, Settings
from minuteforge.transcribe import (
    ASR_META,
    model_dir,
    preselect_model,
    vram_left,
    MissingToken,
    RecognitionError,
    recognize,
    resolve_device,
    segments_to_json,
)


class FakeBackend:
    """WhisperX без WhisperX: считает вызовы и отдаёт готовые сегменты."""

    def __init__(self):
        self.calls = []

    def transcribe(self, audio, *, model, language, batch_size, device, hints=""):
        self.calls.append("transcribe")
        return {"segments": [{"text": "Начнём."}], "language": language}

    def align(self, segments, *, language, audio, device):
        self.calls.append("align")
        return {"segments": [{"text": "Начнём.", "start": 0.0, "end": 2.0}]}

    def diarize(self, audio, aligned, *, token, speakers, device):
        self.calls.append("diarize")
        self.token = token
        self.speakers = speakers
        return {"segments": [{"speaker": "SPEAKER_00", "text": "Начнём.", "start": 0.0, "end": 2.0}]}


@pytest.fixture
def audio(tmp_path):
    path = tmp_path / "meeting.wav"
    path.write_bytes(b"wav")
    return path


@pytest.fixture
def with_token(monkeypatch):
    monkeypatch.setenv(HF_TOKEN_ENV, "hf_test")


def test_auto_device_prefers_the_gpu():
    assert resolve_device("auto", cuda_available=True) == "cuda"
    assert resolve_device("auto", cuda_available=False) == "cpu"


def test_explicit_device_wins():
    assert resolve_device("cpu", cuda_available=True) == "cpu"


def test_full_run_goes_through_all_three_stages(audio, with_token):
    backend = FakeBackend()
    result = recognize(audio, Settings(device="cpu"), backend=backend)

    assert backend.calls == ["transcribe", "align", "diarize"]
    assert result.segments[0]["speaker"] == "SPEAKER_00"
    assert result.language == "ru"
    assert result.device == "cpu"


def test_token_reaches_diarization(audio, with_token):
    backend = FakeBackend()
    recognize(audio, Settings(device="cpu", speakers=3), backend=backend)
    assert backend.token == "hf_test"
    assert backend.speakers == 3


def test_missing_token_says_what_to_do(audio, monkeypatch):
    """Это не поломка, а незаконченная настройка: модели pyannote закрытые."""
    monkeypatch.delenv(HF_TOKEN_ENV, raising=False)
    with pytest.raises(MissingToken, match=HF_TOKEN_ENV):
        recognize(audio, Settings(device="cpu"), backend=FakeBackend())


def test_without_diarization_no_token_is_needed(audio, monkeypatch):
    """Годится, чтобы посмотреть, как вообще распознаётся запись."""
    monkeypatch.delenv(HF_TOKEN_ENV, raising=False)
    backend = FakeBackend()
    result = recognize(audio, Settings(device="cpu"), backend=backend, diarize=False)

    assert backend.calls == ["transcribe", "align"]
    assert result.segments and "speaker" not in result.segments[0]


def test_missing_audio_is_caught_before_loading_models(audio, with_token, tmp_path):
    backend = FakeBackend()
    with pytest.raises(RecognitionError, match="не найден"):
        recognize(tmp_path / "нет.wav", Settings(), backend=backend)
    assert backend.calls == []


def test_steps_are_saved_and_reused(audio, with_token, tmp_path):
    """Если диаризация упала на последнем шаге, сорок минут распознавания
    должны остаться при вас."""
    cache = tmp_path / "шаги"
    first = FakeBackend()
    recognize(audio, Settings(device="cpu"), backend=first, cache_dir=cache)
    assert {p.name for p in (cache / "large-v3").iterdir()} == {
        "transcription.json", "aligned.json", "segments.json"
    }

    second = FakeBackend()
    result = recognize(audio, Settings(device="cpu"), backend=second, cache_dir=cache)
    assert second.calls == [], "ни один шаг не должен считаться заново"
    assert result.reused == ["transcription.json", "aligned.json", "segments.json"]
    assert result.segments[0]["speaker"] == "SPEAKER_00"


def test_partial_cache_continues_from_where_it_stopped(audio, with_token, tmp_path):
    cache = tmp_path / "шаги"
    (cache / "large-v3").mkdir(parents=True)
    (cache / "large-v3" / "transcription.json").write_text(
        json.dumps({"segments": [{"text": "Было"}], "language": "ru"}), encoding="utf-8"
    )
    backend = FakeBackend()
    recognize(audio, Settings(device="cpu"), backend=backend, cache_dir=cache)
    assert backend.calls == ["align", "diarize"], "распознавание заново не нужно"


def test_offline_mode_asks_the_hub_to_stay_home(audio, with_token, monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    recognize(audio, Settings(device="cpu", offline_models=True), backend=FakeBackend())
    import os

    assert os.environ["HF_HUB_OFFLINE"] == "1"


def test_segments_can_be_saved_for_a_machine_without_a_gpu(audio, with_token, tmp_path):
    """По этому файлу протокол пересобирается без распознавания."""
    result = recognize(audio, Settings(device="cpu"), backend=FakeBackend())
    path = segments_to_json(result, tmp_path / "выгрузка" / "segments.json")

    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved[0]["speaker"] == "SPEAKER_00"


# ------------------------------------------------------- доступ к моделям

class Denied(Exception):
    def __init__(self, code):
        super().__init__(f"HTTP {code}")
        self.code = code


def test_access_check_passes_when_both_models_open(with_token):
    from minuteforge.transcribe import GATED_MODELS, check_model_access

    asked = []
    result = check_model_access("hf_test", fetch=lambda url, token: asked.append(url))
    assert set(result.values()) == {""}
    assert len(asked) == len(GATED_MODELS) == 2


def test_access_check_names_the_model_that_is_closed():
    """Моделей две, и человек обычно подписывает только одну — ту, ссылку на
    которую ему дали. Вторая тянется как зависимость и молча ломает запуск."""
    from minuteforge.transcribe import check_model_access

    def fetch(url, token):
        if "segmentation" in url:
            raise Denied(403)

    result = check_model_access("hf_test", fetch=fetch)
    open_models = [m for m, why in result.items() if not why]
    closed = {m: why for m, why in result.items() if why}

    assert len(open_models) == 1
    assert "segmentation-3.0" in list(closed)[0]
    assert "условия" in list(closed.values())[0]


def test_missing_token_is_reported_without_going_online():
    from minuteforge.transcribe import check_model_access

    result = check_model_access(
        None, fetch=lambda url, token: pytest.fail("в сеть ходить незачем")
    )
    assert all(HF_TOKEN_ENV in why for why in result.values())


def test_network_trouble_is_not_disguised_as_a_refusal():
    """Отказ в доступе и отсутствие сети лечатся по-разному."""
    from minuteforge.transcribe import check_model_access

    result = check_model_access(
        "hf_test", fetch=lambda url, token: (_ for _ in ()).throw(OSError("нет сети"))
    )
    assert all("нет сети" in why for why in result.values())


# ------------------------------------------------------------- ход работы

def test_progress_reports_every_step_in_order(audio, with_token):
    from minuteforge.transcribe import STEP_TITLES

    seen = []
    recognize(
        audio, Settings(device="cpu"), backend=FakeBackend(),
        progress=lambda step: seen.append((step.name, step.done, step.share)),
    )

    names = [name for name, done, _ in seen if not done]
    assert names == ["transcribe", "align", "diarize"]
    assert all(STEP_TITLES[n] for n in names)


def test_progress_share_only_grows_and_ends_at_one(audio, with_token):
    shares = []
    recognize(
        audio, Settings(device="cpu"), backend=FakeBackend(),
        progress=lambda step: shares.append(step.share),
    )
    assert shares == sorted(shares), "шкала не должна ехать назад"
    assert shares[-1] == 1.0, "к концу работа сделана целиком"


def test_reused_step_is_marked_as_such(audio, with_token, tmp_path):
    """Шаг, взятый из сохранённого, проходит мгновенно. Если не отличать его
    от посчитанного, человек решит, что распознавание подозрительно быстрое.
    """
    cache = tmp_path / "шаги"
    recognize(audio, Settings(device="cpu"), backend=FakeBackend(), cache_dir=cache)

    reused = []
    recognize(
        audio, Settings(device="cpu"), backend=FakeBackend(), cache_dir=cache,
        progress=lambda step: reused.append(step.reused) if step.done else None,
    )
    assert all(reused), "все три шага должны быть отмечены как взятые готовыми"


def test_broken_progress_callback_does_not_kill_the_run(audio, with_token):
    """Сорок минут работы не должны пропасть из-за ошибки в рисовании
    полоски прогресса."""
    def explode(step):
        raise RuntimeError("некуда рисовать")

    result = recognize(audio, Settings(device="cpu"), backend=FakeBackend(), progress=explode)
    assert result.segments, "работа должна закончиться нормально"


def test_finished_step_reports_how_long_it_took(audio, with_token):
    elapsed = []
    recognize(
        audio, Settings(device="cpu"), backend=FakeBackend(),
        progress=lambda step: elapsed.append(step.elapsed_s) if step.done else None,
    )
    assert len(elapsed) == 3
    assert all(value >= 0 for value in elapsed)


# --------------------------------------------------------- видеопамять

class FakeTorch:
    def __init__(self, available=True, fails=False):
        self.emptied = 0
        outer = self

        class Cuda:
            def is_available(self):
                return available

            def empty_cache(self):
                if fails:
                    raise RuntimeError("драйвер занят")
                outer.emptied += 1

        self.cuda = Cuda()


def test_vram_is_freed_between_steps():
    """Torch держит память в своём распределителе и сам её не отдаёт.
    Шаги идут один за другим, каждый грузит свою модель, и на карте с 8 ГБ
    третий падает на записи, которую первые два прошли без запинки.
    """
    from minuteforge.transcribe import free_vram

    torch = FakeTorch()
    assert free_vram(torch) is True
    assert torch.emptied == 1


def test_nothing_to_free_without_a_gpu():
    from minuteforge.transcribe import free_vram

    torch = FakeTorch(available=False)
    assert free_vram(torch) is False
    assert torch.emptied == 0


def test_failed_cleanup_does_not_break_recognition():
    """Чистка памяти не повод ронять сорок минут работы."""
    from minuteforge.transcribe import free_vram

    assert free_vram(FakeTorch(fails=True)) is False


def test_missing_torch_is_not_an_error():
    """Пакет ставят и без распознавания — torch тогда нет вовсе."""
    from minuteforge.transcribe import free_vram

    assert free_vram() in (True, False)


# ------------------------------------- уступки при нехватке видеопамяти

class OutOfMemoryError(RuntimeError):
    """Так это называется у torch."""


class GreedyBackend(FakeBackend):
    """Отказывает, пока не сойдутся модель и размер порции."""

    def __init__(self, works_with=("small", 1)):
        super().__init__()
        self.works_model, self.works_batch = works_with
        self.attempts = []

    def transcribe(self, audio, *, model, language, batch_size, device, hints=""):
        self.attempts.append((model, batch_size))
        if model != self.works_model or batch_size > self.works_batch:
            raise OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return {"segments": [{"text": "Готово."}], "language": language}


def test_batch_is_halved_before_the_model_is_downgraded(audio, with_token):
    """Порция влияет на память сильно, а на качество не влияет вовсе —
    уступать надо сначала ею."""
    backend = GreedyBackend(works_with=("medium", 2))
    result = recognize(audio, Settings(device="cpu", asr_model="medium", batch_size=8),
                       backend=backend)

    assert [model for model, _ in backend.attempts] == ["medium"] * 3
    assert [batch for _, batch in backend.attempts] == [8, 4, 2]
    assert result.asr_model == "medium", "модель менять не понадобилось"
    assert result.batch_size == 2


def test_model_steps_down_when_the_batch_cannot_shrink(audio, with_token):
    backend = GreedyBackend(works_with=("small", 8))
    result = recognize(audio, Settings(device="cpu", asr_model="medium", batch_size=8),
                       backend=backend)

    assert result.asr_model == "small"
    assert any("не поместилась" in note for note in result.fallbacks)


def test_downgrade_is_said_out_loud(audio, with_token):
    """Расшифровка, сделанная моделью поменьше, — другая расшифровка.
    Человек должен знать, что получил именно её."""
    backend = GreedyBackend(works_with=("tiny", 8))
    result = recognize(audio, Settings(device="cpu", asr_model="large-v3", batch_size=8),
                       backend=backend)

    assert result.asr_model == "tiny"
    assert result.fallbacks, "уступка не должна пройти молча"


def test_nothing_is_conceded_when_everything_fits(audio, with_token):
    result = recognize(audio, Settings(device="cpu", asr_model="medium", batch_size=8),
                       backend=FakeBackend())
    assert result.fallbacks == []
    assert (result.asr_model, result.batch_size) == ("medium", 8)


def test_other_errors_are_not_retried(audio, with_token):
    """Уступать имеет смысл только памяти. Всё остальное повторится так же."""
    class Broken(FakeBackend):
        def transcribe(self, audio, **kwargs):
            self.calls.append("transcribe")
            raise RuntimeError("модель повреждена")

    backend = Broken()
    with pytest.raises(RuntimeError, match="повреждена"):
        recognize(audio, Settings(device="cpu"), backend=backend)
    assert len(backend.calls) == 1


def test_hopeless_case_explains_what_to_free(audio, with_token):
    class Hopeless(FakeBackend):
        def transcribe(self, audio, **kwargs):
            raise OutOfMemoryError("CUDA out of memory")

    with pytest.raises(RecognitionError, match="OLLAMA_KEEP_ALIVE"):
        recognize(audio, Settings(device="cpu", asr_model="tiny"), backend=Hopeless())


def test_custom_model_name_is_tried_first():
    """Дообученную свою модель тоже надо попробовать, а не подменять сразу."""
    from minuteforge.transcribe import _ladder_from

    assert _ladder_from("наша-дообученная")[0] == "наша-дообученная"
    assert _ladder_from("medium")[0] == "medium"
    assert "tiny" in _ladder_from("medium")


def test_cpu_counts_in_int8_not_float16():
    """WhisperX по умолчанию просит float16, а на процессоре такого счёта
    нет: библиотека переходит на float32 — вдвое больше памяти и заметно
    медленнее. Машин без видеокарты это касается напрямую."""
    from minuteforge.transcribe import compute_type_for

    assert compute_type_for("cpu") == "int8"
    assert compute_type_for("cuda") == "float16"


def test_apple_gpu_takes_the_torch_stages_only():
    """Распознавание идёт через CTranslate2 — графическое ядро Apple он не
    умеет. Выравнивание и разметка голосов обычные, torch-овые, и уходят
    туда: половина работы ускоряется без единой настройки."""
    from minuteforge.transcribe import torch_device

    assert torch_device("cpu", mps_available=True) == "mps"
    assert torch_device("cpu", mps_available=False) == "cpu"
    assert torch_device("cuda", mps_available=True) == "cuda"


def test_one_letter_segments_do_not_reach_alignment():
    """Односимвольный сегмент ронял весь разбор на последнем шаге.

    WhisperX выравнивает по переходам между соседними символами, а в сегменте
    из одного знака соседа нет: torch получает пустой список индексов и
    отказывается работать («tensors used as indices must be long...»). Такие
    сегменты Whisper выдаёт постоянно — «А», «И», «—» на паузах.
    """
    from minuteforge.transcribe import align_alignable

    segments = [
        {"text": "Начнём.", "start": 0.0, "end": 2.0},
        {"text": "А", "start": 2.0, "end": 2.3},
        {"text": "Записываю.", "start": 2.3, "end": 4.0},
    ]
    seen = []

    def align(batch):
        seen.append([s["text"] for s in batch])
        return {"segments": [dict(s, words=[{"word": s["text"]}]) for s in batch]}

    result = align_alignable(segments, align)

    assert seen == [["Начнём.", "Записываю."]]
    assert [s["text"] for s in result["segments"]] == ["Начнём.", "А", "Записываю."]


def test_short_segment_keeps_its_text_and_time():
    """Выбросить его нельзя: «Да» в ответ на вопрос — это решение совещания."""
    from minuteforge.transcribe import align_alignable

    result = align_alignable(
        [{"text": "?", "start": 5.0, "end": 5.4}],
        lambda batch: pytest.fail("выравнивать нечего, а вызов был"),
    )

    assert result["segments"] == [{"text": "?", "start": 5.0, "end": 5.4, "words": []}]


def test_alignment_gets_everything_when_nothing_is_short():
    """Обычная запись не должна ничего терять и делиться на части."""
    from minuteforge.transcribe import align_alignable

    segments = [{"text": "Начнём.", "start": 0.0, "end": 2.0}]
    result = align_alignable(segments, lambda batch: {"segments": batch, "word_segments": []})

    assert result["segments"] == segments
    assert "word_segments" in result

def test_hints_are_a_phrase_not_a_list(tmp_path):
    """Подсказка — текст, который модель считает сказанным перед записью.
    Через запятую она принимает его за перечисление, а не за начало фразы,
    которую надо продолжить."""
    from minuteforge.transcribe import read_hints

    words = tmp_path / "слова.txt"
    words.write_text("регоператор\nтерриториальная схема\n", encoding="utf-8")

    assert read_hints(words) == "регоператор, территориальная схема."


def test_a_column_heading_is_not_a_hint(tmp_path):
    """Годится тот же участники.csv, что разобран из списка приглашённых, —
    но «ФИО» на совещании не произносят, и подсказкой это не слово."""
    from minuteforge.transcribe import read_hints

    people = tmp_path / "участники.csv"
    people.write_text("ФИО;Должность\nКовач Наталья Юрьевна;министр\n", encoding="utf-8")

    assert read_hints(people) == "Ковач Наталья Юрьевна."


def test_hints_longer_than_whisper_takes_are_cut_out_loud(tmp_path, caplog):
    """Лишнее Whisper отбрасывает молча, и человек остаётся гадать, почему
    половина фамилий по-прежнему перевирается."""
    from minuteforge.transcribe import HINT_TOKENS, read_hints

    words = tmp_path / "слова.txt"
    words.write_text("\n".join(f"Фамилия{n}" for n in range(400)), encoding="utf-8")

    hints = read_hints(words)
    assert len(hints) / 3 <= HINT_TOKENS + 1
    assert hints.startswith("Фамилия0, Фамилия1,")


def test_no_hints_file_means_recognition_as_before(tmp_path):
    """Без файла всё работает как прежде: подсказка необязательна."""
    from minuteforge.transcribe import read_hints

    assert read_hints(None) == ""
    assert read_hints(tmp_path / "нет-такого.txt") == ""


def test_the_transcript_remembers_it_was_hinted(tmp_path):
    """Подсказки меняют саму расшифровку. Молча это худший случай: два
    прогона расходятся, а отчего — непонятно."""
    from minuteforge.blocks import Block, Transcript
    from minuteforge.pipeline import save_transcript

    transcript = Transcript([Block("SPEAKER_01", "Регоператор доложит в среду.", 0, 5)])
    transcript.model = "large-v3"
    transcript.hints = "регоператор, ТКО."

    where = save_transcript(transcript, tmp_path)
    assert "Распознано с подсказками: регоператор, ТКО." in where["text"].read_text(encoding="utf-8")

    from minuteforge.cli import load_transcript

    assert load_transcript(where["json"]).hints == "регоператор, ТКО."


def test_a_hint_that_starts_with_a_sentence_is_taken_as_speech(tmp_path):
    """Подсказка у Whisper — предыдущий текст, а не перечень. Файл, начатый
    предложением, берётся как есть: резать его по запятым значило бы отдать
    модели обрубок «Заседание Инцидента №58 по обращению с ТКО»."""
    from minuteforge.transcribe import read_hints

    words = tmp_path / "подсказки.txt"
    words.write_text(
        "Заседание штаба по обращению с отходами. Докладывают Ковач и Семенов.\n",
        encoding="utf-8",
    )

    assert read_hints(words) == (
        "Заседание штаба по обращению с отходами. Докладывают Ковач и Семенов."
    )


def test_a_list_is_still_a_list(tmp_path):
    """Точка в середине слова фразой файл не делает: «ВЭБ.РФ» — слово списка."""
    from minuteforge.transcribe import read_hints

    words = tmp_path / "подсказки.txt"
    words.write_text("регоператор\nВЭБ.РФ\n", encoding="utf-8")

    assert read_hints(words) == "регоператор, ВЭБ.РФ."


def test_a_long_hint_is_cut_by_whole_sentences(tmp_path):
    """Оборванная на полуслове подсказка хуже никакой: модель продолжит
    незаконченную мысль вместо того, чтобы слушать запись."""
    from minuteforge.transcribe import read_hints

    words = tmp_path / "подсказки.txt"
    words.write_text(" ".join(f"Предложение номер {n} про отходы." for n in range(200)), encoding="utf-8")

    hint = read_hints(words)
    assert hint.endswith(".")
    assert "Предложение номер 0" in hint
    assert len(hint) / 3 <= 201


class Card:
    """Видеокарта-заглушка: столько свободно, столько всего."""

    def __init__(self, free_gb: float, total_gb: float = 8.0):
        outer = self

        class cuda:
            @staticmethod
            def is_available():
                return True

            @staticmethod
            def mem_get_info():
                return int(outer.free * 2**30), int(outer.total * 2**30)

        self.free = free_gb
        self.total = total_gb
        self.cuda = cuda


def test_free_memory_is_asked_of_the_driver():
    """Своя чистка возвращает память своего процесса, а соседа — Ollama —
    она не касается. Драйвер же отвечает честно, со всеми процессами."""
    assert vram_left(Card(2.0, 8.0)) == (2.0, 8.0)


def test_without_a_card_there_is_nothing_to_report():
    """Нет видеокарты или torch — пусто, и это не ошибка."""

    class NoCard:
        class cuda:
            @staticmethod
            def is_available():
                return False

    assert vram_left(NoCard) is None


def test_pyannote_memory_error_is_out_of_memory():
    """Разметка голосов сообщает о нехватке памяти по-своему.

    whisperx зовёт pyannote, тот ловит OutOfMemoryError и перевыбрасывает
    обычным MemoryError с текстом про batch_size — без слов «out of memory».
    Пока это не считалось нехваткой памяти, прогон падал целиком вместо
    спуска на модель поменьше.
    """
    from minuteforge.transcribe import is_out_of_memory

    beef = MemoryError(
        "batch_size ( 32) is probably too large. "
        "Try with a smaller value until memory error disappears."
    )
    assert is_out_of_memory(beef)


# --- Кэш знает, какой моделью посчитан -------------------------------------


class HintedBackend(FakeBackend):
    """Распознаёт с отметкой модели в тексте — чтобы видеть, чья расшифровка."""

    def transcribe(self, audio, *, model, language, batch_size, device, hints=""):
        self.calls.append("transcribe")
        return {"segments": [{"text": f"Сказано {model}."}], "language": language}

    def align(self, segments, *, language, audio, device):
        self.calls.append("align")
        return {"segments": [{**s, "start": 0.0, "end": 2.0} for s in segments]}

    def diarize(self, audio, aligned, *, token, speakers, device):
        self.calls.append("diarize")
        return {"segments": [{**s, "speaker": "SPEAKER_00"} for s in aligned["segments"]]}


def test_other_model_does_not_reuse_foreign_transcription(audio, with_token, tmp_path):
    """Смена модели раньше тихо брала прежнюю расшифровку: файл назывался так
    же, а какой моделью он посчитан, нигде не стояло. Протокол подписывался
    новой моделью, а текст был от старой."""
    cache = tmp_path / "шаги"
    recognize(audio, Settings(device="cpu", asr_model="large-v3"),
              backend=HintedBackend(), cache_dir=cache)

    second = HintedBackend()
    result = recognize(audio, Settings(device="cpu", asr_model="medium"),
                       backend=second, cache_dir=cache)
    assert second.calls == ["transcribe", "align", "diarize"], "чужие шаги не берутся"
    assert result.segments[0]["text"] == "Сказано medium."
    assert result.asr_model == "medium"

    # И обратно: шаги первой модели целы и берутся.
    third = HintedBackend()
    back = recognize(audio, Settings(device="cpu", asr_model="large-v3"),
                     backend=third, cache_dir=cache)
    assert third.calls == []
    assert back.segments[0]["text"] == "Сказано large-v3."


def test_reused_transcription_keeps_its_model_and_hints(audio, with_token, tmp_path):
    hints = tmp_path / "подсказки.txt"
    hints.write_text("Иркутская область, Ангарск, Саянск, Усть-Кут — сегодня на связи.\n",
                     encoding="utf-8")
    settings = Settings(device="cpu", asr_hints_file=hints)
    cache = tmp_path / "шаги"
    first = recognize(audio, settings, backend=FakeBackend(), cache_dir=cache)
    assert first.hints

    again = recognize(audio, settings, backend=FakeBackend(), cache_dir=cache)
    assert "transcription.json" in again.reused
    assert again.asr_model == "large-v3", "из кэша — но не безымянная"
    assert again.hints == first.hints
    assert again.batch_size == first.batch_size


def test_old_flat_cache_is_not_trusted(audio, with_token, tmp_path):
    """В старой раскладке не записано, какой моделью считали, — значит,
    выдавать её за заказанную модель нельзя."""
    cache = tmp_path / "шаги"
    cache.mkdir()
    (cache / "transcription.json").write_text(
        json.dumps({"segments": [{"text": "Неизвестно чьё"}], "language": "ru"}),
        encoding="utf-8",
    )
    backend = HintedBackend()
    result = recognize(audio, Settings(device="cpu"), backend=backend, cache_dir=cache)
    assert backend.calls[0] == "transcribe"
    assert result.segments[0]["text"] == "Сказано large-v3."


def test_external_model_is_only_taken_from_cache(audio, with_token, tmp_path):
    """GigaAM считается в своём окружении. Здесь его расшифровку можно только
    взять готовой — и ни в коем случае не досчитать Whisper'ом по лестнице."""
    cache = tmp_path / "шаги"
    backend = HintedBackend()
    with pytest.raises(RecognitionError, match="asr_bench"):
        recognize(audio, Settings(device="cpu", asr_model="gigaam-v3_e2e_rnnt"),
                  backend=backend, cache_dir=cache)
    assert backend.calls == []

    folder = cache / model_dir("gigaam-v3_e2e_rnnt")
    folder.mkdir(parents=True)
    (folder / "transcription.json").write_text(json.dumps({
        "segments": [{"text": "Сказано гигаам.", "start": 0.0, "end": 2.0}],
        "language": "ru",
        ASR_META: {"model": "gigaam-v3_e2e_rnnt", "batch_size": 16, "hints": "", "fallbacks": []},
    }), encoding="utf-8")
    result = recognize(audio, Settings(device="cpu", asr_model="gigaam-v3_e2e_rnnt"),
                       backend=backend, cache_dir=cache)
    assert backend.calls == ["align", "diarize"]
    assert result.asr_model == "gigaam-v3_e2e_rnnt"
    assert result.hints == "", "у GigaAM подсказок нет, и протокол не должен их приписать"
    assert result.segments[0]["text"] == "Сказано гигаам."


@pytest.mark.parametrize("name, folder", [
    ("large-v3", "large-v3"),
    ("gigaam-v3_e2e_ctc", "gigaam-v3_e2e_ctc"),
    (r"D:\models\мой whisper", "D_models_мой_whisper"),
    ("", "default"),
])
def test_model_dir_is_a_safe_folder_name(name, folder):
    assert model_dir(name) == folder


# --- Модель из config.yaml в интерфейсе --------------------------------------

UI_MODELS = ["tiny", "base", "small", "medium", "large-v3"]


def test_known_configured_model_is_preselected():
    assert preselect_model("medium", UI_MODELS) == (3, "")


@pytest.mark.parametrize("configured", ["gigaam-v3_e2e_rnnt", "large-v2", r"D:\models\свой"])
def test_unknown_configured_model_is_not_swapped_silently(configured):
    """Раньше незнакомое имя молча становилось large-v3: в файле одна модель,
    считала другая, и по интерфейсу этого было не видно."""
    index, warning = preselect_model(configured, UI_MODELS)
    assert index is None, "заранее не выбирается ничего — ни large-v3, ни другая"
    assert configured in warning
    assert "не запустится" in warning


def test_warning_on_gigaam_points_to_the_command_line():
    _, warning = preselect_model("gigaam-v3_e2e_ctc", UI_MODELS)
    assert "minuteforge run --model gigaam-v3_e2e_ctc" in warning
    _, other = preselect_model("large-v2", UI_MODELS)
    assert "gigaam" not in other


# --- Ход шага ----------------------------------------------------------------


def test_ticker_reports_every_five_percent_with_overall_share():
    from minuteforge.transcribe import STEP_SHARES, ticker

    seen = []
    tick = ticker(seen.append, "transcribe")
    for percent in (0.4, 1.0, 4.9, 5.0, 7.3, 9.99, 10.0, 52.0, 100.0):
        tick(percent)
    assert [s.percent for s in seen] == [0, 5, 10, 50, 100]
    assert all(s.name == "transcribe" and not s.done for s in seen)
    before = STEP_SHARES["audio"]
    assert seen[-1].share == pytest.approx(before + STEP_SHARES["transcribe"])
    assert seen[3].share == pytest.approx(before + STEP_SHARES["transcribe"] * 0.52, abs=1e-3)


def test_ticker_starts_over_when_the_step_restarts():
    """После нехватки памяти шаг идёт заново — и его ход снова виден."""
    from minuteforge.transcribe import ticker

    seen = []
    tick = ticker(seen.append, "transcribe")
    for percent in (10, 40, 5, 10):
        tick(percent)
    assert [s.percent for s in seen] == [10, 40, 5, 10]


def test_printed_progress_lines_become_ticks_and_the_rest_passes_through():
    import io
    from minuteforge.transcribe import _ProgressLines

    ticks, out = [], io.StringIO()
    lines = _ProgressLines(ticks.append, out)
    lines.write("Progress: 12.50%...\nДетектирую речь\n")
    lines.write("Progress: 1")
    lines.write("3.00%...\nхвост без перевода")
    lines.flush()
    assert ticks == [12.5, 13.0]
    assert out.getvalue() == "Детектирую речь\nхвост без перевода"


def test_progress_is_asked_the_way_the_whisperx_version_understands():
    import contextlib
    from minuteforge.transcribe import _ProgressLines, progress_kwargs

    def new(audio, batch_size=8, progress_callback=None): ...
    def old(audio, batch_size=8, print_progress=False): ...
    def ancient(audio, batch_size=8): ...

    tick = lambda p: None  # noqa: E731
    extra, output = progress_kwargs(new, tick)
    assert extra == {"progress_callback": tick}
    extra, output = progress_kwargs(old, tick)
    assert extra == {"print_progress": True}
    assert isinstance(output, contextlib.redirect_stdout)
    assert isinstance(output._new_target, _ProgressLines)
    assert progress_kwargs(ancient, tick)[0] == {}
    assert progress_kwargs(new, None)[0] == {}, "некому сообщать — и просить незачем"


def test_backend_that_tells_its_progress_is_heard(audio, with_token):
    """Ход распознавания доходит до того, кто показывает прогресс, — с
    процентом шага, между началом шага и его концом."""

    class Telling(FakeBackend):
        on_progress = None

        def transcribe(self, *a, **k):
            for percent in (25, 50, 100):
                self.on_progress(percent)
            return super().transcribe(*a, **k)

    seen = []
    recognize(audio, Settings(device="cpu"), backend=Telling(), progress=seen.append)
    steps = [(s.name, s.done, s.percent) for s in seen if s.name == "transcribe"]
    assert steps == [
        ("transcribe", False, None),
        ("transcribe", False, 25),
        ("transcribe", False, 50),
        ("transcribe", False, 100),
        ("transcribe", True, None),
    ]


# --- Параметры whisperx в журнале -------------------------------------------
#
# Задаём мы из них одну — подсказку, остальное whisperx берёт из своих
# умолчаний. Держит он их у разных версий по-разному, поэтому проверяются
# все три вида, а не тот, что стоит сейчас.


def test_asr_options_are_read_from_a_namedtuple():
    from collections import namedtuple

    from minuteforge.transcribe import asr_options

    Options = namedtuple("Options", "beam_size temperatures condition_on_previous_text")

    class Pipeline:
        options = Options(5, [0.0, 0.2], False)

    assert asr_options(Pipeline()) == {
        "beam_size": 5,
        "temperatures": [0.0, 0.2],
        "condition_on_previous_text": False,
    }


def test_asr_options_are_read_from_a_dataclass():
    from dataclasses import dataclass

    from minuteforge.transcribe import asr_options

    @dataclass
    class Options:
        beam_size: int = 5
        no_speech_threshold: float = 0.6

    class Pipeline:
        options = Options()

    assert asr_options(Pipeline()) == {"beam_size": 5, "no_speech_threshold": 0.6}


def test_asr_options_are_read_from_a_plain_object():
    from minuteforge.transcribe import asr_options

    class Options:
        def __init__(self):
            self.beam_size = 5
            self._internal = "не наше дело"

    class Pipeline:
        options = Options()

    assert asr_options(Pipeline()) == {"beam_size": 5}


def test_bulky_options_are_shown_by_size():
    """Подсказка в строке параметров заняла бы её целиком, а числом слов она
    уже записана рядом. Служебные списки бывают на сотни значений."""
    from minuteforge.transcribe import asr_options

    class Options:
        def __init__(self):
            self.initial_prompt = "Заседание штаба. Докладывают двое."
            self.suppress_tokens = list(range(200))
            self.beam_size = 5

    class Pipeline:
        options = Options()

    seen = asr_options(Pipeline())
    assert seen["initial_prompt"] == "<4 слов>"
    assert seen["suppress_tokens"] == "<200 значений>"
    assert seen["beam_size"] == 5


def test_options_nowhere_to_be_found_is_not_a_failure():
    """Версия держит их не там, где мы ищем, — журнал не должен стоить
    распознавания."""
    from minuteforge.transcribe import asr_options, say_asr_options

    class Pipeline:
        pass

    assert asr_options(Pipeline()) == {}
    say_asr_options(Pipeline())  # не падает


class MaxRetryError(Exception):
    """Тёзка ошибки urllib3: узнаём её по имени."""


class LocalEntryNotFoundError(Exception):
    """Тёзка ошибки huggingface_hub."""


def _align_fails_with(cause):
    class NoHub(FakeBackend):
        def align(self, segments, **kwargs):
            # Как whisperx: сетевую ошибку ловит и бросает свою.
            try:
                raise cause
            except Exception:
                raise ValueError("align_model could not be found")

    return NoHub()


@pytest.mark.parametrize("cause, expected", [
    (MaxRetryError("[SSL: CERTIFICATE_VERIFY_FAILED] self-signed"), "сертификат"),
    (MaxRetryError("timed out"), "нет связи"),
    (LocalEntryNotFoundError("no file"), "нет на диске"),
])
def test_hub_failure_is_told_in_short(audio, with_token, tmp_path, cause, expected):
    with pytest.raises(RecognitionError, match=expected) as caught:
        recognize(audio, Settings(device="cpu"), backend=_align_fails_with(cause),
                  cache_dir=tmp_path / "cache")
    text = str(caught.value)
    assert "offline_models" in text
    assert "без «считать заново»" in text
    assert "\n" not in text and len(text) < 350


def test_other_failures_are_not_blamed_on_the_hub(audio, with_token):
    with pytest.raises(ValueError, match="could not be found"):
        recognize(audio, Settings(device="cpu"),
                  backend=_align_fails_with(KeyError("start")))


def test_diarization_works_when_transcription_came_from_cache(tmp_path, monkeypatch):
    """Подмодуль diarize грузим сами: без распознавания его никто не загрузит."""
    import sys

    from minuteforge.transcribe import _WhisperX

    package = tmp_path / "whisperx"
    package.mkdir()
    (package / "__init__.py").write_text(
        "def load_audio(path):\n    return path\n"
        "def assign_word_speakers(diarized, aligned):\n"
        "    return {'segments': diarized}\n",
        encoding="utf-8",
    )
    (package / "diarize.py").write_text(
        "class DiarizationPipeline:\n"
        "    def __init__(self, use_auth_token=None, device=None):\n        pass\n"
        "    def __call__(self, audio, min_speakers=None, max_speakers=None):\n"
        "        return ['SPEAKER_00']\n",
        encoding="utf-8",
    )
    for name in [n for n in sys.modules if n.split(".")[0] == "whisperx"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        found = _WhisperX().diarize(
            "a.wav", {"segments": []}, token="t", speakers=None, device="cpu"
        )
    finally:
        for name in ("whisperx", "whisperx.diarize"):
            sys.modules.pop(name, None)
    assert found == {"segments": ["SPEAKER_00"]}
