"""Распознавание речи с разделением по говорящим.

Обёртка над WhisperX. Сам он тяжёлый — тянет torch, модели на гигабайты и
требует видеокарту, — поэтому ввозится он лениво, внутри функций: пакет
должен ставиться и проверяться там, где ничего этого нет.

Работа идёт в три приёма: распознать, выровнять по времени, разделить по
говорящим. Каждый приём сохраняется на диск. Это не забота о дисковом
пространстве, а единственный способ работать с часовыми записями: если
диаризация упала на последнем шаге, сорок минут распознавания должны
остаться при вас.
"""

from __future__ import annotations

import contextlib
import gc
import inspect
import io
import json
import os
import re
import sys
import time
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

from loguru import logger

from .chunking import estimate_tokens
from .config import HF_TOKEN_ENV, Settings
from .progress import Progress, Step, report


#: Закрытые модели, без согласия на условия которых диаризация не работает.
#: Их две, и это неочевидно: вторая тянется как зависимость первой, а человек
#: обычно подписывает только ту страницу, ссылку на которую ему дали.
GATED_MODELS = ("pyannote/speaker-diarization-3.1", "pyannote/segmentation-3.0")


class RecognitionError(RuntimeError):
    """Распознать не удалось."""


class MissingToken(RecognitionError):
    """Нет токена HuggingFace.

    Отдельно, потому что это не поломка, а незаконченная настройка: модели
    диаризации закрытые, и без токена их не отдадут.
    """


class Backend(Protocol):
    """То, что нужно от WhisperX.

    Объявлено протоколом, чтобы разбор и сохранение шагов проверялись без
    видеокарты и без моделей: подставляется заглушка.
    """

    def transcribe(
        self, audio: str, *, model: str, language: str, batch_size: int,
        device: str, hints: str = "",
    ) -> dict: ...

    def align(self, segments: list[dict], *, language: str, audio: str, device: str) -> dict: ...

    def diarize(
        self, audio: str, aligned: dict, *, token: str, speakers: int | None, device: str
    ) -> dict: ...


#: Модели Whisper от крупной к мелкой. По этой лестнице расчёт спускается,
#: когда видеопамяти не хватило: лучше распознать моделью поменьше, чем не
#: распознать вовсе. Качество при этом падает, и об этом говорится вслух.
MODEL_LADDER = ("large-v3", "large-v2", "large", "medium", "small", "base", "tiny")

def preselect_model(configured: str, choices: Sequence[str]) -> tuple[int | None, str]:
    """Какую модель выбрать в списке заранее и что сказать, если нечего.

    Возвращает (номер в списке или None, предупреждение). Незнакомое имя из
    config.yaml раньше молча заменялось на large-v3: в файле стояла одна
    модель, считала другая, и по интерфейсу этого было не видно. Теперь
    заранее не выбирается ничего — модель человек назовёт сам.
    """
    if configured in choices:
        return list(choices).index(configured), ""
    hint = (
        " Модели gigaam-* в интерфейсе не выбираются: их испытывают через "
        f"minuteforge run --model {configured}."
        if configured.startswith(EXTERNAL_PREFIX) else ""
    )
    return None, (
        f"В config.yaml указана модель распознавания «{configured}», а в "
        "интерфейсе её нет. Распознавание не запустится, пока модель не "
        "выбрана в списке явно: подставлять другую молча нельзя — протокол "
        f"вышел бы не той моделью, что записана в настройках.{hint}"
    )


#: Признак того, что кончилась видеопамять. Torch сообщает об этом
#: по-разному в зависимости от версии, поэтому смотрим и на тип, и на текст.
#:
#: Последний маркер — от pyannote: разметка голосов внутри whisperx ловит
#: OutOfMemoryError сама и перевыбрасывает своим текстом, без слов «out of
#: memory» и обычным MemoryError. Пока его тут не было, нехватка памяти на
#: этом шаге роняла весь прогон вместо спуска на модель поменьше: на записи
#: 17.09 расчёт умер после трёх бесполезных уменьшений порции.
_OUT_OF_MEMORY = (
    "out of memory",
    "cuda oom",
    "не хватает памяти",
    "batch_size",
)


def is_out_of_memory(error: BaseException) -> bool:
    if isinstance(error, MemoryError):
        return True
    return any(mark in str(error).lower() for mark in _OUT_OF_MEMORY) or type(
        error
    ).__name__ == "OutOfMemoryError"


#: Как называются сетевые ошибки у requests, urllib3, httpx и huggingface_hub.
#: По именам, а не по типам: самих библиотек на маке нет, а от версии к версии
#: они меняются местами.
_NETWORK_ERRORS = {
    "MaxRetryError", "NewConnectionError", "NameResolutionError", "SSLError",
    "SSLCertVerificationError", "ProxyError", "ConnectError", "ConnectTimeout",
    "ReadTimeout",
}

#: Так hub отвечает, когда файла на диске нет, а в сеть ему нельзя.
_NOT_ON_DISK = {"LocalEntryNotFoundError", "OfflineModeIsEnabled"}


def explain_hub_failure(error: BaseException, *, saved: bool = False) -> str | None:
    """Короткое объяснение, если модель не удалось взять с HuggingFace.

    Причина лежит в глубине: whisperx и transformers ловят сетевую ошибку и
    бросают свою, поэтому просматривается вся цепочка. Не про сеть — ``None``.

    :param saved: сохранены ли предыдущие шаги — тогда их не надо считать снова.
    """
    chain: list[BaseException] = []
    current: BaseException | None = error
    while current is not None and current not in chain:
        chain.append(current)
        current = current.__cause__ or current.__context__

    names = {type(item).__name__ for item in chain}
    certificate = any("CERTIFICATE_VERIFY_FAILED" in str(item) for item in chain)
    if certificate:
        what = "HuggingFace недоступен: сертификат подменён (антивирус или прокси)."
    elif names & _NETWORK_ERRORS:
        what = "HuggingFace недоступен: нет связи."
    elif names & _NOT_ON_DISK:
        what = "Модели нет на диске, а скачать её не удалось."
    else:
        return None

    if certificate or names & _NETWORK_ERRORS:
        advice = (
            "Если модели уже скачаны, поставьте offline_models: true в "
            "config.yaml и полностью перезапустите программу."
        )
    else:
        advice = (
            "Скачайте её один раз с доступом к huggingface.co "
            "(offline_models: false) или перенесите кэш моделей с другой машины."
        )
    again = " Запускайте без «считать заново»: готовые шаги сохранены." if saved else ""
    return f"{what} {advice}{again}"


#: Сколько времени занимает каждый шаг — доли от общего, по наблюдениям.
#: Точность тут недостижима: она зависит от записи, модели и видеокарты.
#: Но даже грубая шкала честнее крутилки, по которой не понять, идёт работа
#: или всё повисло.
STEP_SHARES = {"audio": 0.05, "transcribe": 0.60, "align": 0.15, "diarize": 0.20}

STEP_TITLES = {
    "audio": "Извлекаю звук",
    "transcribe": "Распознаю речь",
    "align": "Выравниваю по времени",
    "diarize": "Разделяю по говорящим",
}


@dataclass
class Recognition:
    """Итог распознавания."""

    segments: list[dict] = field(default_factory=list)
    language: str = ""
    device: str = ""
    #: Какие шаги взяты из сохранённых файлов, а не посчитаны заново.
    reused: list[str] = field(default_factory=list)
    #: Какой моделью и какой порцией распознавание прошло на самом деле.
    #: Может отличаться от заказанного: при нехватке видеопамяти расчёт
    #: спускается на модель поменьше, и знать об этом нужно — качество
    #: расшифровки другое.
    asr_model: str = ""
    batch_size: int = 0
    #: Что пришлось уступить. Пусто — прошло как заказано.
    fallbacks: list[str] = field(default_factory=list)
    #: С какими подсказками распознавали. Реквизит наравне с моделью:
    #: расшифровка с подсказками — другая расшифровка, и сравнивать её с
    #: прежней можно, только зная об этом.
    hints: str = ""
    #: На каком языке распознавали — том, что заказан настройкой, а не том,
    #: что модель определила сама. Реквизит наравне с подсказками: язык
    #: уходит в Whisper как есть, и английская запись, распознанная
    #: по-русски, выходит набором похоже звучащих русских слов.
    #: ``None`` значит «неизвестно»: так выглядят расшифровки, сохранённые
    #: до появления этого реквизита. Пустая строка — другое дело, это
    #: «язык определяла сама модель».
    asked_language: str | None = None


#: Под каким ключом в ``transcription.json`` лежат реквизиты распознавания.
#: Без них взятая из кэша расшифровка безымянна: протокол не знает, какой
#: моделью и с какими подсказками она сделана.
ASR_META = "minuteforge_asr"

#: Приставка моделей, которые считаются вне этого окружения — сейчас GigaAM
#: (scripts/asr_bench.py, своё окружение со своими torch и pyannote). Здесь
#: такую расшифровку можно только взять из кэша.
EXTERNAL_PREFIX = "gigaam-"


def model_dir(model: str) -> str:
    """Подпапка кэша для модели распознавания.

    У каждой модели свои шаги: прежде ``transcription.json`` лежал в общей
    папке записи, и после смены модели распознавание брало старую
    расшифровку, а выравнивание и разметка голосов шли поверх неё. Протокол
    при этом подписывался новой моделью. Подпапка нужна всем трём шагам, а
    не только первому: выравнивание и разметка посчитаны по расшифровке и
    без неё ничего не стоят.

    Имя модели бывает и путём к своей дообученной — из него оставляем
    только то, что годится в имя папки на любой системе.

    Повторено в scripts/asr_bench.py, который ставится без minuteforge;
    совпадение держит тест.
    """
    return re.sub(r"[^\w.-]+", "_", model.strip()).strip("._") or "default"


def free_vram(torch_module: Any | None = None) -> bool:
    """Возвращает видеопамять, занятую предыдущим шагом.

    Torch не отдаёт память сразу: он держит её в своём распределителе, чтобы
    не просить у драйвера заново. Обычно это правильно, но здесь шаги идут
    один за другим и каждый грузит свою модель — распознавание, выравнивание,
    диаризацию. На карте с 8 ГБ они втроём не помещаются, и без явной чистки
    третий шаг падает с нехваткой памяти на записи, которую первые два
    прошли без запинки.

    Возвращает True, если чистка была: без видеокарты и без torch делать
    нечего, но и ошибкой это не является.
    """
    gc.collect()
    module = torch_module
    if module is None:
        try:
            import torch as module  # noqa: PLC0415
        except ImportError:
            return False
    try:
        if not module.cuda.is_available():
            return False
        module.cuda.empty_cache()
    except Exception as exc:  # чистка памяти не повод ронять расчёт
        logger.warning("Не удалось освободить видеопамять: {}", exc)
        return False
    # Без цифры сообщение ничего не решает: «освобождена» пишется и тогда,
    # когда освобождать было нечего, — память держит соседний процесс, и своя
    # чистка до неё не дотягивается. Цифра сразу говорит, помогло или нет.
    memory = vram_left(module)
    if memory is None:
        logger.debug("Видеопамять освобождена")
    else:
        logger.debug(
            "Видеопамять освобождена: свободно {:.1f} ГБ из {:.1f}", *memory
        )
    return True


def resolve_device(requested: str, cuda_available: bool | None = None) -> str:
    """Выбирает устройство.

    ``auto`` — видеокарта, если она есть. Отдельного разговора стоит случай,
    когда её нет: работать будет, но час записи распознаётся часами, поэтому
    выбор пишется в журнал, а не делается молча.
    """
    if requested and requested != "auto":
        return requested
    if cuda_available is None:
        cuda_available = _cuda_available()
    device = "cuda" if cuda_available else "cpu"
    if device == "cpu":
        logger.warning(
            "Видеокарта не найдена, распознавание пойдёт на процессоре — "
            "это в разы дольше. Двухчасовую запись целиком лучше не брать: "
            "модель small вместо medium и временной интервал на нужный кусок "
            "дают разницу в часы."
        )
    return device


def torch_device(device: str, mps_available: bool | None = None) -> str:
    """Устройство для шагов, которые считает torch.

    Распознавание и всё остальное здесь расходятся, и это не прихоть.
    Распознавание идёт через CTranslate2 — библиотеку, которая графическое
    ядро Apple не умеет вовсе и считает на процессоре. А выравнивание и
    разметка голосов — обычный torch, и вот он в Apple Silicon умеет.

    Поэтому на маке распознавание остаётся на процессоре, а два оставшихся
    шага уходят на графическое ядро. Половина работы ускоряется — это не
    полная победа, но и не «ничего нельзя».
    """
    if device != "cpu":
        return device
    if mps_available is None:
        mps_available = _mps_available()
    return "mps" if mps_available else "cpu"


def _mps_available() -> bool:
    try:
        import torch
    except ImportError:  # pragma: no cover — без torch распознавания нет вовсе
        return False
    backend = getattr(torch.backends, "mps", None)
    return bool(backend and backend.is_available())


def compute_type_for(device: str) -> str:
    """В каких числах считать.

    WhisperX по умолчанию просит float16 — на видеокарте это правильно, а на
    процессоре такого счёта нет: библиотека молча переходит на float32, вдвое
    больше памяти и заметно медленнее. На процессоре считают в int8, и
    разборчивость от этого страдает мало, а время — в разы.
    """
    return "float16" if device == "cuda" else "int8"


def vram_left(torch_module: Any | None = None) -> tuple[float, float] | None:
    """Сколько видеопамяти свободно и сколько её всего, в гигабайтах.

    Нужно затем, что «не хватило видеопамяти» до сих пор объяснялось
    догадками. Своя чистка между шагами есть и работает, но возвращает она
    память **своего** процесса: `torch.cuda.empty_cache()` отдаёт драйверу
    то, что придержал наш распределитель, и ничего не может поделать с
    памятью, занятой соседом. А сосед здесь обычный — Ollama держит языковую
    модель загруженной ещё пять минут после последнего ответа.

    Драйвер же отвечает честно: `mem_get_info` показывает, сколько свободно
    на карте целиком, со всеми чужими процессами. Если перед распознаванием
    свободно два гигабайта из восьми, вопрос «почему уменьшилась порция»
    закрывается одной строкой в журнале, а не рассуждением.

    Нет видеокарты или torch — пусто, и это не ошибка.
    """
    module = torch_module
    if module is None:
        try:
            import torch as module  # noqa: PLC0415
        except ImportError:
            return None
    try:
        if not module.cuda.is_available():
            return None
        free, total = module.cuda.mem_get_info()
    except Exception as exc:  # справка о памяти не повод ронять расчёт
        logger.info("Не удалось узнать, сколько видеопамяти свободно: {}", exc)
        return None
    return free / 2**30, total / 2**30


def recognize(
    audio: str | Path,
    settings: Settings | None = None,
    *,
    backend: Backend | None = None,
    cache_dir: str | Path | None = None,
    diarize: bool = True,
    progress: Progress | None = None,
) -> Recognition:
    """Распознаёт запись и размечает её по говорящим.

    :param cache_dir: куда складывать промежуточные шаги. Готовый шаг при
        повторном запуске читается с диска, а не считается заново.
    :param diarize: делить ли по говорящим. Без разделения протокол выйдет
        сплошным текстом без авторов, но зато не нужен токен HuggingFace —
        годится, чтобы посмотреть, как вообще распознаётся запись.
    :param progress: куда сообщать о ходе работы. Часовая запись считается
        десятки минут, и человеку нужно видеть, что происходит.
    """
    settings = settings or Settings()
    audio = Path(audio)
    if not audio.exists():
        raise RecognitionError(f"Файл не найден: {audio}")

    # До первого шага, а не после падения: уменьшенная порция ничего не
    # роняет, она молча ухудшает расшифровку, и понять причину потом уже
    # не по чему.
    memory = vram_left()
    if memory is not None:
        free, total = memory
        logger.info("Видеопамяти свободно {:.1f} ГБ из {:.1f}", free, total)
        if free < CRAMPED:
            logger.warning(
                "Свободно меньше {:.0f} ГБ — распознавание пойдёт на "
                "уменьшенной порции, а то и на модели поменьше. {}",
                CRAMPED, FREE_THE_MEMORY,
            )

    if settings.offline_models:
        # Модели уже скачаны: не ходить в сеть вовсе. Быстрее на повторных
        # запусках и не отмечает лишний раз использование токена.
        os.environ.setdefault("HF_HUB_OFFLINE", "1")

    token = settings.hf_token
    if diarize and not token:
        # Сообщение длиннее обычного намеренно: сюда упирается каждый, кто
        # запускает инструмент впервые, и почти никто в этот момент не идёт
        # читать документацию. Порядок шагов тут неочевиден — согласие на
        # условия важнее самого токена, без него он бесполезен.
        raise MissingToken(
            "Для разделения по говорящим нужен токен HuggingFace: модели "
            "pyannote закрытые. Токен личный, у каждого свой — он привязан "
            "к аккаунту и заменяет пароль.\n"
            "1. Примите условия на huggingface.co/pyannote/speaker-diarization-3.1 "
            "и huggingface.co/pyannote/segmentation-3.0 — нужны обе.\n"
            "2. Создайте токен типа Read на huggingface.co/settings/tokens.\n"
            f"3. Положите его в переменную окружения {HF_TOKEN_ENV}. "
            "В файл настроек и тем более в код — нельзя.\n"
            f'На Windows: setx {HF_TOKEN_ENV} "hf_..." — и обязательно '
            "закройте окно терминала и откройте новое. В том окне, где "
            "выполнили setx, переменной ещё нет: она достаётся только тем "
            "программам, которые запущены после.\n"
            "Разделение по говорящим можно и отключить — стенограмма будет "
            "без имён, но поручения извлекутся: токен нужен только этому шагу."
        )

    model = settings.asr_model
    external = model.startswith(EXTERNAL_PREFIX)
    cache = Path(cache_dir) / model_dir(model) if cache_dir else None
    if cache is not None and (cache.parent / "transcription.json").exists():
        # Старый кэш, общий для всех моделей. Какой моделью он посчитан, не
        # записано — выдать его за заказанную было бы той самой ошибкой.
        logger.warning(
            "В {} лежат шаги от прежней раскладки: неизвестно, какой моделью они "
            "посчитаны, поэтому не используются. Шаги модели {} — в подпапке {}.",
            cache.parent, model, cache.name,
        )
    if external and not (cache is not None and (cache / "transcription.json").exists()):
        # Здесь, а не на шаге: иначе по лестнице моделей распознавание тихо
        # ушло бы в Whisper, и протокол «GigaAM» оказался бы протоколом medium.
        raise RecognitionError(
            f"Модель {model} в этом окружении не запускается. Сначала распознайте "
            "запись scripts/asr_bench.py в окружении GigaAM — он положит "
            f"transcription.json в {cache if cache is not None else 'папку шагов записи'}."
        )

    backend = backend or _whisperx_backend()
    device = resolve_device(settings.device)
    result = Recognition(device=device)

    # Часть шагов идёт на другом устройстве — см. torch_device.
    helper = torch_device(device)
    if helper != device:
        # Некоторые операции pyannote в Apple Silicon не реализованы. Без
        # этого разрешения torch падает вместо того, чтобы посчитать их на
        # процессоре, и разметка голосов на маке не работает вовсе.
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        logger.info("Выравнивание и разметка голосов пойдут на {}", helper)

    logger.info("Распознавание: модель {}, устройство {}", settings.asr_model, device)
    # Ход шага — тому бэкенду, что умеет о нём рассказать. Атрибутом, а не
    # аргументом: протокол Backend от этого не меняется, заглушки тоже.
    tells = hasattr(backend, "on_progress")
    if tells:
        backend.on_progress = ticker(progress, "transcribe")
    raw = _step(
        cache, "transcription.json", result, progress, "transcribe",
        lambda: _signed(_transcribe_with_fallback(backend, str(audio), settings, device, result), result),
    )
    if "transcription.json" in result.reused:
        _restore_signature(raw, result)
        if ASR_META in raw and not external:
            wanted = read_hints(settings.asr_hints_file)
            if wanted != result.hints:
                # Подсказки входят в расшифровку, а в отпечаток кэша — нет:
                # положили подсказку в папку заседания после прогона — и
                # повторный запуск молча взял бы расшифровку без неё.
                note = (
                    "расшифровка взята из сохранённой и сделана с другими "
                    "подсказками, чем заданы сейчас; чтобы распознать с "
                    "нынешними — «считать заново»"
                )
                logger.warning(note)
                result.fallbacks.append(note)
            if (
                result.asked_language is not None
                and result.asked_language != settings.language
            ):
                # Язык в отпечаток кэша тоже не входит, а в Whisper он идёт
                # как есть: сменить его в настройках и нажать «распознать»
                # означало получить ту же расшифровку на прежнем языке —
                # молча, за секунду и с полной уверенностью. Английская
                # запись, распознанная по-русски, выглядит как связный
                # русский текст, и по ней не видно, что язык был не тот.
                note = (
                    "расшифровка взята из сохранённой и сделана на языке "
                    f"«{_language_name(result.asked_language)}», а сейчас "
                    f"задан «{_language_name(settings.language)}»; чтобы "
                    "распознать на нынешнем — «считать заново»"
                )
                logger.warning(note)
                result.fallbacks.append(note)
    result.language = raw.get("language") or settings.language

    if tells:
        backend.on_progress = ticker(progress, "align")
    aligned = _step(
        cache, "aligned.json", result, progress, "align",
        lambda: backend.align(
            raw.get("segments", []),
            language=result.language,
            audio=str(audio),
            device=helper,
        ),
    )

    if not diarize:
        result.segments = aligned.get("segments", [])
        return result

    if tells:
        backend.on_progress = ticker(progress, "diarize")
    assigned = _step(
        cache, "segments.json", result, progress, "diarize",
        lambda: backend.diarize(
            str(audio),
            aligned,
            token=token or "",
            speakers=settings.speakers,
            device=helper,
        ),
    )
    result.segments = assigned.get("segments", [])
    logger.info("Готово: сегментов {}", len(result.segments))
    return result


def _language_name(code: str | None) -> str:
    """Как назвать язык в сообщении человеку.

    Пустая настройка языка значит не «никакой», а «пусть определит модель», и
    в сообщении о расхождении это надо назвать словами: иначе оно выглядит
    так, будто язык потерялся.
    """
    return code or "определить сам"


def _signed(raw: dict, result: Recognition) -> dict:
    """Расшифровка с реквизитами: кем, какой порцией, на каком языке, с какими подсказками."""
    return {
        **raw,
        ASR_META: {
            "model": result.asr_model,
            "batch_size": result.batch_size,
            "hints": result.hints,
            "language": result.asked_language,
            "fallbacks": list(result.fallbacks),
        },
    }


def _restore_signature(raw: dict, result: Recognition) -> None:
    """Реквизиты расшифровки, взятой из кэша.

    Без этого повторный запуск печатал протокол без модели и без подсказок,
    хотя расшифровка была сделана и той и другими. В кэше прежних версий
    реквизитов нет — тогда остаётся пусто, как и было.
    """
    meta = raw.get(ASR_META) or {}
    result.asr_model = str(meta.get("model") or "")
    result.batch_size = int(meta.get("batch_size") or 0)
    result.hints = str(meta.get("hints") or "")
    # Ключа нет — расшифровка из кэша прежних версий, и язык её неизвестен.
    # Пустая строка тут не годится: она означает «язык определяла модель», и
    # проверка на расхождение ругалась бы на каждую старую расшифровку.
    result.asked_language = (
        str(meta.get("language") or "") if "language" in meta else None
    )
    result.fallbacks = [str(n) for n in meta.get("fallbacks") or []]


def _transcribe_with_fallback(
    backend: Backend,
    audio: str,
    settings: Settings,
    device: str,
    result: Recognition,
) -> dict:
    """Распознаёт, уступая по мере нехватки видеопамяти.

    Сначала уменьшается порция: она влияет на память сильнее всего, а на
    качество не влияет вовсе — только на скорость. Когда уменьшать уже
    некуда, расчёт спускается на модель поменьше. Это уже размен качества
    на возможность закончить, и потому он записывается в результат и
    говорится вслух: расшифровка, сделанная моделью tiny, — это другая
    расшифровка, и человек должен знать, что получил её.

    Заранее угадать, что поместится, нельзя: видеопамять делят и другие
    программы, а длинная запись просит больше короткой.
    """
    ladder = _ladder_from(settings.asr_model)
    last_error: BaseException | None = None
    result.hints = read_hints(settings.asr_hints_file)
    result.asked_language = settings.language

    for model in ladder:
        batch = max(1, settings.batch_size)
        while batch >= 1:
            try:
                value = backend.transcribe(
                    audio,
                    model=model,
                    language=settings.language,
                    batch_size=batch,
                    device=device,
                    hints=result.hints,
                )
            except Exception as exc:
                if not is_out_of_memory(exc):
                    raise
                last_error = exc
                free_vram()
                if batch > 1:
                    batch = max(1, batch // 2)
                    note = f"не хватило видеопамяти, порция уменьшена до {batch}"
                    memory = vram_left()
                    if memory is not None:
                        note = f"{note} (свободно {memory[0]:.1f} ГБ из {memory[1]:.1f})"
                    if not result.fallbacks:
                        # Совет даётся один раз и сразу: раньше он звучал
                        # только тогда, когда не поместилась самая мелкая
                        # модель, то есть когда работа уже провалилась. А
                        # уменьшенная порция не проваливает ничего — она
                        # молча ухудшает расшифровку, и цена этому известна:
                        # на записи 27.08 из неё пропал двухминутный доклад,
                        # то есть целый пункт протокола.
                        note = f"{note}. {FREE_THE_MEMORY}"
                    logger.warning(note)
                    result.fallbacks.append(note)
                    continue
                # Переход говорится здесь, а не после успеха: между отказом на
                # порции 1 и следующей попыткой проходят десятки секунд, и всё
                # это время журнал молчал — со стороны неотличимо от зависания.
                nxt = ladder[ladder.index(model) + 1] if model != ladder[-1] else None
                if nxt:
                    logger.warning(
                        "Модель {} не поместилась даже на порции 1 — спускаюсь на {}",
                        model, nxt,
                    )
                    result.fallbacks.append(f"{model} не поместилась, пробую {nxt}")
                break  # порцию уменьшать больше некуда — меняем модель

            result.asr_model = model
            result.batch_size = batch
            if model != settings.asr_model:
                note = f"модель {settings.asr_model} не поместилась, распознано моделью {model}"
                logger.warning(note)
                result.fallbacks.append(note)
            return value

    raise RecognitionError(
        f"Не хватило видеопамяти даже для самой мелкой модели. {FREE_THE_MEMORY} "
        f"Последняя ошибка: {last_error}"
    )


#: Чем освободить видеопамять. Совет один и тот же и при уменьшенной порции,
#: и при полном отказе: почти всегда память занята языковой моделью, которую
#: Ollama держит загруженной после прошлого разбора.
#: Сколько видеопамяти нужно, чтобы `large-v3` пошла без уступок. Цифра из
#: наблюдений: сама модель просит около пяти гигабайт, и ещё гигабайт с
#: небольшим уходит на порцию и промежуточные тензоры.
CRAMPED = 6.0

FREE_THE_MEMORY = (
    "Освободите её: закройте Ollama или задайте OLLAMA_KEEP_ALIVE=0, "
    "либо уменьшите batch_size в настройках заранее, "
    "либо считайте на процессоре — device=cpu."
)


def _ladder_from(model: str) -> list[str]:
    """Модели от заказанной и ниже.

    Незнакомое имя — например, дообученная своя модель — пробуется первым, а
    дальше идёт обычная лестница: вдруг не поместится именно она.
    """
    if model in MODEL_LADDER:
        return list(MODEL_LADDER[MODEL_LADDER.index(model):])
    return [model, *MODEL_LADDER[MODEL_LADDER.index("medium"):]]


def _step(
    cache: Path | None,
    name: str,
    result: Recognition,
    progress: Progress | None,
    key: str,
    work,
) -> dict:
    """Считает шаг или берёт готовый с диска, сообщая о ходе работы."""
    title = STEP_TITLES.get(key, key)
    report(progress, Step(name=key, title=title, share=_share_before(key)))

    started = time.perf_counter()
    reused = False
    value = None

    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
        path = cache / name
        if path.exists():
            logger.info("Шаг {} взят из {}", name, path)
            result.reused.append(name)
            value = json.loads(path.read_text(encoding="utf-8"))
            reused = True

    if value is None:
        try:
            value = work()
        except RecognitionError:
            raise
        except Exception as exc:
            reason = explain_hub_failure(
                exc, saved=cache is not None and key != "transcribe"
            )
            if reason is None:
                raise
            raise RecognitionError(f"{title}: не вышло. {reason}") from exc
        if cache is not None:
            (cache / name).write_text(
                json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
            )

    if not reused:
        # Именно здесь, а не в конце работы: следующий шаг грузит свою
        # модель, и память ему нужна до того, как он начнёт.
        free_vram()

    report(progress, Step(
        name=key,
        title=title,
        done=True,
        reused=reused,
        elapsed_s=round(time.perf_counter() - started, 1),
        share=_share_after(key),
    ))
    return value


#: Шаг хода, о котором стоит сообщать: чаще — шум в журнале, реже — снова
#: долгие минуты молчания.
TICK_PERCENT = 5


def ticker(progress: Progress | None, key: str) -> Callable[[float], None]:
    """Принимает проценты шага (0–100) и сообщает их, не чаще чем раз в
    :data:`TICK_PERCENT`. Доля всей работы считается по :data:`STEP_SHARES`.

    Повторная попытка после нехватки памяти начинает шаг с нуля — счёт
    тогда тоже начинается заново, иначе её ход был бы не виден.
    """
    last = [-1.0]

    def tick(percent: float) -> None:
        percent = max(0.0, min(100.0, float(percent)))
        mark = percent // TICK_PERCENT * TICK_PERCENT
        if mark < last[0]:
            last[0] = -1.0
        if mark <= last[0]:
            return
        last[0] = mark
        share = _share_before(key) + STEP_SHARES.get(key, 0.0) * percent / 100
        report(progress, Step(
            name=key, title=STEP_TITLES.get(key, key), share=round(share, 3), percent=mark,
        ))

    return tick


_PROGRESS_LINE = re.compile(r"^\s*Progress:\s*([\d.]+)%")


class _ProgressLines(io.TextIOBase):
    """Вывод, из которого строки «Progress: 42.00%...» уходят в ``tick``.

    Старые whisperx сообщают о ходе только печатью — по строке на каждый
    кусок записи, сотни строк на часовое совещание. Их перехватываем и
    сообщаем по-своему, реже; всё остальное идёт дальше, куда шло.
    """

    def __init__(self, tick: Callable[[float], None], through):
        self.tick, self.through, self.rest = tick, through, ""

    def write(self, text: str) -> int:
        self.rest += text
        *lines, self.rest = self.rest.split("\n")
        for line in lines:
            found = _PROGRESS_LINE.match(line)
            if found:
                self.tick(float(found.group(1)))
            else:
                self.through.write(line + "\n")
        return len(text)

    def flush(self) -> None:
        if self.rest and not _PROGRESS_LINE.match(self.rest):
            self.through.write(self.rest)
            self.rest = ""
        self.through.flush()


def progress_kwargs(func: Callable, tick: Callable[[float], None] | None):
    """Как попросить у функции whisperx её ход — по сигнатуре, а не по версии.

    Возвращает (именованные аргументы, обёртка вывода). Новые whisperx (3.8.3+)
    принимают ``progress_callback``, старые — только ``print_progress``, совсем
    старые — ничего: тогда шаг идёт молча, как прежде.
    """
    if tick is None:
        return {}, contextlib.nullcontext()
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return {}, contextlib.nullcontext()
    if "progress_callback" in params:
        return {"progress_callback": tick}, contextlib.nullcontext()
    if "print_progress" in params:
        return {"print_progress": True}, contextlib.redirect_stdout(_ProgressLines(tick, sys.stdout))
    return {}, contextlib.nullcontext()


def _share_before(key: str) -> float:
    """Сколько сделано к началу шага."""
    total = 0.0
    for name, share in STEP_SHARES.items():
        if name == key:
            break
        total += share
    return round(total, 3)


def _share_after(key: str) -> float:
    return round(min(1.0, _share_before(key) + STEP_SHARES.get(key, 0.0)), 3)


#: Сколько знаков должно быть в сегменте, чтобы его можно было выровнять.
#: Выравнивание идёт по переходам между соседними символами: WhisperX строит
#: решётку, где каждый шаг — «остаться на этом символе или перейти к
#: следующему». В сегменте из одного знака следующего символа нет, список
#: переходов оказывается пустым, torch считает пустой список вещественным и
#: отказывается индексировать им — с сообщением «tensors used as indices must
#: be long, int, byte or bool tensors». Whisper такие сегменты выдаёт
#: постоянно: «А», «И», «—» — междометия и обрывки на паузах. Один такой
#: сегмент в часовой записи ронял весь разбор на последнем шаге.
MIN_ALIGNABLE_CHARS = 2


def is_alignable(segment: dict) -> bool:
    """Можно ли выравнивать этот сегмент, не роняя WhisperX."""
    return len(str(segment.get("text") or "").strip()) >= MIN_ALIGNABLE_CHARS


def _unaligned(segment: dict) -> dict:
    """Сегмент в том виде, в каком его отдаёт WhisperX, когда выровнять не смог.

    Времена остаются от распознавания — секунда-другая неточности. Выбросить
    такой сегмент было бы хуже: «Да» и «Нет» в ответ на вопрос — это решение
    совещания, и оно должно остаться в стенограмме.
    """
    return {
        "text": segment.get("text", ""),
        "start": segment.get("start"),
        "end": segment.get("end"),
        "words": [],
    }


def align_alignable(segments: Sequence[dict], align: Callable[[list[dict]], dict]) -> dict:
    """Выравнивает всё, кроме сегментов, на которых WhisperX падает.

    Короткие сегменты изымаются перед вызовом и возвращаются на своё место по
    времени начала — с временами от распознавания. Порядок сегментов важен:
    из них потом собираются реплики, а реплика, приехавшая не туда, меняет
    смысл разговора.

    :param align: чем выравнивать. Вынесено параметром, чтобы разбор
        проверялся без видеокарты и без моделей.
    """
    short = [s for s in segments if not is_alignable(s)]
    if not short:
        return align(list(segments))

    logger.info(
        "Выравниваю без {} коротких сегментов из {}: WhisperX на них падает",
        len(short), len(segments),
    )
    rest = [s for s in segments if is_alignable(s)]
    aligned = align(rest) if rest else {"segments": [], "word_segments": []}

    merged = list(aligned.get("segments", [])) + [_unaligned(s) for s in short]
    # Сортировка устойчивая: при совпадении времён выровненный сегмент
    # остаётся впереди возвращённого.
    merged.sort(key=lambda s: (s.get("start") is None, s.get("start") or 0.0))
    return {**aligned, "segments": merged}


def _cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


#: Названия колонок, которыми открывается файл-справочник. Подсказкой они
#: не являются: «ФИО» на совещании не произносят.
HEADINGS = frozenset({
    "фио", "фамилия", "имя", "участник", "участники", "слово", "слова",
    "термин", "термины", "название",
})

#: Сколько подсказки принимает Whisper. Окно модели — 448 токенов, половина
#: отведена под предыдущий текст, и всё сверх этого она отбрасывает молча.
#: Поэтому режем сами и говорим, что не поместилось.
HINT_TOKENS = 200


def read_hints(path: "str | Path | None") -> str:
    """Свои слова для распознавания — как их ждёт Whisper.

    Подсказка у Whisper — это **предыдущий текст**: модель считает, что перед
    записью прозвучало вот это, и продолжает в том же духе. Отсюда две формы
    файла, и они не равноценны.

    **Связной фразой** — если первая строка кончается точкой. Берётся как
    есть, до конца последнего поместившегося предложения. Это родная для
    модели форма: она получает не перечень, а речь того же склада, что
    ожидается дальше.

    **Списком** — по слову в строке, или csv, тогда берётся первая колонка,
    и годится тот же `участники.csv`, что разобран из списка приглашённых.
    Слова сшиваются через запятую. Форма простая, но чужеродная: на записи
    штаба список из 54 слов не дал ничего, а расшифровка вышла на 5 % короче
    и с лишними галлюцинациями на тишине. Похоже, перечень уводит декодер в
    перечислительный лад и занимает весь бюджет подсказки.

    Не поместившееся отбрасывается здесь, а не в модели, и попадает в
    журнал: молча укоротить подсказку значит оставить человека гадать,
    почему половина фамилий по-прежнему перевирается.
    """
    if not path:
        logger.info(
            "Подсказки распознаванию не заданы (asr_hints_file) — "
            "фамилии и термины разбираются на слух."
        )
        return ""
    try:
        lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    except OSError as exc:
        logger.warning("Не прочитать подсказки {}, распознаю без них: {}", path, exc)
        return ""

    meaningful = [line.strip() for line in lines if line.strip()]
    if meaningful and _looks_like_speech(meaningful[0]):
        return _fit_speech(meaningful)

    words: list[str] = []
    for line in lines:
        word = line.split(";")[0].split(",")[0].strip()
        if word and word not in words:
            words.append(word)
    if words and words[0].lower() in HEADINGS:
        # Первая строка csv — название колонки, а не слово. «ФИО» в
        # подсказке сбивает модель: она такого на совещании не услышит.
        words.pop(0)
    if not words:
        return ""

    kept: list[str] = []
    while words and estimate_tokens(", ".join(kept + words[:1])) <= HINT_TOKENS:
        kept.append(words.pop(0))
    if words:
        logger.warning(
            "Подсказок больше, чем принимает Whisper: взяты первые {}, "
            "отброшено {} ({}…). Важное ставьте в начало файла. Если это "
            "список участников — оставьте в нём одни фамилии: их влезет "
            "втрое больше, а коверкает распознавание прежде всего их.",
            len(kept), len(words), ", ".join(words[:3]),
        )
    logger.info("Подсказки распознаванию: {} слов списком", len(kept))
    return ", ".join(kept) + "."


def _looks_like_speech(line: str) -> bool:
    """Фраза это или строка списка.

    Различает точка в конце: в списке фамилий и терминов её не ставят, а
    предложение без неё не кончается. Внутренняя точка не в счёт — «ВЭБ.РФ»
    остаётся словом списка.
    """
    return " " in line and line.rstrip().endswith((".", "!", "?", "…"))


def _fit_speech(lines: list[str]) -> str:
    """Подсказка-фраза, урезанная по целым предложениям.

    По целым намеренно: оборванная на полуслове подсказка хуже никакой —
    модель продолжит незаконченную мысль вместо того, чтобы слушать запись.
    """
    text = " ".join(lines)
    sentences = re.findall(r"[^.!?…]+[.!?…]+|\S+$", text)
    kept: list[str] = []
    for sentence in sentences:
        if estimate_tokens("".join(kept + [sentence])) > HINT_TOKENS:
            break
        kept.append(sentence)
    if not kept:
        logger.warning(
            "Первое же предложение подсказки длиннее, чем принимает Whisper "
            "(~{} токенов) — распознаю без подсказок. Разбейте его короче.",
            HINT_TOKENS,
        )
        return ""
    if len(kept) < len(sentences):
        logger.warning(
            "Подсказка длиннее, чем принимает Whisper: взяты первые {} "
            "предложений из {}, остальное отброшено.",
            len(kept), len(sentences),
        )
    hint = " ".join(s.strip() for s in kept)
    logger.info("Подсказки распознаванию: фраза в {} слов", len(hint.split()))
    return hint


def _whisperx_backend() -> Backend:
    """Настоящий WhisperX. Ввозится лениво — его может не быть вовсе."""
    try:
        import whisperx  # noqa: F401
    except ImportError as exc:  # pragma: no cover — проверяется вручную
        raise RecognitionError(
            "Не установлен whisperx. Он нужен только для распознавания; "
            "поставьте вместе с зависимостями: pip install -e '.[asr]'"
        ) from exc
    return _WhisperX()


#: Параметры, которые в журнале только мешают: сам текст подсказки (он
#: записан рядом числом слов) и служебные списки на сотни значений.
#: Показываются размером, а не целиком.
_BULKY = ("initial_prompt", "prefix", "hotwords", "suppress_tokens")


def asr_options(asr: Any) -> dict[str, Any]:
    """Параметры распознавания, с которыми whisperx согласился работать.

    Приложение задаёт из них одну — подсказку. Всё остальное whisperx берёт
    из своих умолчаний, а они у разных версий разные, и поменять их мы можем
    только зная, от чего отталкиваемся: на записи 19.11 расшифровка ушла в
    петлю из 24 повторов, и спорить о порогах было не о чем — значений никто
    не видел.

    Лежат они у разных версий по-разному: то namedtuple, то обычный класс с
    полями. Поэтому достаются по возможностям объекта, а не по версии. Не
    нашлись — пустой словарь: журнал не должен стоить распознавания.
    """
    options = getattr(asr, "options", None)
    if options is None:
        return {}
    if hasattr(options, "_asdict"):
        found = dict(options._asdict())
    elif is_dataclass(options) and not isinstance(options, type):
        found = asdict(options)
    elif hasattr(options, "__dict__"):
        found = {k: v for k, v in vars(options).items() if not k.startswith("_")}
    else:
        return {}
    return {name: _bulk(name, value) for name, value in found.items()}


def _bulk(name: str, value: Any) -> Any:
    """Громоздкое — размером, а не целиком: строку журнала читают глазами."""
    if name not in _BULKY or not value:
        return value
    if isinstance(value, str):
        return f"<{len(value.split())} слов>"
    if isinstance(value, (list, tuple, set)):
        return f"<{len(value)} значений>"
    return value


def say_asr_options(asr: Any) -> None:
    """Пишет параметры распознавания в журнал — одной строкой, чтобы скопировать.

    Вместе с ними — настройки нарезки по голосу: петли повторов случаются
    внутри куска, и его границы к делу относятся не меньше порогов.
    """
    found = asr_options(asr)
    if found:
        logger.info(
            "Параметры whisperx: {}",
            ", ".join(f"{name}={found[name]!r}" for name in sorted(found)),
        )
    else:
        logger.info(
            "Параметры whisperx посмотреть не удалось: эта версия держит их "
            "не там, где мы ищем. Распознаванию это не мешает."
        )
    vad = getattr(asr, "_vad_params", None) or getattr(asr, "vad_params", None)
    if vad:
        logger.info("Нарезка по голосу: {}", vad)


class _WhisperX:  # pragma: no cover — требует моделей и видеокарты
    """Тонкая обёртка: вызовы WhisperX и ничего больше."""

    #: Кому сообщать ход текущего шага — ставит recognize.
    on_progress: Callable[[float], None] | None = None

    def transcribe(
        self, audio: str, *, model: str, language: str, batch_size: int,
        device: str, hints: str = "",
    ) -> dict:
        import whisperx

        common = dict(language=language, compute_type=compute_type_for(device))
        try:
            asr = whisperx.load_model(
                model, device,
                asr_options={"initial_prompt": hints} if hints else None,
                **common,
            )
        except TypeError as exc:
            # Ранние whisperx не знают ``asr_options``. Молча считать без
            # подсказок нельзя: распознавание без них другое, и человек
            # должен знать, что получил именно его.
            logger.warning(
                "Распознавание без подсказок: whisperx их не принимает ({}). "
                "Расшифровка выйдет прежней, но фамилии и термины в ней "
                "будут коверкаться чаще.", exc,
            )
            asr = whisperx.load_model(model, device, **common)
        say_asr_options(asr)
        sound = whisperx.load_audio(audio)
        extra, output = progress_kwargs(asr.transcribe, self.on_progress)
        try:
            with output:
                return asr.transcribe(sound, batch_size=batch_size, **extra)
        finally:
            # Модель больше не нужна, а следующему шагу нужна её память.
            del asr
            free_vram()

    def align(self, segments: list[dict], *, language: str, audio: str, device: str) -> dict:
        import whisperx

        model, metadata = whisperx.load_align_model(language_code=language, device=device)
        sound = whisperx.load_audio(audio)
        extra, output = progress_kwargs(whisperx.align, self.on_progress)
        try:
            with output:
                return align_alignable(
                    segments,
                    lambda batch: whisperx.align(
                        batch, model, metadata, sound, device,
                        return_char_alignments=False, **extra,
                    ),
                )
        finally:
            del model, metadata
            free_vram()

    def diarize(
        self, audio: str, aligned: dict, *, token: str, speakers: int | None, device: str
    ) -> dict:
        import whisperx
        # Явно, а не через whisperx.diarize: сам whisperx подмодули не грузит.
        # Он появлялся попутно с распознаванием, и когда расшифровка бралась
        # с диска, шаг падал с AttributeError.
        from whisperx.diarize import DiarizationPipeline

        pipeline = DiarizationPipeline(use_auth_token=token, device=device)
        sound = whisperx.load_audio(audio)
        extra, output = progress_kwargs(pipeline.__call__, self.on_progress)
        try:
            with output:
                diarized = pipeline(
                    sound, min_speakers=speakers, max_speakers=speakers, **extra
                )
            return whisperx.assign_word_speakers(diarized, aligned)
        finally:
            del pipeline
            free_vram()


def check_model_access(
    token: str | None,
    *,
    models: Sequence[str] = GATED_MODELS,
    fetch: Callable[[str, str], Any] | None = None,
) -> dict[str, str]:
    """Пускают ли к закрытым моделям с этим токеном.

    Возвращает ``{модель: причина отказа}``; пустая строка означает, что
    доступ есть. Проверка занимает секунду и стоит того: иначе отказ
    вскроется после сорока минут распознавания, на последнем шаге.

    :param fetch: чем ходить в сеть. Вынесено параметром, чтобы проверять
        разбор ответов, не обращаясь к HuggingFace.
    """
    if not token:
        return {model: f"нет токена в {HF_TOKEN_ENV}" for model in models}

    fetch = fetch or _http_head
    result: dict[str, str] = {}
    for model in models:
        try:
            fetch(f"https://huggingface.co/api/models/{model}", token)
            result[model] = ""
        except Exception as exc:  # сеть, отказ, что угодно — всё это «нельзя»
            result[model] = _access_reason(exc)
    return result


def _access_reason(exc: Exception) -> str:
    code = getattr(exc, "code", None)
    if code in (401, 403):
        return "условия модели не приняты либо токен без прав на чтение"
    if code == 404:
        return "модель не найдена: возможно, у вашей версии whisperx другая"
    return str(exc)


def _http_head(url: str, token: str) -> Any:
    import urllib.request

    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    return urllib.request.urlopen(request, timeout=10)


def segments_to_json(recognition: Recognition, path: str | Path) -> Path:
    """Сохраняет сегменты отдельным файлом.

    Пригождается чаще, чем кажется: по этому файлу протокол пересобирается
    без распознавания, а значит без видеокарты — например, на другой машине.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(recognition.segments, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return path
