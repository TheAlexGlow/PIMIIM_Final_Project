"""Curated intents for evidence questions about chronic insomnia in adults."""

import re


CLINICAL_PREFIX = "insomnia_"
INSOMNIA = re.compile(r"бессонниц|\binsomnia\b", re.IGNORECASE)
AVOID = re.compile(r"\bне\s+(?:(?:стоит|следует|нужно)\s+)?(?:рекоменду\w*|приним\w*|примен\w*)|избега|нежелатель|avoid|recommend against|\bnot\s+(?:use|take|recommend)", re.IGNORECASE)
UNSUPPORTED_CONTEXT = re.compile(
    r"(?i)беремен|кормящ|лактац|подрост|\bдет(?:и|ям|ей|ском)\b|\bреб[её]н\w*|"
    r"pregnan|breastfeed|pediatric|children|"
    r"\bапно[эе]\b|\bosa\b|нарколепс|деменц|передозир|overdose|"
    r"остр\w*\s+бессонниц|acute insomnia|"
    r"биполяр|при депресси|от депресси|от тревог|болезн\w+\s+(?:печен|почек)|"
    r"взаимодейств|совместим|сочетать|противопоказан|дозиров|\bдоз[ауые]\b|сколько\s+мг|\d+\s*(?:мг|mg)\b|"
    r"contraindic|interaction|dosage",
)
UNKNOWN_DETAIL = re.compile(r"(?i)побочн|side effect|смертност|метаанализ|исследовани[ейя]|регистраци|\bрф\b|в россии")
PERSONAL_REQUEST = re.compile(
    r"(?i)\b(?:мне|у меня|я принимаю|пью|принимаю|принимал[аи]?|"
    r"у моего|я беремен\w*|my |for me|should i|can i|i take|"
    r"назнач[ьи]\w*|выпиши\w*|подбер[иу]\w*|посоветуй\w*|"
    r"prescribe|анамнез\w*|выписк\w* из|эпикриз\w*|истори[яию] болезни)\b",
)

TOPICS = {
    "cbt": ("КПТ‑И при хронической бессоннице", r"кпт\s*[-‐‑–]?\s*и\b|\bcbt[- ]?i\b|когнитивно.?поведен"),
    "trazodone": ("Тразодон при хронической бессоннице", r"тразодон|триттико|\btrazodone\b"),
    "antihistamines": ("Антигистаминные при хронической бессоннице",
                       r"антигистамин|дифенгидрамин|димедрол|доксиламин|гидроксизин|прометазин|"
                       r"antihistamin|diphenhydramine|doxylamine|hydroxyzine|promethazine"),
    "ramelteon": ("Рамелтеон при хронической бессоннице", r"рамелтеон|\bramelteon\b"),
    "melatonin": ("Мелатонин при хронической бессоннице", r"мелатонин|\bmelatonin\b"),
    "benzodiazepines": ("Бензодиазепины при хронической бессоннице",
                        r"(?<!не)бензодиазепин|темазепам|триазолам|(?<!non-)benzodiazepine|temazepam|triazolam"),
    "doxepin": ("Доксепин при хронической бессоннице с трудностями поддержания сна", r"доксепин|\bdoxepin\b"),
    "orexin": ("Антагонисты орексиновых рецепторов при хронической бессоннице",
               r"орексин|даридорексант|лемборексант|суворексант|orexin|daridorexant|lemborexant|suvorexant"),
    "zdrugs": ("Z-препараты при хронической бессоннице и трудностях засыпания",
               r"\bz[-– ]*препарат|\bz[- ]*drug|золпидем|залеплон|эсзопиклон|zolpidem|zaleplon|eszopiclone"),
}
CAPTIONS = {
    f"{CLINICAL_PREFIX}{key}": title
    for key, (title, _) in TOPICS.items()
} | {
    "insomnia_overview": "Рекомендации по лечению хронической бессонницы",
    "insomnia_avoid": "Лекарства, которые руководства не рекомендуют при хронической бессоннице",
    "insomnia_onset": "Трудности засыпания при хронической бессоннице",
    "insomnia_maintenance": "Ночные пробуждения и трудности поддержания сна при хронической бессоннице",
}
TOPIC_PATTERNS = {key: re.compile(pattern, re.IGNORECASE) for key, (_, pattern) in TOPICS.items()}
TREATMENT = re.compile(
    r"(?i)лечени|лечить|терапи|рекомендаци|рекоменду|снотворн|препарат|лекарств|таблетк|"
    r"назначен|приним|фармакотерап|гайдлайн|treat|medication|guideline|pharmacotherap"
)
NAMED_OTHER_DRUG = re.compile(
    r"(?i)\b(?:препарат|лекарство|таблетки)\s+(?!от\b|для\b|при\b|какие\b|не\b|можно\b|нельзя\b|рекомендуют\b|рекомендуется\b|помогает\b|подходит\b|лучше\b|выбрать\b|назначают\b|принимать\b)[A-Za-zА-Яа-яЁё-]+"
)


def clinical_topics(text: str) -> tuple[str, ...]:
    """Map named medicines and treatment questions to fixed source topics."""
    matches = tuple(f"{CLINICAL_PREFIX}{key}" for key, pattern in TOPIC_PATTERNS.items() if pattern.search(text))
    if matches == ("insomnia_cbt",) and re.search(r"(?i)не помогл|недостаточн|после курса", text):
        return ("insomnia_overview",)
    if matches:
        return matches
    if INSOMNIA.search(text) and (TREATMENT.search(text) or AVOID.search(text)):
        if AVOID.search(text):
            return ("insomnia_avoid",)
        if re.search(r"(?i)перв\w*\s+лини\w*|first.line", text):
            return ("insomnia_cbt",)
        onset = re.search(r"(?i)засыпан|заснуть|sleep onset", text)
        maintenance = re.search(r"(?i)пробужд|поддержани\w* сна|sleep maintenance", text)
        if bool(onset) != bool(maintenance):
            return ("insomnia_onset" if onset else "insomnia_maintenance",)
        return ("insomnia_overview",)
    return ()


GUIDELINE_PATTERNS = {
    "va_dod_insomnia": re.compile(r"(?i)\bva\s*[/&-]\s*dod\b|\bva\s+dod\b"),
    "aasm_insomnia": re.compile(r"(?i)\baasm\b"),
    "european_insomnia": re.compile(r"(?i)европейск|\besrs\b|european"),
}


def requested_guideline(text: str) -> str | None:
    matching = [name for name, pattern in GUIDELINE_PATTERNS.items() if pattern.search(text)]
    return matching[0] if len(matching) == 1 else None


NO_CLINICAL_EVIDENCE = (
    "В проверенном клиническом корпусе нет ответа на этот вопрос. "
    "В нём есть рекомендации для взрослых с хронической бессонницей. "
    "Можно уточнить тему или открыть список руководств."
)
CLINICAL_SCOPE_NOTE = (
    "Область ответа — хроническая бессонница у взрослых. Ниже позиции отдельных руководств "
    "с их условиями и силой рекомендации."
)
CLINICAL_PERSONAL = (
    "Для индивидуального подбора или отмены препарата нужна оценка врача. Здесь доступны рекомендации для групп взрослых. "
    "Например, спросите «Какие препараты не рекомендует VA/DoD при хронической бессоннице?»."
)
