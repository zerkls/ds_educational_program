"""Verify short Russian answers against the supplied knowledge base."""

import re
from collections.abc import Iterable

from config import CATALOG

_AGE_FACT = re.compile(r"\b(\d+)\s*(?:-\s*(\d+)\s*)?(?:лет|год(?:а)?)\b")
_DURATION = re.compile(r"\b(\d+)\s*мин(?:ут(?:а|ы)?)?\b")
_GROUP_SIZE = re.compile(r"\b(?:групп\w*\s+)?(?:больше|свыше)\s+(\d+)")
_CLAUSE = re.compile(
    r"[,;.!?…]+|\b(?:но|однако|поэтому|а также)\b"
    r"|\bи\s+(?=(?:можно|нужно|запрещено|дети|это|сто(?:ит|ят)|"
    r"требу\w*|подход\w*|включа\w*|леч\w*)\b)"
)
_SPECIES = {
    "сосна": r"\bсосн\w*\b",
    "дуб": r"\bдуб\w*\b",
    "береза": r"\b(?:берез\w*|берест\w*)\b",
    "ель": r"\b(?:ель|елов\w*)\b|\b(?:по|из)\s+ели\b",
    "липа": r"\b(?:лип[аеуы]|липов\w*)\b",
}
_METHODS = {
    "сосна": r"\bрезьб\w*\b",
    "дуб": r"\b(?:плетени\w*|прут\w*)\b",
    "береза": r"\bроспис\w*\b",
    "ель": r"\bмозаик\w*\b",
    "липа": r"\bвыпилов\w*\b",
}
_TOPICS = {
    "сосна": _METHODS["сосна"] + r"|\bнож(?:а|ом|у|е)?\b",
    "дуб": _METHODS["дуб"] + r"|\bклеев\w*\s+пистолет\w*\b",
    "береза": _METHODS["береза"],
    "ель": _METHODS["ель"],
    "липа": _METHODS["липа"],
    "общее": (
        r"\b(?:подгрупп\w*|индивидуальн\w*\s+контрол\w*"
        r"|групп\w*\s+(?:больше|свыше|из\s+\d+)"
        r"|больш\w*\s+групп\w*|(?:детей|участников|человек)\s+в\s+групп\w*)\b"
    ),
}
_TOOLS = {
    "нож-копировальник": r"\bнож\w*-копировальник\w*\b",
    "молоток": r"\bмолот(?:ок|к\w*)\b",
    "стусло": r"\bстусл\w*\b",
    "ножницы": r"\bножниц\w*\b",
    "клеевой пистолет": r"\bклеев\w*\s+пистолет\w*\b",
    "акриловые краски": r"\b(?:акрилов\w*\s+краск\w*|краск\w*\s+акрилов\w*)\b",
    "лист бересты": r"\bлист\w*\s+берест\w*\b",
    "клей пва": r"\bкле[йяюем]+\s+пва\b",
    "шаблоны": r"\bшаблон\w*\b",
    "лобзик": r"\bлобзик\w*\b",
    "наждачная бумага": r"\b(?:наждачн\w*\s+бумаг\w*|наждачк\w*)\b",
}
_WOODWORK = re.compile(r"\b(?:древесин\w*|дерев(?:о|ьев|ья)|ремесл\w*)\b")
_KNIFE_DIRECTION_RULE = "острием от себя"
_KNIFE_PROHIBITION = re.compile(
    r"\b(?:нельзя|запрещено|не\s+направ\w*|не\s+держ\w*)\b"
    r".*\bострием к себе\b"
    r"|\bострием к себе\b.*\b(?:нельзя|запрещено)\b"
)
_CHILD_SUBJECT = r"(?:дети|детям|ребенок|ребенку)"
_PERMISSION = r"(?:можно|могут|может|вправе|разрешено|разрешается)"
_PROHIBITION = (
    r"(?:нельзя|запрещено|запрещается|не могут|не может|не должн\w*)"
)
_SAFETY = (
    # Each entry defines a KB cue, a supported paraphrase and a contradiction.
    (r"в перчатках", r"\bв перчатках\b",
     r"\b(?:без перчаток|перчатки не (?:нужны|обязательны))\b"),
    (_KNIFE_DIRECTION_RULE, r"\bострием от себя\b",
     r"\b(?:острием к себе|не направ\w*.{0,30}острием от себя)\b"),
    (r"стол закрепить струбцинами",
     r"\bзакреп\w*\s+стол\s+струбцинами\b|\bстол закреп\w* струбцинами\b",
     r"\b(?:не закреп\w*\s+стол|стол.{0,18}не закреп\w*|без струбцин)\b"),
    (r"стружку убирать щеткой",
     r"\bстружк\w*.{0,30}щетк\w*\b|\bщетк\w*.{0,30}стружк\w*\b",
     r"\bстружк\w*.{0,30}(?:руками|ладонью)\b"),
    (r"клеевой пистолет использует только взрослый",
     r"\b(?:только взросл\w*|лишь взросл\w*)\b"
     rf"|\b{_CHILD_SUBJECT}\b.*\b{_PROHIBITION}\b"
     rf"|\b{_PROHIBITION}\b.*\b{_CHILD_SUBJECT}\b",
     rf"\b{_CHILD_SUBJECT}\s+(?:(?:сами?|самостоятельно)\s+)?{_PERMISSION}\b"
     rf"|(?<!не )\b{_PERMISSION}\b.*\b{_CHILD_SUBJECT}\b"),
    (r"прутья проверить на сучки", r"\bпровер\w*.{0,24}сучк\w*\b",
     r"\b(?:не провер\w*.{0,24}сучк\w*|можно не провер\w* прут\w*)\b"),
)


def _normalize(value: str) -> str:
    """Unify case, spelling and dashes before pattern matching."""
    value = value.casefold().replace("ё", "е")
    return " ".join(re.sub(r"[\u2010-\u2015\u2212]", "-", value).split())


def _topics(text: str, available: set[str]) -> set[str]:
    """Find topics named by the text or identifiable through domain terms."""
    species = _named_topics(text, _SPECIES) & available
    if species:
        group_rule = re.search(_TOPICS["общее"], text)
        return species | ({"общее"} & available if group_rule else set())
    return {
        topic for topic in available
        if re.search(_TOPICS.get(topic, rf"\b{re.escape(topic)}\b"), text)
    }


def _named_topics(text: str, patterns: dict[str, str]) -> set[str]:
    """Return all topics whose names or aliases occur in the text."""
    return {
        topic for topic, pattern in patterns.items() if re.search(pattern, text)
    }


def _ages(text: str) -> set[tuple[int, int]]:
    """Read asserted closed age intervals, including a single age."""
    return {
        (int(low), int(high or low)) for low, high in _AGE_FACT.findall(text)
    }


def _tools(text: str) -> set[str]:
    """Recognize instruments and resources, including known inflections."""
    return {
        name for name, pattern in _TOOLS.items() if re.search(pattern, text)
    }


def _inspect_safety(
    clauses: list[str], records: list[dict],
) -> tuple[list[dict], set[str]]:
    """Apply polarity checks only for rules present in selected KB records."""
    violations = []
    checked = set()
    for record in records:
        if not record["text"].startswith("тб:"):
            continue
        for cue, support, contradict in _SAFETY:
            if not re.search(cue, record["text"]):
                continue
            for clause in clauses:
                # Avoid applying the adult-only rule to unrelated tools.
                if "пистолет" in cue and not (
                    "клеевой пистолет" in _tools(clause)
                    or re.match(r"(?:только взросл\w*|детям нельзя)\b", clause)
                ):
                    continue
                if (
                    cue == _KNIFE_DIRECTION_RULE
                    and _KNIFE_PROHIBITION.search(clause)
                ):
                    checked.add(clause)
                    continue
                if re.search(contradict, clause):
                    detail = f"{record['id']}: противоречие правилу «{cue}»."
                    violations.append({
                        "type": "safety_violation",
                        "detail": detail,
                    })
                    checked.add(clause)
                elif re.search(support, clause):
                    checked.add(clause)
    return violations, checked


def _group_claim(clause: str, record: dict) -> str | None:
    """Check a clause against the general group rule when recognizable."""
    text = record["text"]
    threshold = _GROUP_SIZE.search(text)
    if threshold is None:
        return None
    stated = _GROUP_SIZE.search(clause)
    if stated:
        return "confirmed" if stated[1] == threshold[1] else "contradicted"
    if "подгрупп" in text and "подгрупп" in clause:
        negated = re.search(r"\bне раздел\w*", clause)
        return "contradicted" if negated else "confirmed"
    phrase = r"индивидуальн\w*\s+контрол\w*"
    if re.search(phrase, text) and re.search(phrase, clause):
        negated = re.search(r"\bбез\s+" + phrase, clause)
        return "contradicted" if negated else "confirmed"
    return None


def _fact_checks(
    clause: str, records: list[dict],
) -> Iterable[tuple[str, str]]:
    """Yield fact labels and supporting or contradicting KB references."""
    facts = {
        "возраст": _ages(clause),
        "продолжительность": set(_DURATION.findall(clause)),
        "инструменты и материалы": _tools(clause),
    }
    for name, stated in facts.items():
        if not stated:
            continue
        refs = []
        for record in records:
            if record["topic"] == "общее" or record["text"].startswith("тб:"):
                continue
            values = {
                "возраст": _ages(record["text"]),
                "продолжительность": set(_DURATION.findall(record["text"])),
                "инструменты и материалы": _tools(record["text"]),
            }[name]
            if not values:
                continue
            if name == "возраст":
                agrees = all(
                    any(low <= a <= b <= high for low, high in values)
                    for a, b in stated
                )
            else:
                agrees = stated <= values
            negated = re.search(
                r"\b(?:не (?:подходит|нуж\w*|требу\w*|длится)|можно без)\b",
                clause,
            )
            if agrees and not negated:
                break
            refs.append(record["id"])
        else:
            yield name, ", ".join(refs)


def _scoped_records(
    question: str, answer: str, records: list[dict],
) -> tuple[list[dict], bool, bool]:
    """Select records from the question before considering answer cues."""
    available = {record["topic"] for record in records}
    named = _topics(question, available)
    if not named and (not available or not _WOODWORK.search(question)):
        return [], False, False
    domain_topics = named - {"общее"}
    ambiguous = not named or len(domain_topics) > 1
    if not named:
        named = _topics(answer, available)
    scoped = [record for record in records if record["topic"] in named]
    return scoped, ambiguous, True


def verify_answer(
    question: str, answer: str, knowledge_base: list[dict],
) -> dict:
    """Return consistency, violations and heuristic confidence."""
    settings = CATALOG["verification"]
    question, answer = _normalize(question), _normalize(answer)
    records = [
        {
            **entry,
            "topic": _normalize(entry["topic"]),
            "text": _normalize(entry["text"]),
        }
        for entry in knowledge_base
    ]
    scoped, ambiguous, in_scope = _scoped_records(question, answer, records)
    if not in_scope:
        return {
            "verdict": "out_of_scope",
            "violations": [],
            "confidence": settings["out_of_scope_confidence"],
        }

    clauses = [part.strip(" -:«»") for part in _CLAUSE.split(answer)]
    clauses = [part for part in clauses if part and part not in {"да", "нет"}]
    violations, safety_claims = _inspect_safety(clauses, scoped)
    kb_clauses = {
        part.strip(" -:«»")
        for record in scoped
        for part in _CLAUSE.split(record["text"].removeprefix("тб:"))
    }
    supported = bool(safety_claims)
    scoped_topics = {record["topic"] for record in scoped}
    for clause in clauses:
        if clause in safety_claims:
            continue
        group_result = None
        for record in scoped:
            if record["topic"] != "общее":
                continue
            group_result = _group_claim(clause, record)
            if group_result:
                supported = True
                if group_result == "contradicted":
                    detail = f"{record['id']}: неверное правило для группы."
                    violations.append({
                        "type": "fact_error",
                        "detail": detail,
                    })
                break
        if _ages(clause) or _DURATION.search(clause) or _tools(clause):
            supported = True
            subjects = _named_topics(clause, _SPECIES) or _named_topics(
                clause, _METHODS
            )
            fact_records = scoped
            if subjects:
                fact_records = [
                    record for record in records if record["topic"] in subjects
                ]
            errors = list(_fact_checks(clause, fact_records))
            if not errors and subjects - scoped_topics:
                violations.append({
                    "type": "unsupported_claim",
                    "detail": "Факт относится к другой программе.",
                })
            for name, refs in errors:
                violations.append({
                    "type": "fact_error" if refs else "unsupported_claim",
                    "detail": (
                        f"{refs}: не совпадает поле «{name}»." if refs
                        else f"В базе нет сведений по полю «{name}»."
                    ),
                })
        elif clause in kb_clauses:
            supported = True
        elif group_result is None:
            violations.append({
                "type": "unsupported_claim",
                "detail": f"Нет основания в выбранных записях: «{clause}».",
            })

    if not supported and not violations:
        violations.append({
            "type": "unsupported_claim",
            "detail": "В ответе нет проверяемого факта.",
        })

    confidence = settings["matched_confidence"]
    if not any(item["type"] == "safety_violation" for item in violations):
        if ambiguous:
            confidence = settings["ambiguous_confidence"]
        elif any(item["type"] == "unsupported_claim" for item in violations):
            confidence = settings["unsupported_confidence"]
    return {
        "verdict": "inconsistent" if violations else "consistent",
        "violations": violations,
        "confidence": confidence,
    }
