"""Program ranking and material calculations."""

import re
from decimal import Decimal

from config import CATALOG

_AGE = re.compile(
    r"(\d+)(?:\s*[-\u2010-\u2015\u2212]\s*(\d+))?\s*(?:лет|год(?:а)?)?"
)


def _age_range(value: object) -> tuple[int, int] | None:
    """Parse a single age or a closed interval with an optional suffix."""
    if type(value) is int:
        return (value, value) if value >= 0 else None
    if not isinstance(value, str):
        return None
    match = _AGE.fullmatch(value.strip().casefold())
    if match is None:
        return None
    low, high = int(match[1]), int(match[2] or match[1])
    return (low, high) if low <= high else None


def _tool_key(value: str) -> str:
    """Normalize capitalization, whitespace and equivalent Russian spelling."""
    return " ".join(value.casefold().replace("ё", "е").split())


def recommend_program(params: dict, programs: list[dict]) -> list[dict]:
    """Rank programs that cover the entire requested age interval."""
    ages = _age_range(params.get("age"))
    if ages is None:
        return []

    weights = CATALOG["recommendation_weights"]
    duration = params.get("duration_minutes")
    available = params.get("available_tools")
    available_keys = (
        None if available is None else {_tool_key(tool) for tool in available}
    )
    low, high = ages
    age_label = str(low) if low == high else f"{low}-{high}"
    participants = params.get("participants_count")
    threshold = CATALOG["materials"]["large_group_threshold"]
    large_group = type(participants) is int and participants > threshold
    ranked = []
    for program in programs:
        age_min, age_max = program["age_min"], program["age_max"]
        if not age_min <= low <= high <= age_max:
            continue

        factors = {"age": (high - low + 1) / (age_max - age_min + 1)}
        reasons = [f"Возраст подходит: {age_label} ({age_min}-{age_max} лет)."]
        if type(duration) is int and duration > 0:
            minutes = program["duration_minutes"]
            ratio = min(minutes, duration) / max(minutes, duration)
            factors["duration"] = ratio
            reasons.append(
                f"Программа: {minutes} мин, запрос: {duration} мин."
            )

        required = program.get("required_tools") or []
        missing = []
        if not required:
            factors["tools"] = 1.0
            reasons.append("Инструменты не требуются по справочнику.")
        elif available_keys is None:
            reasons.append("Доступность инструментов неизвестна.")
        else:
            missing = [
                tool for tool in required
                if _tool_key(tool) not in available_keys
            ]
            factors["tools"] = (len(required) - len(missing)) / len(required)
            if missing:
                reasons.append(f"Нужно подготовить: {', '.join(missing)}.")
            else:
                reasons.append("Все инструменты доступны.")

        if large_group:
            reasons.append(
                "Большая группа: запланируйте деление на подгруппы."
            )

        score = sum(weights[key] * value for key, value in factors.items())
        score /= sum(weights[key] for key in factors)
        ranked.append({
            "program_id": program["id"],
            "score": score,
            "reasons": reasons,
            "missing_tools": missing,
        })

    ranked.sort(key=lambda item: (-item["score"], item["program_id"]))
    return ranked


def calculate_materials(program: dict, participants_count: int) -> dict:
    """Multiply supplied per-person quantities by a positive group size."""
    if type(participants_count) is not int or participants_count <= 0:
        raise ValueError("Количество участников должно быть целым числом > 0.")

    settings = CATALOG["materials"]
    notes = []
    if participants_count > settings["large_group_threshold"]:
        notes.append("Большая группа: разделите участников на подгруппы.")

    materials = program.get("materials_calc")
    if not materials:
        notes.append("В справочнике нет данных о расходе материалов.")
        return {"items": [], "notes": notes}

    items = []
    for material in materials:
        quantity = Decimal(str(material["per_person"])) * participants_count
        items.append({
            "name": material["name"],
            "quantity_per_person": material["per_person"],
            "total_quantity": float(
                round(quantity, settings["quantity_decimal_places"])
            ),
            "unit": material["unit"],
        })
    return {"items": items, "notes": notes}
