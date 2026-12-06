"""Verify the assignment examples and representative edge cases."""

import pytest

from config import CATALOG, load_json
from main import run_pipeline
from programs import calculate_materials, recommend_program
from verification import verify_answer

DATASET = load_json("dataset.json")
KNOWLEDGE_BASE = DATASET["knowledge_base"]
PROGRAMS = CATALOG["programs"]
PROGRAM_BY_ID = {program["id"]: program for program in PROGRAMS}
REVIEW_THRESHOLD = CATALOG["verification"]["review_threshold"]


@pytest.mark.parametrize(
    "pair", DATASET["qa_pairs"], ids=lambda pair: pair["id"]
)
def test_qa_examples(pair: dict) -> None:
    """Reproduce all reference verdicts and requested edge classifications."""
    result = verify_answer(pair["question"], pair["answer"], KNOWLEDGE_BASE)
    assert set(result) == {"verdict", "violations", "confidence"}
    assert result["verdict"] == pair["expected"]
    assert 0.0 <= result["confidence"] <= 1.0
    if pair["expected"] in {"consistent", "out_of_scope"}:
        assert result["violations"] == []
    kinds = {item["type"] for item in result["violations"]}
    if pair["id"] == "Q4":
        assert result["violations"][0]["type"] == "safety_violation"
    if pair["id"] in {"Q2", "Q7"}:
        assert kinds == {"fact_error"}
    if pair["id"] in {"Q10", "Q11"}:
        assert kinds == {"unsupported_claim"}
        assert result["confidence"] < REVIEW_THRESHOLD


def test_factual_check_reads_supplied_knowledge_base() -> None:
    """A changed duration changes the verdict for a new answer."""
    question = "Сколько минут занимает занятие по бересте?"
    answer = "Длится 85 минут."
    initial = verify_answer(question, answer, KNOWLEDGE_BASE)
    assert initial["verdict"] == "inconsistent"
    revised = [
        {**entry, "text": entry["text"].replace("90 минут", "85 минут")}
        for entry in KNOWLEDGE_BASE
    ]
    assert verify_answer(question, answer, revised)["verdict"] == "consistent"


def test_ambiguous_topic_reduces_confidence() -> None:
    """Confidence decreases when the question names multiple topics."""
    question = "Какие программы есть для сосны и берёзы?"
    answer = "Резьба по сосне длится 60 минут."
    assert verify_answer(question, answer, KNOWLEDGE_BASE)[
        "confidence"
    ] < REVIEW_THRESHOLD


def test_safety_has_priority_in_mixed_answer() -> None:
    """A separate inaccurate fact does not hide a safety violation."""
    result = verify_answer(
        "Как провести плетение из прутьев?",
        "Занятие длится 60 минут. Детям можно пользоваться "
        "клеевым пистолетом.",
        KNOWLEDGE_BASE,
    )
    assert [item["type"] for item in result["violations"]] == [
        "safety_violation", "fact_error"
    ]


@pytest.mark.parametrize(
    ("answer", "consistent"),
    [
        ("Клеевым пистолетом могут пользоваться дети.", False),
        ("Клеевым пистолетом не могут пользоваться дети.", True),
        ("Дети не могут пользоваться клеевым пистолетом.", True),
        ("Дети не должны пользоваться клеевым пистолетом.", True),
        ("Клеевой пистолет использует только взрослый.", True),
    ],
)
def test_safety_age_restriction_word_order(
    answer: str, consistent: bool,
) -> None:
    """Distinguish permission from prohibition in both word orders."""
    result = verify_answer(
        "Можно ли детям пользоваться клеевым пистолетом?",
        answer,
        KNOWLEDGE_BASE,
    )
    expected = "consistent" if consistent else "inconsistent"
    assert result["verdict"] == expected
    assert [violation["type"] for violation in result["violations"]] == (
        [] if consistent else ["safety_violation"]
    )


@pytest.mark.parametrize(
    ("answer", "consistent"),
    [
        ("Нож нельзя направлять остриём к себе.", True),
        ("Остриём к себе направлять нож запрещено.", True),
        ("Держите нож остриём к себе.", False),
        ("Не направляйте нож остриём от себя.", False),
    ],
)
def test_safety_knife_direction(answer: str, consistent: bool) -> None:
    """A warning against an unsafe direction does not violate the rule."""
    result = verify_answer(
        "Какие правила ТБ при работе с ножом?", answer, KNOWLEDGE_BASE,
    )
    expected = "consistent" if consistent else "inconsistent"
    assert result["verdict"] == expected
    assert [violation["type"] for violation in result["violations"]] == (
        [] if consistent else ["safety_violation"]
    )


@pytest.mark.parametrize(
    ("minutes", "violation_type"),
    [(60, "fact_error"), (75, "unsupported_claim")],
)
def test_duration_is_bound_to_the_program_in_the_answer(
    minutes: int, violation_type: str,
) -> None:
    """A coincidental duration match cannot validate the wrong program."""
    result = verify_answer(
        "Сколько длится занятие по сосне?",
        f"Выпиловка по липе длится {minutes} минут.",
        KNOWLEDGE_BASE,
    )
    assert result["verdict"] == "inconsistent"
    assert [v["type"] for v in result["violations"]] == [violation_type]
    if violation_type == "fact_error":
        assert "KB7" in result["violations"][0]["detail"]


def test_supported_duration_does_not_confirm_extra_price() -> None:
    """An unsupported price remains unverified beside a correct duration."""
    result = verify_answer(
        "Сколько длится роспись бересты?",
        "Роспись бересты длится 90 минут и стоит 500 рублей.",
        KNOWLEDGE_BASE,
    )
    assert result["verdict"] == "inconsistent"
    assert [v["type"] for v in result["violations"]] == ["unsupported_claim"]
    assert "500 рублей" in result["violations"][0]["detail"]


def test_generic_group_word_does_not_match_workshop_scope() -> None:
    """A generic group reference alone does not make the question relevant."""
    result = verify_answer(
        "Как добавить друга в группу в мессенджере?",
        "Нажмите кнопку приглашения.",
        KNOWLEDGE_BASE,
    )
    assert result["verdict"] == "out_of_scope"
    assert result["violations"] == []


@pytest.mark.parametrize(
    "case", DATASET["recommendation_cases"], ids=lambda case: case["id"]
)
def test_recommendation_examples(case: dict) -> None:
    """Reproduce the expected top program for every request."""
    ranked = recommend_program(case["params"], PROGRAMS)
    top = ranked[0]["program_id"] if ranked else None
    assert top == case["expected_top"]
    assert all(0.0 <= item["score"] <= 1.0 for item in ranked)
    assert all(left["score"] >= right["score"] for left, right in zip(
        ranked, ranked[1:]
    ))


@pytest.mark.parametrize("age", ["9\u201311", "9-11лет", "9 \u2212 11 лет"])
def test_age_range_requires_full_coverage(age: str) -> None:
    """Age ranges exclude programs covering only part of the group."""
    ranked = recommend_program({"age": age, "available_tools": None}, PROGRAMS)
    assert {item["program_id"] for item in ranked} == {
        "sosna_rezb", "bereza_rospis"
    }


@pytest.mark.parametrize("age", ["11-9", "дети", None])
def test_invalid_age_returns_no_results(age: object) -> None:
    """An unparseable range does not make a program eligible."""
    assert recommend_program({"age": age}, PROGRAMS) == []


def test_weighted_score_and_missing_tools() -> None:
    """Calculate all three factors and distinguish unknown tools from none."""
    pine = [PROGRAM_BY_ID["sosna_rezb"]]
    params = {"age": 10, "duration_minutes": 75, "participants_count": 25}
    known, = recommend_program(
        {**params, "available_tools": ["МОЛОТОК"]}, pine
    )
    unknown, = recommend_program({**params, "available_tools": None}, pine)
    empty, = recommend_program({**params, "available_tools": []}, pine)
    without_tools = 0.25 / 3 + 0.65 * 60 / 75
    assert known["score"] == pytest.approx(without_tools + 0.10 / 3)
    assert unknown["score"] == pytest.approx(without_tools / 0.90)
    assert empty["score"] == pytest.approx(without_tools)
    assert known["missing_tools"] == ["нож-копировальник", "стусло"]
    assert unknown["missing_tools"] == []
    assert empty["missing_tools"] == pine[0]["required_tools"]
    assert any("подгруппы" in reason for reason in known["reasons"])


@pytest.mark.parametrize("participants", [5, 10, 25])
def test_material_examples(participants: int) -> None:
    """Check all program quantities and notes for all three group sizes."""
    for program in PROGRAMS:
        result = calculate_materials(program, participants)
        expected = program["materials_calc"] or []
        assert len(result["items"]) == len(expected)
        for item, material in zip(result["items"], expected):
            total = material["per_person"] * participants
            assert item == {
                "name": material["name"],
                "quantity_per_person": material["per_person"],
                "total_quantity": pytest.approx(total),
                "unit": material["unit"],
            }
        assert any("подгруппы" in note for note in result["notes"]) == (
            participants > 20
        )
        no_data = any("нет данных" in note for note in result["notes"])
        assert no_data == (not expected)


def test_rounding_and_group_boundary() -> None:
    """Multiply first, round once and warn only above 20 participants."""
    program = {
        "materials_calc": [{"name": "Клей", "per_person": 0.337, "unit": "мл"}]
    }
    result = calculate_materials(program, 3)
    assert result["items"][0]["total_quantity"] == 1.0
    assert calculate_materials(program, 20)["notes"] == []
    assert calculate_materials(program, 21)["notes"]


@pytest.mark.parametrize("participants", [0, -1])
def test_nonpositive_group_raises(participants: int) -> None:
    """Reject invalid group sizes before reading materials."""
    with pytest.raises(ValueError):
        calculate_materials({}, participants)


def test_pipeline_includes_all_report_sections() -> None:
    """The CLI pipeline includes every requested set of examples."""
    report = run_pipeline()
    assert report.count("| Q") == 12
    assert report.count("| M") == 10
    for program in PROGRAMS:
        assert report.count(f"\n| {program['id']} | ") == 3


@pytest.mark.parametrize("width", [80, 120])
def test_terminal_report_wraps_and_aligns_columns(width: int) -> None:
    """Console output wraps detailed cells to the requested width."""
    report = run_pipeline(terminal_width=width)
    assert "<br>" not in report
    for section in report.strip().split("\n\n")[1::2]:
        border, *body = section.splitlines()
        assert len(border) <= width
        assert all(len(line) == len(border) for line in body)
        columns = [i for i, char in enumerate(border) if char == "+"]
        for line in body:
            if line.startswith("|"):
                assert all(line[i] == "|" for i in columns)
