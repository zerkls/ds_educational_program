"""Run the three parts of the assignment and print reproducible tables."""

import argparse
from itertools import zip_longest
from shutil import get_terminal_size
from textwrap import wrap

from config import CATALOG, ROOT, load_json
from programs import calculate_materials, recommend_program
from verification import verify_answer


def _markdown_table(headers: tuple[str, ...], rows: list[tuple]) -> str:
    """Render a Markdown table with escaped cell separators."""
    header = "| " + " | ".join(headers) + " |"
    separator = "| " + " | ".join("---" for _ in headers) + " |"
    body = [
        "| " + " | ".join(
            str(cell).replace("|", r"\|").replace("\n", "<br>") for cell in row
        ) + " |"
        for row in rows
    ]
    return "\n".join([header, separator, *body])


def _terminal_table(
    headers: tuple[str, ...], rows: list[tuple], width: int,
) -> str:
    """Align columns and wrap cells to the available terminal width."""
    data = [headers, *(tuple(map(str, row)) for row in rows)]
    natural = [
        max(len(line) for cell in column for line in cell.split("\n"))
        for column in zip(*data)
    ]
    column_count = len(headers)
    budget = max(column_count, width - (3 * column_count + 1))
    widths = [
        min(18, max(
            (len(word) for cell in column for word in cell.split()), default=1
        ))
        for column in zip(*data)
    ]
    while sum(widths) > budget:
        index = max(
            range(column_count),
            key=lambda i: (widths[i], natural[i] - widths[i]),
        )
        widths[index] -= 1
    while sum(widths) < min(budget, sum(natural)):
        index = min(
            (i for i in range(column_count) if widths[i] < natural[i]),
            key=widths.__getitem__,
        )
        widths[index] += 1

    border = "+-" + "-+-".join("-" * size for size in widths) + "-+"
    lines = [border]
    for row in data:
        cells = [
            [
                line for paragraph in cell.split("\n")
                for line in (wrap(paragraph, size) or [""])
            ]
            for cell, size in zip(row, widths)
        ]
        for parts in zip_longest(*cells, fillvalue=""):
            lines.append(
                "| " + " | ".join(
                    part.ljust(size) for part, size in zip(parts, widths)
                ) + " |"
            )
        lines.append(border)
    return "\n".join(lines)


def run_pipeline(*, terminal_width: int | None = None) -> str:
    """Run all examples and render the same data in either report format."""
    dataset = load_json("dataset.json")
    programs = CATALOG["programs"]
    threshold = CATALOG["verification"]["review_threshold"]
    answers = []
    for pair in dataset["qa_pairs"]:
        result = verify_answer(
            pair["question"], pair["answer"], dataset["knowledge_base"]
        )
        violations = "\n".join(
            f"{item['type']}: {item['detail']}"
            for item in result["violations"]
        )
        review = "Да" if result["confidence"] < threshold else "Нет"
        answers.append((
            pair["id"], pair["expected"], result["verdict"],
            f"{result['confidence']:.2f}", review, violations or "-",
        ))

    recommendations = []
    for case in dataset["recommendation_cases"]:
        ranked = recommend_program(case["params"], programs)
        if ranked:
            top = ranked[0]
            recommendations.append((
                case["id"], case["expected_top"] or "-", top["program_id"],
                f"{top['score']:.3f}", ", ".join(top["missing_tools"]) or "-",
                " ".join(top["reasons"]),
            ))
        else:
            recommendations.append((
                case["id"], case["expected_top"] or "-", "-", "-", "-",
                "Нет программы для всего возрастного диапазона.",
            ))

    materials = []
    for program in programs:
        for count in (5, 10, 25):
            result = calculate_materials(program, count)
            items = "\n".join(
                f"{item['name']}: {item['quantity_per_person']} на чел., "
                f"итого {item['total_quantity']:.1f} {item['unit']}"
                for item in result["items"]
            )
            materials.append((
                program["id"], count, items or "-",
                " ".join(result["notes"]) or "-",
            ))

    sections = (
        (
            "1. Проверка ответов",
            ("ID", "Ожидалось", "Вердикт", "Confidence", "Ручная проверка",
             "Нарушения"),
            answers,
        ),
        (
            "2. Подбор программ",
            ("ID", "Ожидалось", "Top-1", "Score", "Не хватает", "Причины"),
            recommendations,
        ),
        (
            "3. Расчёт материалов",
            ("Программа", "Участников", "Материалы", "Примечания"),
            materials,
        ),
    )
    if terminal_width is None:
        return "\n\n".join(
            f"## {title}\n\n{_markdown_table(headers, rows)}"
            for title, headers, rows in sections
        ) + "\n"
    return "\n\n".join(
        f"{title}\n\n{_terminal_table(headers, rows, terminal_width)}"
        for title, headers, rows in sections
    ) + "\n"


def main() -> None:
    """Print the report or verify the checked-in table block."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--markdown", action="store_true", help="Вывод в Markdown")
    mode.add_argument(
        "--check-results", action="store_true", help="Сверка с RESULTS.md"
    )
    args = parser.parse_args()
    if args.check_results:
        saved = (ROOT / "RESULTS.md").read_text(encoding="utf-8")
        if run_pipeline() not in saved:
            parser.exit(
                1, "Таблицы в RESULTS.md отличаются от вывода пайплайна.\n"
            )
        print("Таблицы в RESULTS.md совпадают с выводом пайплайна.")
    else:
        width = None
        if not args.markdown:
            width = get_terminal_size((100, 24)).columns
        print(run_pipeline(terminal_width=width), end="")


if __name__ == "__main__":
    main()
