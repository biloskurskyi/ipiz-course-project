from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle

RESULTS = Path(__file__).parent / "results"
USE_CASES = [
    "Обрати активи", "Задати період перевірки", "Налаштувати еволюційний метод", "Налаштувати градієнтний метод",
    "Переглянути порівняння методів", "Переглянути частки і графіки", "Завантажити частки у CSV",
]
FLOW = [
    ("Yahoo Finance", "денні ціни 15 активів"),
    ("load_prices", "кеш data/prices.csv"),
    ("split_returns", "дохідності: навчання / перевірка"),
    ("annual_stats", "вектор μ і матриця Σ"),
]
METHODS = [("equal_weights", "рівні частки"), ("run_evolutionary", "DE, scipy"), ("run_gradient", "SLSQP, scipy")]
OUTPUTS = [("app.py", "екранні форми Streamlit"), ("experiments.py", "таблиці і графіки results/")]


def draw_actor(axes, x, y, label) -> None:
    axes.add_patch(Ellipse((x, y + 0.55), 0.3, 0.3, fill=False, linewidth=1.5))
    axes.plot([x, x], [y + 0.4, y - 0.1], color="black")
    axes.plot([x - 0.3, x + 0.3], [y + 0.25, y + 0.25], color="black")
    axes.plot([x, x - 0.25], [y - 0.1, y - 0.5], color="black")
    axes.plot([x, x + 0.25], [y - 0.1, y - 0.5], color="black")
    axes.text(x, y - 0.8, label, ha="center", fontsize=11)


def plot_use_cases() -> None:
    figure = Figure(figsize=(10, 6.5))
    axes = figure.subplots()
    axes.set_xlim(0, 10)
    axes.set_ylim(0, 8.2)
    axes.axis("off")
    axes.add_patch(Rectangle((2.3, 0.2), 5.4, 7.8, fill=False, linewidth=1.5))
    axes.text(5, 7.7, "Програма оптимізації портфеля", ha="center", fontsize=12, weight="bold")
    draw_actor(axes, 1, 4, "Користувач")
    draw_actor(axes, 9, 4, "Yahoo Finance")
    for index, name in enumerate(USE_CASES):
        y = 6.9 - index * 0.95
        axes.add_patch(Ellipse((5, y), 4.6, 0.75, fill=False, linewidth=1.2))
        axes.text(5, y, name, ha="center", va="center", fontsize=11)
        axes.plot([1.35, 2.7], [4.3, y], color="black", linewidth=0.8)
    axes.plot([7.3, 8.65], [6.9, 4.3], color="black", linewidth=0.8)
    axes.text(8.1, 5.9, "ціни", fontsize=10, rotation=-60)
    figure.tight_layout()
    figure.savefig(RESULTS / "uml_use_cases.png", dpi=150)


def draw_box(axes, x, y, title, subtitle, width=3.2) -> None:
    axes.add_patch(FancyBboxPatch((x - width / 2, y - 0.35), width, 0.7, boxstyle="round,pad=0.05", fill=False, linewidth=1.3))
    axes.text(x, y + 0.1, title, ha="center", va="center", fontsize=11, weight="bold", family="monospace")
    axes.text(x, y - 0.17, subtitle, ha="center", va="center", fontsize=9.5)


def draw_arrow(axes, start, end) -> None:
    axes.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=14, linewidth=1.1, color="black"))


def plot_functional_scheme() -> None:
    figure = Figure(figsize=(10, 9))
    axes = figure.subplots()
    axes.set_xlim(0, 10)
    axes.set_ylim(0, 9.5)
    axes.axis("off")
    for index, (title, subtitle) in enumerate(FLOW):
        y = 9 - index * 1.3
        draw_box(axes, 5, y, title, subtitle)
        if index:
            draw_arrow(axes, (5, y + 0.95), (5, y + 0.38))
    for (title, subtitle), x in zip(METHODS, (1.8, 5, 8.2)):
        draw_box(axes, x, 3.6, title, subtitle, 3.0)
        draw_arrow(axes, (5, 4.73), (x, 3.98))
        draw_arrow(axes, (x, 3.22), (5, 2.48))
    draw_box(axes, 5, 2.1, "evaluate, growth_curve", "показники на періоді перевірки", 3.6)
    for (title, subtitle), x in zip(OUTPUTS, (3, 7)):
        draw_box(axes, x, 0.6, title, subtitle, 3.4)
        draw_arrow(axes, (5, 1.72), (x, 0.98))
    figure.tight_layout()
    figure.savefig(RESULTS / "functional_scheme.png", dpi=150)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    plot_use_cases()
    plot_functional_scheme()


if __name__ == "__main__":
    main()
