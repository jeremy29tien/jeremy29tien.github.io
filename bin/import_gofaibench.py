"""Refresh the blog's GOFAIBench snapshot from a local benchmark checkout.

Run python3 bin/import_gofaibench.py /path/to/GOFAIBench after regenerating
the benchmark's tables and plots. Export only public result fields.
"""
import argparse
import csv
import json
from collections import defaultdict
from datetime import date
from html import escape
from pathlib import Path

SITE = Path(__file__).resolve().parents[1]
ASSETS = SITE / "assets/blog/gofaibench/leaderboard"
GROUPS = {
    "Language": {"sst2": "SST-2", "trec6": "TREC-6", "snli": "SNLI", "ptb": "PTB ↓"},
    "Vision": {"mnist": "MNIST", "fashion_mnist": "Fashion-MNIST", "cifar10": "CIFAR-10", "caltech101": "Caltech-101"},
    "Tabular": {"adult": "Adult", "dry_bean": "Dry Bean", "letter": "Letter", "har": "HAR"},
    "Reinforcement learning": {"pong": "Pong", "breakout": "Breakout", "cartpole": "CartPole", "halfcheetah": "HalfCheetah"},
}
MODELS = {"Astra": "GPT-6-Astra", "6.1 Sol": "GPT-6.1-Sol", "5.6 Sol": "GPT-5.6-Sol"}
METRICS = {"accuracy": "Accuracy", "perplexity": "Perplexity", "mean_episode_return": "Mean episode return"}
ROLES = {"Simple ML": "Simple ML", "SOTA ML": "Strong ML", "Random policy": "Random policy"}


def write_csv(filename, headers, rows):
    with (ASSETS / filename).open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(headers)
        writer.writerows(rows)


def sst_plot(rows):
    """A slope chart with true endpoint positions and separated text labels."""
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 436" width="800" height="436">',
           '<title>SST-2 accuracy on validation and test</title>',
           '<rect width="800" height="436" fill="#fff"/>',
           '<g font-family="Arial, Helvetica, sans-serif" font-size="17" fill="#25344a">']
    def label(x, y, anchor, text, color, bold=False):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" font-weight="{700 if bold else 400}">{escape(text)}</text>')

    for x, anchor, heading in [(265, "end", "Validation accuracy"), (535, "start", "Test accuracy")]:
        label(x, 34, anchor, heading, "#25344a", True)
    # Keep the vertical scale identical on both sides. Only the leaders fan out.
    def y(row, split):
        return round(73 + (96 - 100 * row[split + "_metric_value"]) * 12.8, 1)
    positions = {}
    for split, x in [("validation", 310), ("test", 490)]:
        svg.append(f'<path d="M{x} 57V410" stroke="#c8d2df" stroke-width="1.5"/>')
        ordered = sorted(rows, key=lambda r: y(r, split))
        offsets = [y(r, split) - 30*i for i, r in enumerate(ordered)]
        # Pool overlapping labels and center each group over its points.
        blocks = []
        for value in offsets:
            blocks.append([value])
            while len(blocks) > 1 and sum(blocks[-2])/len(blocks[-2]) > sum(blocks[-1])/len(blocks[-1]):
                blocks[-2:] = [blocks[-2] + blocks[-1]]
        labels = [sum(b)/len(b) for b in blocks for _ in b]
        for i, row in enumerate(ordered):
            positions[split, row["label"]] = round(labels[i] + 30*i, 1)
    for row in sorted(rows, key=lambda r: r["label"] == "5.6 Sol"):
        key = row["label"]
        name = {"Simple ML": "TF-IDF + logistic", "SOTA ML": "DeBERTa-v3-base"}.get(key, MODELS.get(key, key))
        main = key == "5.6 Sol"
        ink = "#b33727" if main else ("#1659a4" if key == "6.1 Sol" else "#394b61")
        line = ink if main or key == "6.1 Sol" else "#95a5b8"
        left, right = y(row, "validation"), y(row, "test")
        svg.append(f'<path d="M310 {left}L490 {right}" stroke="{line}" stroke-width="{4 if main else 2.2}"/>')
        for split, pos, x, direction in [("validation", left, 310, -1), ("test", right, 490, 1)]:
            at = positions[split, key]
            svg.append(f'<path d="M{x} {pos}L{x+direction*35} {at}" stroke="{line}" stroke-width="1.5"/>')
            svg.append(f'<circle cx="{x}" cy="{pos}" r="{4.8 if main else 3.6}" fill="{ink}" stroke="white" stroke-width="1"/>')
            anchor = "end" if direction < 0 else "start"
            label(x+direction*45, at+6, anchor, f'{row[split+"_metric_value"]*100:.2f}%', ink, True)
            label(x+direction*128, at+6, anchor, name, ink, main)
    (ASSETS / "sst2-splits.svg").write_text("\n".join(svg + ["</g></svg>\n"]))


def main(root):
    source = root / "leaderboard/updated-prompt"
    report = json.loads((source.parent / "leaderboard.json").read_text())
    references = {r["run_id"]: r["model_label"] for r in json.loads((source / "baseline_data.json").read_text())}
    tasks = defaultdict(list)
    for row in report["results"]:
        tasks[row["task_id"], row["comparison_prompt_variant"]].append(row)
    assert set(t for t, _ in tasks) == {t for group in GROUPS.values() for t in group}
    assert {variant for _, variant in tasks} == {"architecture-learning", "learning"}
    ASSETS.mkdir(exist_ok=True, parents=True)
    sections, rankings = [], []
    for category, names in GROUPS.items():
        boards = []
        sections.append(dict(name=category, boards=boards))
        for task, title in names.items():
            for variant in sorted(v for t, v in tasks if t == task):
                rows = tasks[task, variant]
                metric = rows[0]["metric"]
                def score(value):
                    text = f"{100*value:.2f}%" if metric == "accuracy" else f"{value:,.2f}"
                    return text.replace("-", "−")
                display = []
                for r in rows:
                    is_agent = r["method"] == "Agent"
                    name = MODELS.get(r["label"], r["label"]) if is_agent else references[r["run_id"]]
                    role = ("Codex" if name.startswith("GPT-") else "Claude Code") if is_agent else ROLES[r["label"]]
                    delta = r["test_difference_from_strong_ml"]
                    assert r["rank"] and r["validation_rank"] and r["test_status"] == "scored"
                    display.append(dict(rank=r["rank"], name=name, role=role, test=score(r["test_metric_value"]),
                                        validation=score(r["validation_metric_value"]),
                                        delta=f"{delta:+,.2f}".replace("-", "−") if delta else "0.00",
                                        tokens=f'{r["total_tokens"]:,}' if is_agent else "—"))
                    rankings.append([task, variant, name, role, metric, r["rank"], r["test_metric_value"], r["validation_rank"],
                                     r["validation_metric_value"], delta, r["difference_unit"], r["total_tokens"]])
                top = next(i for i, r in enumerate(rows) if r["method"] == "Agent")
                tied = [d["name"] for r, d in zip(rows, display) if r["method"] == "Agent" and r["rank"] == rows[top]["rank"]]
                strong = next(i for i, r in enumerate(rows) if r["label"] == "SOTA ML")
                prefix = task + ("_learning" if variant == "learning" else "")
                plots = []
                for split in ["test", "validation"]:
                    filename = f"{prefix}_{'validation_' if split == 'validation' else ''}{metric}_vs_tokens.svg"
                    svg = (source / filename).read_text()
                    if any(x in svg for x in ["/home/", "/data/", "<script", "file://"]):
                        raise ValueError(f"Unexpected content in {filename}")
                    (ASSETS / filename).write_text(svg)
                    plots.append(dict(split=split.capitalize(), file=filename))
                board = dict(id=task, title=title, variant=variant, metric=METRICS[metric],
                             direction="Higher" if rows[0]["higher_is_better"] else "Lower",
                             leader=" & ".join(tied), best=display[top]["test"], strong=display[strong]["test"],
                             delta=display[top]["delta"], ahead=rows[top]["rank"] < rows[strong]["rank"],
                             plots=plots, rows=display)
                boards.append(board)
    write_csv("rankings.csv", ["task", "prompt", "model", "role", "metric", "test_rank", "test_score",
              "validation_rank", "validation_score", "test_minus_strong_ml", "difference_unit", "total_tokens"], rankings)
    with (source / "plot_data.csv").open() as f:
        points = list(csv.DictReader(f))
    write_csv("token-scores.csv", ["task", "prompt", "model", "stage", "tokens", "metric", "test_score", "validation_score"],
              ([p["task"], p["prompt_variant"], MODELS.get(p["model"], p["model"]), p["kind"],
                p["tokens"], p["metric"], p["test_metric_value"], p["validation_metric_value"]] for p in points))
    data = dict(date=date.fromisoformat(report["run_selection_as_of"]).strftime("%B %d, %Y"), sections=sections)
    (SITE / "_data/gofaibench.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    sst_plot(tasks["sst2", "architecture-learning"])
    print(f"Exported {len(tasks)} rankings, {len(rankings)} rows, {len(points)} observations.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    main(parser.parse_args().benchmark)
