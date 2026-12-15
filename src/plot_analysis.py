"""Generate presentation charts from the configured quotes and saved evaluation."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from train import ROOT, load_quotes


def main():
    config = json.loads((ROOT / "config/dataset.json").read_text())
    quotes, _, _ = load_quotes(config)
    target = quotes[config["target_column"]]
    baseline = config["normal_multiplier"]
    company = config["company_value"]
    output = ROOT / "reports/charts"
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": "#334155",
                         "text.color": "#0f172a", "axes.titleweight": "bold"})

    def save(fig, filename):
        fig.savefig(output / filename, dpi=180, bbox_inches="tight", pad_inches=0.35)
        plt.close(fig)

    counts = target.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar([f"{value:g}x" for value in counts.index], counts,
                  color=["#64748b" if value == baseline else "#0f766e" for value in counts.index])
    ax.set_yscale("log")
    ax.set_ylim(6, 650000)
    ax.bar_label(bars, labels=[f"{n:,}" for n in counts], padding=4)
    ax.set(title=f"{company} quotes by observed surge multiplier",
           xlabel="Observed multiplier", ylabel="Quotes (log scale)")
    save(fig, "01-surge-distribution.png")

    hour = quotes[config["timestamp_column"]].dt.tz_convert(config.get("timezone", "UTC")).dt.hour
    hourly = target.gt(baseline).groupby(hour).agg(["size", "mean"])
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(hourly.index, hourly["mean"] * 100, color="#0f766e")
    ax.axhline(target.gt(baseline).mean() * 100, color="#b45309", linestyle="--", label="Overall rate")
    ax.set_xticks(range(24))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}%"))
    ax.set(title=f"Share of {company} quotes with surge by hour",
           xlabel=f"Local hour ({config.get('timezone', 'UTC')})",
           ylabel="Quotes above base multiplier")
    ax.legend(frameon=False)
    save(fig, "02-surge-by-hour.png")

    report = json.loads((ROOT / "reports/evaluation.json").read_text())
    tiers = report["by_multiplier"]
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar([f"{row['actual']:g}x" for row in tiers],
                  [row["rmse"] for row in tiers], color="#0f766e")
    ax.bar_label(bars, labels=[f"{row['rmse']:.3f}\n(n={row['count']:,})" for row in tiers],
                 padding=5, fontsize=10)
    ax.set_ylim(0, max(row["rmse"] for row in tiers) * 1.23)
    ax.set(title="Prediction error rises at higher observed multipliers",
           xlabel="Observed multiplier on the held-out test set", ylabel="RMSE (multiplier units)")
    save(fig, "03-error-by-multiplier.png")
    rates = (target > baseline).groupby(quotes["source"]).mean().sort_values() * 100
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(rates.index, rates, color="#0f766e")
    ax.bar_label(bars, fmt="%.2f%%", padding=4)
    ax.set_xlim(0, rates.max() * 1.22)
    ax.set(title="Surge frequency by pickup area", xlabel="Share of quotes above base (%)")
    save(fig, "04-pickup.png")
    corr = quotes[config["numeric_features"] + config.get("weather", {}).get("features", []) + [config["target_column"]]].corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=35, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if abs(v) > .6 else "black")
    ax.set_title("Pearson correlations across cleaned quotes")
    save(fig, "05-correlations.png")
    print(hourly.sort_values("mean", ascending=False).head(3).to_string())


if __name__ == "__main__":
    main()
