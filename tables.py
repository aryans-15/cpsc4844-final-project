import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np


def summary(values, digits=3):
    values = list(values)
    result = f"{mean(values):.{digits}f}"
    if len(values) > 1:
        result += f" ± {stdev(values):.{digits}f}"
    return result


def export(run):
    def read(name):
        return json.loads((run / "results" / f"{name}.json").read_text())

    out = run / "tables"
    out.mkdir(exist_ok=True)

    def write(number, columns, rows):
        path = out / f"table_{number}.csv"
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(columns)
            writer.writerows(rows)
        print(path)

    # Stored losses are per neuron. The paper sums over neurons.
    with np.load(run / "prepared" / "counts.npz") as counts:
        neurons = len(counts["unit_id"])

    domains = ["real", "synthetic"]
    names = ["Baseline", "Synthetic"]
    prediction = read("prediction")["domains"]
    reg = read("regularization")
    seeds = reg["seeds"]
    rows = []
    for key in ["constant|real", "constant|synthetic", "recent|real",
                "recent|synthetic", "hmm|real", "transformer|real", "transformer|synthetic"]:
        keys = [f"{key}|{s}" for s in seeds] if key.startswith("transformer") else [key]
        row = [key]
        for domain in domains:
            scores = prediction[domain]["scores"]
            row.append(summary(scores[k] * neurons for k in keys))
        rows.append(row)
    write(1, ["Poisson loss per bin", "Recorded", "Synthetic"], rows)

    spaces = [read(f"geometry_{d}")["spaces"] for d in domains]
    models = [[f"{d}_s{s}_L2" for s in seeds] for d in domains]
    untrained = sorted(k for k in spaces[0] if k.startswith("untrained") and k.endswith("_L2"))
    rows = []
    for label, keys in zip(names + ["Untrained", "8-bin mean"], models + [untrained, ["mean8"]]):
        row = [label]
        for data in spaces:
            row.append(summary(data[k]["pairs"]["pearson"] for k in keys))
            row.append(summary(data[k]["probe"]["r2_test"] for k in keys))
        rows.append(row)
    write(2, ["Model", "Recorded r", "Recorded R2", "Synthetic r", "Synthetic R2"], rows)

    # Table 3 uses full forecasting histories, not the standalone windows.
    series = [[reg["histories"][f"{w}|{s}"] for s in seeds] for w in reg["weights"]]
    write(3, ["Measure"] + [f"lambda={w}" for w in reg["weights"]], [
        ["PHATE Spearman"] + [summary(x["target_spearman"] for x in group) for group in series],
        ["HMM Pearson"] + [summary(x["pairs"]["pearson"] for x in group) for group in series],
        ["Poisson loss per bin"] + [summary(x["test_next_bin_loss"] * neurons for x in group)
                                    for group in series],
    ])

    # Smoke tests can have too few distinct beliefs for some cluster counts.
    ks = sorted(spaces[0][models[0][0]]["kmeans_ari"], key=int)
    rows = []
    for k in ks:
        row = [k]
        for data in spaces:
            for keys in models:
                scores = [data[key]["kmeans_ari"].get(k) for key in keys]
                row.append("NA" if None in scores else f"{mean(scores):.2f}")
        rows.append(row)
    write(4, ["Clusters"] + [f"{d} test: {name} ARI" for d in domains for name in names], rows)

    rows = []
    for name, keys in zip(names, models):
        row = [name]
        for data in spaces:
            row.append(summary((100 * data[k]["pca_heldout_cumulative_variance"][1]
                                for k in keys), digits=0))
        rows.append(row)
    write(5, ["Model", "Recorded variance (%)", "Synthetic variance (%)"], rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, nargs="?", default=Path("outputs/full"))
    export(parser.parse_args().run)
