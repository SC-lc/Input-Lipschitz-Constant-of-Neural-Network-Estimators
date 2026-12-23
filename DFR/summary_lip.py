from __future__ import annotations

import os

import numpy as np
import pandas as pd


def aggregate_experiment_results() -> None:
    """
    Aggregate replicate-level empirical input-smoothness proxy results.

    The code structure is intentionally kept the same as the corresponding
    test-error aggregation script. Only the input path, number of seeds,
    value-reading position, and output filenames differ.
    """
    n_repeat = 50

    n_train_values =  [100, 118, 139, 164, 193, 228, 268, 316, 373, 439, 518, 611, 720, 849, 1000] 

    replicate_records = []

    for n in n_train_values:
        for seed in range(1, n_repeat+1):
            file_path = f"./Holder/beta1.0/n{n}s{seed}.csv"

            if not os.path.exists(file_path):
                print(f"Warning: file not found: {file_path}")
                continue

            try:
                df = pd.read_csv(file_path)

                if df.empty:
                    print(f"Warning: empty file: {file_path}")
                    continue

                # The empirical input-smoothness proxy is stored
                # in the first row and second column.
                cols = {str(c).strip().lower(): c for c in df.columns}
                if "holder_constant" in cols:
                    value = float(df[cols["holder_constant"]].iloc[0])
                else:
                    value = float(df.iloc[0, 2])

                if np.isfinite(value) and value > 0:
                    replicate_records.append(
                        {
                            "n_train": n,
                            "seed": seed,
                            "value": value,
                        }
                    )
                else:
                    print(
                        f"Warning: invalid value in {file_path}: {value}"
                    )

            except Exception as exc:
                print(f"Error reading {file_path}: {exc}")

    raw_df = pd.DataFrame(replicate_records)

    if raw_df.empty:
        raise RuntimeError(
            "No valid replicate-level smoothness proxy values were found."
        )

    duplicated = raw_df.duplicated(
        subset=["n_train", "seed"],
        keep=False,
    )

    if duplicated.any():
        raise ValueError(
            "Duplicate (n_train, seed) observations were found."
        )

    output_dir = "./Summary"
    os.makedirs(output_dir, exist_ok=True)

    # Preserve all Monte Carlo repetitions for seed-level bootstrap.
    raw_df.to_csv(
        os.path.join(output_dir, "replicate_lip.csv"),
        index=False,
    )

    # Produce descriptive summaries for plotting and reporting.
    summary_df = (
        raw_df.groupby("n_train", as_index=False)["value"]
        .agg(
            n_replications="count",
            mean="mean",
            sd="std",
            median="median",
        )
        .sort_values("n_train")
        .reset_index(drop=True)
    )

    summary_df["se"] = (
        summary_df["sd"]
        / np.sqrt(summary_df["n_replications"])
    )

    summary_df.to_csv(
        os.path.join(output_dir, "summary_lip.csv"),
        index=False,
    )

    print(summary_df)


if __name__ == "__main__":
    aggregate_experiment_results()