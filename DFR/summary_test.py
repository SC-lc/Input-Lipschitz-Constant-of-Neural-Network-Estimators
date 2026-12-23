from __future__ import annotations

import os

import numpy as np
import pandas as pd


def aggregate_experiment_results() -> None:
    """
    Aggregate replicate-level test-error results.

    Outputs
    -------
    replicate_test.csv
        Replicate-level data with columns:
        n_train, seed, value

    summary_test.csv
        Descriptive statistics at each training sample size.
    """
    n_train_values = [100, 118, 139, 164, 193, 228, 268, 316, 373, 439, 518, 611, 720, 849, 1000]
    n_repeat = 50

    # Container used to store the final summary results
    replicate_records = []

    # Iterate over each training sample size
    for n in n_train_values:

        # Traverse all seed-specific result files
        for seed in range(1, n_repeat+1):
            file_path = f"./perf/n{n}s{seed}.csv"

            if not os.path.exists(file_path):
                print(f"Warning: file not found: {file_path}")
                continue

            try:
                df = pd.read_csv(file_path)

                if df.empty:
                    print(f"Warning: empty file: {file_path}")
                    continue

                if df.shape[1] < 2:
                    print(
                        f"Warning: fewer than two columns in {file_path}"
                    )
                    continue

                # test error
                cols = {str(c).strip().lower(): c for c in df.columns}
                if "test_error" in cols:
                    value = float(df[cols["test_error"]].iloc[0])
                else:
                    value = float(df.iloc[1, 1])

                # Positive values are required for the subsequent
                # log-log regression.
                if np.isfinite(value) and value > 0:
                    replicate_records.append(
                        {
                            "n_train": int(n),
                            "seed": int(seed),
                            "value": value,
                        }
                    )

            except Exception as exc:
                print(f"Error reading {file_path}: {exc}")

    replicate_df = pd.DataFrame(replicate_records)

    if replicate_df.empty:
        raise RuntimeError( "No valid replicate-level test-error values were found.")

    # Each seed should contribute at most one value for each n.
    duplicated = replicate_df.duplicated(
        subset=["n_train", "seed"],
        keep=False,
    )

    if duplicated.any():
        duplicate_pairs = (
            replicate_df.loc[
                duplicated,
                ["n_train", "seed"],
            ]
            .drop_duplicates()
            .sort_values(["n_train", "seed"])
        )

        raise ValueError(
            "Duplicate (n_train, seed) observations were found:\n"
            f"{duplicate_pairs.head(20).to_string(index=False)}"
        )

    replicate_df = (
        replicate_df
        .sort_values(["seed", "n_train"])
        .reset_index(drop=True)
    )

    # Descriptive summaries at each fixed sample size.
    summary_df = (
        replicate_df.groupby("n_train", as_index=False)["value"]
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

    output_dir = "./Summary"
    os.makedirs(
        output_dir,
        exist_ok=True,
    )

    replicate_output = os.path.join(
        output_dir,
        "replicate_test.csv",
    )

    summary_output = os.path.join(
        output_dir,
        "summary_test.csv",
    )

    # Used by the seed-level cluster-bootstrap ratio code.
    replicate_df.to_csv(replicate_output,  index=False)

    # Used for descriptive summaries and plotting.
    summary_df.to_csv(summary_output, index=False)

    print(
        "Processing completed.\n"
        f"Replicate-level data saved to: {replicate_output}\n"
        f"Summary data saved to: {summary_output}"
    )

    print("\nSummary preview:")
    print(
        summary_df.to_string(
            index=False
        )
    )


if __name__ == "__main__":
    aggregate_experiment_results()