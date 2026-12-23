from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


N_TRAIN_VALUES = (100, 143, 204, 291, 415, 592, 845, 1206, 1722, 2457, 3507, 5000)


def aggregate_experiment_results(
    input_dir: str | Path = "./perf/M1_cde",
    output_dir: str | Path = "./Summary/M1_cde",
    n_train_values: tuple[int, ...] = N_TRAIN_VALUES,
    n_repeat: int = 50,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read replicate files, validate their identifiers, and summarize losses."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir.resolve()}")
    if n_repeat < 1:
        raise ValueError("n_repeat must be positive.")

    seed_column = "seed"
    test_error_column = "test_error_cpc"
    expected_seeds = set(range(n_repeat))
    replicate_records = []

    for n in n_train_values:
        observed_seeds = set()

        for s in range(n_repeat):
            file_path = input_dir / f"n{n}s{s}.csv"
            if not file_path.is_file():
                continue

            try:
                df = pd.read_csv(file_path, float_precision="round_trip")
            except (OSError, UnicodeError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
                print(f"Warning: cannot read {file_path}: {exc}")
                continue

            if df.empty:
                print(f"Warning: empty file: {file_path}")
                continue

            missing_columns = {seed_column, test_error_column}.difference(df.columns)
            if missing_columns:
                print(f"Warning: missing columns {sorted(missing_columns)} in {file_path}")
                continue

            # Each n{n}s{s}.csv represents exactly one replication.
            if len(df) != 1:
                raise ValueError(f"Expected one row in {file_path}, found {len(df)}.")

            seed = pd.to_numeric(df[seed_column], errors="coerce").iloc[0]
            if not np.isfinite(seed) or seed != s:
                raise ValueError(f"Seed mismatch in {file_path}: expected {s}, found {seed!r}.")

            if "n_train" in df.columns:
                recorded_n = pd.to_numeric(df["n_train"], errors="coerce").iloc[0]
                if not np.isfinite(recorded_n) or recorded_n != n:
                    raise ValueError(
                        f"Sample-size mismatch in {file_path}: expected {n}, found {recorded_n!r}."
                    )

            value = pd.to_numeric(df[test_error_column], errors="coerce").iloc[0]
            if not np.isfinite(value):
                print(f"Warning: nonnumeric or non-finite {test_error_column} in {file_path}")
                continue

            replicate_records.append({"n_train": int(n), "seed": int(seed), "value": float(value)})
            observed_seeds.add(int(seed))

        # Check completeness only after reading all replicate files for this n.
        missing_seeds = sorted(expected_seeds - observed_seeds)
        if missing_seeds:
            print(f"Warning: missing or invalid replications for n={n}: seeds {missing_seeds}")

    replicate_df = pd.DataFrame(replicate_records, columns=["n_train", "seed", "value"])
    if replicate_df.empty:
        raise RuntimeError("No valid replicate-level test-loss values were found.")

    duplicated = replicate_df.duplicated(subset=["n_train", "seed"], keep=False)
    if duplicated.any():
        pairs = replicate_df.loc[duplicated, ["n_train", "seed"]].drop_duplicates()
        raise ValueError(
            "Duplicate (n_train, seed) observations were found:\n"
            f"{pairs.head(20).to_string(index=False)}"
        )

    replicate_df = replicate_df.sort_values(["seed", "n_train"]).reset_index(drop=True)
    summary_df = (
        replicate_df.groupby("n_train")["value"]
        .agg(n_replications="count", mean="mean", sd="std", median="median")
        .reset_index()
        .sort_values("n_train")
        .reset_index(drop=True)
    )
    summary_df["se"] = summary_df["sd"] / np.sqrt(summary_df["n_replications"])

    output_dir.mkdir(parents=True, exist_ok=True)
    replicate_output = output_dir / "replicate_test.csv"
    summary_output = output_dir / "summary_test.csv"
    replicate_df.to_csv(replicate_output, index=False)
    summary_df.to_csv(summary_output, index=False)

    print(
        "Processing completed.\n"
        f"Replicate-level data saved to: {replicate_output}\n"
        f"Summary data saved to: {summary_output}"
    )
    print("\nSummary preview:")
    print(summary_df.to_string(index=False))
    return replicate_df, summary_df


if __name__ == "__main__":
    aggregate_experiment_results()
