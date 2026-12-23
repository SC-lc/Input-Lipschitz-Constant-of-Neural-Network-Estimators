import pandas as pd
import numpy as np
import os
import glob

def aggregate_experiment_results():
    # Fixed the parameters
    fixed_m = 20
    target_net_id = 3  
    n_repeat = 50
    
    # Training sample sizes
    n_train_values= [10, 13, 17, 23, 31, 42, 57, 78, 106, 145, 198, 271, 400]
    # ===========================================

    # Container used to store the final summary results
    replicate_records = []

    # Iterate over each training sample size
    for n in n_train_values:
    
        # Traverse all seed-specific result files
        for seed in range(n_repeat):
            file_path = f"./perf/n{n}m{fixed_m}s{seed}.csv"

            if not os.path.exists(file_path):
                print(f"Warning: file not found: {file_path}")
                continue

            try:
                df = pd.read_csv(file_path)

                target_row = df[np.isclose(df['net_id'], target_net_id)]

                if target_row.empty:
                    print(
                        f"Warning: net_id={target_net_id} not found "
                        f"in {file_path}"
                    )
                    continue
                
                value = float(target_row.iloc[0, 4])
                if np.isfinite(value) and value > 0:
                    replicate_records.append(
                        {
                            "n_train": n,
                            "seed": seed,
                            "value": value,
                        }
                    )
            except Exception as exc:
                print(f"Error reading {file_path}: {exc}")

    raw_df = pd.DataFrame(replicate_records)

    if raw_df.empty:
        raise RuntimeError("No valid replicate-level values were found.")

    output_dir = "./Summary"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
     # Preserve all Monte Carlo repetitions.
    raw_df.to_csv(
        os.path.join(output_dir, "replicate_test.csv"),
        index=False,
    )

    # Produce descriptive summaries for figures and tables.
    summary_df = (
        raw_df.groupby("n_train", as_index=False)["value"]
        .agg(
            n_replications="count",
            mean="mean",
            sd="std",
            median="median",
        )
    )

    summary_df["se"] = (
        summary_df["sd"]
        / np.sqrt(summary_df["n_replications"])
    )

    summary_df.to_csv(
        os.path.join(output_dir, "summary_test.csv"),
        index=False,
    )

    print(summary_df)


if __name__ == "__main__":
    aggregate_experiment_results()