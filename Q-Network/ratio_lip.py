from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd


def load_complete_seed_matrix(
    input_path: str,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Read replicate-level data and convert it to a complete seed-by-n matrix.

    Required CSV columns
    --------------------
    n_train:
        Training sample size.

    seed:
        Monte Carlo seed.

    value:
        Empirical input-smoothness proxy.

    Returns
    -------
    n_values:
        One-dimensional array of sample sizes with shape (K,).

    value_matrix:
        Matrix with shape (R, K), where rows correspond to complete
        seed-level curves and columns correspond to sample sizes.
    """
    data = pd.read_csv(input_path)

    required_columns = {"n_train", "seed", "value"}
    missing_columns = required_columns.difference(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    data = data.copy()

    data["n_train"] = pd.to_numeric(
        data["n_train"],
        errors="coerce",
    )
    data["value"] = pd.to_numeric(
        data["value"],
        errors="coerce",
    )

    data = data[
        np.isfinite(data["n_train"])
        & np.isfinite(data["value"])
        & data["seed"].notna()
        & (data["n_train"] > 0)
        & (data["value"] > 0)
    ].copy()

    if data.empty:
        raise ValueError(
            "No valid positive observations were found."
        )

    # Each (n_train, seed) pair should have only one value.
    duplicated = data.duplicated(
        subset=["n_train", "seed"],
        keep=False,
    )

    if duplicated.any():
        duplicated_pairs = (
            data.loc[duplicated, ["n_train", "seed"]]
            .drop_duplicates()
            .sort_values(["n_train", "seed"])
        )

        raise ValueError(
            "Duplicate (n_train, seed) observations were found:\n"
            f"{duplicated_pairs.head(20).to_string(index=False)}"
        )


    # Rows: seed; columns: sample size.
    matrix_df = data.pivot(
        index="seed",
        columns="n_train",
        values="value",
    )

    matrix_df = matrix_df.sort_index(axis=1)

    # Retain only seeds with results at every sample size.
    matrix_df = matrix_df.dropna(
        axis=0,
        how="any",
    )

    if matrix_df.shape[0] < 2:
        raise ValueError(
            "Fewer than two complete seed-level curves were found."
        )

    if matrix_df.shape[1] < 3:
        raise ValueError(
            "At least three sample-size points are required."
        )

    n_values = matrix_df.columns.to_numpy(
        dtype=float,
    )

    value_matrix = matrix_df.to_numpy(
        dtype=float,
    )

    if not np.all(np.isfinite(value_matrix)):
        raise ValueError(
            "The complete seed matrix contains non-finite values."
        )

    if np.any(value_matrix <= 0):
        raise ValueError(
            "All values must be positive for the log-log regression."
        )

    return n_values, value_matrix


def compute_inverse_variance_weights(
    means: np.ndarray,
    variances: np.ndarray,
    n_replications: int,
) -> np.ndarray:
    """
    Compute inverse-variance weights for log(mean(value)).

    Delta-method approximation:

        Var(log(mean(value)))
        approximately equals
        variance / (R * mean(value)^2).

    Parameters
    ----------
    means:
        Shape (K,) or (B, K).

    variances:
        Same shape as means.

    n_replications:
        Number of seed-level curves R.

    Returns
    -------
    weights:
        Array having the same shape as means.
    """
    input_was_one_dimensional = means.ndim == 1

    means_2d = np.atleast_2d(means)
    variances_2d = np.atleast_2d(variances)

    var_log_mean = (
        variances_2d
        / (
            n_replications
            * means_2d**2
        )
    )

    valid_positive = (
        np.isfinite(var_log_mean)
        & (var_log_mean > 0)
    )

    positive_values = np.where(
        valid_positive,
        var_log_mean,
        np.nan,
    )

    # Compute a separate variance floor for every bootstrap curve.
    with warnings.catch_warnings():
        warnings.simplefilter(
            "ignore",
            category=RuntimeWarning,
        )

        row_medians = np.nanmedian(
            positive_values,
            axis=1,
        )

    all_zero_or_invalid = ~np.isfinite(row_medians)

    variance_floor = np.maximum(
        np.where(
            all_zero_or_invalid,
            1.0,
            row_medians * 1e-8,
        ),
        1e-12,
    )

    cleaned_variances = np.where(
        valid_positive,
        var_log_mean,
        variance_floor[:, None],
    )

    cleaned_variances = np.maximum(
        cleaned_variances,
        variance_floor[:, None],
    )

    weights = 1.0 / cleaned_variances

    # If all variances in one curve are zero, use equal weights.
    weights[all_zero_or_invalid, :] = 1.0

    if input_was_one_dimensional:
        return weights[0]

    return weights


def fit_original_loglog_wls(
    n_values: np.ndarray,
    value_matrix: np.ndarray,
) -> tuple[float, float]:
    """
    Fit the original weighted log-log regression.

    Model
    -----
        log(mean(value at n))
        =
        intercept + slope * log(n).

    Returns
    -------
    slope:
        Overall empirical power-law exponent.

    weighted_r_squared:
        Weighted coefficient of determination.
    """
    n_replications = value_matrix.shape[0]

    means = np.mean(
        value_matrix,
        axis=0,
    )

    variances = np.var(
        value_matrix,
        axis=0,
        ddof=1,
    )

    weights = compute_inverse_variance_weights(
        means=means,
        variances=variances,
        n_replications=n_replications,
    )

    x = np.log(n_values)
    y = np.log(means)

    sum_weights = np.sum(weights)

    x_weighted_mean = (
        np.sum(weights * x)
        / sum_weights
    )

    y_weighted_mean = (
        np.sum(weights * y)
        / sum_weights
    )

    x_centered = x - x_weighted_mean
    y_centered = y - y_weighted_mean

    denominator = np.sum(
        weights * x_centered**2
    )

    if not np.isfinite(denominator) or denominator <= 0:
        raise np.linalg.LinAlgError(
            "The weighted regression denominator is non-positive."
        )

    slope = (
        np.sum(
            weights
            * x_centered
            * y_centered
        )
        / denominator
    )

    intercept = (
        y_weighted_mean
        - slope * x_weighted_mean
    )

    fitted = intercept + slope * x

    ss_residual = np.sum(
        weights * (y - fitted) ** 2
    )

    ss_total = np.sum(
        weights
        * (y - y_weighted_mean) ** 2
    )

    weighted_r_squared = (
        np.nan
        if ss_total <= 0
        else 1.0 - ss_residual / ss_total
    )

    return float(slope), float(weighted_r_squared)


def fit_bootstrap_slopes_vectorized(
    log_n_values: np.ndarray,
    bootstrap_means: np.ndarray,
    bootstrap_variances: np.ndarray,
    n_replications: int,
) -> np.ndarray:
    """
    Fit WLS slopes for a batch of bootstrap samples simultaneously.

    Parameters
    ----------
    log_n_values:
        Shape (K,).

    bootstrap_means:
        Shape (B_batch, K).

    bootstrap_variances:
        Shape (B_batch, K).

    n_replications:
        Number of sampled seed-level curves in each bootstrap sample.

    Returns
    -------
    slopes:
        Shape (B_batch,).
    """
    weights = compute_inverse_variance_weights(
        means=bootstrap_means,
        variances=bootstrap_variances,
        n_replications=n_replications,
    )

    y = np.log(bootstrap_means)

    sum_weights = np.sum(
        weights,
        axis=1,
    )

    x_weighted_mean = (
        np.sum(
            weights * log_n_values[None, :],
            axis=1,
        )
        / sum_weights
    )

    y_weighted_mean = (
        np.sum(
            weights * y,
            axis=1,
        )
        / sum_weights
    )

    x_centered = (
        log_n_values[None, :]
        - x_weighted_mean[:, None]
    )

    y_centered = (
        y
        - y_weighted_mean[:, None]
    )

    numerator = np.sum(
        weights
        * x_centered
        * y_centered,
        axis=1,
    )

    denominator = np.sum(
        weights
        * x_centered**2,
        axis=1,
    )

    slopes = np.divide(
        numerator,
        denominator,
        out=np.full_like(
            numerator,
            np.nan,
            dtype=float,
        ),
        where=(
            np.isfinite(denominator)
            & (denominator > 0)
        ),
    )

    return slopes


def bootstrap_seed_curves_numpy(
    value_matrix: np.ndarray,
    n_values: np.ndarray,
    n_bootstrap: int,
    random_seed: int,
    batch_size: int = 1_000,
) -> np.ndarray:
    """
    Perform seed-level curve bootstrap using NumPy.

    Each row of value_matrix is one complete seed-level curve.
    Rows are sampled with replacement, while all sample-size columns
    are retained jointly.

    Bootstrap samples are processed in batches to limit memory usage.
    """
    if n_bootstrap <= 0:
        raise ValueError(
            "n_bootstrap must be positive."
        )

    if batch_size <= 0:
        raise ValueError(
            "batch_size must be positive."
        )

    n_replications, n_points = value_matrix.shape

    if n_replications < 2:
        raise ValueError(
            "At least two seed-level curves are required."
        )

    if n_points < 3:
        raise ValueError(
            "At least three sample-size points are required."
        )

    rng = np.random.default_rng(
        random_seed,
    )

    log_n_values = np.log(
        n_values,
    )

    valid_slopes = []

    completed = 0

    while completed < n_bootstrap:
        current_batch_size = min(
            batch_size,
            n_bootstrap - completed,
        )

        sampled_seed_indices = rng.integers(
            low=0,
            high=n_replications,
            size=(
                current_batch_size,
                n_replications,
            ),
        )

        sampled_values = value_matrix[
            sampled_seed_indices,
            :
        ]

        bootstrap_means = np.mean(
            sampled_values,
            axis=1,
        )

        bootstrap_variances = np.var(
            sampled_values,
            axis=1,
            ddof=1,
        )

        batch_slopes = fit_bootstrap_slopes_vectorized(
            log_n_values=log_n_values,
            bootstrap_means=bootstrap_means,
            bootstrap_variances=bootstrap_variances,
            n_replications=n_replications,
        )

        batch_slopes = batch_slopes[
            np.isfinite(batch_slopes)
        ]

        if batch_slopes.size > 0:
            valid_slopes.append(
                batch_slopes
            )

        completed += current_batch_size

    if not valid_slopes:
        raise RuntimeError(
            "No valid bootstrap slope was obtained."
        )

    return np.concatenate(
        valid_slopes,
    )


def one_sided_centered_bootstrap_test(
    slope_hat: float,
    bootstrap_slopes: np.ndarray,
    null_slope: float = 0.5,
    significance_level: float = 0.05,
) -> dict[str, float | bool | str]:
    """
    Test H0: alpha <= null_slope against H1: alpha > null_slope.

    The seed-cluster bootstrap distribution is centered at the original
    estimate to approximate the sampling distribution under the boundary
    null alpha = null_slope:

        alpha_b_null
        = null_slope + (alpha_b_star - slope_hat).

    The one-sided p-value is the proportion of null-centered bootstrap
    slopes at least as large as the observed slope. A +1 correction is
    used so that the Monte Carlo p-value is never exactly zero.

    A one-sided basic-bootstrap lower confidence bound is also returned:

        lower_bound
        = slope_hat - q_(1-significance_level)
          (alpha_b_star - slope_hat).
    """
    if not 0 < significance_level < 1:
        raise ValueError(
            "significance_level must lie strictly between 0 and 1."
        )

    bootstrap_slopes = np.asarray(
        bootstrap_slopes,
        dtype=float,
    )
    bootstrap_slopes = bootstrap_slopes[
        np.isfinite(bootstrap_slopes)
    ]

    if bootstrap_slopes.size == 0:
        raise ValueError(
            "No finite bootstrap slopes were supplied to the test."
        )

    bootstrap_deviations = (
        bootstrap_slopes - slope_hat
    )

    null_centered_slopes = (
        null_slope + bootstrap_deviations
    )

    exceedance_count = int(
        np.sum(null_centered_slopes >= slope_hat)
    )

    one_sided_p_value = (
        exceedance_count + 1
    ) / (
        bootstrap_slopes.size + 1
    )

    critical_deviation = float(
        np.quantile(
            bootstrap_deviations,
            1.0 - significance_level,
        )
    )

    one_sided_lower_bound = float(
        slope_hat - critical_deviation
    )

    reject_null = bool(
        one_sided_p_value < significance_level
    )

    conclusion = (
        f"Reject H0: slope <= {null_slope:g}; "
        f"evidence supports slope > {null_slope:g}."
        if reject_null
        else
        f"Do not reject H0: slope <= {null_slope:g}; "
        f"insufficient evidence that slope > {null_slope:g}."
    )

    return {
        "null_slope": float(null_slope),
        "one_sided_bootstrap_p_value": float(one_sided_p_value),
        "one_sided_confidence_level": float(1.0 - significance_level),
        "one_sided_basic_lower_bound": one_sided_lower_bound,
        "significance_level": float(significance_level),
        "reject_h0_slope_le_null": reject_null,
        "test_conclusion": conclusion,
        "bootstrap_test_method": "centered seed-cluster bootstrap",
    }


def monte_carlo_bootstrap_slope_numpy(
    input_path: str,
    output_path: str,
    n_bootstrap: int = 10_000,
    random_seed: int = 2026,
    batch_size: int = 1_000,
    null_slope: float = 0.5,
    significance_level: float = 0.05,
) -> pd.DataFrame:
    """
    Estimate the overall log-log slope using a NumPy seed-level
    cluster bootstrap.

    Only the requested seven output fields are saved.
    """
    n_values, value_matrix = load_complete_seed_matrix(
        input_path=input_path,
    )

    slope_alpha, weighted_r_squared = (
        fit_original_loglog_wls(
            n_values=n_values,
            value_matrix=value_matrix,
        )
    )

    bootstrap_slopes = bootstrap_seed_curves_numpy(
        value_matrix=value_matrix,
        n_values=n_values,
        n_bootstrap=n_bootstrap,
        random_seed=random_seed,
        batch_size=batch_size,
    )

    alpha = significance_level

    bootstrap_ci_lower, bootstrap_ci_upper = (
        np.quantile(
            bootstrap_slopes,
            [alpha / 2.0, 1.0 - alpha / 2.0],
        )
    )

    bootstrap_se = (
        float(
            np.std(
                bootstrap_slopes,
                ddof=1,
            )
        )
        if bootstrap_slopes.size >= 2
        else np.nan
    )

    test_result = one_sided_centered_bootstrap_test(
            slope_hat=slope_alpha,
            bootstrap_slopes=bootstrap_slopes,
            null_slope=null_slope,
            significance_level=significance_level,
        )
    
    result_record: dict[str, object] = {
        "slope_alpha": slope_alpha,
        "bootstrap_ci_level": 1.0 - significance_level,
        "bootstrap_ci_lower": float(bootstrap_ci_lower),
        "bootstrap_ci_upper": float(bootstrap_ci_upper),
        "bootstrap_se": bootstrap_se,
        "weighted_r_squared": weighted_r_squared,
        "n_bootstrap_valid": int(bootstrap_slopes.size),
        "bootstrap_unit": "seed cluster",
        "hypothesis_null": f"slope <= {null_slope:g}",
        "hypothesis_alternative": f"slope > {null_slope:g}",
        **test_result,
    }
    
    result_df = pd.DataFrame(
        [result_record]
    )

    output_file = Path(
        output_path,
    )

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    result_df.to_csv(
        output_file,
        index=False,
    )

    return result_df


if __name__ == "__main__":
    result = monte_carlo_bootstrap_slope_numpy(
        input_path="./Summary/Scenario1/replicate_lip.csv",
        output_path="./Summary/Scenario1/ratio_lip.csv",
        n_bootstrap=10_000,
        random_seed=2026,
        batch_size=1_000,
        null_slope=0.5,
        significance_level=0.05,
    )

    print(
        result.to_string(index=False)
    )