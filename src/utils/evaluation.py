# Evaluation of trained neural posterior estimators on simulated test data:
# test-set simulation, posterior sampling, validation losses, point-estimate
# metrics, BayesFlow diagnostics and posterior plots.

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import bayesflow as bf
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import shutil
import yaml


from src.dataloaders.yan_model_simulation_script import vec_simulator as yan_simulator
from src.utils.plot_posteriors import plot_all_posteriors
from src.dataloaders.yan_model_simulation_script import vectorized_sample_prior
from src.utils.bayesflow_diagnostics_functions import create_bayesflow_diagnostics
from src.dataloaders.gp_model_simulation_script import (
    vec_simulator as gp_simulator,
    vectorized_sample_prior as vectorized_sample_prior_gp
)
from src.utils.transform_bounded_to_unbounded_and_reverse import (
    unconstrained_to_constrained_yan,
    unconstrained_to_constrained_du_dl,
    constrained_to_unconstrained_du_dl,
    unconstrained_to_constrained_gp,
    constrained_to_unconstrained_gp
)


# Vectorized transformations: full model (10 parameters)
vmapped_unconstrained_to_constrained_yan = jax.jit(
    jax.vmap(unconstrained_to_constrained_yan, in_axes=(0, None))
)

# du and dl only
vmapped_unconstrained_to_constrained_du_dl = jax.jit(
    jax.vmap(unconstrained_to_constrained_du_dl, in_axes=(0, None))
)

vmapped_constrained_to_unconstrained_du_dl = jax.jit(
    jax.vmap(constrained_to_unconstrained_du_dl, in_axes=(0, None))
)

# Gaussian process benchmark (4 parameters)
vmapped_unconstrained_to_constrained_gp = jax.jit(
    jax.vmap(unconstrained_to_constrained_gp, in_axes=(0, None))
)

vmapped_constrained_to_unconstrained_gp = jax.jit(
    jax.vmap(constrained_to_unconstrained_gp, in_axes=(0, None))
)

# ---------------------------------------------------------------------
# 0. Directory helper
# ---------------------------------------------------------------------
def get_output_dirs(base_dir="output"):
    """
    Create and return (model_dir, results_dir, plots_dir) under base_dir.
    Structure:
        output/
          models/
          results/
          plots/
    """
    model_dir = os.path.join(base_dir, "models")
    results_dir = os.path.join(base_dir, "results")
    plots_dir = os.path.join(base_dir, "plots")

    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    return model_dir, results_dir, plots_dir


# ---------------------------------------------------------------------
# NaN Filter Function
# ---------------------------------------------------------------------
def filter_nans_from_posteriors(posteriors_dict, verbose=True):
    """
    Filter NaN/Inf from posteriors before metrics.
    Includes NaN percentage monitoring to diagnose numerical issues.
    """
    posteriors_cleaned = {}

    for dataset_name, samples in posteriors_dict.items():
        samples_clean = np.array(samples, copy=True)
        nan_mask = np.isnan(samples_clean)
        inf_mask = np.isinf(samples_clean)
        nan_count = nan_mask.sum()
        inf_count = inf_mask.sum()

        # Calculate NaN percentage
        nan_percentage = (nan_count / samples_clean.size) * 100

        if nan_count > 0 or inf_count > 0:
            if verbose:
                print(f"\n[NAN-CHECK] {dataset_name}:")
                print(f"  Total NaN values: {nan_count}")
                print(f"  Total Inf values: {inf_count}")

                # Share of NaN values
                if nan_percentage > 5:
                    print(f"  WARNING: {nan_percentage:.2f}% of the samples are NaN;")
                    print(f"     this suggests numerical instability (check the parameter bounds)")
                elif nan_percentage > 1:
                    print(f"  {nan_percentage:.2f}% NaN (can occur for extreme phi values); replaced below")
                else:
                    print(f"  {nan_percentage:.4f}% NaN")

            n_params = samples_clean.shape[-1]
            for p_idx in range(n_params):
                param_data = samples_clean[:, :, p_idx]
                param_nan = np.isnan(param_data).sum()
                param_inf = np.isinf(param_data).sum()

                if param_nan > 0 or param_inf > 0:
                    if verbose:
                        print(f"  Parameter {p_idx}: {param_nan} NaNs, {param_inf} Infs")

                    valid_mask = ~(np.isnan(param_data) | np.isinf(param_data))
                    valid_values = param_data[valid_mask]

                    if len(valid_values) > 0:
                        replacement = np.median(valid_values)
                        param_data[~valid_mask] = replacement
                        if verbose:
                            print(f"    -> replaced with the median, {replacement:.6f}")
                    else:
                        param_data[~valid_mask] = 0.0
                        if verbose:
                            print(f"    -> no valid values; set to 0.0")
        else:
            if verbose:
                print(f"[NAN-CHECK] {dataset_name}: no NaN/Inf values")

        posteriors_cleaned[dataset_name] = samples_clean

    return posteriors_cleaned

# ---------------------------------------------------------------------
# 1. Save trained BF2 model
# ---------------------------------------------------------------------
def save_model(approximator, model_dir, model_name="Yan_BF2"):
    """
    Save the trained ContinuousApproximator as a .keras file.
    """
    os.makedirs(model_dir, exist_ok=True)
    out_path = os.path.join(model_dir, f"{model_name}.keras")
    approximator.save(out_path)
    print(f"[SAVE] Model saved -> {out_path}")
    return out_path


# ---------------------------------------------------------------------
# 2. Save training loss curve
# ---------------------------------------------------------------------
def save_training_loss(history, plots_dir, drop_first=5000, ma_window=100):
    """
    Save:
      i) raw loss values
      ii) original BayesFlow loss plot
      iii) moving-average plot (with accurate x-axis)
    """

    os.makedirs(plots_dir, exist_ok=True)

    # i) Save raw losses
    losses = np.array(history.history["loss"])
    raw_loss_path = os.path.join(plots_dir, "raw_losses.npy")
    np.save(raw_loss_path, losses)
    print(f"[SAVE] Raw loss values -> {raw_loss_path}")

    # ii) Original BayesFlow loss plot
    fig = bf.diagnostics.plots.loss(history=history)
    out_path = os.path.join(plots_dir, "training_loss.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[SAVE] Original training loss plot -> {out_path}")

    # iii) Moving Average (if enough data)

    required_len = drop_first + ma_window

    if len(losses) > required_len:

        # Trim early values
        trimmed = losses[drop_first:]

        # Compute moving average
        kernel = np.ones(ma_window) / ma_window
        moving_avg = np.convolve(trimmed, kernel, mode="valid")
        start_iter = drop_first + (ma_window - 1)
        x_vals = np.arange(start_iter, start_iter + len(moving_avg))

        # Plot
        plt.figure(figsize=(10, 5))
        plt.plot(x_vals, moving_avg, label=f"Moving Avg (window={ma_window})")
        plt.title(f"Smoothed Training Loss (after discarding first {drop_first})")
        plt.xlabel("Iteration")
        plt.ylabel("Loss")
        plt.legend()

        ma_plot_path = os.path.join(plots_dir, "training_loss_moving_avg.png")
        plt.savefig(ma_plot_path, dpi=300)
        plt.close()
        print(f"[SAVE] Moving-average smoothed loss plot -> {ma_plot_path}")

        # Save smoothed values
        ma_values_path = os.path.join(plots_dir, "smoothed_losses.npy")
        np.save(ma_values_path, moving_avg)
        print(f"[SAVE] Smoothed loss values -> {ma_values_path}")

    else:
        print(f"[SKIP] Not enough data to compute moving average. "
              f"Need > {required_len}, got {len(losses)}.")
        ma_plot_path = None
        ma_values_path = None

    return {
        "raw_loss_file": raw_loss_path,
        "original_plot": out_path,
        "smoothed_plot": ma_plot_path,
        "smoothed_values": ma_values_path,
    }


# ---------------------------------------------------------------------
# 3. Test data with a random number of replicates
# ---------------------------------------------------------------------

def simulate_randomR(simulator, n_test, config_file=None, train_only_dl_du=False, batch_size=100):
    """
    Generate test data with a random number of replicates, in batches to limit memory use.

    Supports 3 modes:
    - Yan full (10 params)
    - Yan du/dl only (2 params)
    - GP (4 params)
    """

    print(f"[SIMULATE] Generating {n_test} test samples in batches of {batch_size}...")

    model_type = config_file["model_config"]["model_type"]

    # =====================================================================
    # MODE 1: GP model (4 parameters)
    # =====================================================================
    if model_type == 'gp':
        print(f"[SIMULATE] Mode: GP (phi1, phi2, phi12, rho12)")

        bounds_list = config_file["model_config"]["bounds_list"]
        GRID_SIZE = config_file["simulation_config"]["GRID_SIZE"]
        MIN_nr_reps = config_file["simulation_config"]["MIN_nr_replicates"]
        MAX_nr_reps = config_file["simulation_config"]["MAX_nr_replicates"]

        # Extract GP bounds
        gp_bounds_tuple = tuple(
            tuple(v) if isinstance(v, list) else v
            for _, v in bounds_list[:3]
        )

        # Generate in batches
        all_params = []
        all_Xrand = []

        key = jax.random.PRNGKey(42)

        for i in range(0, n_test, batch_size):
            batch_n = min(batch_size, n_test - i)
            batch_num = (i // batch_size) + 1
            total_batches = (n_test - 1) // batch_size + 1

            print(f"[SIMULATE] Batch {batch_num}/{total_batches}: Generating {batch_n} samples...")

            # Generate keys
            key, subkey = jax.random.split(key)
            batch_keys = jax.random.split(subkey, batch_n)

            # Sample GP parameters (constrained space)
            batch_params = np.array(
                vectorized_sample_prior_gp(batch_keys, gp_bounds_tuple)
            )  # Shape: (batch_n, 4)

            # Generate X using GP simulator
            batch_X = np.array(
                gp_simulator(
                    jnp.array(batch_params),
                    batch_keys,
                    GRID_SIZE,
                    MIN_nr_reps,
                    MAX_nr_reps
                )
            )

            all_params.append(batch_params)
            all_Xrand.append(batch_X)

            print(f"[SIMULATE] Batch {batch_num}/{total_batches} done | X shape: {batch_X.shape}")

        # Concatenate all batches
        true_params_gp = np.vstack(all_params)  # (n_test, 4) constrained
        Xrand = np.vstack(all_Xrand)

        print(f"[SIMULATE] All batches done")
        print(f"[SIMULATE] true_params_gp: {true_params_gp.shape}")
        print(f"[SIMULATE] Xrand: {Xrand.shape}")

        return true_params_gp, Xrand, true_params_gp

    # =====================================================================
    # MODE 2: Yan model - du/dl only
    # =====================================================================
    elif train_only_dl_du and config_file is not None:
        print(f"[SIMULATE] Mode: Yan (du, dl only)")

        bounds_list = config_file["model_config"]["bounds_list"]
        bounds_tuple = tuple(tuple(v) if isinstance(v, list) else v for _, v in bounds_list)

        GRID_SIZE = config_file["simulation_config"]["GRID_SIZE"]
        MIN_nr_reps = config_file["simulation_config"]["MIN_nr_replicates"]
        MAX_nr_reps = config_file["simulation_config"]["MAX_nr_replicates"]

        # Generate in batches
        all_params_full = []
        all_params_subset = []
        all_Xrand = []

        key = jax.random.PRNGKey(42)

        for i in range(0, n_test, batch_size):
            batch_n = min(batch_size, n_test - i)
            batch_num = (i // batch_size) + 1
            total_batches = (n_test - 1) // batch_size + 1

            print(f"[SIMULATE] Batch {batch_num}/{total_batches}: Generating {batch_n} samples...")

            key, subkey = jax.random.split(key)
            batch_keys = jax.random.split(subkey, batch_n)

            # Sample full 10 parameters (constrained)
            batch_params_full = np.array(
                vectorized_sample_prior(batch_keys, bounds_tuple)
            )

            # Generate X using Yan simulator
            batch_X = np.array(
                yan_simulator(
                    jnp.array(batch_params_full),
                    batch_keys,
                    GRID_SIZE,
                    MIN_nr_reps,
                    MAX_nr_reps
                )
            )

            # Extract du, dl (indices 4, 5)
            batch_params_subset = batch_params_full[:, 4:6]

            all_params_full.append(batch_params_full)
            all_params_subset.append(batch_params_subset)
            all_Xrand.append(batch_X)

            print(f"[SIMULATE] Batch {batch_num}/{total_batches} complete")

        true_params_full = np.vstack(all_params_full)
        true_params_subset = np.vstack(all_params_subset)
        Xrand = np.vstack(all_Xrand)

        print(f"[SIMULATE] All batches done")
        print(f"[SIMULATE] true_params_subset (du, dl): {true_params_subset.shape}")
        print(f"[SIMULATE] true_params_full: {true_params_full.shape}")

        return true_params_subset, Xrand, true_params_full

    # =====================================================================
    # MODE 3: Yan model - all parameters or from simulator
    # =====================================================================
    else:
        print(f"[SIMULATE] Mode: all parameters (from simulator)")

        all_theta = []
        all_X = []

        for i in range(0, n_test, batch_size):
            batch_n = min(batch_size, n_test - i)
            batch_num = (i // batch_size) + 1
            total_batches = (n_test - 1) // batch_size + 1

            print(f"[SIMULATE] Batch {batch_num}/{total_batches}: Generating {batch_n} samples...")

            sim_data = simulator.sample(batch_n)
            batch_theta = np.array(sim_data["theta"])
            batch_X = np.array(sim_data["x"])

            all_theta.append(batch_theta)
            all_X.append(batch_X)

            print(f"[SIMULATE] Batch {batch_num}/{total_batches} complete")

        true_params = np.vstack(all_theta)
        Xrand = np.vstack(all_X)

        print(f"[SIMULATE] All batches done")
        print(f"[SIMULATE] true_params: {true_params.shape}")

        return true_params, Xrand, true_params

# ---------------------------------------------------------------------
# 4. Test data with a fixed number of replicates R
# ---------------------------------------------------------------------

def simulate_fixed_R_datasets(true_params, GRID_SIZE, MAX_nr_replicates, R_values,
                               model_type='yan', batch_size=50):
    """
    Generate test data with exactly R replicates for each R in R_values.

    Parameters
    ----------
    model_type : str
        'yan' or 'gp' - determines which simulator to use
    """

    n_test = true_params.shape[0]
    datasets = {}

    # Choose simulator based on model type
    if model_type == 'gp':
        simulator_func = gp_simulator
        print(f"[SIM] Using GP simulator for fixed-R datasets")
    else:
        simulator_func = yan_simulator
        print(f"[SIM] Using Yan simulator for fixed-R datasets")

    for R in R_values:
        print(f"[SIM] Simulating fixed-R data for R = {R} (batched, batch_size={batch_size})...")

        # Smaller batches for larger R (memory)
        adaptive_batch_size = batch_size
        if R >= 2500:
            adaptive_batch_size = min(batch_size, 20)
        elif R >= 2000:
            adaptive_batch_size = min(batch_size, 30)
        elif R >= 1500:
            adaptive_batch_size = min(batch_size, 50)

        print(f"[SIM]   Using adaptive batch_size = {adaptive_batch_size} for R = {R}")

        # Prepare output array
        X_all = np.zeros(
            (n_test, GRID_SIZE, GRID_SIZE, 2 * MAX_nr_replicates),
            dtype=np.float32,
        )

        # Process in batches
        key = jax.random.PRNGKey(12345 + R)

        for i in range(0, n_test, adaptive_batch_size):
            batch_end = min(i + adaptive_batch_size, n_test)
            batch_n = batch_end - i
            batch_num = (i // adaptive_batch_size) + 1
            total_batches = (n_test - 1) // adaptive_batch_size + 1

            # Get batch of parameters
            batch_params = jnp.array(true_params[i:batch_end])

            # Generate keys
            key, subkey = jax.random.split(key)
            batch_keys = jax.random.split(subkey, batch_n)

            # Simulate using appropriate simulator
            X_batch = simulator_func(
                batch_params,
                batch_keys,
                GRID_SIZE,
                R,
                R
            )
            X_batch = np.array(X_batch, dtype=np.float32)

            # Store in output array (with padding if needed)
            if R < MAX_nr_replicates:
                X_all[i:batch_end, ..., :2*R] = X_batch
            else:
                X_all[i:batch_end] = X_batch[..., :2*MAX_nr_replicates]

            if batch_num % 5 == 0 or batch_num == total_batches:
                print(f"[SIM]   Batch {batch_num}/{total_batches} complete")

            del X_batch, batch_params, batch_keys
            import gc
            gc.collect()

        print(f"[SIM] X{R} shape: {X_all.shape}")
        datasets[f"X{R}"] = X_all

    return datasets

# ---------------------------------------------------------------------
# 5. Wrap numpy arrays as BF2 conditions dict
# ---------------------------------------------------------------------
def to_bayesflow_dict(x_array):
    """
    Convert raw numpy arrays into a dict compatible with the adapter used in training.
    The adapter did: rename("x", "summary_variables"), so here we use key "summary_variables".
    """
    return {"summary_variables": x_array.astype(np.float64)}


# ---------------------------------------------------------------------
# 6. Posterior sampling
# ---------------------------------------------------------------------
def sample_posteriors(approximator, datasets_dict, n_post, batch_size=20):

    posteriors = {}

    for name, data in datasets_dict.items():
        print(f"[POST] Sampling posteriors for {name}...")

        n_test = data.shape[0]
        results = []

        for i in range(0, n_test, batch_size):
            batch = data[i:i+batch_size]
            cond = to_bayesflow_dict(batch)
            samples = approximator.sample(num_samples=n_post, conditions=cond)["theta"]
            results.append(samples)

        posteriors[name] = np.vstack(results)
        print(f"[POST] {name}: posterior shape {posteriors[name].shape}")

    return posteriors


# ---------------------------------------------------------------------
# 7. Save posteriors and true parameters
# ---------------------------------------------------------------------
def save_posteriors_and_data(posteriors, true_params, Xrand,
                             results_dir, R_datasets=None):
    """
    Save true_params, Xrand, fixed-R datasets, and their posterior samples.
    """
    os.makedirs(results_dir, exist_ok=True)

    np.save(os.path.join(results_dir, "true_params.npy"), true_params)
    np.save(os.path.join(results_dir, "Xrand.npy"), Xrand)
    print(f"[SAVE] true_params.npy and Xrand.npy in {results_dir}")

    if R_datasets is not None:
        for name, arr in R_datasets.items():
            np.save(os.path.join(results_dir, f"{name}.npy"), arr)
            print(f"[SAVE] {name}.npy")

    for name, samples in posteriors.items():
        np.save(os.path.join(results_dir, f"post_{name}.npy"), samples)
        print(f"[SAVE] post_{name}.npy")

# ---------------------------------------------------------------------
# 8. Save the config_file
# ---------------------------------------------------------------------
def save_config(config_dict, save_dir):
    """
    Save the *dictionary* config as YAML for reproducibility.
    """
    os.makedirs(save_dir, exist_ok=True)
    out_path = os.path.join(save_dir, "used_config.yaml")

    with open(out_path, "w") as f:
        yaml.safe_dump(config_dict, f, sort_keys=False)

    print(f"[SAVE] Config saved -> {out_path}")
    return out_path

# ---------------------------------------------------------------------
# 9. Compute validation loss for each dataset (in batches)
# ---------------------------------------------------------------------
def compute_validation_losses(approximator, true_params, datasets_dict, batch_size=20):
    """
    Compute mean negative log probability (loss) for each dataset.
    Uses batching to avoid OOM errors.
    Lower loss = better fit.
    """
    losses = {}

    for name, data in datasets_dict.items():
        print(f"[LOSS] Computing loss for {name}...")

        n_test = data.shape[0]
        all_log_probs = []

        # Process in batches to avoid OOM
        for i in range(0, n_test, batch_size):
            batch_data = data[i:i+batch_size]
            batch_params = true_params[i:i+batch_size]

            # Combine theta and x in one dict
            combined_data = {
                "theta": batch_params,
                "summary_variables": batch_data
            }

            # Compute log prob for this batch
            log_probs = approximator.log_prob(data=combined_data)
            all_log_probs.append(log_probs)

        # Combine all batches and compute mean loss
        all_log_probs = np.concatenate(all_log_probs)
        mean_loss = -np.mean(all_log_probs)

        losses[name] = float(mean_loss)
        print(f"[LOSS] {name}: {mean_loss:.4f}")

    return losses

# ---------------------------------------------------------------------
# 10. Compute MSE and MAE for point estimators
# ---------------------------------------------------------------------
def compute_point_estimator_metrics(posteriors, true_params, param_names=None):
    """
    Compute MSE and MAE for posterior means and medians.

    Parameters
    ----------
    posteriors : dict
        Dictionary: key -> posterior samples (shape: [N_test, N_samples, P])
    true_params : np.ndarray
        Array of shape [N_test, P] with true parameter values (constrained space)
    param_names : list of str, optional
        Parameter names for reporting

    Returns
    -------
    metrics_dict : dict
        Dictionary with structure:
        {
            dataset_name: {
                param_name: {
                    'mse_mean': float,
                    'mae_mean': float,
                    'mse_median': float,
                    'mae_median': float
                }
            }
        }
    """

    if param_names is None:
        P = posteriors[list(posteriors.keys())[0]].shape[-1]
        param_names = [f"param{i+1}" for i in range(P)]

    metrics = {}

    for dataset_name, samples in posteriors.items():
        print(f"[METRICS] Computing metrics for {dataset_name}...")

        metrics[dataset_name] = {}

        # samples shape: (n_test, n_post, P)
        # Compute posterior means and medians
        posterior_means = np.mean(samples, axis=1)  # (n_test, P)
        posterior_medians = np.median(samples, axis=1)  # (n_test, P)

        # Compute metrics for each parameter
        for p_idx, p_name in enumerate(param_names):
            true_vals = true_params[:, p_idx]
            pred_mean = posterior_means[:, p_idx]
            pred_median = posterior_medians[:, p_idx]

            # MSE and MAE for mean estimator
            mse_mean = np.mean((pred_mean - true_vals) ** 2)
            mae_mean = np.mean(np.abs(pred_mean - true_vals))

            # MSE and MAE for median estimator
            mse_median = np.mean((pred_median - true_vals) ** 2)
            mae_median = np.mean(np.abs(pred_median - true_vals))

            metrics[dataset_name][p_name] = {
                'mse_mean': float(mse_mean),
                'mae_mean': float(mae_mean),
                'mse_median': float(mse_median),
                'mae_median': float(mae_median)
            }

            print(f"  {p_name}: MSE(mean)={mse_mean:.6f}, MAE(mean)={mae_mean:.6f}, "
                  f"MSE(median)={mse_median:.6f}, MAE(median)={mae_median:.6f}")

    return metrics


# ---------------------------------------------------------------------
# 11. Save metrics to file
# ---------------------------------------------------------------------
def save_metrics(metrics, results_dir):
    """
    Save metrics dictionary to both YAML and NPY formats.
    """
    os.makedirs(results_dir, exist_ok=True)

    # Save as YAML (human-readable)
    yaml_path = os.path.join(results_dir, "point_estimator_metrics.yaml")
    with open(yaml_path, 'w') as f:
        yaml.safe_dump(metrics, f, sort_keys=False)
    print(f"[SAVE] Metrics saved -> {yaml_path}")

    # Save as NPY (for easy loading in Python)
    npy_path = os.path.join(results_dir, "point_estimator_metrics.npy")
    np.save(npy_path, metrics, allow_pickle=True)
    print(f"[SAVE] Metrics saved -> {npy_path}")

    return yaml_path, npy_path

# ---------------------------------------------------------------------
# 12. Full evaluation
# ---------------------------------------------------------------------

def run_full_evaluation(
    approximator,
    simulator,
    config_file,
    base_output_dir="output",
    history=None,
    R_values=(250, 300, 350, 400),
    n_test=1000,
    n_post=1000,
    save_posteriors=False,
    plot_posteriors=True,
):

    save_dir = os.path.join(base_output_dir, "results")
    os.makedirs(save_dir, exist_ok=True)

    save_config(config_file, save_dir)

    print("\n==============================")
    print("   Starting evaluation")
    print("==============================\n")

    model_type = config_file["model_config"]["model_type"]
    train_only_dl_du = config_file.get('train_only_dl_du', False)

    model_dir, results_dir, plots_dir = get_output_dirs(base_output_dir)

    sim_cfg = config_file["simulation_config"]
    GRID_SIZE = sim_cfg["GRID_SIZE"]
    MAX_nr_reps = sim_cfg["MAX_nr_replicates"]

    # Extract bounds from config
    bounds_list = config_file["model_config"]["bounds_list"]
    bounds_tuple = tuple(tuple(v) if isinstance(v, list) else v for _, v in bounds_list)

    # Save model
    save_model(approximator, model_dir, model_name=model_type)

    # Save training loss
    if history is not None:
        save_training_loss(history, plots_dir)

    # =====================================================================
    # Test data with a random number of replicates
    # =====================================================================
    if model_type == 'gp':
        print("[EVAL] Model type: GP (4 parameters)")
        true_params_gp, Xrand, _ = simulate_randomR(
            simulator, n_test, config_file=config_file
        )
        # true_params_gp: (n_test, 4) constrained
        # Xrand: (n_test, G, G, 2*MAX)
        true_params_full = true_params_gp  # For fixed-R simulation

    elif train_only_dl_du:
        print("[EVAL] Model type: Yan (du, dl only)")
        true_params_subset, Xrand, true_params_full = simulate_randomR(
            simulator, n_test, config_file=config_file, train_only_dl_du=True
        )

    else:
        print("[EVAL] Model type: Yan (all 10 parameters)")
        true_params_trans, Xrand, _ = simulate_randomR(simulator, n_test, config_file=config_file)

        # Back-transform to constrained space
        true_params_full = np.array(
            vmapped_unconstrained_to_constrained_yan(
                jnp.array(true_params_trans),
                bounds_tuple
            )
        )

    # =====================================================================
    # Test data with fixed numbers of replicates
    # =====================================================================
    print("[SIM] Generating Fixed-R datasets")
    R_datasets = simulate_fixed_R_datasets(
        true_params_full, GRID_SIZE, MAX_nr_reps, R_values,
        model_type=model_type,
        batch_size=30
    )

    # Collect all datasets
    all_datasets = {"Xrand": Xrand}
    all_datasets.update(R_datasets)

    # =====================================================================
    # Validation losses (true parameters in the unconstrained space)
    # =====================================================================
    print("\n[LOSS] Computing validation losses...")

    if model_type == 'gp':
        # GP: transform to unconstrained
        true_params_for_loss = np.array(
            vmapped_constrained_to_unconstrained_gp(
                jnp.array(true_params_gp),
                bounds_tuple
            )
        )
    elif train_only_dl_du:
        true_params_for_loss = np.array(
            vmapped_constrained_to_unconstrained_du_dl(
                jnp.array(true_params_subset),
                bounds_tuple
            )
        )
    else:
        true_params_for_loss = true_params_trans

    val_losses = compute_validation_losses(
        approximator,
        true_params_for_loss,
        all_datasets,
        batch_size=20
    )

    loss_path = os.path.join(results_dir, "validation_losses.npy")
    np.save(loss_path, val_losses)
    print(f"[SAVE] Validation losses -> {loss_path}")

    # =====================================================================
    # Posterior sampling
    # =====================================================================
    posteriors = sample_posteriors(approximator, all_datasets, n_post=n_post)

    # =====================================================================
    # Back-transform the posterior samples to the constrained space
    # =====================================================================
    print("[TRANSFORM] Starting vectorized back-transformation...")
    posteriors_bt = {}

    for name, samples in posteriors.items():
        print(f"[TRANSFORM] Back-transforming {name}...")

        shp = samples.shape
        flat = samples.reshape(-1, shp[-1])

        if model_type == 'gp':
            # GP: 4 parameters
            flat_bt = vmapped_unconstrained_to_constrained_gp(
                jnp.array(flat),
                bounds_tuple
            )
        elif train_only_dl_du:
            # Yan du/dl: 2 parameters
            flat_bt = vmapped_unconstrained_to_constrained_du_dl(
                jnp.array(flat),
                bounds_tuple
            )
        else:
            # Yan full: 10 parameters
            flat_bt = vmapped_unconstrained_to_constrained_yan(
                jnp.array(flat),
                bounds_tuple
            )

        posteriors_bt[name] = np.array(flat_bt).reshape(shp)
        print(f"[TRANSFORM] {name} completed: {posteriors_bt[name].shape}")

    # =====================================================================
    # Parameter names
    # =====================================================================
    param_names = config_file["model_config"]["parameter_names"]

    if model_type == 'gp':
        param_names = param_names[0:4]  # ['phi1', 'phi2', 'phi12', 'rho12']
        true_params_for_plot = true_params_gp
    elif train_only_dl_du:
        param_names = [param_names[4], param_names[5]]  # ['du', 'dl']
        true_params_for_plot = true_params_subset
    else:
        true_params_for_plot = true_params_full

    # =====================================================================
    # Replace NaN/Inf values before computing the metrics
    # =====================================================================
    print("\n[NAN-FILTER] Detecting and removing NaN/Inf values...")
    posteriors_bt = filter_nans_from_posteriors(posteriors_bt, verbose=True)


    # =====================================================================
    # Point-estimate metrics, diagnostics and plots
    # =====================================================================
    print("\n[METRICS] Computing point estimator metrics...")
    metrics = compute_point_estimator_metrics(
        posteriors=posteriors_bt,
        true_params=true_params_for_plot,
        param_names=param_names
    )

    save_metrics(metrics, results_dir)

    if save_posteriors:
        save_posteriors_and_data(
            posteriors=posteriors_bt,
            true_params=true_params_for_plot,
            Xrand=Xrand,
            results_dir=results_dir,
            R_datasets=R_datasets,
        )

    # BayesFlow diagnostics
    print("\n[BF-DIAG] Creating BayesFlow default diagnostic plots...")

    if 'Xrand' in posteriors_bt:
        create_bayesflow_diagnostics(
            posteriors_bt=posteriors_bt['Xrand'],
            true_params=true_params_for_plot,
            param_names=param_names,
            plots_dir=plots_dir,
            dataset_name='Xrand'
        )

    if len(R_values) > 0:
        highest_R = R_values[-1]
        highest_R_name = f'X{highest_R}'

        if highest_R_name in posteriors_bt:
            create_bayesflow_diagnostics(
                posteriors_bt=posteriors_bt[highest_R_name],
                true_params=true_params_for_plot,
                param_names=param_names,
                plots_dir=plots_dir,
                dataset_name=highest_R_name
            )

    print("[BF-DIAG] BayesFlow diagnostics done\n")

    if plot_posteriors:
        plot_all_posteriors(
            posteriors=posteriors_bt,
            true_params=true_params_for_plot,
            save_dir=plots_dir,
            param_names=param_names,
            max_points=100,
        )

    print("\n[EVAL] Full evaluation completed.\n")
