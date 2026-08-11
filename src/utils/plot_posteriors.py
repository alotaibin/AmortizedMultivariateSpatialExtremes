# -*- coding: utf-8 -*-
"""
Posterior plotting utilities for BayesFlow v2 – Yan & Huser model
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ===============================================================
# Core plotting function
# ===============================================================
def plot_all_posteriors(
        posteriors: dict,
        true_params: np.ndarray,
        save_dir: str,
        param_names=None,
        max_points=100
    ):
    """
    Generate and save:
        1) Combined posterior-vs-true plots for each parameter
        2) Individual posterior-vs-true plots for the random-R case
        3) Pair plot for phi12 vs rho12 (if both present)

    Parameters
    ----------
    posteriors : dict
        Dictionary:  key → posterior samples (shape: [N_test, N_samples, P])
        Example:
            {
                "X50": array([...]),
                "X80": array([...]),
                "X100": array([...]),
                "X150": array([...]),
                "Xrand": array([...]),
            }

    true_params : np.ndarray
        Array of shape [N_test, P]

    save_dir : str
        Folder where plots will be saved

    param_names : list of str
        Optional custom parameter names

    max_points : int
        Plot only the first 100 points for readability
    """

    os.makedirs(save_dir, exist_ok=True)

    if param_names is None:
        P = posteriors[list(posteriors.keys())[0]].shape[-1]
        param_names = [f"param{i+1}" for i in range(P)]

    # -----------------------------------------
    # Color palette
    # -----------------------------------------
    customblue = "#4C72B0"
    colors = ["#8FAFD6", "#91C9A2", "#E18F91", "#B4A9D3", "#4C72B0"]

    # -----------------------------------------
    # Helper: compute summary stats
    # -----------------------------------------
    def compute_stats(samples):
        means = np.mean(samples, axis=1)
        lower = np.percentile(samples, 2.5, axis=1)
        upper = np.percentile(samples, 97.5, axis=1)
        return means, lower, upper

    # ===============================================================
    # 1. Combined plots for all R-cases
    # ===============================================================
    for p_idx, p_name in enumerate(param_names):

        plt.figure(figsize=(8, 6))

        for color, (label, samples) in zip(colors, posteriors.items()):
            means, lower, upper = compute_stats(samples[:, :, p_idx])

            tp = true_params[:, p_idx][:max_points]
            mu = means[:max_points]
            lo = lower[:max_points]
            up = upper[:max_points]

            yerr = [mu - lo, up - mu]

            plt.errorbar(
                tp, mu, yerr=yerr,
                fmt='o',
                color=color,
                capsize=3,
                markersize=3,
                label=label
            )

        mn, mx = plt.gca().get_xlim()
        plt.plot([mn, mx], [mn, mx], color="#C44E52", linestyle='--', linewidth=1)

        plt.xlabel(f"True {p_name}", fontsize=12)
        plt.ylabel(f"Posterior mean {p_name}", fontsize=12)
        plt.title(f"Posterior Mean vs True ({p_name})", fontsize=13, color=customblue)
        plt.grid(True, linestyle=':', alpha=0.6)
        plt.legend()
        plt.tight_layout(pad=1.5)

        fname = os.path.join(save_dir, f"all_posteriors_{p_name}.png")
        plt.savefig(fname, dpi=300, bbox_inches="tight")
        plt.close()

        print(f" Saved combined plot for {p_name} → {fname}")

    # ===============================================================
    # 2. Individual plots for random-R
    # ===============================================================
    if "Xrand" in posteriors:
        post_rand = posteriors["Xrand"]

        for p_idx, p_name in enumerate(param_names):

            means, lower, upper = compute_stats(post_rand[:, :, p_idx])

            tp = true_params[:, p_idx][:max_points]
            mu = means[:max_points]
            lo = lower[:max_points]
            up = upper[:max_points]
            yerr = [mu - lo, up - mu]

            plt.figure(figsize=(8, 6))
            plt.errorbar(tp, mu, yerr=yerr,
                         fmt='o', color=customblue,
                         capsize=3, markersize=3)

            mn, mx = plt.gca().get_xlim()
            plt.plot([mn, mx], [mn, mx], color="#C44E52", linestyle='--', linewidth=1)

            plt.xlabel(f"True {p_name}", fontsize=12)
            plt.ylabel(f"Posterior mean {p_name}", fontsize=12)
            plt.title(f"Posterior vs True ({p_name}, R ~ uniform)", fontsize=13, color=customblue)
            plt.grid(True, linestyle=':', alpha=0.6)
            plt.tight_layout(pad=1.5)

            fname = os.path.join(save_dir, f"post_rand_{p_name}.png")
            plt.savefig(fname, dpi=300, bbox_inches="tight")
            plt.close()

            print(f" Saved individual random-R plot for {p_name} → {fname}")

    # ===============================================================
    # 3. Pair plot for phi12 vs rho12 (if both present)
    # ===============================================================
    try:
        phi12_idx = param_names.index('phi12')
        rho12_idx = param_names.index('rho12')
        phi1_idx = param_names.index('phi1')
        phi2_idx = param_names.index('phi2')
        
        print(f"\n Creating phi12-rho12 pair plots...")
        
        # For each dataset, create a pair plot
        for dataset_name, samples in posteriors.items():
            
            plt.figure(figsize=(8, 8))
            
            # Extract posterior means for phi12 and rho12
            phi12_means = np.mean(samples[:, :, phi12_idx], axis=1)[:max_points]
            rho12_means = np.mean(samples[:, :, rho12_idx], axis=1)[:max_points]
            
            # Extract true values
            phi12_true = true_params[:, phi12_idx][:max_points]
            rho12_true = true_params[:, rho12_idx][:max_points]
            
            # Scatter plot: posterior means
            plt.scatter(phi12_means, rho12_means, alpha=0.5, s=30, 
                       color=customblue, label='Posterior means', edgecolors='none', zorder=3)
            
            # Scatter plot: true values
            plt.scatter(phi12_true, rho12_true, alpha=0.7, s=50, 
                       color='#C44E52', marker='x', linewidths=2, label='True values', zorder=4)
            
            plt.xlabel('phi12', fontsize=13)
            plt.ylabel('rho12', fontsize=13)
            plt.title(f'Joint Distribution: phi12 vs rho12 ({dataset_name})', 
                     fontsize=14, color=customblue)
            plt.grid(True, linestyle=':', alpha=0.4)
            plt.legend(fontsize=11)
            plt.tight_layout()
            
            fname = os.path.join(save_dir, f"pairplot_phi12_rho12_{dataset_name}.png")
            plt.savefig(fname, dpi=300, bbox_inches="tight")
            plt.close()
            
            print(f" Saved pair plot for {dataset_name} → {fname}")
        
        # Combined plot with all datasets
        plt.figure(figsize=(10, 8))
        
        for color, (dataset_name, samples) in zip(colors, posteriors.items()):
            phi12_means = np.mean(samples[:, :, phi12_idx], axis=1)[:max_points]
            rho12_means = np.mean(samples[:, :, rho12_idx], axis=1)[:max_points]
            
            plt.scatter(phi12_means, rho12_means, alpha=0.5, s=25, 
                       color=color, label=dataset_name, edgecolors='none', zorder=3)
        
        # True values on top
        phi12_true = true_params[:, phi12_idx][:max_points]
        rho12_true = true_params[:, rho12_idx][:max_points]
        plt.scatter(phi12_true, rho12_true, alpha=0.7, s=60, 
                   color='black', marker='x', linewidths=2.5, label='True values', zorder=4)
        
        plt.xlabel('phi12', fontsize=14, fontweight='bold')
        plt.ylabel('rho12', fontsize=14, fontweight='bold')
        plt.title('Joint Distribution: phi12 vs rho12 (All Datasets)', 
                 fontsize=15, color=customblue, fontweight='bold')
        plt.grid(True, linestyle=':', alpha=0.4)
        plt.legend(fontsize=10, loc='best')
        plt.tight_layout()
        
        fname = os.path.join(save_dir, "pairplot_phi12_rho12_combined.png")
        plt.savefig(fname, dpi=300, bbox_inches="tight")
        plt.close()
        
        print(f" Saved combined pair plot → {fname}")
        
    except ValueError:
        print(" [SKIP] Required params (phi1, phi2, phi12, rho12) not all present, skipping pair plots")