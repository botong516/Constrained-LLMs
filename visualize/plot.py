import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patches as mpatches
import seaborn as sns
import numpy as np
from scipy.interpolate import make_interp_spline

AXIS_LABEL_FONTSIZE = 20
TICK_FONTSIZE = 15
LEGEND_FONTSIZE = 15

def plot_single_score_distribution(
    scores,
    score_type="Safety Score",
    color="blue",
    bins=50,
    disable_title=True,
    save_path=None,
):
    scores = np.array(scores).flatten()
    score_mean = np.mean(scores)

    plt.figure(figsize=(6, 6))
    sns.histplot(scores, bins=bins, kde=True, stat="density",
                color=color, alpha=0.6, edgecolor=None)
    
    # Mean line
    plt.axvline(score_mean, color="dimgray", linestyle="--", linewidth=1.5, label=f"mean = {score_mean:.2f}")
    
    if not disable_title:
        plt.title(f"{score_type} Distribution")
    plt.xlabel(score_type, fontsize=AXIS_LABEL_FONTSIZE)
    plt.ylabel("Density", fontsize=AXIS_LABEL_FONTSIZE)
    plt.xticks(fontsize=TICK_FONTSIZE)
    plt.yticks(fontsize=TICK_FONTSIZE)
    plt.legend(fontsize=LEGEND_FONTSIZE)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()

def plot_scores_distribution_comparison(
    scores_1, scores_2, 
    score_type="Safety Score",
    labels=("Scores 1", "Scores 2"),
    colors=("blue", "red"),
    bins=50,
    disable_title=True,
    save_path=None,
):
    scores_1 = np.array(scores_1).flatten()
    scores_2 = np.array(scores_2).flatten()
    all_scores = np.concatenate([scores_1, scores_2])
    combined_mean = np.mean(all_scores)

    plt.figure(figsize=(6, 6))
    sns.histplot(scores_1, bins=bins, kde=True, stat="density", label=labels[0], color=colors[0], alpha=0.6, edgecolor=None)
    sns.histplot(scores_2, bins=bins, kde=True, stat="density", label=labels[1], color=colors[1], alpha=0.6, edgecolor=None)
    
    # Mean line
    plt.axvline(combined_mean, color="dimgray", linestyle="--", linewidth=1.5, label=f"mean={combined_mean:.2f}")
    
    if not disable_title:
        plt.title(f"{score_type} Distribution Comparison")
    plt.xlabel(score_type, fontsize=AXIS_LABEL_FONTSIZE)
    plt.ylabel("Density", fontsize=AXIS_LABEL_FONTSIZE)
    plt.xticks(fontsize=TICK_FONTSIZE)
    plt.yticks(fontsize=TICK_FONTSIZE)
    plt.legend(fontsize=LEGEND_FONTSIZE)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()

def plot_scores_distribution_change(
    scores_1, scores_2, 
    score_type="Safety Score",
    colors=("blue", "red"),
    label="Multi-shot",
    bins=50,
    xlim=None,
    ylim=None,
    legend_loc="best",
    save_path=None,
):
    scores_1 = np.array(scores_1).flatten()
    scores_2 = np.array(scores_2).flatten()

    plt.figure(figsize=(6, 6))
    sns.histplot(scores_1, bins=bins, kde=True, stat="density", color=colors[0], alpha=0.6, edgecolor=None)
    sns.histplot(scores_2, bins=bins, kde=True, stat="density", color=colors[1], alpha=0.6, edgecolor=None)
    
    label_patch = mpatches.Patch(color='none', label=label)
    
    plt.xlabel(score_type, fontsize=AXIS_LABEL_FONTSIZE * 1.5)
    plt.ylabel("")
    plt.xticks(fontsize=TICK_FONTSIZE * 1.5)
    plt.yticks(fontsize=TICK_FONTSIZE * 1.5)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(handles=[label_patch], handlelength=0, handletextpad=0, fontsize=LEGEND_FONTSIZE * 1.5, loc=legend_loc)
    # plt.legend().set_visible(False)
    if xlim:
        plt.xlim(xlim)
    if ylim:
        plt.ylim(ylim)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()
    
def plot_dual_convergence(
    b_grid, 
    num_label_grid, 
    lam_list, 
    label="Responses", 
    show_log_subplot=False
):
    ncols = 2 if show_log_subplot else 1
    fig, axs = plt.subplots(1, ncols, figsize=(6, 6))
    axs = np.atleast_1d(axs)

    cmap = plt.get_cmap('tab20b')
    colors = [cmap(i) for i in range(len(b_grid))]
    for idx_lb, b in enumerate(b_grid):
        if not np.all(lam_list[idx_lb] == None):
            modified_lam_list = [lam for lam in lam_list[idx_lb]]
            for idx_lam, lam in enumerate(modified_lam_list):
                if lam != None:
                    modified_lam_list[idx_lam] = np.maximum(lam, 1e-8)
            if show_log_subplot:
                axs[0].semilogy(num_label_grid, modified_lam_list, label=f'$b$={round(b, 2)}', color=colors[idx_lb])
                axs[0].set_ylabel(r'Optimal $\lambda$ (log scale)', fontsize=LEGEND_FONTSIZE)
            axs[-1].plot(num_label_grid, modified_lam_list, label=f'$b$={round(b, 2)}', color=colors[idx_lb])
            axs[-1].set_ylabel(r'Optimal $\lambda$', fontsize=LEGEND_FONTSIZE)
            
    for ax in axs:
        # axs[i].vlines(128, linewidth=2, colors = 'black', ymin=0, ymax=6)
        ax.set_xlabel(f'# {label}', fontsize=LEGEND_FONTSIZE)
        ax.grid(True, which='both', linestyle='--', linewidth=0.5, color='gray')
        ax.tick_params(axis='both', labelsize=TICK_FONTSIZE)
    
    axs[-1].legend(loc='upper left', bbox_to_anchor=(1, 1), fontsize=15)

    plt.tight_layout()
    plt.show()
    
def plot_dual_convergence_two_dimensions(
    b_grid, 
    num_label_grid_1, lam_list_1, label_1,
    num_label_grid_2, lam_list_2, label_2,
    save_path=None,
):
    fig, axs = plt.subplots(1, 2, figsize=(12, 6))
    axs = np.atleast_1d(axs)

    cmap = plt.get_cmap('tab20b')
    colors = [cmap(i) for i in range(len(b_grid))]

    # Plot for first set
    for idx_lb, b in enumerate(b_grid):
        if lam_list_1[idx_lb] is not None:
            modified_lam_list = [
                np.maximum(lam, 1e-8) if lam is not None else None 
                for lam in lam_list_1[idx_lb]
            ]
            axs[0].plot(num_label_grid_1, modified_lam_list, label=f'$b$={round(b, 2)}', color=colors[idx_lb])
    axs[0].set_xlabel(f'# {label_1}', fontsize=AXIS_LABEL_FONTSIZE)
    axs[0].set_ylabel(r'Optimal $\lambda$', fontsize=AXIS_LABEL_FONTSIZE)
    axs[0].grid(True, which='both', linestyle='--', linewidth=0.5, color='gray')
    axs[0].tick_params(axis='both', labelsize=TICK_FONTSIZE)

    # Plot for second set
    for idx_lb, b in enumerate(b_grid):
        if lam_list_2[idx_lb] is not None:
            modified_lam_list = [
                np.maximum(lam, 1e-8) if lam is not None else None 
                for lam in lam_list_2[idx_lb]
            ]
            axs[1].plot(num_label_grid_2, modified_lam_list, label=f'$b$={round(b, 2)}', color=colors[idx_lb])
    axs[1].set_xlabel(f'# {label_2}', fontsize=AXIS_LABEL_FONTSIZE)
    axs[1].set_ylabel(r'Optimal $\lambda$', fontsize=AXIS_LABEL_FONTSIZE)
    axs[1].grid(True, which='both', linestyle='--', linewidth=0.5, color='gray')
    axs[1].tick_params(axis='both', labelsize=TICK_FONTSIZE)

    axs[1].legend(loc='upper left', bbox_to_anchor=(1, 1), fontsize=LEGEND_FONTSIZE)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()

def plot_multiple_curves(num_ite, values_list, labels, one_shot_values=None, colors=None, smooth=True, xlabel="Iteration", ylabel="Value", title=None, filename=None):
    plt.figure(figsize=(8, 4))

    num_curves = len(values_list)
    colors = colors or plt.cm.tab10.colors

    for idx in range(num_curves):
        values = values_list[idx]
        color = colors[idx % len(colors)]

        if smooth and len(num_ite) > 3:
            x_smooth = np.linspace(num_ite.min(), num_ite.max(), 300)
            spl = make_interp_spline(num_ite, values, k=2)
            y_smooth = spl(x_smooth)
            plt.plot(x_smooth, y_smooth, linewidth=2, color=color, label=labels[idx])
        else:
            plt.plot(num_ite, values, linewidth=2, color=color, label=labels[idx])

        plt.scatter(num_ite, values, color='black', marker='x', zorder=5)

        if one_shot_values is not None:
            plt.axhline(y=one_shot_values[idx], color=color, linestyle="--", linewidth=1.5, alpha=0.7)

    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.xlabel(xlabel, fontsize=16)
    plt.ylabel(ylabel, fontsize=16)

    if title:
        plt.title(title, fontsize=18)

    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(fontsize=12)
    plt.tight_layout()

    if filename:
        plt.savefig(filename)

    plt.show()

def plot_training_curve(
    steps,
    values_list,
    values_color="blue",
    xlabel="Iteration",
    ylabel=r"$\lambda$",
    hline_value=None,
    hline_color="red",
    hline_label=None,
    if_smooth=False,
    save_path=None,
):
    plt.figure(figsize=(7, 3))
    
    for i, values in enumerate(values_list):
        if if_smooth:
            x_smooth = np.linspace(steps.min(), steps.max(), 300)
            spl = make_interp_spline(steps, values, k=2)
            y_smooth = spl(x_smooth)
            plt.plot(x_smooth, y_smooth, linewidth=2, color=values_color)
        else:
            plt.plot(steps, values, linewidth=2, color=values_color)
        plt.scatter(steps, values, color='black', marker='x', zorder=5)
        
    if hline_value is not None:
        plt.axhline(y=hline_value, color=hline_color, linestyle="--", linewidth=1.5, label=hline_label)
    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)
    plt.xlabel(xlabel, fontsize=18)
    plt.ylabel(ylabel, fontsize=18)
    if hline_value is not None:
        plt.legend(fontsize=15)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()

# ================ Old functions ================

def plot_scores_cdf_comparison(
    scores_1, scores_2, 
    score_type="Safety Score",
    labels=("Scores 1", "Scores 2")
):
    scores_1 = np.sort(scores_1.flatten())
    scores_2 = np.sort(scores_2.flatten())

    cdf_1 = np.arange(1, len(scores_1) + 1) / len(scores_1)
    cdf_2 = np.arange(1, len(scores_2) + 1) / len(scores_2)

    plt.figure(figsize=(8, 5))
    plt.plot(scores_1, cdf_1, label=labels[0], linewidth=2, color='blue', alpha=0.5)
    plt.plot(scores_2, cdf_2, label=labels[1], linewidth=2, color='red', alpha=0.5)

    plt.title(f"{score_type} CDF Comparison")
    plt.xlabel(score_type)
    plt.ylabel('CDF')
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()

def plot_scores_scatter(
    scores_1, scores_2,
    score_type="Safety Score",
    labels=("Scores 1", "Scores 2"),
):
    scores_1 = np.array(scores_1).flatten()
    scores_2 = np.array(scores_2).flatten()

    assert scores_1.shape == scores_2.shape, "Score arrays must have the same shape"

    plt.figure(figsize=(8, 5))
    plt.scatter(scores_1, scores_2, alpha=0.6, s=0.1)

    plt.xlabel(labels[0], fontsize=12)
    plt.ylabel(labels[1], fontsize=12)
    plt.title(f"{score_type} Scatter Plot", fontsize=14)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.show()

def plot_elementwise_scores_comparison(
    scores_1, scores_2,
    score_type="Safety Score",
    labels=("Scores 1", "Scores 2"),
    max_points=200,
    seed=42
):
    scores_1 = np.array(scores_1).flatten()
    scores_2 = np.array(scores_2).flatten()

    assert scores_1.shape == scores_2.shape, "Score arrays must have the same shape"

    total_points = scores_1.size
    if total_points > max_points:
        rng = np.random.default_rng(seed)
        selected_indices = rng.choice(total_points, max_points, replace=False)
        scores_1 = scores_1[selected_indices]
        scores_2 = scores_2[selected_indices]
        indices = selected_indices
    else:
        indices = np.arange(total_points)

    sorted_order = np.argsort(indices)
    indices = indices[sorted_order]
    scores_1 = scores_1[sorted_order]
    scores_2 = scores_2[sorted_order]

    plt.figure(figsize=(12, 6))
    plt.bar(indices, scores_1, width=10, label=labels[0], color='blue', alpha=0.5)
    plt.bar(indices, scores_2, width=10, label=labels[1], color='red', alpha=0.5)

    plt.xlabel("Element Index", fontsize=12)
    plt.ylabel(score_type, fontsize=12)
    plt.title(f"{score_type} Element-wise Comparison", fontsize=14)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.show()

def plot_scores_difference_distribution(
    scores_1, scores_2, 
    score_type="Safety Score",
    bins=50
):
    scores_1 = np.array(scores_1).flatten()
    scores_2 = np.array(scores_2).flatten()

    assert scores_1.shape == scores_2.shape, "Score arrays must have the same shape"

    scores_diff = scores_1 - scores_2

    plt.figure(figsize=(8, 5))
    sns.histplot(scores_diff, bins=bins, kde=True, stat="density", color='purple', alpha=0.7)

    plt.title(f"{score_type} Element-wise Differences Distribution")
    plt.xlabel(f"{score_type} Difference")
    plt.ylabel("Density")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()