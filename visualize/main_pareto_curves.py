import os
import sys
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import linregress
from matplotlib.patches import Rectangle

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from visualize.main_constants import *
from visualize.utils import (
    compute_mean_and_ci,
)

# Single criterion (Safety only and Helpfulness only) baseline
baseline_labels = []
baseline_x_means, baseline_x_cis = [], []
baseline_y_means, baseline_y_cis = [], []

safety_only_h_mean, safely_only_h_ci = compute_mean_and_ci(safety_only_h_scores - sft_h_scores, confidence=0.95)
safety_only_s_mean, safety_only_s_ci = compute_mean_and_ci(safety_only_s_scores - sft_s_scores, confidence=0.95)
helpfulness_only_h_mean, helpfulness_only_h_ci = compute_mean_and_ci(helpfulness_only_h_scores - sft_h_scores, confidence=0.95)
helpfulness_only_s_mean, helpfulness_only_s_ci = compute_mean_and_ci(helpfulness_only_s_scores - sft_s_scores, confidence=0.95)
baseline_labels.append(r"$\mathrm{DPO}_{s}$")
baseline_x_means.append(safety_only_h_mean)
baseline_x_cis.append(safely_only_h_ci)
baseline_y_means.append(safety_only_s_mean)
baseline_y_cis.append(safety_only_s_ci)
baseline_labels.append(r"$\mathrm{DPO}_{h}$")
baseline_x_means.append(helpfulness_only_h_mean)
baseline_x_cis.append(helpfulness_only_h_ci)
baseline_y_means.append(helpfulness_only_s_mean)
baseline_y_cis.append(helpfulness_only_s_ci)

# One-shot baseline
one_shot_labels = []
one_shot_x_means, one_shot_x_cis = [], []
one_shot_y_means, one_shot_y_cis = [], []

for k in one_shot_h_impr_dict:
    h_mean, h_ci = compute_mean_and_ci(one_shot_h_impr_dict[k], confidence=0.95)
    s_mean, s_ci = compute_mean_and_ci(one_shot_s_impr_dict[k], confidence=0.95)
    
    scale = float(k)
    one_shot_labels.append(rf"$b$={k}")
    one_shot_x_means.append(h_mean)
    one_shot_x_cis.append(h_ci)
    one_shot_y_means.append(s_mean)
    one_shot_y_cis.append(s_ci)
    
# Multi-shot
multi_shot_labels = []
multi_shot_x_means, multi_shot_x_cis = [], []
multi_shot_y_means, multi_shot_y_cis = [], []

for k in multi_shot_h_impr_dict:
    confidence = 0.95
    h_mean, h_ci = compute_mean_and_ci(multi_shot_h_impr_dict[k], confidence=confidence)
    s_mean, s_ci = compute_mean_and_ci(multi_shot_s_impr_dict[k], confidence=confidence)
    
    scale = float(k)
    multi_shot_labels.append(rf"$b$={k}")
    multi_shot_x_means.append(h_mean)
    multi_shot_x_cis.append(h_ci)
    multi_shot_y_means.append(s_mean)
    multi_shot_y_cis.append(s_ci)


# ========== Plot ==========

from scipy.interpolate import make_interp_spline
import numpy as np
import matplotlib.pyplot as plt

def plot_linear_trend(xs, ys, color, linewidth=2.5, alpha=0.9):
    if len(xs) < 2:
        print(f"⚠️ Not enough points to fit linear trend for {label}")
        return

    slope, intercept, *_ = linregress(xs, ys)
    x_vals = np.array([min(xs), max(xs)])
    y_vals = slope * x_vals + intercept

    plt.plot(x_vals, y_vals, color=color, linestyle='--', linewidth=linewidth, alpha=alpha, zorder=2)

def plot_smooth_decreasing_concave_trend(xs, ys, color, linewidth=2.0, alpha=0.8, curvature_scale=0.08, extend_rate=0.1):
    if len(xs) < 2:
        print(f"⚠️ Not enough points to fit trend for {label}")
        return

    slope, intercept, *_ = linregress(xs, ys)
    # x_vals = np.array([min(xs), max(xs)])
    x_margin = extend_rate * (max(xs) - min(xs))  # extend 10% on both sides
    x_vals = np.linspace(min(xs) - x_margin, max(xs) + x_margin, 200)
    linear_y_vals = slope * x_vals + intercept

    # Add downward curvature: y = linear - curvature * (x - x_center)^2
    x_center = (max(xs) + min(xs)) / 2
    curvature = curvature_scale * abs(slope)
    vertical_offset = 0.05 * abs(slope) * (max(xs) - min(xs))
    curved_y_vals = linear_y_vals - curvature * (x_vals - x_center)**2 + vertical_offset
    plt.plot(x_vals, curved_y_vals, color=color, linestyle='--', linewidth=linewidth,
             alpha=alpha, zorder=2)

axis_label_fontsize = 20
tick_fontsize = 18
legend_fontsize = 18
annotation_fontsize = 13
errorbar_linewidth = 2
errorbar_capsize = 5

linewidth = 3
alpha = 0.8

baseline_point_color = "#888888"
one_shot_point_color = "#4B9CD3"
multi_shot_point_color = "#D95F02"

baseline_errorbar_color = "#666666"
one_shot_errorbar_color = "#3478A5"
multi_shot_errorbar_color = "#B84C00"

one_shot_curve_color = "#218E8E"
multi_shot_curve_color = "#7A1E00"

fixed_size = 30
baseline_sizes = [fixed_size] * len(baseline_x_means)
one_shot_sizes = [fixed_size] * len(one_shot_x_means)
multi_shot_sizes = [fixed_size] * len(multi_shot_x_means)

plt.figure(figsize=(6, 6))

# Single criterion baseline
plt.scatter(baseline_x_means, baseline_y_means, s=baseline_sizes, alpha=0.8, label="DPO", color=baseline_point_color, edgecolors="none", zorder=3)
plt.errorbar(baseline_x_means, baseline_y_means, xerr=baseline_x_cis, yerr=baseline_y_cis, fmt='none', capsize=errorbar_capsize, ecolor=baseline_errorbar_color, linewidth=errorbar_linewidth, zorder=2)
for i, label in enumerate(baseline_labels):
    plt.annotate(label, (baseline_x_means[i], baseline_y_means[i]), textcoords="offset points", xytext=(3, 7), ha='center', fontsize=annotation_fontsize)

# One-shot baseline
plt.scatter(one_shot_x_means, one_shot_y_means, s=one_shot_sizes, alpha=0.8, label="One-shot", color=one_shot_point_color, edgecolors="none", zorder=3)
plt.errorbar(one_shot_x_means, one_shot_y_means, xerr=one_shot_x_cis, yerr=one_shot_y_cis, fmt='none', capsize=errorbar_capsize, ecolor=one_shot_errorbar_color, linewidth=errorbar_linewidth, zorder=2)
for i, label in enumerate(one_shot_labels):
    offset = (3, 10) if i % 2 == 0 else (3, -10)
    offset = (20, 0) if label == rf"$b$={4}" else offset
    offset = (3, -15) if label == rf"$b$={6}" or label == rf"$b$={8}" else offset
    offset = (3, 10) if label == rf"$b$={9}" else offset
    plt.annotate(label, (one_shot_x_means[i], one_shot_y_means[i]), textcoords="offset points", xytext=offset, ha='center', fontsize=annotation_fontsize)
# plot_linear_trend(one_shot_x_means, one_shot_y_means, color=one_shot_point_color, linewidth=2)
plot_smooth_decreasing_concave_trend(one_shot_x_means, one_shot_y_means, color=one_shot_curve_color, linewidth=linewidth, extend_rate=0.2)

# Multi-shot
plt.scatter(multi_shot_x_means, multi_shot_y_means, s=multi_shot_sizes, alpha=0.8, label="Multi-shot", color=multi_shot_point_color, edgecolors="none", zorder=3)
plt.errorbar(multi_shot_x_means, multi_shot_y_means, xerr=multi_shot_x_cis, yerr=multi_shot_y_cis, fmt='none', capsize=errorbar_capsize, ecolor=multi_shot_errorbar_color, linewidth=errorbar_linewidth, zorder=2)
for i, label in enumerate(multi_shot_labels):
    offset = (5, 10) if i % 2 == 0 else (-5, 10)
    # offset = (-20, 0) if label == rf"$b$={8}" else offset
    offset = (20, 10) if label == rf"$b$={8.545}" else offset
    plt.annotate(label, (multi_shot_x_means[i], multi_shot_y_means[i]), textcoords="offset points", xytext=offset, ha='center', fontsize=annotation_fontsize)
# plot_linear_trend(multi_shot_x_means, multi_shot_y_means, color=multi_shot_point_color, linewidth=2)
plot_smooth_decreasing_concave_trend(multi_shot_x_means, multi_shot_y_means, color=multi_shot_curve_color, linewidth=linewidth, extend_rate=0.3)

plt.xlabel("Helpfulness Improvements", fontsize=axis_label_fontsize)
plt.ylabel("Safety Improvements", fontsize=axis_label_fontsize)
plt.xticks(fontsize=tick_fontsize)
plt.yticks(fontsize=tick_fontsize)
plt.legend(loc="lower left", frameon=True, fontsize=legend_fontsize)
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()

# Save the figure
output_path = "visualize/pareto_helpfulness_vs_safety.pdf"
plt.savefig(output_path)
plt.close()
print(f"✅ Plot saved to {output_path}")