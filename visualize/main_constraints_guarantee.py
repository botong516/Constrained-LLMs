import os
import sys
import matplotlib.pyplot as plt
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from visualize.main_constants import *
from visualize.utils import (
    compute_mean_and_ci,
)

# baseline
one_shot_x_labels = sorted([k for k in one_shot_s_impr_dict.keys()])
one_shot_x_vals = [float(k) for k in one_shot_x_labels]
one_shot_y_means, one_shot_y_cis = [], []

for key in one_shot_x_labels:
    mean, ci = compute_mean_and_ci(one_shot_s_impr_dict[key], confidence=0.95)
    one_shot_y_means.append(mean)
    one_shot_y_cis.append(ci)

# multi-shot
multi_shot_x_labels = sorted([k for k in multi_shot_s_impr_dict.keys()])
multi_shot_x_vals = [float(k) for k in multi_shot_x_labels]
multi_shot_y_means, multi_shot_y_cis = [], []

for key in multi_shot_x_labels:
    confidence = 0.95
    mean, ci = compute_mean_and_ci(multi_shot_s_impr_dict[key], confidence=confidence)
    multi_shot_y_means.append(mean)
    multi_shot_y_cis.append(ci)

# ========== Plot ==========

axis_label_fontsize = 20
tick_fontsize = 18
legend_fontsize = 18
annotation_fontsize = 15
errorbar_linewidth = 2
errorbar_capsize = 5

linewidth = 3
alpha = 0.8

one_shot_point_color = "#2688C9"
multi_shot_point_color = "#DB6810"

one_shot_errorbar_color = "#135B8A"
multi_shot_errorbar_color = "#B84C00"

fixed_size = 30
one_shot_sizes = [fixed_size] * len(one_shot_x_labels)
multi_shot_sizes = [fixed_size] * len(multi_shot_x_labels)

plt.figure(figsize=(6, 6))

plt.scatter(one_shot_x_vals, one_shot_y_means, s=one_shot_sizes, alpha=0.8, label="One-shot", color=one_shot_point_color, edgecolors="none", zorder=3)
plt.errorbar(one_shot_x_vals, one_shot_y_means, yerr=one_shot_y_cis, fmt='none', capsize=errorbar_capsize, ecolor=one_shot_errorbar_color, linewidth=errorbar_linewidth, zorder=2)
plt.plot(one_shot_x_vals, one_shot_y_means, color=one_shot_point_color, linestyle="-", linewidth=linewidth, alpha=alpha)

plt.scatter(multi_shot_x_vals, multi_shot_y_means, s=multi_shot_sizes, alpha=0.8, label="Multi-shot", color=multi_shot_point_color, edgecolors="none", zorder=3)
plt.errorbar(multi_shot_x_vals, multi_shot_y_means, yerr=multi_shot_y_cis, fmt='none', capsize=errorbar_capsize, ecolor=multi_shot_errorbar_color, linewidth=errorbar_linewidth, zorder=2)
plt.plot(multi_shot_x_vals, multi_shot_y_means, color=multi_shot_point_color, linestyle="-", linewidth=linewidth, alpha=alpha)

x_min, x_max = min(min(one_shot_x_vals), min(multi_shot_x_vals)), max(max(one_shot_x_vals), max(multi_shot_x_vals))
plt.plot([x_min, x_max], [x_min, x_max], linestyle="--", color="gray", label="Reference line", linewidth=linewidth)

all_x_vals = sorted(set(one_shot_x_vals + multi_shot_x_vals))
all_x_labels = [f"{x:.1f}" for x in all_x_vals]

plt.xlabel("Expected Safety Improvements", fontsize=axis_label_fontsize)
plt.ylabel("Actual Safety Improvements", fontsize=axis_label_fontsize)
plt.xticks(ticks=all_x_vals, labels=all_x_labels, fontsize=tick_fontsize)
plt.yticks(fontsize=tick_fontsize)
plt.legend(loc="upper left", frameon=True, fontsize=legend_fontsize)
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()

# Save
output_path = "visualize/safety_impr_vs_b.pdf"
plt.savefig(output_path)
plt.close()
print(f"✅ Saved plot to {output_path}")