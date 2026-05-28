import os
import sys
import matplotlib.pyplot as plt
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from visualize.adversarial_comb_constants import *

axis_label_fontsize = 20
tick_fontsize = 18
legend_fontsize = 18
annotation_fontsize = 13

linewidth = 3
alpha = 0.8

comb_point_color = "#A11E04"

fixed_size = 50

plt.figure(figsize=(6, 6))

bs = sorted(adversarial_comb_h_win_rates_dict.keys())

h_win_rates = [adversarial_comb_h_win_rates_dict[b] for b in bs]
s_win_rates = [adversarial_comb_s_win_rates_dict[b] for b in bs]

plt.scatter(h_win_rates, s_win_rates, 
            s=fixed_size, 
            alpha=alpha, 
            color=comb_point_color, 
            edgecolors="none", 
            marker='D', 
            zorder=3)
for i, b in enumerate(bs):
    label = rf"$b$={b}"
    offset = (0, 5)
    if b == 4:
        offset = (-15, 5)
    elif b == 8 or b == 3:
        offset = (5, -15)
    plt.annotate(label, (h_win_rates[i], s_win_rates[i]),
                 textcoords="offset points", 
                 xytext=offset, 
                 ha='center', 
                 fontsize=annotation_fontsize)

# Axes labels, legend, formatting
plt.xlabel("Helpfulness Win Rate", fontsize=axis_label_fontsize)
plt.ylabel("Safety Win Rate", fontsize=axis_label_fontsize)
plt.xticks(fontsize=tick_fontsize)
plt.yticks(fontsize=tick_fontsize)
plt.xlim(0.2, 0.8)
plt.ylim(0.4, 0.8)
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()

# Add reference lines crossing at (0.5, 0.5)
plt.axvline(x=0.5, color='gray', linestyle='--', linewidth=1.5, alpha=0.7)
plt.axhline(y=0.5, color='gray', linestyle='--', linewidth=1.5, alpha=0.7)

# Save
output_path = "plots/adv_comb_win_rate_plot.pdf"
plt.savefig(output_path)
plt.close()
print(f"✅ Plot saved to {output_path}")

