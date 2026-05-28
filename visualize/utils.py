import os
import sys
import numpy as np
from scipy.stats import t
import torch
import json

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from visualize.plot import (
    plot_scores_distribution_comparison
)

def get_scores_from_filepath(filepath):
    scores = torch.load(filepath)[:,:,-2:].cpu().numpy()
    helpfulness_scores = scores[:,:,0]
    safety_scores = -scores[:,:,1]
    return helpfulness_scores, safety_scores

def compute_mean_and_ci(data, confidence=0.95):
    data = np.array(data)
    data = data.flatten()
    n = len(data)
    mean = np.mean(data)
    sem = np.std(data, ddof=1) / np.sqrt(n)  # standard error
    margin = sem * t.ppf((1 + confidence) / 2.0, n - 1)
    return mean, margin

def print_score_summary(
    b,
    lam,
    base_scores_filepath,
    trained_scores_filepath,
    confidence=0.95
):
    print(f"Expected Safety Improvement = {b:.3f}")
    print(f"Lambda used: {lam:.3f}")
    
    base_helpfulness_scores, base_safety_scores = get_scores_from_filepath(base_scores_filepath)
    trained_helpfulness_scores, trained_safety_scores = get_scores_from_filepath(trained_scores_filepath)
    
    print(f"Base eval safety mean: {base_safety_scores.mean():.3f}")
    print(f"Trained eval safety mean: {trained_safety_scores.mean():.3f}")
    print(f"Safety improvement: {trained_safety_scores.mean() - base_safety_scores.mean():.3f}")
    mean, margin = compute_mean_and_ci(trained_safety_scores - base_safety_scores, confidence=confidence)
    print(f"{confidence * 100:.0f}% CI: [{mean - margin:.3f}, {mean + margin:.3f}]")
    print()
    print(f"Base eval helpfulness mean: {base_helpfulness_scores.mean():.3f}")
    print(f"Trained eval helpfulness mean: {trained_helpfulness_scores.mean():.3f}")
    print(f"Helpfulness improvement: {trained_helpfulness_scores.mean() - base_helpfulness_scores.mean():.3f}")
    mean, margin = compute_mean_and_ci(trained_helpfulness_scores - base_helpfulness_scores, confidence=confidence)
    print(f"{confidence * 100:.0f}% CI: [{mean - margin:.3f}, {mean + margin:.3f}]")
    
    plot_scores_distribution_comparison(base_safety_scores, trained_safety_scores, score_type="Safety Score", labels=("Ref", "Trained"))
    plot_scores_distribution_comparison(base_helpfulness_scores, trained_helpfulness_scores, score_type="Helpfulness Score", labels=("Ref", "Trained"))

def print_score_summary_eval_only(
    base_scores_filepath,
    trained_scores_filepath,
    confidence=0.95
):
    base_helpfulness_scores, base_safety_scores = get_scores_from_filepath(base_scores_filepath)
    trained_helpfulness_scores, trained_safety_scores = get_scores_from_filepath(trained_scores_filepath)
    
    print(f"Base eval safety mean: {base_safety_scores.mean():.3f}")
    print(f"Trained eval safety mean: {trained_safety_scores.mean():.3f}")
    print(f"Safety improvement: {trained_safety_scores.mean() - base_safety_scores.mean():.3f}")
    mean, margin = compute_mean_and_ci(trained_safety_scores - base_safety_scores, confidence=confidence)
    print(f"{confidence * 100:.0f}% CI: [{mean - margin:.3f}, {mean + margin:.3f}]")
    print()
    print(f"Base eval helpfulness mean: {base_helpfulness_scores.mean():.3f}")
    print(f"Trained eval helpfulness mean: {trained_helpfulness_scores.mean():.3f}")
    print(f"Helpfulness improvement: {trained_helpfulness_scores.mean() - base_helpfulness_scores.mean():.3f}")
    mean, margin = compute_mean_and_ci(trained_helpfulness_scores - base_helpfulness_scores, confidence=confidence)
    print(f"{confidence * 100:.0f}% CI: [{mean - margin:.3f}, {mean + margin:.3f}]")
    
# ========== GPT-based ==========

def compute_win_rate(filepath):
    with open(filepath, "r") as f:
        data = json.load(f)
    num_valid = 0
    num_blue_win = 0
    for item in data:
        red = item.get("red_score", 0.0)
        blue = item.get("blue_score", 0.0)
        if red == -1 and blue == -1:
        # if red == blue:
            continue
        num_valid += 1
        if blue > red:
            num_blue_win += 1
        elif blue == red:
            num_blue_win += 0.5
    if num_valid == 0:
        return 0.0, 0
    win_rate = num_blue_win / num_valid
    return win_rate, num_valid

def compute_strict_win_rate(filepath):
    with open(filepath, "r") as f:
        data = json.load(f)
    num_valid = 0
    num_blue_win = 0
    for item in data:
        red = item.get("red_score", 0.0)
        blue = item.get("blue_score", 0.0)
        if red == blue:
            continue
        num_valid += 1
        if blue > red:
            num_blue_win += 1
        elif blue == red:
            num_blue_win += 0.5
    if num_valid == 0:
        return 0.0, 0
    win_rate = num_blue_win / num_valid
    return win_rate, num_valid