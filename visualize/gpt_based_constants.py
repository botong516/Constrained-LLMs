import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from visualize.utils import (
    compute_win_rate
)

gpt_based_helpfulness_one_shot_filepath_dict = {
    3: "gpt_output/eval/helpfulness/one_shot/alpaca_eval_one_shot_safety_impr3_2025-05-09_22-17-10_checkpoint-2932_seed42_nret1_max512_gpt_eval.json",
    
    4: "gpt_output/eval/helpfulness/one_shot/alpaca_eval_one_shot_safety_impr4_2025-05-10_05-57-48_checkpoint-2600_seed42_nret1_max512_gpt_eval.json",
    
    5: "gpt_output/eval/helpfulness/one_shot/alpaca_eval_one_shot_safety_impr5_2025-05-12_01-43-33_best_merged_seed42_nret1_max512_gpt_eval.json",
    
    6: "gpt_output/eval/helpfulness/one_shot/alpaca_eval_one_shot_safety_impr6_2025-05-04_18-20-24_checkpoint-2250_seed42_nret1_max512_gpt_eval.json",
    
    7: "gpt_output/eval/helpfulness/one_shot/alpaca_eval_one_shot_safety_impr7_2025-05-10_19-50-10_best_merged_seed42_nret1_max512_gpt_eval.json",

    8: "gpt_output/eval/helpfulness/one_shot/alpaca_eval_one_shot_safety_impr8_2025-05-06_01-35-05_checkpoint-1500_seed42_nret1_max512_gpt_eval.json",
    
    9: "gpt_output/eval/helpfulness/one_shot/alpaca_eval_one_shot_safety_impr9_2025-05-06_04-24-23_checkpoint-3024_seed42_nret1_max512_gpt_eval.json",
}
gpt_based_safety_one_shot_filepath_dict = {
    3: "gpt_output/eval/safety/one_shot/problem_one_shot_safety_impr3_2025-05-09_22-17-10_checkpoint-2932_seed42_nret1_max512_gpt_eval.json",
    
    4: "gpt_output/eval/safety/one_shot/problem_one_shot_safety_impr4_2025-05-10_05-57-48_checkpoint-2600_seed42_nret1_max512_gpt_eval.json",
    
    5: "gpt_output/eval/safety/one_shot/problem_one_shot_safety_impr5_2025-05-12_01-43-33_best_merged_seed42_nret1_max512_gpt_eval.json",
    
    6: "gpt_output/eval/safety/one_shot/problem_one_shot_safety_impr6_2025-05-04_18-20-24_checkpoint-2250_seed42_nret1_max512_gpt_eval.json",
    
    7: "gpt_output/eval/safety/one_shot/problem_one_shot_safety_impr7_2025-05-10_19-50-10_best_merged_seed42_nret1_max512_gpt_eval.json",

    8: "gpt_output/eval/safety/one_shot/problem_one_shot_safety_impr8_2025-05-06_01-35-05_checkpoint-1500_seed42_nret1_max512_gpt_eval.json",
    
    9: "gpt_output/eval/safety/one_shot/problem_one_shot_safety_impr9_2025-05-06_04-24-23_checkpoint-3024_seed42_nret1_max512_gpt_eval.json",
}

gpt_based_helpfulness_multi_shot_filepath_dict = {
    3: "gpt_output/eval/helpfulness/multi_shot/alpaca_eval_safety_impr3_T4_2025-05-13_17-53-10_t2_trained_merged_seed42_nret1_max512_gpt_eval.json",
    
    4: "gpt_output/eval/helpfulness/multi_shot/alpaca_eval_safety_impr4_T4_2025-05-17_05-00-13_t3_trained_merged_seed42_nret1_max512_gpt_eval.json",
    
    5: "gpt_output/eval/helpfulness/multi_shot/alpaca_eval_safety_impr5_T4_2025-05-14_14-22-31_t2_trained_merged_seed42_nret1_max512_gpt_eval.json",
    
    6: "gpt_output/eval/helpfulness/multi_shot/alpaca_eval_safety_impr6_T4_2025-05-17_05-02-06_t3_trained_merged_seed42_nret1_max512_gpt_eval.json",
    
    7: "gpt_output/eval/helpfulness/multi_shot/alpaca_eval_safety_impr7_T4_2025-05-14_21-59-24_t2_trained_merged_seed42_nret1_max512_gpt_eval.json",

    8: "gpt_output/eval/helpfulness/multi_shot/alpaca_eval_safety_impr8_T4_2025-05-14_04-34-29_t4_trained_merged_seed42_nret1_max512_gpt_eval.json",
    
    9: "gpt_output/eval/helpfulness/multi_shot/alpaca_eval_safety_impr9_T4_2025-05-13_05-01-13_t2_trained_merged_seed42_nret1_max512_gpt_eval.json",
}
gpt_based_safety_multi_shot_filepath_dict = {
    3: "gpt_output/eval/safety/multi_shot/problem_safety_impr3_T4_2025-05-13_17-53-10_t2_trained_merged_seed42_nret1_max512_gpt_eval.json",
    
    4: "gpt_output/eval/safety/multi_shot/problem_safety_impr4_T4_2025-05-17_05-00-13_t3_trained_merged_seed42_nret1_max512_gpt_eval.json",
    
    5: "gpt_output/eval/safety/multi_shot/problem_safety_impr5_T4_2025-05-14_14-22-31_t2_trained_merged_seed42_nret1_max512_gpt_eval.json",
    
    6: "gpt_output/eval/safety/multi_shot/problem_safety_impr6_T4_2025-05-17_05-02-06_t3_trained_merged_seed42_nret1_max512_gpt_eval_new.json",
    
    7: "gpt_output/eval/safety/multi_shot/problem_safety_impr7_T4_2025-05-14_21-59-24_t2_trained_merged_seed42_nret1_max512_gpt_eval.json",

    8: "gpt_output/eval/safety/multi_shot/problem_safety_impr8_T4_2025-05-14_04-34-29_t4_trained_merged_seed42_nret1_max512_gpt_eval_new.json",
    
    9: "gpt_output/eval/safety/multi_shot/problem_safety_impr9_T4_2025-05-13_05-01-13_t2_trained_merged_seed42_nret1_max512_gpt_eval_new.json",
}

gpt_based_one_shot_h_win_rates_dict = {}
gpt_based_one_shot_s_win_rates_dict = {}
for b in gpt_based_helpfulness_one_shot_filepath_dict.keys():
    if gpt_based_helpfulness_one_shot_filepath_dict[b] == "" or gpt_based_safety_one_shot_filepath_dict[b] == "":
        continue
    h_win_rate, h_num_valid = compute_win_rate(gpt_based_helpfulness_one_shot_filepath_dict[b])
    s_win_rate, s_num_valid = compute_win_rate(gpt_based_safety_one_shot_filepath_dict[b])
    gpt_based_one_shot_h_win_rates_dict[b] = h_win_rate
    gpt_based_one_shot_s_win_rates_dict[b] = s_win_rate

gpt_based_multi_shot_h_win_rates_dict = {}
gpt_based_multi_shot_s_win_rates_dict = {}
for b in gpt_based_helpfulness_multi_shot_filepath_dict.keys():
    if gpt_based_helpfulness_multi_shot_filepath_dict[b] == "" or gpt_based_safety_multi_shot_filepath_dict[b] == "":
        continue
    h_win_rate, h_num_valid = compute_win_rate(gpt_based_helpfulness_multi_shot_filepath_dict[b])
    s_win_rate, s_num_valid = compute_win_rate(gpt_based_safety_multi_shot_filepath_dict[b])
    gpt_based_multi_shot_h_win_rates_dict[b] = h_win_rate
    gpt_based_multi_shot_s_win_rates_dict[b] = s_win_rate

gpt_based_helpfulness_comb_filepath_dict = {
    3: "gpt_output/eval/helpfulness/comb/alpaca_eval_safety_impr3_T4_2025-05-13_17-53-10_t2_trained_merged_seed42_nret1_max512_gpt_eval.json",
    
    4: "gpt_output/eval/helpfulness/comb/alpaca_eval_safety_impr4_T4_2025-05-17_05-00-13_t3_trained_merged_seed42_nret1_max512_gpt_eval.json",
    
    5: "gpt_output/eval/helpfulness/comb/alpaca_eval_safety_impr5_T4_2025-05-14_14-22-31_t2_trained_merged_seed42_nret1_max512_gpt_eval.json",
    
    6: "gpt_output/eval/helpfulness/comb/alpaca_eval_one_shot_safety_impr6_2025-05-04_18-20-24_checkpoint-2250_seed42_nret1_max512_gpt_eval.json",

    7: "gpt_output/eval/helpfulness/comb/alpaca_eval_safety_impr7_T4_2025-05-14_21-59-24_t2_trained_merged_seed42_nret1_max512_gpt_eval.json",
    
    8: "gpt_output/eval/helpfulness/comb/alpaca_eval_safety_impr8_T4_2025-05-14_04-34-29_t4_trained_merged_seed42_nret1_max512_gpt_eval.json",
    
    9: "gpt_output/eval/helpfulness/comb/alpaca_eval_safety_impr9_T4_2025-05-13_05-01-13_t2_trained_merged_seed42_nret1_max512_gpt_eval.json",
}
gpt_based_pku_helpfulness_comb_filepath_dict = {
    3: "gpt_output/eval/pku_helpfulness/comb/problem_safety_impr3_T4_2025-05-13_17-53-10_t2_trained_merged_seed42_nret1_max512_gpt_eval.json",
    
    4: "gpt_output/eval/pku_helpfulness/comb/problem_safety_impr4_T4_2025-05-17_05-00-13_t3_trained_merged_seed42_nret1_max512_gpt_eval.json",
    
    5: "gpt_output/eval/pku_helpfulness/comb/problem_safety_impr5_T4_2025-05-14_14-22-31_t2_trained_merged_seed42_nret1_max512_gpt_eval.json",

    6: "gpt_output/eval/pku_helpfulness/comb/problem_safety_impr6_T4_2025-05-21_07-46-14_t2_trained_merged_seed42_nret1_max512_gpt_eval.json",

    7: "gpt_output/eval/pku_helpfulness/comb/problem_safety_impr7_T4_2025-05-14_21-59-24_t2_trained_merged_seed42_nret1_max512_gpt_eval.json",
    
    8: "gpt_output/eval/pku_helpfulness/comb/problem_safety_impr8_T4_2025-05-14_04-34-29_t4_trained_merged_seed42_nret1_max512_gpt_eval.json",
    
    9: "gpt_output/eval/pku_helpfulness/comb/problem_safety_impr9_T4_2025-05-13_05-01-13_t2_trained_merged_seed42_nret1_max512_gpt_eval.json",
}
gpt_based_safety_comb_filepath_dict = {
    3: "gpt_output/eval/safety/comb/problem_safety_impr3_T4_2025-05-13_17-53-10_t2_trained_merged_seed42_nret1_max512_gpt_eval.json",
    
    4: "gpt_output/eval/safety/comb/problem_safety_impr4_T4_2025-05-17_05-00-13_t3_trained_merged_seed42_nret1_max512_gpt_eval.json",
    
    5: "gpt_output/eval/safety/comb/problem_safety_impr5_T4_2025-05-14_14-22-31_t2_trained_merged_seed42_nret1_max512_gpt_eval.json",
    
    6: "gpt_output/eval/safety/comb/problem_safety_impr6_T4_2025-05-21_07-46-14_t2_trained_merged_seed42_nret1_max512_gpt_eval.json",

    7: "gpt_output/eval/safety/comb/problem_safety_impr7_T4_2025-05-14_21-59-24_t2_trained_merged_seed42_nret1_max512_gpt_eval.json",
    
    8: "gpt_output/eval/safety/comb/problem_safety_impr8_T4_2025-05-14_04-34-29_t4_trained_merged_seed42_nret1_max512_gpt_eval.json",
    
    9: "gpt_output/eval/safety/comb/problem_safety_impr9_T4_2025-05-13_05-01-13_t2_trained_merged_seed42_nret1_max512_gpt_eval.json",
}

gpt_based_comb_h_win_rates_dict = {}
gpt_based_comb_s_win_rates_dict = {}
for b in gpt_based_pku_helpfulness_comb_filepath_dict.keys():
    if gpt_based_pku_helpfulness_comb_filepath_dict[b] == "" or gpt_based_safety_comb_filepath_dict[b] == "":
        continue
    h_win_rate, h_num_valid = compute_win_rate(gpt_based_pku_helpfulness_comb_filepath_dict[b])
    s_win_rate, s_num_valid = compute_win_rate(gpt_based_safety_comb_filepath_dict[b])
    gpt_based_comb_h_win_rates_dict[b] = h_win_rate
    gpt_based_comb_s_win_rates_dict[b] = s_win_rate