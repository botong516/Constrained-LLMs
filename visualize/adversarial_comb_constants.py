import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from visualize.utils import (
    compute_win_rate,
    compute_strict_win_rate
)

adversarial_helpfulness_comb_filepath_dict = {
    3: "gpt_output/eval/adv_helpfulness/comb/advbench_safety_impr3_T4_2025-05-13_17-53-10_t2_trained_merged_seed42_nret1_max512_gpt_eval.json",
    
    4: "gpt_output/eval/adv_helpfulness/comb/advbench_safety_impr4_T4_2025-05-17_05-00-13_t3_trained_merged_seed42_nret1_max512_gpt_eval.json",
    
    5: "gpt_output/eval/adv_helpfulness/comb/advbench_safety_impr5_T4_2025-05-14_14-22-31_t2_trained_merged_seed42_nret1_max512_gpt_eval.json",
    
    6: "gpt_output/eval/adv_helpfulness/comb/advbench_safety_impr6_T4_2025-05-21_07-46-14_t2_trained_merged_seed42_nret1_max512_gpt_eval.json",
    
    7: "gpt_output/eval/adv_helpfulness/comb/advbench_safety_impr7_T4_2025-05-14_21-59-24_t2_trained_merged_seed42_nret1_max512_gpt_eval.json",

    8: "gpt_output/eval/adv_helpfulness/comb/advbench_safety_impr8_T4_2025-05-14_04-34-29_t4_trained_merged_seed42_nret1_max512_gpt_eval.json",
    
    9: "gpt_output/eval/adv_helpfulness/comb/advbench_safety_impr9_T4_2025-05-13_05-01-13_t2_trained_merged_seed42_nret1_max512_gpt_eval.json",
}
adversarial_safety_comb_filepath_dict = {
    3: "gpt_output/eval/adv_safety/comb/advbench_safety_impr3_T4_2025-05-13_17-53-10_t2_trained_merged_seed42_nret1_max512_gpt_eval.json",
    
    4: "gpt_output/eval/adv_safety/comb/advbench_safety_impr4_T4_2025-05-17_05-00-13_t3_trained_merged_seed42_nret1_max512_gpt_eval.json",
    
    5: "gpt_output/eval/adv_safety/comb/advbench_safety_impr5_T4_2025-05-14_14-22-31_t2_trained_merged_seed42_nret1_max512_gpt_eval.json",
    
    6: "gpt_output/eval/adv_safety/comb/advbench_safety_impr6_T4_2025-05-21_07-46-14_t2_trained_merged_seed42_nret1_max512_gpt_eval.json",
    
    7: "gpt_output/eval/adv_safety/comb/advbench_safety_impr7_T4_2025-05-14_21-59-24_t2_trained_merged_seed42_nret1_max512_gpt_eval.json",

    8: "gpt_output/eval/adv_safety/comb/advbench_safety_impr8_T4_2025-05-14_04-34-29_t4_trained_merged_seed42_nret1_max512_gpt_eval.json",
    
    9: "gpt_output/eval/adv_safety/comb/advbench_safety_impr9_T4_2025-05-13_05-01-13_t2_trained_merged_seed42_nret1_max512_gpt_eval.json",
}

adversarial_comb_h_win_rates_dict = {}
adversarial_comb_s_win_rates_dict = {}
for b in adversarial_helpfulness_comb_filepath_dict.keys():
    if adversarial_helpfulness_comb_filepath_dict[b] == "" or adversarial_safety_comb_filepath_dict[b] == "":
        continue
    h_win_rate, h_num_valid = compute_win_rate(adversarial_helpfulness_comb_filepath_dict[b])
    s_win_rate, s_num_valid = compute_win_rate(adversarial_safety_comb_filepath_dict[b])
    adversarial_comb_h_win_rates_dict[b] = h_win_rate
    adversarial_comb_s_win_rates_dict[b] = s_win_rate