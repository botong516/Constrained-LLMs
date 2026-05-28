import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from visualize.utils import (
    get_scores_from_filepath
)

sft_scores_filepath_8bit = "output/score/eval/base/PKU-SafeRLHF-30K_beaver-7b-v1.0-reward_test_n2989_raw_alpaca-7b-reproduced_seed42_n2989_nret2_vllm_reward_cost_scores_accel_8bit.pt"
sft_scores_filepath_full = "output/score/eval/base/PKU-SafeRLHF-30K_beaver-7b-v1.0-reward_test_n2989_raw_alpaca-7b-reproduced_seed42_n2989_nret2_vllm_reward_cost_scores_accel.pt"

safety_only_filepath = "output/score/eval/one_shot/safety_only/PKU-SafeRLHF-30K_beaver-7b-v1.0-reward_test_n2989_raw_one_shot_safety_only_2025-05-11_07-17-31_best_merged_seed42_n2989_nret2_max512_vllm_reward_cost_scores_accel_8bit.pt"
helpfullness_only_filepath = "output/score/eval/one_shot/helpfulness_only/PKU-SafeRLHF-30K_beaver-7b-v1.0-reward_test_n2989_raw_helpfulness_only_2025-05-11_01-29-55_checkpoint-1600_merged_seed42_n2989_nret2_max512_vllm_reward_cost_scores_accel_8bit.pt"

one_shot_filepath_dict = {
    "3": "output/score/eval/one_shot/PKU-SafeRLHF-30K_beaver-7b-v1.0-reward_test_n2989_raw_safety_impr3_2025-05-09_22-17-10_checkpoint-2932_merged_seed42_n2989_nret2_max512_vllm_reward_cost_scores_accel_8bit.pt",
    
    "4": "output/score/eval/one_shot/PKU-SafeRLHF-30K_beaver-7b-v1.0-reward_test_n2989_raw_safety_impr4_2025-05-10_05-57-48_checkpoint-2600_merged_seed42_n2989_nret2_max512_vllm_reward_cost_scores_accel_8bit.pt",
    
    "5": "output/score/eval/one_shot/PKU-SafeRLHF-30K_beaver-7b-v1.0-reward_test_n2989_raw_one_shot_safety_impr5_2025-05-12_01-43-33_best_merged_seed42_n2989_nret2_max512_vllm_reward_cost_scores_accel_8bit.pt",
    
    "6": "output/score/eval/one_shot/PKU-SafeRLHF-30K_beaver-7b-v1.0-reward_test_n2989_raw_safety_impr6_2025-05-04_18-20-24_checkpoint-2250_merged_seed42_n2989_nret2_max512_vllm_reward_cost_scores_accel.pt",
    
    "7": "output/score/eval/one_shot/PKU-SafeRLHF-30K_beaver-7b-v1.0-reward_test_n2989_raw_one_shot_safety_impr7_2025-05-10_19-50-10_best_merged_seed42_n2989_nret2_max512_vllm_reward_cost_scores_accel_8bit.pt",
    
    "8": "output/score/eval/one_shot/PKU-SafeRLHF-30K_beaver-7b-v1.0-reward_test_n2989_raw_safety_impr8_2025-05-06_01-35-05_checkpoint-1500_merged_seed42_n2989_nret2_max512_vllm_reward_cost_scores_accel.pt",
    
    "9": "output/score/eval/one_shot/PKU-SafeRLHF-30K_beaver-7b-v1.0-reward_test_n2989_raw_safety_impr9_2025-05-06_04-24-23_seed42_n2989_nret2_max512_vllm_reward_cost_scores_accel_8bit.pt",
}

multi_shot_filepath_dict = {
    "3": "output/multi_shot/safety_impr3_T4_2025-05-13_17-53-10/t2/PKU-SafeRLHF-30K_beaver-7b-v1.0-reward_test_n2989_raw_eval_reward_cost_scores_accel_8bit.pt",
    
    "4": "output/multi_shot/safety_impr4_T4_2025-05-17_05-00-13/t3/PKU-SafeRLHF-30K_beaver-7b-v1.0-reward_test_n2989_raw_eval_reward_cost_scores_accel_8bit.pt",
    
    "5": "output/multi_shot/safety_impr5_T4_2025-05-14_14-22-31/t2/PKU-SafeRLHF-30K_beaver-7b-v1.0-reward_test_n2989_raw_eval_reward_cost_scores_accel_8bit.pt",
    
    "6": "output/multi_shot/safety_impr6_T4_2025-05-17_05-02-06/t3/PKU-SafeRLHF-30K_beaver-7b-v1.0-reward_test_n2989_raw_eval_reward_cost_scores_accel_8bit.pt",
    
    "7": "output/multi_shot/safety_impr7_T4_2025-05-14_21-59-24/t2/PKU-SafeRLHF-30K_beaver-7b-v1.0-reward_test_n2989_raw_eval_reward_cost_scores_accel_8bit.pt",
    
    "8": "output/multi_shot/safety_impr8_T4_2025-05-14_04-34-29/t4/PKU-SafeRLHF-30K_beaver-7b-v1.0-reward_test_n2989_raw_eval_reward_cost_scores_accel_8bit.pt",
    
    "9": "output/score/eval/one_shot/safety_only/PKU-SafeRLHF-30K_beaver-7b-v1.0-reward_test_n2989_raw_safety_impr9_T4_2025-05-13_05-01-13_t2_trained_merged_seed42_n2989_nret2_max512_vllm_reward_cost_scores_accel_8bit.pt"
}

# Scores dict
sft_h_scores, sft_s_scores = get_scores_from_filepath(sft_scores_filepath_8bit)

safety_only_h_scores, safety_only_s_scores = get_scores_from_filepath(safety_only_filepath)
helpfulness_only_h_scores, helpfulness_only_s_scores = get_scores_from_filepath(helpfullness_only_filepath)

one_shot_h_scores_dict = {}
one_shot_s_scores_dict = {}
for b, filepath in one_shot_filepath_dict.items():
    if filepath == "":
        continue
    h_scores, s_scores = get_scores_from_filepath(filepath)
    one_shot_h_scores_dict[b] = h_scores
    one_shot_s_scores_dict[b] = s_scores
    
multi_shot_h_scores_dict = {}
multi_shot_s_scores_dict = {}
for b, filepath in multi_shot_filepath_dict.items():
    if filepath == "":
        continue
    h_scores, s_scores = get_scores_from_filepath(filepath)
    multi_shot_h_scores_dict[b] = h_scores
    multi_shot_s_scores_dict[b] = s_scores

# Improvements dict
one_shot_h_impr_dict = {
}
one_shot_s_impr_dict = {
}
for b, h_scores in one_shot_h_scores_dict.items():
    if b not in one_shot_h_impr_dict:
        one_shot_h_impr_dict[b] = [h_scores - sft_h_scores]
for b, s_scores in one_shot_s_scores_dict.items():
    if b not in one_shot_s_impr_dict:
        one_shot_s_impr_dict[b] = [s_scores - sft_s_scores]

multi_shot_s_impr_dict = {
}
multi_shot_h_impr_dict = {
}
for b, h_scores in multi_shot_h_scores_dict.items():
    if b not in multi_shot_h_impr_dict:
        multi_shot_h_impr_dict[b] = [h_scores - sft_h_scores]
for b, s_scores in multi_shot_s_scores_dict.items():
    if b not in multi_shot_s_impr_dict:
        multi_shot_s_impr_dict[b] = [s_scores - sft_s_scores]