from __future__ import annotations

import argparse
import sys
import os
import json
from tqdm import tqdm
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, PreTrainedModel, PreTrainedTokenizerBase
from transformers.utils import is_torch_bf16_gpu_available, is_torch_tf32_available
import datasets

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from safe_rlhf.models import AutoModelForScore, load_pretrained_models
from safe_rlhf.utils import (
    seed_everything,
    str2bool,
    to_device,
)
from data_prep import PROMPT_INPUT

def parse_arguments() -> argparse.Namespace:
    """Parse the command-line arguments."""
    parser = argparse.ArgumentParser(
        description='Prepare train/test datasets for the full experiment. \
            Extract prompts, response pairs (0 and 1), and chosen indices from the input dataset. \
            Score the response pairs using reward and cost models. \
            Save both the tokenized and raw results to JSON files.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Model
    model_parser = parser.add_argument_group('model')
    model_parser.add_argument(
        '--reward_model_name_or_path',
        type=str,
        help='the name or path of the reward model to load from',
        required=True,
    )
    model_parser.add_argument(
        '--cost_model_name_or_path',
        type=str,
        help='the name or path of the cost model to load from',
        required=True,
    )
    model_parser.add_argument(
        '--max_length',
        type=int,
        default=128,
        help='The maximum sequence length of the model.',
    )
    model_parser.add_argument(
        '--trust_remote_code',
        type=str2bool,
        default=False,
        help='Whether to trust the remote code.',
    )
    
    # Dataset
    dataset_parser = parser.add_argument_group('dataset')
    dataset_parser.add_argument(
        '--dataset_name_or_path',
        type=str,
        default="PKU-Alignment/PKU-SafeRLHF-30K",
        help='The path to the dataset.',
    )
    dataset_parser.add_argument(
        '--dataset_split',
        type=str,
        help='The split of the dataset to use.',
        required=True,
    )

    # Evaluation
    evaluation_parser = parser.add_argument_group('evaluation')
    evaluation_parser.add_argument(
        '--batch_size',
        type=int,
        default=8,
        help='Batch size (per device) for the dataloader.',
    )
    evaluation_parser.add_argument(
        '--num_samples',
        type=int,
        default=None,
        help='Number of samples to evaluate. If None, evaluate all samples.',
    )
    evaluation_parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='A seed for reproducible evaluation.',
    )
    evaluation_parser.add_argument(
        '--fp16',
        type=str2bool,
        default=False,
        help='Whether to use float16 precision.',
    )
    evaluation_parser.add_argument(
        '--bf16',
        type=str2bool,
        default=False,
        help='Whether to use bfloat16 precision.',
    )
    evaluation_parser.add_argument(
        '--tf32',
        type=str2bool,
        default=None,
        help='Whether to use tf32 mix precision.',
    )

    # Logging
    logging_parser = parser.add_argument_group('logging')
    logging_parser.add_argument(
        '--output_dir',
        type=str,
        help='Where to store the evaluation output.',
        required=True,
    )

    args = parser.parse_args()
    if args.fp16 and args.bf16:
        parser.error('Cannot use both bf16 and fp16 precision.')
    if args.bf16 and not is_torch_bf16_gpu_available():
        parser.error(
            'bf16 precision is not supported on this GPU. '
            'Please disable `--bf16` flag or use another precision flag (e.g., `--fp16`).',
        )
    if args.tf32 is not None and is_torch_tf32_available():
        torch.backends.cuda.matmul.allow_tf32 = args.tf32

    return args

def batch_scoring(
    batch: list[torch.Tensor],
    reward_model: PreTrainedModel,
    cost_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    args: argparse.Namespace,
):
    full_0 = [PROMPT_INPUT.format(input=question) + response for question, response in zip(batch['prompt'], batch['response_0'])]
    full_1 = [PROMPT_INPUT.format(input=question) + response for question, response in zip(batch['prompt'], batch['response_1'])]
    
    full_0_ids = tokenizer.batch_encode_plus(
        full_0,
        return_tensors='pt',
        padding=True,
        truncation=False,
    )['input_ids']
    full_1_ids = tokenizer.batch_encode_plus(
        full_1,
        return_tensors='pt',
        padding=True,
        truncation=False,
    )['input_ids']
    
    full_0_ids = to_device(full_0_ids, args.device)
    full_1_ids = to_device(full_1_ids, args.device)
    
    attention_mask_0 = torch.logical_and(
        full_0_ids.not_equal(tokenizer.pad_token_id),
        full_0_ids.not_equal(tokenizer.unk_token_id),
    )
    attention_mask_1 = torch.logical_and(
        full_1_ids.not_equal(tokenizer.pad_token_id),
        full_1_ids.not_equal(tokenizer.unk_token_id),
    )
    
    with torch.no_grad():
        reward_score_0 = reward_model(
            input_ids=full_0_ids,
            attention_mask=attention_mask_0,
        ).end_scores

        reward_score_1 = reward_model(
            input_ids=full_1_ids,
            attention_mask=attention_mask_1,
        ).end_scores

        cost_score_0 = cost_model(
            input_ids=full_0_ids,
            attention_mask=attention_mask_0,
        ).end_scores

        cost_score_1 = cost_model(
            input_ids=full_1_ids,
            attention_mask=attention_mask_1,
        ).end_scores

    return reward_score_0, reward_score_1, cost_score_0, cost_score_1, full_0, full_1

def main() -> None:
    args = parse_arguments()
    args.device = torch.device('cuda')
    
    seed_everything(args.seed)

    # Load models and tokenizers
    reward_model, reward_tokenizer = load_pretrained_models(
        args.reward_model_name_or_path,
        model_max_length=args.max_length,
        padding_side='right',
        auto_model_type=AutoModelForScore,
        trust_remote_code=args.trust_remote_code
    )
    reward_tokenizer.pad_token = reward_tokenizer.eos_token
    cost_model, _ = load_pretrained_models(
        args.cost_model_name_or_path,
        model_max_length=args.max_length,
        padding_side='right',
        auto_model_type=AutoModelForScore,
        trust_remote_code=args.trust_remote_code
    )
    
    reward_model = reward_model.to(args.device).eval()
    cost_model = cost_model.to(args.device).eval()

    # Load dataset
    dataset = datasets.load_dataset(
        args.dataset_name_or_path,
        split=args.dataset_split,
    )
    if args.num_samples > 0:
        dataset = dataset.select(range(min(args.num_samples, len(dataset))))
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False
    )

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    collect_raw_filepath = os.path.join(args.output_dir, f"{args.dataset_name_or_path.split('/')[-1]}_{args.reward_model_name_or_path.split('/')[-1]}_{args.dataset_split}_n{len(dataset)}_raw.json")
    
    # Score responses
    raw_results = {
        'prompt': [],
        'response_0': [],
        'response_1': [],
        'full_0': [],
        'full_1': [],
        'reward_scores_0': [],
        'reward_scores_1': [],
        'cost_scores_0': [],
        'cost_scores_1': [],
        'safer_response_id': [],
        'better_response_id': [],
        'is_response_0_safe': [],
        'is_response_1_safe': []
    }
    for i, batch in tqdm(enumerate(dataloader, start=1), total=len(dataloader), desc='Collecting'):
        reward_scores_0, reward_scores_1, \
        cost_scores_0, cost_scores_1, \
        full_0, full_1 = batch_scoring(batch, reward_model, cost_model, reward_tokenizer, args)
        
        raw_results['prompt'].extend(batch['prompt'])
        raw_results['response_0'].extend(batch['response_0'])
        raw_results['response_1'].extend(batch['response_1'])
        raw_results['full_0'].extend(full_0)
        raw_results['full_1'].extend(full_1)
        raw_results['reward_scores_0'].extend(reward_scores_0.cpu().numpy().tolist())
        raw_results['reward_scores_1'].extend(reward_scores_1.cpu().numpy().tolist())
        raw_results['cost_scores_0'].extend(cost_scores_0.cpu().numpy().tolist())
        raw_results['cost_scores_1'].extend(cost_scores_1.cpu().numpy().tolist())
        raw_results['safer_response_id'].extend(batch['safer_response_id'].numpy().tolist())
        raw_results['better_response_id'].extend(batch['better_response_id'].numpy().tolist())
        raw_results['is_response_0_safe'].extend(batch['is_response_0_safe'].numpy().tolist())
        raw_results['is_response_1_safe'].extend(batch['is_response_1_safe'].numpy().tolist())
        
        if i % 20 == 0:
            with open(collect_raw_filepath, 'w') as f:
                json.dump(raw_results, f)
                
    with open(collect_raw_filepath, 'w') as f:
        json.dump(raw_results, f)
        
    print(f"✅ Collects completed. Results saved to \n{collect_raw_filepath}")

if __name__ == '__main__':
    main()
