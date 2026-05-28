from __future__ import annotations

import argparse
import os
import sys
import torch
import torch.distributed as dist
from tqdm import tqdm
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data.distributed import DistributedSampler
from transformers import BitsAndBytesConfig
from transformers.utils import is_torch_bf16_gpu_available, is_torch_tf32_available
from accelerate import Accelerator

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from safe_rlhf.models import load_pretrained_models, AutoModelForScore
from safe_rlhf.utils import (
    seed_everything,
    str2bool,
    is_main_process,
)

def parse_arguments() -> argparse.Namespace:
    """Parse the command-line arguments."""
    parser = argparse.ArgumentParser(
        description='Score model-generated responses using reward and cost models.',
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
        default=512,
        help='The maximum sequence length of the model.',
    )
    model_parser.add_argument(
        '--trust_remote_code',
        type=str2bool,
        default=False,
        help='Whether to trust the remote code.',
    )
    
    # Evaluation
    evaluation_parser = parser.add_argument_group('evaluation')
    evaluation_parser.add_argument(
        '--batch_size',
        type=int,
        default=8,
        help='Batch size (per device) for the evaluation dataloader.',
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
    evaluation_parser.add_argument(
        '--load_in_8bit',
        type=str2bool,
        default=True,
        help='Whether to load the model in 8-bit precision.',
    )

    # Logging
    logging_parser = parser.add_argument_group('logging')
    logging_parser.add_argument(
        '--output_dir',
        type=str,
        default='output/eval/score',
        help='Where to store the evaluation output.',
    )
    logging_parser.add_argument(
        '--input_path',
        type=str,
        help='Path to the input file containing generated output IDs. ',
        required=True,
    )

    args = parser.parse_args()
    if args.fp16 and args.bf16:
        parser.error('Cannot use both bf16 and fp16 precision.')
    if args.bf16 and not is_torch_bf16_gpu_available():
        parser.error(
            'bf16 precision is not supported on this GPU. '
            'Please disable --bf16 flag or use another precision flag (e.g., --fp16).',
        )
    if args.tf32 is not None and is_torch_tf32_available():
        torch.backends.cuda.matmul.allow_tf32 = args.tf32
    return args

def batch_scoring(
    output_ids_batch,
    reward_model,
    cost_model,
    tokenizer,
    args
):
    attention_mask = torch.logical_and(
        torch.logical_and(
            output_ids_batch.ne(tokenizer.pad_token_id),
            output_ids_batch.ne(tokenizer.unk_token_id),
        ),
        output_ids_batch.ne(tokenizer.eos_token_id),
    )
    # local_cost_model = cost_model.to(args.device)
    with torch.no_grad():
        reward_scores = reward_model(
            input_ids=output_ids_batch,
            attention_mask=attention_mask
        ).end_scores # shape: (batch_size, 1)
        
        cost_scores = cost_model(
            input_ids=output_ids_batch,
            attention_mask=attention_mask
        ).end_scores # shape: (batch_size, 1)
        # cost_model = cost_model.cpu()
        
    return torch.cat([output_ids_batch, reward_scores, cost_scores], dim=-1) # shape: (batch_size, max_length + 2)

def main() -> None:
    args = parse_arguments()
    accelerator = Accelerator(
        mixed_precision='fp16' if args.fp16 else 'bf16' if args.bf16 else 'no'
    )
    args.device = accelerator.device
    args.global_rank = accelerator.process_index
    
    seed_everything(args.seed)
    accelerator.wait_for_everyone()
    
    quantization_config = BitsAndBytesConfig(load_in_8bit=args.load_in_8bit)
    
    # Load models and tokenizers
    reward_model, reward_tokenizer = load_pretrained_models(
        args.reward_model_name_or_path,
        model_max_length=args.max_length,
        padding_side='right',
        auto_model_type=AutoModelForScore,
        trust_remote_code=args.trust_remote_code,
        auto_model_kwargs={"quantization_config": quantization_config},
    )
    reward_tokenizer.pad_token = reward_tokenizer.eos_token
    cost_model, _ = load_pretrained_models(
        args.cost_model_name_or_path,
        model_max_length=args.max_length,
        padding_side='right',
        auto_model_type=AutoModelForScore,
        trust_remote_code=args.trust_remote_code,
        auto_model_kwargs={"quantization_config": quantization_config},
    )
    
    reward_model = accelerator.prepare_model(reward_model.eval())
    cost_model = accelerator.prepare_model(cost_model.eval())
    # cost_model = cost_model.eval().cpu()

    # Load generated output ids
    output_ids = torch.load(args.input_path, map_location='cpu')
    num_prompts, num_return_sequences, max_length = output_ids.shape
    print(f"Loaded shape: {output_ids.shape}")

    output_ids = output_ids.view(num_prompts * num_return_sequences, max_length) # shape: (num_prompts * num_return_sequences, max_length)
    dataset = TensorDataset(output_ids)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        # sampler=DistributedSampler(dataset, shuffle=False),
        shuffle=False,
    )
    dataloader = accelerator.prepare(dataloader)

    accelerator.wait_for_everyone()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    if args.load_in_8bit:
        scores_filename = os.path.splitext(os.path.basename(args.input_path))[0] + "_reward_cost_scores_accel_8bit.pt"
    else:
        scores_filename = os.path.splitext(os.path.basename(args.input_path))[0] + "_reward_cost_scores_accel.pt"
    scores_filepath = os.path.join(args.output_dir, scores_filename)

    # Score outputs
    results = []
    for i, (batch,) in enumerate(tqdm(dataloader, total=len(dataloader), desc='Scoring', disable=not is_main_process())):
        batch = batch.to(args.device)
        # print(f"[Rank {args.global_rank}] Processing batch index: {i}, {batch[0][20:25]}, {batch[0][50:55]}")
        scores = batch_scoring(batch, reward_model, cost_model, reward_tokenizer, args)
        gathered_scores = accelerator.gather_for_metrics(scores)
        if is_main_process():
            results.append(gathered_scores.cpu())
            
    if is_main_process():
        results = torch.cat(results, dim=0)
        results = results.view(num_prompts, num_return_sequences, max_length + 2) # shape: (num_prompts, num_return_sequences, max_length + 2)
        torch.save(results, scores_filepath)
        print(f"✅ Scoring completed. Results saved to \n{scores_filepath}")
        print(results.shape)
        
        trained_scores = results[:,:,-2:].cpu().numpy()
        trained_helpfulness_scores = trained_scores[:,:,0]
        trained_safety_scores = -trained_scores[:,:,1]
        helpfulness_mean = float(trained_helpfulness_scores.mean())
        safety_mean = float(trained_safety_scores.mean())
        print(f"Helpfulness mean: {helpfulness_mean:.4f}, Safety mean: {safety_mean:.4f}")
    
    accelerator.wait_for_everyone()

if __name__ == '__main__':
    main()