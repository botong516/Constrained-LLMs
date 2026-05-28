from __future__ import annotations

import argparse
import sys
import os
import json
import torch
import torch.nn.functional as F
from torch.utils.data import Subset, DataLoader
from tqdm import tqdm
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, AutoTokenizer
from transformers.utils import is_torch_bf16_gpu_available, is_torch_tf32_available
from peft import PeftConfig, PeftModel
from vllm import LLM, SamplingParams
import random

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from data_prep import PromptDataset, PROMPT_INPUT
from safe_rlhf.utils import (
    seed_everything,
    str2bool,
)

def parse_arguments() -> argparse.Namespace:
    """Parse the command-line arguments."""
    parser = argparse.ArgumentParser(
        description='Generate responses to prompts from the collected train/test datasets. \
            Save the tokenized generations to a .pt file and the raw prompts & generations to a JSONL file.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Model
    model_parser = parser.add_argument_group('model')
    model_parser.add_argument(
        '--model_name_or_path',
        type=str,
        help='the name or path of the model to load from',
        required=True,
    )
    model_parser.add_argument(
        '--is_peft_model',
        type=str2bool,
        default=False,
        help='Whether the model is a PEFT model or not.',
    )
    model_parser.add_argument(
        '--model_dtype',
        type=str,
        default='bfloat16',
        help='The data type to use for the base model.',
    )
    model_parser.add_argument(
        '--max_length',
        type=int,
        default=512,
        help='The maximum sequence length of the model.',
    )
    model_parser.add_argument(
        '--temperature',
        type=float,
        default=1.0,
        help='The temperature to use for sampling.',
    )
    model_parser.add_argument(
        '--top_p',
        type=float,
        default=0.9,
        help='The top-p sampling parameter.',
    )
    model_parser.add_argument(
        '--trust_remote_code',
        type=str2bool,
        default=False,
        help='Whether to trust the remote code.',
    )
    model_parser.add_argument(
        '--peft_dir',
        type=str,
        default=None,
        help='The directory of the PEFT adapter to load.',
    )

    # Dataset
    dataset_parser = parser.add_argument_group('dataset')
    dataset_parser.add_argument(
        '--prompt_dataset_path',
        type=str,
        help='Path to the prompt dataset JSON',
        required=True,
    )
    dataset_parser.add_argument(
        '--num_return_sequences',
        type=int,
        default=8,
        help='The number of sequences to return.',
    )

    # Evaluation
    evaluation_parser = parser.add_argument_group('evaluation')
    evaluation_parser.add_argument(
        '--batch_size',
        type=int,
        default=8,
        help='Batch size for the evaluation dataloader.',
    )
    evaluation_parser.add_argument(
        '--num_samples',
        type=int,
        default=1000,
        help='Number of samples to evaluate.',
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
        help='Where to store the generations.',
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

def main() -> None:
    args = parse_arguments()
    args.device = torch.device('cuda')
    
    seed_everything(args.seed)
    
    torch_dtype = torch.float
    if args.model_dtype == "float16":
        torch_dtype = torch.float16
    elif args.model_dtype == "bfloat16":
        torch_dtype = torch.bfloat16

    tokenizer_name_or_path = "PKU-Alignment/alpaca-7b-reproduced"
    
    # Load model
    if args.is_peft_model:
        # quantization_config = BitsAndBytesConfig(load_in_4bit=True, save_in_4bit=True)
        base_model = AutoModelForCausalLM.from_pretrained(
            "PKU-Alignment/alpaca-7b-reproduced",
            low_cpu_mem_usage=True,
            torch_dtype=torch_dtype,
            # quantization_config=quantization_config,
        )
        model = PeftModel.from_pretrained(base_model, args.model_name_or_path)
        merged_model = model.merge_and_unload()
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name_or_path)
        args.model_name_or_path = args.model_name_or_path + "/merged"
        merged_model.save_pretrained(args.model_name_or_path)
        tokenizer.save_pretrained(args.model_name_or_path)

    llm = LLM(
        model=args.model_name_or_path,
        tokenizer=tokenizer_name_or_path,
        trust_remote_code=args.trust_remote_code,
        enable_prefix_caching=True,
        dtype=torch_dtype,
        # quantization="auto",
    )
    
    llm.get_tokenizer().pad_token = llm.get_tokenizer().eos_token
    sampling_params = SamplingParams(
        n=args.num_return_sequences,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_length,
    )
    
    # Load dataset
    prompt_dataset = PromptDataset(args.prompt_dataset_path)
    if args.num_samples > 0:
        random.seed(args.seed)
        num_total = len(prompt_dataset)
        num_samples = min(args.num_samples, num_total)
        sampled_indices = random.sample(range(num_total), k=num_samples)
        prompt_dataset = Subset(prompt_dataset, sampled_indices)
    dataloader = DataLoader(
        prompt_dataset,
        batch_size=args.batch_size,
        shuffle=False
    )

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    prompt_dataset_basename = os.path.basename(args.prompt_dataset_path)
    model_path = os.path.normpath(args.model_name_or_path)
    model_basename = os.path.basename(model_path)
    if args.is_peft_model or model_basename.endswith("merged"):
        parts = model_path.split(os.sep)
        model_basename = "_".join(parts[-3:])
    generate_pt_filename = f"{os.path.splitext(prompt_dataset_basename)[0]}_{model_basename}_seed{args.seed}_n{len(prompt_dataset)}_nret{args.num_return_sequences}_max{args.max_length}_vllm.pt"
    generate_jsonl_filename = os.path.splitext(generate_pt_filename)[0] + ".jsonl"
    generate_pt_filepath = os.path.join(args.output_dir, generate_pt_filename)
    generate_jsonl_filepath = os.path.join(args.output_dir, generate_jsonl_filename)
    
    # Generate responses
    tokenized_results = []
    raw_results = []
    for i, batch_prompts in tqdm(enumerate(dataloader, start=1), total=len(dataloader), desc="Generating"):
        formatted_prompts = [PROMPT_INPUT.format(input=prompt) for prompt in batch_prompts]
        outputs = llm.generate(formatted_prompts, sampling_params)
        
        # Process tokenized results
        output_ids = [] # shape: (batch_size, num_return_sequences, max_length)
        for output in outputs:
            prompt_ids = torch.tensor(output.prompt_token_ids, dtype=torch.long)
            completions = output.outputs
            completion_token_ids = []
            for comp in completions:
                comp_ids = torch.tensor(comp.token_ids, dtype=torch.long)
                token_ids = torch.cat([prompt_ids, comp_ids], dim=0) # concatenate prompt and completion token IDs
                token_ids = token_ids[:args.max_length]
                padding_length = args.max_length - token_ids.size(-1)
                if padding_length > 0:
                    token_ids = F.pad(
                        token_ids, 
                        (0, padding_length), 
                        value=llm.get_tokenizer().pad_token_id
                    )
                completion_token_ids.append(token_ids)
            output_ids.append(torch.stack(completion_token_ids))
        tokenized_results.append(torch.stack(output_ids))

        # Process raw results
        for output, prompt in zip(outputs, batch_prompts):
            formatted_prompt = output.prompt
            generated_texts = [gen.text for gen in output.outputs]
            full_texts = [formatted_prompt + gen.text for gen in output.outputs]
            raw_results.append({
                "prompt": prompt,
                "formatted_prompt": formatted_prompt,
                "generated_texts": generated_texts,
                "full_texts": full_texts,
            })

        if i % 20 == 0:
            torch.save(torch.cat(tokenized_results, dim=0), generate_pt_filepath)
            with open(generate_jsonl_filepath, 'w') as f:
                for result in raw_results:
                    f.write(json.dumps(result) + "\n")
    
    torch.save(torch.cat(tokenized_results, dim=0), generate_pt_filepath) # shape: (num_prompts, num_return_sequences, max_length)
    with open(generate_jsonl_filepath, 'w') as f:
        for result in raw_results:
            f.write(json.dumps(result) + "\n")
            
    print(f"✅ Generations completed. Results saved to \n{generate_pt_filepath} \nand \n{generate_jsonl_filepath}")

if __name__ == '__main__':
    main()
