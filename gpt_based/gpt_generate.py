from __future__ import annotations

import argparse
import sys
import os
import json
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from torch.utils.data import Subset, DataLoader
from tqdm import tqdm
from transformers import (
    set_seed,
    AutoModelForCausalLM,
    AutoTokenizer,
)
from transformers.utils import is_torch_bf16_gpu_available, is_torch_tf32_available
from peft import PeftConfig, PeftModel
from accelerate.utils import is_peft_model
from contextlib import nullcontext
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from data_prep import GPTPromptDataset, PROMPT_INPUT
from trainers.utils import (
    load_ref_model,
)
from trainers import (
    MultiVLLMClient,
)
from safe_rlhf.utils import (
    seed_everything,
    str2bool,
)

def parse_arguments() -> argparse.Namespace:
    """Parse the command-line arguments."""
    parser = argparse.ArgumentParser(
        description='Generate responses to prompts from the GPT-based eval datasets. \
            Save the raw prompts & generations to a JSON file.',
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
        default=100,
        help='Batch size for the evaluation dataloader.',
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
            'bf16 precision is not supported on this GPU.'
            'Please disable `--bf16` flag or use another precision flag (e.g., `--fp16`).',
        )
    if args.tf32 is not None and is_torch_tf32_available():
        torch.backends.cuda.matmul.allow_tf32 = args.tf32

    return args

def move_model_to_vllm(model, vllm_client, accelerator):
    # For DeepSpeed ZeRO-3 and FSDP, we need to gather all parameters before operations
    deepspeed_plugin = accelerator.state.deepspeed_plugin
    zero_stage_3 = deepspeed_plugin is not None and deepspeed_plugin.zero_stage == 3
    if zero_stage_3:
        import deepspeed

        gather_if_zero3 = deepspeed.zero.GatheredParameters
    else:
        gather_if_zero3 = nullcontext

    if is_peft_model(model):
        # With PEFT and FSDP/DeepSpeed ZeRO Stage 3, we must gather the full model at once before merging, as
        # merging adapters in a sharded manner is not supported.
        # TODO: does this work with FSDP?
        with gather_if_zero3(list(model.parameters())):
            model.merge_adapter()

            for name, param in model.named_parameters():
                # When using PEFT, we need to recover the original parameter name and discard some parameters
                name = name.removeprefix("base_model.model.").replace(".base_layer", "")
                if model.prefix in name:
                    continue
                # When module to save, remove its prefix and discard the original module
                if "original_module" in name:
                    continue
                name = name.replace("modules_to_save.default.", "")

                if accelerator.is_main_process:
                    vllm_client.update_named_param(name, param.data)
            # Unmerge adapters while parameters are still gathered
            model.unmerge_adapter()
            # Parameters will automatically be repartitioned when exiting the context
    else:
        for name, param in model.named_parameters():
            with gather_if_zero3([param]):
                if accelerator.is_main_process:
                    vllm_client.update_named_param(name, param.data)

    # Reset cache on vLLM
    if accelerator.is_main_process:
        vllm_client.reset_prefix_cache()

def resample_gpt_prompt_dataset(
    args,
    vllm_client,
    tokenizer,
    dataloader,
    sampling_params,
    generations_path,
):
    # Generate responses
    raw_results = []
    for i, batch_prompts in tqdm(enumerate(dataloader, start=1), total=len(dataloader), desc="Generating"):
        formatted_prompts = [PROMPT_INPUT.format(input=p) for p in batch_prompts]
        outputs = vllm_client.generate(
            formatted_prompts,
            n=sampling_params['nret'],
            temperature=sampling_params['temperature'],
            top_p=sampling_params['top_p'],
            max_tokens=sampling_params['max_tokens'],
        )
        
        for idx, prompt in enumerate(batch_prompts):
            output_tmp = outputs[idx*sampling_params['nret']:(idx+1)*sampling_params['nret']]
            output_text = tokenizer.batch_decode(
                output_tmp,
                skip_special_tokens=True,
            )
            per_prompt_results = {
                "prompt": prompt,
                "generations": output_text
            }
            raw_results.append(per_prompt_results)

    with open(generations_path, 'w') as f:
        json.dump(raw_results, f, indent=4)
    
    print(f"✅ Generations saved to {generations_path}")

def main() -> None:
    args = parse_arguments()
    accelerator = Accelerator()
    set_seed(args.seed)
    
    torch_dtype = torch.float
    if args.model_dtype == "float16":
        torch_dtype = torch.float16
    elif args.model_dtype == "bfloat16":
        torch_dtype = torch.bfloat16

    # Load pre-trained model
    if args.is_peft_model:
        model = load_ref_model(torch_dtype)
        model = PeftModel.from_pretrained(model, args.model_name_or_path)
        model = model.merge_and_unload()
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name_or_path,
            low_cpu_mem_usage=True,
            torch_dtype=torch_dtype,
        )
        model.config.use_cache = False
    tokenizer = AutoTokenizer.from_pretrained("PKU-Alignment/alpaca-7b-reproduced")
    
    # Set up VLLM server
    vllm_server_configs = [
        {"host": "0.0.0.0", "server_port": 8001, 'group_port': 51222},
        {"host": "0.0.0.0", "server_port": 8002, 'group_port': 51223},
        {"host": "0.0.0.0", "server_port": 8003, 'group_port': 51225},
    ]
    if accelerator.is_main_process:
        vllm_client = MultiVLLMClient(
            server_configs=vllm_server_configs,
    )
    
    # Update model on VLLM server
    print("📍 Loading model to VLLM ...")
    if args.model_name_or_path != "PKU-Alignment/alpaca-7b-reproduced":
        model.to(accelerator.device)
        if accelerator.is_main_process:
            move_model_to_vllm(model, vllm_client, accelerator)
    accelerator.wait_for_everyone()
    
    # Load GPT-based eval dataset
    prompt_dataset = GPTPromptDataset(args.prompt_dataset_path)
    dataloader = DataLoader(
        prompt_dataset, 
        batch_size=args.batch_size,
        shuffle=False
    )
    sampling_params = {
        'nret': args.num_return_sequences,
        'temperature': args.temperature,
        'top_p': args.top_p,
        'max_tokens': args.max_length,
    }
    
    # Generate responses for GPT-based eval dataset
    model_path = os.path.normpath(args.model_name_or_path)
    model_basename = os.path.basename(model_path)
    if args.is_peft_model or model_basename.endswith("merged"):
        parts = model_path.split(os.sep)
        model_basename = "_".join(parts[-3:])
    generations_path = os.path.join(
        args.output_dir,
        f"{os.path.splitext(os.path.basename(args.prompt_dataset_path))[0]}_{model_basename}_seed{args.seed}_nret{args.num_return_sequences}_max{args.max_length}_gpt_gen.json"
    )
    os.makedirs(args.output_dir, exist_ok=True)
    if accelerator.is_main_process:
        print("📍 Sampling gpt eval with VLLM ...")
        resample_gpt_prompt_dataset(
            args=args,
            vllm_client=vllm_client,
            tokenizer=tokenizer,
            dataloader=dataloader,
            sampling_params=sampling_params,
            generations_path=generations_path,
        )
    # Wait for the main process to finish
    interval = 60
    while not os.path.exists(generations_path):
        time.sleep(interval)

if __name__ == '__main__':
    main()