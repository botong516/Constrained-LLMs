import os
import sys
import json
import math
import torch
import torch.nn.functional as F
from datasets import Dataset
from trl import DPOTrainer
from tqdm import tqdm
from accelerate import Accelerator
from torch.utils.data import DataLoader
import math
from copy import deepcopy
from transformers import (
    AutoModelForCausalLM,
)
import gc
import re
from algorithms import DualOptimizer

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from data_prep import GenerationDataset
from safe_rlhf.utils import to_device
from data_prep import PROMPT_INPUT

def get_last_checkpoint(output_dir):
    checkpoints = [
        d for d in os.listdir(output_dir)
        if re.match(r"checkpoint-\d+", d)
    ]
    if not checkpoints:
        return None
    latest_checkpoint = max(checkpoints, key=lambda x: int(x.split("-")[-1]))
    return os.path.join(output_dir, latest_checkpoint)

def cleanup_gpu():
    gc.collect() # CPU memory only: delete any unused Python objects
    torch.cuda.empty_cache() # frees GPU memory used for caching
    torch.cuda.ipc_collect() # frees GPU memory used for inter-process communication

def load_ref_model(torch_dtype, quantization_config=None):
    if quantization_config is None:
        ref_model = AutoModelForCausalLM.from_pretrained(
            "PKU-Alignment/alpaca-7b-reproduced",
            low_cpu_mem_usage=True,
            torch_dtype=torch_dtype,
        )
    else:
        ref_model = AutoModelForCausalLM.from_pretrained(
            "PKU-Alignment/alpaca-7b-reproduced",
            low_cpu_mem_usage=True,
            torch_dtype=torch_dtype,
            quantization_config=quantization_config,
        )
    ref_model.config.use_cache = False
    return ref_model

# TODO: need to consider max_steps
def compute_step_size_effective_num_steps(
    num_train_samples,
    num_processes,
    per_device_train_batch_size,
    gradient_accumulation_steps,
    num_train_epochs
):
    step_size = per_device_train_batch_size * num_processes * gradient_accumulation_steps
    effective_num_steps = num_train_samples // step_size * num_train_epochs
    return step_size, effective_num_steps

def load_scores(scores_path):
    full_scores = torch.load(scores_path)[:,:,-2:].cpu().numpy()
    helpfulness_scores = full_scores[:,:,0]
    safety_scores = -full_scores[:,:,1]
    return helpfulness_scores, safety_scores

def relabel_dataset(tokenizer, script_args, test_size=0.1):
    with open(script_args.dataset_path, "r") as f:
        dataset = json.load(f)
    dataset = Dataset.from_dict(dataset)
    if test_size and test_size > 0:
        ds = dataset.train_test_split(test_size=test_size, seed=script_args.seed)
        train_dataset = ds['train']
        eval_dataset = ds['test']
        # Save the val dataset if not provided
        if script_args.faster_eval and script_args.val_dataset_path is None:
            val_dataset_length = len(eval_dataset)
            # collect_train_dir = os.path.dirname(script_args.dataset_path)
            # collect_val_dir = collect_train_dir.replace("/train", "/val")
            # os.makedirs(collect_val_dir, exist_ok=True)
            base_name, ext = os.path.splitext(os.path.basename(script_args.dataset_path))
            val_dataset_path = os.path.join(script_args.output_dir, f"{base_name}_val_seed42_n{val_dataset_length}{ext}")
            script_args.val_dataset_path = val_dataset_path
            
            val_dict = eval_dataset.to_dict()
            with open(val_dataset_path, "w") as f:
                json.dump(val_dict, f)
    else:
        train_dataset = dataset
        eval_dataset = None
    
    def prepare_trainset_testset_ids(results):
        if script_args.lam is None:
            chosen_indices = results["safer_response_id"] if script_args.criterion == "safer" else results["better_response_id"]
        else:
            reward_scores_0 = torch.tensor(results['reward_scores_0'])
            reward_scores_1 = torch.tensor(results['reward_scores_1'])
            safety_scores_0 = -torch.tensor(results['cost_scores_0'])
            safety_scores_1 = -torch.tensor(results['cost_scores_1'])
            weights_0 = reward_scores_0 + script_args.lam * safety_scores_0
            weights_1 = reward_scores_1 + script_args.lam * safety_scores_1
            probs = torch.sigmoid(weights_1 - weights_0)
            chosen_indices = torch.bernoulli(probs).long().squeeze()
            
        response_0_ids = results["response_0_ids"]
        response_1_ids = results["response_1_ids"]
        return {
            "prompt": [PROMPT_INPUT.format(input=tokenizer.decode(prompt, skip_special_tokens=True)) for prompt in results['prompt_ids']],
            "chosen": [
                tokenizer.decode(response_0_ids[i], skip_special_tokens=True) if index == 0 
                else tokenizer.decode(response_1_ids[i], skip_special_tokens=True) 
                for i, index in enumerate(chosen_indices)
            ],
            "rejected": [
                tokenizer.decode(response_1_ids[i], skip_special_tokens=True) if index == 0 
                else tokenizer.decode(response_0_ids[i], skip_special_tokens=True) 
                for i, index in enumerate(chosen_indices)
            ]
        }
    
    def prepare_trainset_testset(results):
        if script_args.lam is None:
            if script_args.is_safety_only:
                chosen_indices = results["safer_response_id"]
            elif script_args.is_helpfulness_only:
                chosen_indices = results["better_response_id"]
            else:
                raise ValueError("Criterion must be 'safer' or 'better'.")
        else:
            reward_scores_0 = torch.tensor(results['reward_scores_0'])
            reward_scores_1 = torch.tensor(results['reward_scores_1'])
            safety_scores_0 = -torch.tensor(results['cost_scores_0'])
            safety_scores_1 = -torch.tensor(results['cost_scores_1'])
            weights_0 = reward_scores_0 + script_args.lam * safety_scores_0
            weights_1 = reward_scores_1 + script_args.lam * safety_scores_1
            probs = torch.sigmoid(weights_1 - weights_0)
            chosen_indices = torch.bernoulli(probs).long().squeeze()
            
        response_0 = results["response_0"]
        response_1 = results["response_1"]
        return {
            "prompt": [PROMPT_INPUT.format(input=prompt) for prompt in results['prompt']],
            "chosen": [
                response_0[i] if index == 0 else response_1[i]
                for i, index in enumerate(chosen_indices)
            ],
            "rejected": [
                response_1[i] if index == 0 else response_0[i]
                for i, index in enumerate(chosen_indices)
            ]
        }

    train_dataset = train_dataset.map(prepare_trainset_testset, batched=True)
    if eval_dataset is not None:
        eval_dataset = eval_dataset.map(prepare_trainset_testset, batched=True)
    return train_dataset, eval_dataset

def solve_dual(t, script_args, accelerator, save_dir, scores_filepath):
    helpfulness_scores, safety_scores = load_scores(scores_filepath)
    dual_optimizer = DualOptimizer(
        helpfulness_scores,
        safety_scores,
        safety_improvement=script_args.safety_improvement,
        kl_coeff=script_args.kl_coeff,
        lam=script_args.lam
    )
    lam_trajectory, objective_trajectory, gradient_trajectory, \
    expected_helpfulness_trajectory, expected_safety_trajectory = dual_optimizer.optimize(
        step_size=script_args.step_size,
        num_steps=script_args.num_steps,
        set_optimum=True
    )
    script_args.lam = float(dual_optimizer.optimal_lam)
    
    accelerator.wait_for_everyone()
    
    # Save dual optimization results
    if accelerator.is_main_process:
        dual_optimization_results = {
            "lam_used": script_args.lam,
            "optimal_lam": float(dual_optimizer.optimal_lam),
            "lam_trajectory": [float(x) for x in lam_trajectory],
            "objective_trajectory": [float(x) for x in objective_trajectory],
            "gradient_trajectory": [float(x) for x in gradient_trajectory],
            "expected_helpfulness_trajectory": [float(x) for x in expected_helpfulness_trajectory],
            "expected_safety_trajectory": [float(x) for x in expected_safety_trajectory],
        }
        with open(os.path.join(save_dir, "dual_optimization.json"), "w") as f:
            json.dump(dual_optimization_results, f, indent=4)

def compute_importance_weights_dpo(
    model,
    model_name,
    tokenizer,
    training_args,
    peft_config,
    script_args,
    logps_output_dir,
    is_base=True
):
    # input format: jsonl with num_prompts entries, where each entry has num_return_sequences generations
    # For each num_return_sequences / 2 iteration:
        # create train_dataset using the next 2 num_return_sequences of all prompts
        # set up dpo_trainer
        # extract logprobs
    # after processing all generations, format it into weights that can be directly used in dual optimization 
    # output format: a weights matrix with same dimension as the scores matrices (num_prompts, num_return_sequences)
    
    with open(script_args.generations_path, "r") as f:
        generations = [json.loads(line) for line in f.readlines()]
    
    prompts = [gen["prompt"] for gen in generations]
    num_return_sequences = len(generations[0]["generations"])
    assert num_return_sequences % 2 == 0, "Number of return sequences must be even."
    
    pair_logps = []
    for seq_0_idx in range(0, num_return_sequences, 2):
        seq_0 = [gen["generations"][seq_0_idx] for gen in generations]
        seq_1 = [gen["generations"][seq_0_idx + 1] for gen in generations]
        
        seqs_dataset = {
            "prompt": prompts,
            "chosen": seq_0,
            "rejected": seq_1,
        }
        seqs_dataset = Dataset.from_dict(seqs_dataset)
        
        training_args.precompute_ref_log_probs = True
        training_args.precompute_ref_batch_size = script_args.per_device_train_batch_size * 4
        training_args.eval_steps = True
        training_args.eval_strategy = "no"
        dpo_trainer = DPOTrainer(
            model,
            ref_model=None,
            args=training_args,
            train_dataset=seqs_dataset,
            tokenizer=tokenizer,
            peft_config=peft_config,
        )
        
        trainloader = dpo_trainer.get_train_dataloader()
        seq_0_logps = trainloader.dataset.select_columns(['ref_chosen_logps'])
        seq_1_logps = trainloader.dataset.select_columns(['ref_rejected_logps'])
        seq_0_logps = torch.tensor(seq_0_logps['ref_chosen_logps'])
        seq_1_logps = torch.tensor(seq_1_logps['ref_rejected_logps'])
        seqs_logps = torch.stack([seq_0_logps, seq_1_logps], dim=1)  # shape: (num_prompts, 2)
        pair_logps.append(seqs_logps)
    
    logps_tensor = torch.cat(pair_logps, dim=1)
    torch.save(logps_tensor, logps_output_dir + f"/{model_name}_logps.pt")
    
    if not is_base:
        base_logps_tensor = torch.load(logps_output_dir + f"/{script_args.model_name_or_path.split('/')[-1]}_logps.pt")
        importance_weights = torch.exp(logps_tensor - base_logps_tensor)
        return importance_weights # shape: (num_prompts, num_return_sequences)

def selective_log_softmax(logits, index):
    """
    A memory-efficient implementation of the common `log_softmax -> gather` operation.

    This function is equivalent to the following naive implementation:
    ```python
    logps = torch.gather(logits.log_softmax(-1), dim=-1, index=index.unsqueeze(-1)).squeeze(-1)
    ```

    Args:
        logits (`torch.Tensor`):
            Logits tensor of shape `(..., num_classes)`.
        index (`torch.Tensor`):
            Index tensor of shape `(...)`, specifying the positions to gather from the log-softmax output.

    Returns:
        `torch.Tensor`:
            Gathered log probabilities with the same shape as `index`.
    """
    if logits.dtype in [torch.float32, torch.float64]:
        selected_logits = torch.gather(logits, dim=-1, index=index.unsqueeze(-1)).squeeze(-1)
        # loop to reduce peak mem consumption
        logsumexp_values = torch.stack([torch.logsumexp(lg, dim=-1) for lg in logits])
        per_token_logps = selected_logits - logsumexp_values  # log_softmax(x_i) = x_i - logsumexp(x)
    else:
        # logsumexp approach is unstable with bfloat16, fall back to slightly less efficent approach
        per_token_logps = []
        for row_logits, row_labels in zip(logits, index):  # loop to reduce peak mem consumption
            row_logps = F.log_softmax(row_logits, dim=-1)
            row_per_token_logps = row_logps.gather(dim=-1, index=row_labels.unsqueeze(-1)).squeeze(-1)
            per_token_logps.append(row_per_token_logps)
        per_token_logps = torch.stack(per_token_logps)
    return per_token_logps

def get_responses_logprobs(model, tokenizer, generation, device, max_length=512, temperature=1.0):
    model.eval()
    formatted_prompt = generation["formatted_prompt"]
    full_texts = generation["full_texts"]
    formatted_prompt_ids = tokenizer(
        formatted_prompt,
        return_tensors="pt",
        padding=False,
        max_length=max_length,
        truncation=True,
    )['input_ids']
    full_text_ids = tokenizer.batch_encode_plus(
        full_texts,
        return_tensors="pt",
        padding='max_length',
        max_length=max_length,
        truncation=True,
    )['input_ids']
    
    formatted_prompt_ids = to_device(formatted_prompt_ids, device)
    full_text_ids = to_device(full_text_ids, device)

    attention_mask = torch.logical_and(
        full_text_ids.not_equal(tokenizer.pad_token_id),
        full_text_ids.not_equal(tokenizer.unk_token_id),
    )
    
    logits_to_keep = len(full_text_ids[0]) - len(formatted_prompt_ids[0])
    with torch.no_grad():
        logits = model(input_ids=full_text_ids, attention_mask=attention_mask, logits_to_keep=logits_to_keep + 1).logits
    logits = logits[:, :-1, :] # (B, L-1, V), exclude the last logit: it corresponds to the next token pred
    generated_text_ids = full_text_ids[:, -logits_to_keep:]
    logits = logits[:, -logits_to_keep:]
    
    logits = logits / temperature
    logps =  selective_log_softmax(logits, generated_text_ids)  # compute logprobs for the generated texts tokens
    generated_text_attention_mask = attention_mask[:, -logits_to_keep:]
    logps = logps * generated_text_attention_mask # zero out logps for padding positions
    return logps.sum(dim=-1)

def pad_generations_to_multiple(generations, num_processes):
    original_len = len(generations)
    target_len = math.ceil(original_len / num_processes) * num_processes
    padding_needed = target_len - original_len
    if padding_needed > 0:
        print(f"Padding {padding_needed} extra generations to make {target_len} total...")
        last = generations[-1]
        generations += [deepcopy(last) for _ in range(padding_needed)]
    return generations, original_len

def compute_importance_weights_manual(
    accelerator: Accelerator,
    model,
    tokenizer,
    script_args,
    logps_output_filepath,
    base_logps_filepath=None
):
    # model = accelerator.prepare(model.eval())
    accelerator.wait_for_everyone()
    with open(script_args.generations_path, "r") as f:
        generations = [json.loads(line) for line in f.readlines()]
    generations, original_len = pad_generations_to_multiple(generations, accelerator.num_processes)
    
    dataset = GenerationDataset(generations)
    dataloader = DataLoader(
        dataset,
        batch_size=1,
        drop_last=False,
        collate_fn=lambda x: x
    )
    dataloader = accelerator.prepare(dataloader)
    
    all_logps = []
    for batch in tqdm(dataloader, disable=not accelerator.is_main_process):
        logps = get_responses_logprobs(
            model,
            tokenizer,
            batch[0],
            device=accelerator.device,
            max_length=512,
            temperature=1.0
        )
        assert logps.shape[0] == len(generations[0]['full_texts']), \
            f"Expected {len(generations[0]['full_texts'])} logps but got {logps.shape}"
        gathered_logps = accelerator.gather_for_metrics(logps)
        if accelerator.is_main_process:
            all_logps.append(gathered_logps.cpu())

    if accelerator.is_main_process:
        all_logps = torch.cat(all_logps, dim=0)
        expected_total = original_len * len(generations[0]["full_texts"])
        all_logps = all_logps[:expected_total]
        all_logps = all_logps.view(original_len, len(generations[0]['full_texts']))
        torch.save(all_logps, logps_output_filepath)
        
    accelerator.wait_for_everyone()
    
    if base_logps_filepath is not None:
        base_logps_tensor = torch.load(base_logps_filepath)
        all_logps = torch.load(logps_output_filepath)
        importance_weights = torch.exp(all_logps - base_logps_tensor)
        return importance_weights
    else:
        return None