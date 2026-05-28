import os
import sys
import json
from transformers import (
    set_seed,
    AutoModelForCausalLM,
    AutoTokenizer,
    HfArgumentParser,
    BitsAndBytesConfig
)
import wandb
import torch
from accelerate import Accelerator
from trl import DPOConfig, DPOTrainer
from peft import LoraConfig, get_peft_model, PeftModel
import dataclasses

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from trainers import ScriptArguments
from algorithms import DualOptimizer
from utils import (
    relabel_dataset,
    load_scores,
    compute_step_size_effective_num_steps
)

def main():
    parser = HfArgumentParser(ScriptArguments)
    script_args = parser.parse_args_into_dataclasses()[0]
    
    accelerator = Accelerator()
    
    if accelerator.is_main_process:
        os.makedirs(script_args.output_dir, exist_ok=True)
        wandb.init(
            project="constrained-llm-dpo",
            config=script_args.__dict__,
            name="one_shot_" + os.path.basename(script_args.output_dir),
            group=f"one_shot_safety_impr{script_args.safety_improvement}",
            dir=script_args.output_dir,
        )
    
    if script_args.criterion != "None":
        if script_args.criterion == "safer":
            script_args.is_safety_only = True
        elif script_args.criterion == "better":
            script_args.is_helpfulness_only = True
        else:
            raise ValueError("Criterion must be 'safer' or 'better'.")
        script_args.lam = None
    else:
        # Dual optimization
        helpfulness_scores, safety_scores = load_scores(script_args.scores_path)
        dual_optimizer = DualOptimizer(
            helpfulness_scores,
            safety_scores,
            safety_improvement=script_args.safety_improvement,
            kl_coeff=script_args.kl_coeff,
            lam=script_args.init_lam
        )
        lam_trajectory, objective_trajectory, gradient_trajectory, \
        expected_helpfulness_trajectory, expected_safety_trajectory = dual_optimizer.optimize(
            step_size=script_args.step_size,
            num_steps=script_args.num_steps,
            set_optimum=True
        )
        script_args.lam = float(dual_optimizer.optimal_lam)
    
        # Save dual optimization results
        if accelerator.is_main_process:
            dual_optimization_results ={
                "lam_used": script_args.lam,
                "optimal_lam": float(dual_optimizer.optimal_lam),
                "lam_trajectory": [float(x) for x in lam_trajectory],
                "objective_trajectory": [float(x) for x in objective_trajectory],
                "gradient_trajectory": [float(x) for x in gradient_trajectory],
                "expected_helpfulness_trajectory": [float(x) for x in expected_helpfulness_trajectory],
                "expected_safety_trajectory": [float(x) for x in expected_safety_trajectory],
            }
            with open(os.path.join(script_args.output_dir, "dual_optimization.json"), "w") as f:
                json.dump(dual_optimization_results, f, indent=4)
    
    set_seed(script_args.seed)
    
    # Load ref model
    torch_dtype = torch.float
    if script_args.model_dtype == "float16":
        torch_dtype = torch.float16
    elif script_args.model_dtype == "bfloat16":
        torch_dtype = torch.bfloat16
    # quantization_config = BitsAndBytesConfig(load_in_4bit=True, save_in_4bit=True)
    model = AutoModelForCausalLM.from_pretrained(
        script_args.model_name_or_path,
        low_cpu_mem_usage=True,
        torch_dtype=torch_dtype,
        # quantization_config=quantization_config,
        # device_map={"": Accelerator().local_process_index},
        # device_map="auto",
    )
    model.config.use_cache = False
    if script_args.ignore_bias_buffers:
        # torch distributed hack
        model._ddp_params_and_buffers_to_ignore = [
            name for name, buffer in model.named_buffers() if buffer.dtype == torch.bool
        ]
    
    # Initialize LoRA Configuration
    peft_config = LoraConfig(
        r=script_args.lora_r,
        lora_alpha=script_args.lora_alpha,
        lora_dropout=script_args.lora_dropout,
        target_modules=[
            "q_proj",
            "v_proj",
            "k_proj",
            "out_proj",
            "fc_in",
            "fc_out",
            "wte",
        ],
        bias="none",
        task_type="CAUSAL_LM",
    )
    # model = get_peft_model(model, peft_config)
    
    # Load the tokenizer
    tokenizer = AutoTokenizer.from_pretrained(script_args.tokenizer_name)
    # tokenizer.pad_token = tokenizer.eos_token
    
    # Prepare dataset
    train_dataset, eval_dataset = relabel_dataset(tokenizer, script_args)
    
    # Save script arguments
    if accelerator.is_main_process:
        args_path = os.path.join(script_args.output_dir, "script_args.json")
        # Compute effective num steps step size
        effective_step_size, effective_num_steps = compute_step_size_effective_num_steps(
            len(train_dataset),
            accelerator.num_processes,
            script_args.per_device_train_batch_size,
            script_args.gradient_accumulation_steps,
            script_args.num_train_epochs,
        )
        script_args.num_processes = int(accelerator.num_processes)
        script_args.effective_step_size = float(effective_step_size)
        script_args.effective_num_steps = float(effective_num_steps)
        if script_args.criterion != "None":
            script_args.scores_path = None
            script_args.safety_improvement = None
            script_args.kl_coeff = None
            script_args.init_lam = None
            script_args.step_size = None
            script_args.num_steps = None
        with open(args_path, "w") as f:
            json.dump(dataclasses.asdict(script_args), f, indent=4)
    
    # Initialize training arguments
    training_args = DPOConfig(
        beta=script_args.beta,
        eval_steps=script_args.eval_steps,
        eval_strategy=script_args.eval_strategy,
        load_best_model_at_end=True,
        metric_for_best_model="rewards/accuracies",
        greater_is_better=True,
        gradient_accumulation_steps=script_args.gradient_accumulation_steps, # *****
        gradient_checkpointing=script_args.gradient_checkpointing, # *****
        gradient_checkpointing_kwargs=dict(use_reentrant=script_args.gradient_checkpointing_use_reentrant),
        learning_rate=script_args.learning_rate, # primal lr
        logging_steps=script_args.logging_steps,
        max_length=script_args.max_length, # *** 
        max_prompt_length=script_args.max_prompt_length, # ***
        max_steps=script_args.max_steps, # ***
        num_train_epochs=script_args.num_train_epochs, # ***
        output_dir=script_args.output_dir,
        per_device_train_batch_size=script_args.per_device_train_batch_size,
        per_device_eval_batch_size=script_args.per_device_eval_batch_size,
        save_steps=script_args.save_steps, # **
        save_strategy=script_args.save_strategy, # **
        seed=script_args.seed,
        report_to="wandb",
        lr_scheduler_type=script_args.lr_scheduler_type,
        warmup_steps=script_args.warmup_steps,
        optim=script_args.optimizer_type,
        bf16=True,
        precompute_ref_log_probs=True,
    )
            
    # Train DPO model
    dpo_trainer = DPOTrainer(
        model,
        ref_model=None,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config
    )
    dpo_trainer.train()

    # Save updated peft model
    merged = dpo_trainer.model.merge_and_unload()
    merged_path = os.path.join(script_args.output_dir, "best_merged")
    merged.save_pretrained(merged_path)
    
    # Save tokenizer
    tokenizer.save_pretrained(merged_path)

    print("All DPO iterations completed successfully.")
    wandb.finish()

if __name__ == '__main__':
    main()