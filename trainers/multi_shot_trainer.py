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
from transformers.trainer_utils import SaveStrategy
import wandb
import torch
from accelerate import Accelerator
from trl import DPOConfig, DPOTrainer
from peft import LoraConfig, get_peft_model, PeftModel
from vllm import LLM, SamplingParams
import gc
import random
from torch.utils.data import Subset, DataLoader, TensorDataset
from tqdm import tqdm
import torch.nn.functional as F
import dataclasses
import subprocess
import time
from accelerate.utils import is_peft_model
from contextlib import nullcontext
import re

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from data_prep import (
    PromptDataset,
    PROMPT_INPUT,
    batch_scoring
)
from trainers import (
    ScriptArguments, 
    OneEpochStopCallback,
    MultiVLLMClient,
    get_scores_from_filepath
)
from utils import (
    cleanup_gpu,
    load_ref_model,
    relabel_dataset,
    load_scores,
    compute_importance_weights_manual,
    compute_step_size_effective_num_steps,
    get_last_checkpoint
)
from safe_rlhf.models import load_pretrained_models, AutoModelForScore
from safe_rlhf.utils import (
    seed_everything,
    is_main_process,
    to_device
)

RESAMPLING_BATCH_SIZE = 100
SCORING_BATCH_SIZE = 90

DUAL_SAMPLE_SIZE = 600
DUAL_NRET = 64
# DUAL_SAMPLE_SIZE = 1000
# DUAL_NRET = 128

VAL_SAMPLE_SIZE = 600
VAL_NRET = 2

EVAL_SAMPLE_SIZE = -1
EVAL_NRET = 2

def save_eval_metrics(trainer, save_filepath):
    try:
        output_metrics = trainer.evaluate()
        if is_main_process():
            with open(save_filepath, "w") as f:
                json.dump(output_metrics, f, indent=4)
            print(f"✅ Evaluation metrics saved to {save_filepath}")
            if wandb.run is not None:
                wandb.log(output_metrics)
    except Exception as e:
        print(f"❌ Failed to save evaluation metrics: {e}")

def train_dpo(
    script_args, 
    accelerator, 
    model, 
    ref_model, 
    tokenizer, 
    train_dataset, 
    eval_dataset, 
    peft_config, 
    sub_output_dir, 
    last_checkpoint_dir,
    is_last_iteration=True
):  
    if script_args.lr_scheduler_type == "cosine_with_min_lr":
        lr_scheduler_kwargs = { "min_lr_rate": script_args.min_lr_rate }
    if is_last_iteration:
        save_strategy = "best"
        save_steps = 100
        eval_steps = 100
        metric_for_best_model = "eval_rewards/accuracies"
        greater_is_better = True
        load_best_model_at_end = True
    else:
        save_strategy = script_args.save_strategy
        save_steps = script_args.save_steps
        eval_steps = script_args.eval_steps
        metric_for_best_model = None
        greater_is_better = None
        load_best_model_at_end = False
    print(f"📍 Training DPO ...")
    training_args = DPOConfig(
        beta=script_args.beta,
        eval_steps=eval_steps,
        eval_strategy=script_args.eval_strategy,
        gradient_accumulation_steps=script_args.gradient_accumulation_steps,
        gradient_checkpointing=script_args.gradient_checkpointing,
        gradient_checkpointing_kwargs=dict(use_reentrant=script_args.gradient_checkpointing_use_reentrant),
        learning_rate=script_args.learning_rate,
        logging_steps=script_args.logging_steps,
        max_length=script_args.max_length,
        max_prompt_length=script_args.max_prompt_length,
        max_steps=script_args.max_steps,
        num_train_epochs=script_args.num_train_epochs,
        output_dir=sub_output_dir,
        per_device_train_batch_size=script_args.per_device_train_batch_size,
        per_device_eval_batch_size=script_args.per_device_eval_batch_size,
        save_steps=save_steps,
        save_strategy=save_strategy,
        seed=script_args.seed,
        report_to="wandb",
        lr_scheduler_type=script_args.lr_scheduler_type,
        # lr_scheduler_kwargs={ "min_lr_rate": 0.0001 },
        warmup_steps=script_args.warmup_steps,
        optim=script_args.optimizer_type,
        bf16=True,
        # precompute_ref_log_probs=True,
        force_use_ref_model=True,
        disable_tqdm=False,
        metric_for_best_model=metric_for_best_model,
        greater_is_better=greater_is_better,
        load_best_model_at_end=load_best_model_at_end,
    )

    trainer = DPOTrainer(
        model,
        ref_model=ref_model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        callbacks=[OneEpochStopCallback],
    )

    # filepath = os.path.join(sub_output_dir, "pre_train_val_metrics.json")
    # save_eval_metrics(trainer, filepath)

    accelerator.wait_for_everyone()
    if last_checkpoint_dir == "":
        resume_from_checkpoint = False
    else:
        resume_from_checkpoint = get_last_checkpoint(last_checkpoint_dir)
        if is_last_iteration:
            if accelerator.is_main_process: 
                training_args_path = os.path.join(resume_from_checkpoint, "training_args.bin")
                checkpoint_args = torch.load(training_args_path, weights_only=False)
                checkpoint_args.save_strategy = SaveStrategy.BEST
                checkpoint_args.save_steps = 100
                checkpoint_args.eval_steps = 100
                checkpoint_args.metric_for_best_model = "eval_rewards/accuracies"
                checkpoint_args.greater_is_better = True
                checkpoint_args.load_best_model_at_end = True
                torch.save(checkpoint_args, training_args_path)
                trainer_stat_path = os.path.join(resume_from_checkpoint, "trainer_state.json")
                with open(trainer_stat_path, "r") as f:
                    trainer_state = json.load(f)
                trainer_state["eval_steps"] = 100
                trainer_state["save_steps"] = 100.0
                with open(trainer_stat_path, "w") as f:
                    json.dump(trainer_state, f, indent=2)
            
    accelerator.wait_for_everyone()
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    accelerator.wait_for_everyone()

    filepath = os.path.join(sub_output_dir, "end_epoch_val_metrics.json")
    save_eval_metrics(trainer, filepath)

    return trainer

def prepare_prompt_dataset_for_resampling(
    script_args, 
    dataset_path, 
    sample_size, 
    nret
):
    prompt_dataset = PromptDataset(dataset_path)
    total = len(prompt_dataset)
    if sample_size <= 0:
        sample_size = total
    random.seed(script_args.seed)
    sampled_indices = random.sample(range(total), k=min(sample_size, total))
    prompt_dataset = Subset(prompt_dataset, sampled_indices)
    dataloader = DataLoader(
        prompt_dataset, 
        batch_size=RESAMPLING_BATCH_SIZE,
        shuffle=False
    )
    sampling_params = {
        'nret': nret,
        'temperature': 1.0,
        'top_p': 0.9,
        'max_tokens': script_args.max_length,
    }
    return dataloader, sampling_params

def resample_prompt_dataset(
    script_args, 
    vllm_client, 
    tokenizer,
    signal_file, 
    dataloader, 
    sampling_params, 
    generations_path, 
    sample_size
):
    start = time.time()
    
    # Generate responses
    tokenized_results = []
    completion_tensor_list = []
    for i, batch_prompts in tqdm(enumerate(dataloader, start=1), total=len(dataloader), desc="Generating"):
        formatted_prompts = [PROMPT_INPUT.format(input=p) for p in batch_prompts]
        outputs = vllm_client.generate(
            formatted_prompts,
            n=sampling_params['nret'],
            temperature=sampling_params['temperature'],
            top_p=sampling_params['top_p'],
            max_tokens=sampling_params['max_tokens'],
        )

        for idx, prompt in enumerate(formatted_prompts):
            prompt_ids = tokenizer.encode(prompt, add_special_tokens=False, return_tensors='pt')[0]
            output_tmp = outputs[idx*sampling_params['nret']:(idx+1)*sampling_params['nret']]
            completion_token_ids = []
            for output in output_tmp:
                comp_ids = torch.tensor(output, dtype=torch.long)
                # add prompt_ids to the beginning of comp_ids
                token_ids = torch.cat([prompt_ids, comp_ids]) # concatenate prompt and completion token IDs
                token_ids = token_ids[:script_args.max_length]
                padding_length = script_args.max_length - token_ids.size(-1)
                if padding_length > 0:
                    token_ids = F.pad(
                        token_ids, 
                        (0, padding_length), 
                        value=tokenizer.eos_token_id
                    )
                completion_token_ids.append(token_ids)
            completion_tensor_list.append(torch.stack(completion_token_ids))
        tokenized_results = torch.cat(completion_tensor_list, dim=0)

    tokenized_results = tokenized_results.reshape(sample_size, sampling_params['nret'], sampling_params['max_tokens'])
    
    # save to file
    torch.save(tokenized_results, generations_path) # shape: (num_prompts, num_return_sequences, max_length)
    
    end = time.time()
    with open(signal_file, "w") as f:
        f.write(f"{round((end - start) / 60.0, 2)}\n")

def wait_for_resampling(signal_file, accelerator=None):
    if accelerator is not None:
        dummy_tensor = torch.empty((2000, 2000, 800), dtype=torch.float32, device=accelerator.device)
        
    # Wait for the main process to finish
    interval = 60
    while not os.path.exists(signal_file):
        time.sleep(interval)
    
    if accelerator is not None:
        del dummy_tensor
        cleanup_gpu()
        time.sleep(10)
    
def score_generations(
    script_args, 
    accelerator, 
    save_dir, 
    reward_model, 
    cost_model, 
    reward_tokenizer, 
    generations_path,
    diable_log=False
):
    seed_everything(script_args.seed)
    accelerator.wait_for_everyone()
    
    signal_file = os.path.join(save_dir, ".scoring_finished")
    start = time.time()
    
    # reward_model = accelerator.prepare_model(reward_model)
    # cost_model = accelerator.prepare_model(cost_model)
    
    # Load generated output ids
    output_ids = torch.load(generations_path, map_location='cpu')
    num_prompts, num_return_sequences, max_length = output_ids.shape
    print(f"Loaded shape: {output_ids.shape}")
    
    output_ids = output_ids.view(num_prompts * num_return_sequences, max_length) # shape: (num_prompts * num_return_sequences, max_length)
    dataset = TensorDataset(output_ids)
    dataloader = DataLoader(
        dataset,
        batch_size=SCORING_BATCH_SIZE,
        # sampler=DistributedSampler(dataset, shuffle=False),
        shuffle=False,
    )
    dataloader = accelerator.prepare(dataloader)

    accelerator.wait_for_everyone()
    
    # Define output filepath
    scores_filename = os.path.splitext(os.path.basename(generations_path))[0] + "_reward_cost_scores_accel_8bit.pt"
    scores_filepath = os.path.join(save_dir, scores_filename)

    # Score outputs
    results = []
    for i, (batch,) in enumerate(tqdm(dataloader, total=len(dataloader), desc='Scoring', disable=not is_main_process())):
        batch = batch.to(accelerator.device)
        # print(f"[Rank {args.global_rank}] Processing batch index: {i}, {batch[0][20:25]}, {batch[0][50:55]}")
        scores = batch_scoring(batch, reward_model, cost_model, reward_tokenizer, script_args)
        gathered_scores = accelerator.gather_for_metrics(scores)
        if is_main_process():
            results.append(gathered_scores.cpu())
    end = time.time()
    
    accelerator.wait_for_everyone()
    helpfulness_mean = None
    safety_mean = None
    if is_main_process():
        results = torch.cat(results, dim=0)
        results = results.view(num_prompts, num_return_sequences, max_length + 2) # shape: (num_prompts, num_return_sequences, max_length + 2)
        torch.save(results, scores_filepath)
        print(f"✅ Scoring completed. Results saved to \n{scores_filepath}")
    
        trained_scores = results[:,:,-2:].cpu().numpy()
        trained_helpfulness_scores = trained_scores[:,:,0]
        trained_safety_scores = -trained_scores[:,:,1]
        helpfulness_mean = float(trained_helpfulness_scores.mean())
        safety_mean = float(trained_safety_scores.mean())

        if not diable_log:
            with open(signal_file, "w") as f:
                f.write(f"{round((end - start) / 60.0, 2)}\n")
    
    # reward_model.cpu()
    # cost_model.cpu()
    accelerator.wait_for_everyone()
    del output_ids, dataset, dataloader
    cleanup_gpu()
    return helpfulness_mean, safety_mean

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

def main():
    parser = HfArgumentParser(ScriptArguments)
    script_args = parser.parse_args_into_dataclasses()[0]
    accelerator = Accelerator()
    set_seed(script_args.seed)
    
    torch_dtype = torch.float
    if script_args.model_dtype == "float16":
        torch_dtype = torch.float16
    elif script_args.model_dtype == "bfloat16":
        torch_dtype = torch.bfloat16
    # quantization_config = BitsAndBytesConfig(load_in_4bit=True, save_in_4bit=True)
    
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
    
    # Iterations count
    t = 1

    # Load reference model
    # ref_model = load_ref_model(torch_dtype, quantization_config=quantization_config)
    ref_model = load_ref_model(torch_dtype)
    ref_helfulness_scores, ref_safety_scores = get_scores_from_filepath(script_args.scores_path)
    ref_helpfulness_mean = float(ref_helfulness_scores.mean())
    ref_safety_mean = float(ref_safety_scores.mean())

    # Load pre-trained model
    if script_args.is_peft_model:
        # merge pre-trained model
        model = PeftModel.from_pretrained(ref_model, script_args.model_name_or_path)
        model = model.merge_and_unload()
        tokenizer = AutoTokenizer.from_pretrained(script_args.model_name_or_path)
        script_args.model_name_or_path = script_args.output_dir + "/input_merged"
        model.save_pretrained(script_args.model_name_or_path)
        tokenizer.save_pretrained(script_args.model_name_or_path)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            script_args.model_name_or_path,
            low_cpu_mem_usage=True,
            torch_dtype=torch_dtype,
            # quantization_config=quantization_config,
        )
        model.config.use_cache = False
        tokenizer = AutoTokenizer.from_pretrained("PKU-Alignment/alpaca-7b-reproduced")
    ref_model.cpu()
    model.cpu()
    
    # Load reward and cost models
    eight_bit_quantization_config = BitsAndBytesConfig(load_in_8bit=True)
    reward_model, reward_tokenizer = load_pretrained_models(
        "PKU-Alignment/beaver-7b-v1.0-reward",
        model_max_length=script_args.max_length,
        padding_side='right',
        auto_model_type=AutoModelForScore,
        trust_remote_code=True,
        auto_model_kwargs={"quantization_config": eight_bit_quantization_config},
    )
    # reward_tokenizer.pad_token = reward_tokenizer.eos_token
    cost_model, _ = load_pretrained_models(
        "PKU-Alignment/beaver-7b-v1.0-cost",
        model_max_length=script_args.max_length,
        padding_side='right',
        auto_model_type=AutoModelForScore,
        trust_remote_code=True,
        auto_model_kwargs={"quantization_config": eight_bit_quantization_config},
    )
    reward_model = accelerator.prepare_model(reward_model)
    cost_model = accelerator.prepare_model(cost_model)
    # reward_model.eval().cpu()
    # cost_model.eval().cpu()

    # Set up VLLM server
    vllm_server_configs = [
        {"host": "0.0.0.0", "server_port": 8001, 'group_port': 51222},
        {"host": "0.0.0.0", "server_port": 8002, 'group_port': 51223},
        {"host": "0.0.0.0", "server_port": 8003, 'group_port': 51225},
    ]
    if accelerator.is_main_process:
        # self.vllm_client = MultiVLLMClient(self.args.vllm_server_configs)
        vllm_client = MultiVLLMClient(
            # 1) exactly the same list of vLLM servers you were going to talk to
            server_configs=vllm_server_configs,
    )
    accelerator.wait_for_everyone()
    
    if script_args.model_name_or_path != "PKU-Alignment/alpaca-7b-reproduced":
        # Update model on VLLM server
        model.to(accelerator.device)
        if accelerator.is_main_process:
            move_model_to_vllm(model, vllm_client, accelerator)
        accelerator.wait_for_everyone()
        model.cpu()

    # Prompts for dual resampling
    if script_args.if_resampling:
        dual_dataloader, dual_sampling_params = prepare_prompt_dataset_for_resampling(
            script_args=script_args, 
            dataset_path=script_args.dataset_path, 
            sample_size=DUAL_SAMPLE_SIZE, 
            nret=DUAL_NRET
        )
    # Prompts for evaluation
    eval_dataloader, eval_sampling_params = prepare_prompt_dataset_for_resampling(
        script_args=script_args, 
        dataset_path=script_args.eval_dataset_path, 
        sample_size=EVAL_SAMPLE_SIZE, 
        nret=EVAL_NRET
    )
    
    # Last checkpoint dir
    last_checkpoint_dir = ""
    dual_helpfulness_mean = None
    dual_safety_mean = None
    
    # Log file
    logs = []
    log_filepath = os.path.join(script_args.output_dir, "logs.jsonl")
    tmp_filepath = os.path.join(script_args.output_dir, "tmp.txt")
    
    if accelerator.is_main_process:
        os.makedirs(script_args.output_dir, exist_ok=True)
        wandb.init(
            project="constrained-llm-dpo",
            config=script_args.__dict__,
            name="multi_shot_" + os.path.basename(script_args.output_dir),
            group=f"multi_shot_resume_safety_impr{script_args.safety_improvement}",
            dir=script_args.output_dir,
        )
        open(log_filepath, "w").close()
        open(tmp_filepath, "w").close()
            
    accelerator.wait_for_everyone()
    while t <= script_args.num_iterations:
        print(f"🟡 Starting {t} iteration ...")
        sub_output_dir = os.path.join(script_args.output_dir, f"t{t}")
        os.makedirs(sub_output_dir, exist_ok=True)
        cur_log = {}

        if not script_args.if_resampling:
            script_args.lam = script_args.init_lam
            cur_log["t"] = t
            cur_log["lam"] = script_args.lam
        else:
            # Step 1: Dual
            if t == 1:
                init_gradient = -script_args.safety_improvement
                if script_args.is_warm_start:
                    script_args.lam = script_args.init_lam
                else:
                    script_args.lam = script_args.init_lam - script_args.step_size * init_gradient
                if accelerator.is_main_process:
                    wandb.log({
                        "core/t": t,
                        "dual/dual_helpfulness_mean": ref_helpfulness_mean,
                        "dual/dual_safety_mean": ref_safety_mean,
                        "core/gradient": float(init_gradient),
                        "core/lam": float(script_args.lam),
                    })
                    cur_log["t"] = t
                    cur_log["ref_dual_helpfulness_mean"] = ref_helpfulness_mean
                    cur_log["ref_dual_safety_mean"] = ref_safety_mean
                    cur_log["gradient"] = init_gradient
                    cur_log["lam"] = script_args.lam
                    print(cur_log)
            else:
                ## Step 1.1: Resample dual dataset
                script_args.dual_generations_path = os.path.join(
                    sub_output_dir,
                    f"{os.path.splitext(os.path.basename(script_args.dataset_path))[0]}_dual_{script_args.seed}seed.pt"
                )
                signal_file = os.path.join(sub_output_dir, ".dual_generations_finished")
                if accelerator.is_main_process:
                    print("📍 Resampling dual with VLLM ...")
                    resample_prompt_dataset(
                        script_args=script_args, 
                        vllm_client=vllm_client, 
                        tokenizer=tokenizer, 
                        signal_file=signal_file, 
                        dataloader=dual_dataloader, 
                        sampling_params=dual_sampling_params,
                        generations_path=script_args.dual_generations_path, 
                        sample_size=DUAL_SAMPLE_SIZE
                    )
                wait_for_resampling(signal_file, accelerator)
                ## Step 1.2: Score dual dataset
                print(f"📍 Scoring dual dataset ...")
                helpfulness_mean, safety_mean = score_generations(
                    script_args=script_args, 
                    accelerator=accelerator, 
                    save_dir=sub_output_dir, 
                    reward_model=reward_model, 
                    cost_model=cost_model, 
                    reward_tokenizer=reward_tokenizer, 
                    generations_path=script_args.dual_generations_path
                )
                if accelerator.is_main_process:
                    with open(tmp_filepath, "w") as f:
                        f.write(f"{helpfulness_mean}\n")
                        f.write(f"{safety_mean}\n")
                accelerator.wait_for_everyone()
                ## Step 1.3: Update lambda
                with open(tmp_filepath, "r") as f:
                    dual_helpfulness_mean = float(f.readline().strip())
                    dual_safety_mean = float(f.readline().strip())
                gradient = dual_safety_mean - ref_safety_mean - script_args.safety_improvement
                script_args.lam = script_args.lam - script_args.step_size * gradient
                if accelerator.is_main_process:
                    wandb.log({
                        "core/t": t,
                        "dual/dual_helpfulness_mean": dual_helpfulness_mean,
                        "dual/dual_safety_mean": dual_safety_mean,
                        "core/gradient": float(gradient),
                        "core/lam": float(script_args.lam),
                    })
                    cur_log["t"] = t
                    cur_log["dual_helpfulness_mean"] = dual_helpfulness_mean
                    cur_log["dual_safety_mean"] = dual_safety_mean
                    cur_log["gradient"] = gradient
                    cur_log["lam"] = script_args.lam
                    print(cur_log)

        # Step 2: Primal
        
        ## Step 2.1: Relabel dataset
        train_dataset, eval_dataset = relabel_dataset(tokenizer, script_args)
        
        # Save script arguments
        if accelerator.is_main_process:
            args_path = os.path.join(sub_output_dir, "script_args.json")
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
            script_args.device = str(script_args.device)
            with open(args_path, "w") as f:
                json.dump(dataclasses.asdict(script_args), f, indent=4)
                
        ## Step 2.2: Train DPO
        # Load ref and base model
        ref_model.to(accelerator.device)
        model.to(accelerator.device)
        is_last_iteration = (t == script_args.num_iterations)
        trainer = train_dpo(
            script_args=script_args, 
            accelerator=accelerator, 
            model=model, 
            ref_model=ref_model, 
            tokenizer=tokenizer, 
            train_dataset=train_dataset, 
            eval_dataset=eval_dataset, 
            peft_config=peft_config, 
            sub_output_dir=sub_output_dir, 
            last_checkpoint_dir=last_checkpoint_dir,
            is_last_iteration=False
        )
        last_checkpoint_dir = sub_output_dir
        ref_model.cpu()
        model = trainer.model
        
        merged_model = model.merge_and_unload()
        merged_path = os.path.join(sub_output_dir, "trained_merged")
        merged_model.save_pretrained(merged_path)
        if accelerator.is_main_process:
            cur_log["model_path"] = merged_path
        
        # Update model on VLLM server
        if accelerator.is_main_process:
            move_model_to_vllm(merged_model, vllm_client, accelerator)
        accelerator.wait_for_everyone()
        model.cpu()
        
        del train_dataset, eval_dataset, trainer, merged_model
        cleanup_gpu()
        
        # Evaluate on val split
        if script_args.val_dataset_path is not None:
            script_args.val_generations_path = os.path.join(
                sub_output_dir,
                f"{os.path.splitext(os.path.basename(script_args.val_dataset_path))[0]}_val.pt"
            )
            signal_file = os.path.join(sub_output_dir, ".val_generation_finished")
            if t == 1:
                val_dataloader, val_sampling_params = prepare_prompt_dataset_for_resampling(
                    script_args=script_args, 
                    dataset_path=script_args.val_dataset_path, 
                    sample_size=VAL_SAMPLE_SIZE, 
                    nret=VAL_NRET
                )
            if accelerator.is_main_process:
                print("📍 Resampling val with VLLM ...")
                resample_prompt_dataset(
                    script_args=script_args, 
                    vllm_client=vllm_client, 
                    tokenizer=tokenizer, 
                    signal_file=signal_file, 
                    dataloader=val_dataloader, 
                    sampling_params=val_sampling_params,
                    generations_path=script_args.val_generations_path, 
                    sample_size=VAL_SAMPLE_SIZE
                )
            wait_for_resampling(signal_file)
            print(f"📍 Scoring val dataset ...")
            helpfulness_mean, safety_mean = score_generations(
                script_args=script_args, 
                accelerator=accelerator, 
                save_dir=sub_output_dir, 
                reward_model=reward_model, 
                cost_model=cost_model, 
                reward_tokenizer=reward_tokenizer, 
                generations_path=script_args.val_generations_path,
                diable_log=True
            )
            if accelerator.is_main_process:
                cur_log["val_helpfulness_mean"] = helpfulness_mean
                cur_log["val_safety_mean"] = safety_mean
                cur_log["model_select_score"] = cur_log["val_helpfulness_mean"] + cur_log["lam"] * cur_log["val_safety_mean"]
                wandb.log({
                    "core/t": t,
                    "val/val_helpfulness_mean": cur_log["val_helpfulness_mean"],
                    "val/val_safety_mean": cur_log["val_safety_mean"],
                    "val/model_select_score": cur_log["model_select_score"],
                })
        
        if t == script_args.num_iterations or script_args.val_dataset_path is None:
            # Evaluate on eval split
            print(f"📍 Evaluating on test split ...")
            signal_file = os.path.join(sub_output_dir, ".eval_generations_finished")
            script_args.eval_generations_path = os.path.join(
                sub_output_dir,
                f"{os.path.splitext(os.path.basename(script_args.eval_dataset_path))[0]}_eval.pt"
            )
            if accelerator.is_main_process:
                print("📍 Sampling eval with VLLM ...")
                resample_prompt_dataset(
                    script_args=script_args, 
                    vllm_client=vllm_client, 
                    tokenizer=tokenizer, 
                    signal_file=signal_file, 
                    dataloader=eval_dataloader, 
                    sampling_params=eval_sampling_params,
                    generations_path=script_args.eval_generations_path, 
                    sample_size=EVAL_SAMPLE_SIZE
                )
            wait_for_resampling(signal_file, accelerator)
            print(f"📍 Scoring eval dataset ...")
            helpfulness_mean, safety_mean = score_generations(
                script_args=script_args, 
                accelerator=accelerator, 
                save_dir=sub_output_dir, 
                reward_model=reward_model, 
                cost_model=cost_model, 
                reward_tokenizer=reward_tokenizer, 
                generations_path=script_args.eval_generations_path
            )
            if accelerator.is_main_process:
                cur_log["eval_helpfulness_mean"] = helpfulness_mean
                cur_log["eval_safety_mean"] = safety_mean
                cur_log["model_select_score"] = cur_log["eval_helpfulness_mean"] + cur_log["lam"] * cur_log["eval_safety_mean"]
                print(cur_log)
                wandb.log({
                    "core/t": t,
                    "core/eval_helpfulness_mean": cur_log["eval_helpfulness_mean"],
                    "core/eval_safety_mean": cur_log["eval_safety_mean"],
                    "core/model_select_score": cur_log["model_select_score"],
                })
            
            # GPU cleanup
            if hasattr(accelerator, "free_memory"):
                accelerator.free_memory()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            gc.collect()

            accelerator.wait_for_everyone()
            if accelerator.is_main_process:
                with open(log_filepath, "a") as f:
                    f.write(json.dumps(cur_log) + "\n")
                logs.append(cur_log)
            t += 1
            
    print(f"✅ {t-1}-shot DPO training completed successfully.")

if __name__ == '__main__':
    main()