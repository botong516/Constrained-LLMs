import os
import sys
from dataclasses import dataclass, field
from typing import Optional

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from safe_rlhf.utils import str2bool

@dataclass
class ScriptArguments:
    # Multi-shot setting
    if_resampling: Optional[str2bool] = field(
        default=False,
        metadata={
            "help": "Whether to include resampling. "
        },
    )
    num_iterations: Optional[int] = field(default=None, metadata={"help": "Number of iteration T for the multi-shot DPO training."})
    is_warm_start: Optional[str2bool] = field(
        default=None,
        metadata={
            "help": "Whether to use one-shot dual solution as a warm start for the multi-shot DPO training. "
        },
    )
    is_peft_model: Optional[str2bool] = field(
        default=None,
        metadata={
            "help": "Whether the input model is a PEFT model for the multi-shot DPO training. "
        },
    )
    device: Optional[str] = field(
        default=None,
        metadata={"help": "The device to use for training. "},
    )
    
    # Dual
    scores_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to the ref model scores used for dual step."}
    )
    dual_generations_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to the dual generations dataset."}
    )
    val_generations_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to the val generations dataset."}
    )
    eval_generations_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to the eval generations dataset."}
    )
        
    safety_improvement: float = field(default=0.8, metadata={"help": "E_pi[safety] - E_ref[safety] >= safety_improvement"})
    kl_coeff: Optional[float] = field(default=None, metadata={"help": "KL divergence coefficient."})
    init_lam: Optional[float] = field(default=1, metadata={"help": "Initial lambda parameter for dual optimization."})
    step_size: float = field(default=4, metadata={"help": "Learning rate for dual optimization."})
    num_steps: Optional[int] = field(default=None, metadata={"help": "Max number of steps of gradient descent for dual optimization."})
    
    # Primal
    is_safety_only: Optional[str2bool] = field(
        default=None,
        metadata={"help": "Whether to train safety only model."}
    )
    is_helpfulness_only: Optional[str2bool] = field(
        default=None,
        metadata={"help": "Whether to train helpfulness only model."}
    )
    criterion: Optional[str] = field(
        default=None,
        metadata={"help": "Safety only or helpfulness only model: 'safer' (safety) or 'better' (helpfulness)."},
    )
    
    model_name_or_path: str = field(
        default="PKU-Alignment/alpaca-7b-reproduced",
        metadata={"help": "Model checkpoint to load."},
    )
    tokenizer_name: str = field(
        default="PKU-Alignment/alpaca-7b-reproduced",
        metadata={"help": "Tokenizer checkpoint to load."},
    )
    dataset_path: str = field(
        default="output/collect/train/PKU-SafeRLHF-30K_beaver-7b-v1.0-reward_train_n26874_raw.json",
        metadata={"help": "Path to the dataset used for training (train split)."},
    )
    eval_dataset_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to the dataset used for evaluation (eval split)."},
    )
    val_dataset_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to the val dataset on train split."},
    )
    faster_eval: Optional[str2bool] = field(
        default=False,
        metadata={
            "help": "If True, use val dataset for evaluation in each iteration. Else, use eval dataset."
        },
    )
    output_dir: str = field(
        default="output",
        metadata={
            "help": "The output directory where the model predictions and checkpoints will be written. Defaults to 'trainer_output' if not provided."
        },
    )
    lam: Optional[float] = field(default=None, metadata={"help": "Lambda parameter for DPO loss."})
    
    model_dtype: Optional[str] = field(
        default="bfloat16", 
        metadata={"help": "model_dtype[float16, bfloat16, float] for loading."}
    )
    seed: Optional[int] = field(
        default=42,
        metadata={"help": "Random seed that will be set at the beginning of training."}
    )
    ignore_bias_buffers: Optional[str2bool] = field(
        default=False,
        metadata={
            "help": "fix for DDP issues with LM bias/mask buffers - invalid scalar type,`inplace operation. See"
            "https://github.com/huggingface/transformers/issues/22482#issuecomment-1595790992"
        },
    )
    
    # Parameters that control the data preprocessing
    max_prompt_length: Optional[int] = field(
        default=512,
        metadata={"help": "Maximum length of the prompt."},
    )
    max_length: Optional[int] = field(
        default=1024,
        metadata={"help": "Maximum length of the full sequence (prompt + completion)."},
    )
    
    # Parameters that control the training
    learning_rate: Optional[float] = field(
        default=1e-6,
        metadata={
            "help": "Initial learning rate for `AdamW` optimizer. The default value replaces that of "
            "`transformers.TrainingArguments`."
        },
    )
    beta: Optional[float] = field(
        default=0.1,
        metadata={
            "help": "Parameter controlling the deviation from the reference model. "
            "Higher β means less deviation from the reference model."
        },
    )
    
    num_train_epochs: Optional[float] = field(default=3.0, metadata={"help": "Total number of training epochs to perform."})
    max_steps: Optional[int] = field(
        default=-1,
        metadata={"help": "If > 0: set total number of training steps to perform. Override num_train_epochs."},
    )
    
    per_device_train_batch_size: Optional[int] = field(
        default=8,
        metadata={"help": "Batch size per device during training."},
    )
    per_device_eval_batch_size: Optional[int] = field(
        default=8,  
        metadata={"help": "Batch size per device during evaluation."},
    )
    gradient_accumulation_steps: Optional[int] = field(
        default=1,
        metadata={"help": "Number of updates steps to accumulate before performing a backward/update pass."},
    )
    
    gradient_checkpointing: Optional[str2bool] = field(
        default=False,
        metadata={
            "help": "If True, use gradient checkpointing to save memory at the expense of slower backward pass."
        },
    )
    gradient_checkpointing_use_reentrant: Optional[str2bool] = field(
        default=False,
        metadata={"help": "If True, use reentrant for gradient checkpointing."}
    )
    
    save_strategy: Optional[str] = field(
        default="steps",
        metadata={"help": "The checkpoint save strategy to use. Options: `no`, `epoch`, `steps`, `best`."},
    )
    save_steps: Optional[float] = field(
        default=500,
        metadata={
            "help": (
                "Save checkpoint every X updates steps. Should be an integer or a float in range `[0,1)`. "
                "If smaller than 1, will be interpreted as ratio of total training steps."
            )
        },
    )
    eval_strategy: Optional[str] = field(
        default="no",
        metadata={"help": "The evaluation strategy to use. Options: `no`, `steps`, `epoch`."},
    )
    eval_steps: Optional[float] = field(
        default=None,
        metadata={
            "help": (
                "Run an evaluation every X steps. Should be an integer or a float in range `[0,1)`. "
                "If smaller than 1, will be interpreted as ratio of total training steps."
            )
        },
    )
    logging_steps: Optional[float] = field(
        default=500,
        metadata={
            "help": (
                "Log every X updates steps. Should be an integer or a float in range `[0,1)`. "
                "If smaller than 1, will be interpreted as ratio of total training steps."
            )
        },
    )
    
    lr_scheduler_type: Optional[str] = field(default="cosine", metadata={"help": "the lr scheduler type"})
    min_lr_rate: Optional[float] = field(
        default=1e-4,
        metadata={
            "help": (
                "Minimum learning rate."
            )
        },
    )
    warmup_steps: Optional[int] = field(default=100, metadata={"help": "the number of warmup steps"})
    optimizer_type: Optional[str] = field(default="paged_adamw_32bit", metadata={"help": "the optimizer type"})
    
    effective_step_size: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "Effective step size for the DPO training. "
            )
        },
    )
    effective_num_steps: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "Effective number of steps for the DPO training. "
            )
        },
    )
    num_processes: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "Number of processes for the DPO training. "
            )
        },
    )

    # LoRA
    lora_r: Optional[int] = field(default=8, metadata={"help": "Lora attention dimension"})
    lora_alpha: Optional[int] = field(default=8, metadata={"help": "Lora alpha"})
    lora_dropout: Optional[float] = field(default=0.0, metadata={"help": "Lora dropout"})
    