from oscd_trainer import OSCDTrainer
from oscd_config import OSCDConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from datasets import load_dataset, interleave_datasets
from string import Template
import argparse, yaml
import torch.distributed as dist
from os.path import join

from dotenv import load_dotenv
load_dotenv()

def parse_args():
    parser = argparse.ArgumentParser(description="OSCD Trainer")
    parser.add_argument("--learning_rate", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--num_train_epochs", type=int, default=1, help="Number of training epochs")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=64, help="Gradient accumulation steps")
    parser.add_argument("--output_dir", type=str, help="Output directory")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen3-4B-Thinking-2507", help="Model name")
    parser.add_argument("--seed", type=int, default=42, help="Seed") 
    args = parser.parse_args()
    return args
    
def load_tooluse_dataset(config_path="dataconfig.yaml", seed=42):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    all_processed_subsets = []

    for name, ds_info in config["datasets"].items():
        path = ds_info["path"]
        split = ds_info["split"]
        name_or_config = ds_info.get("subset_name")
        if name_or_config:
            raw_ds = load_dataset(path, name_or_config, split=split) # Load dataset on-demand from Hugging Face
        else:
            raw_ds = load_dataset(path, split=split)
        lang_cols = ds_info.get("language_columns", {})
        for lang_key, col_name in lang_cols.items():
            
            def process_lang(example):
                raw_input = example.get(col_name, "")
                cleaned_content = str(raw_input).strip()
                
                subs = {"input_content": cleaned_content}
                
                # Fetch templates for the specified language
                lang_templates = ds_info["templates"].get(lang_key, {})
                student_template = lang_templates["student"]
                teacher_template = lang_templates.get("teacher", student_template) 
                formatted_student_prompt = Template(student_template).safe_substitute(subs)
                formatted_teacher_prompt = Template(teacher_template).safe_substitute(subs)

                return {
                    "prompt": [{"role": "user", "content": formatted_student_prompt}],
                    "teacher_prompt": [{"role": "user", "content": formatted_teacher_prompt}],
                    "target_lang": lang_key, 
                }

            lang_ds = raw_ds.map(
                process_lang,
                remove_columns=raw_ds.column_names,
                desc=f"Processing {name} ({lang_key})"
            )
            all_processed_subsets.append(lang_ds)

    if not all_processed_subsets: raise ValueError("No datasets were processed.")
    num_subsets = len(all_processed_subsets)
    equal_probs = [1.0 / num_subsets] * num_subsets
    combined_dataset = interleave_datasets(
        all_processed_subsets,
        probabilities=equal_probs,
        stopping_strategy="first_exhausted",
        seed=seed
    )
    return combined_dataset.shuffle(seed=seed)


if __name__ == "__main__":
    args = parse_args()
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16,
    )
    model.enable_input_require_grads() 
    
    teacher_model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    dataset = load_tooluse_dataset(config_path="dataconfig.yaml", seed=args.seed)

    config = OSCDConfig(
        seed=args.seed,
        use_vllm = True,
        vllm_mode="colocate",
        vllm_tensor_parallel_size=1, 
        vllm_gpu_memory_utilization=0.25,
        vllm_enable_sleep_mode=False, 
        learning_rate = args.learning_rate,
        warmup_ratio = 0.1,
        lr_scheduler_type = "cosine", 
        logging_steps = 1,
        bf16 = True,
        fp16 = False,
        per_device_train_batch_size = 1,
        gradient_accumulation_steps = args.gradient_accumulation_steps,
        num_generations = 1, 
        max_prompt_length = 4096, 
        max_completion_length = 8192, 
        num_train_epochs = args.num_train_epochs,
        save_steps = 25,
        max_grad_norm = 1,
        report_to = "none", 
        output_dir = args.output_dir,
        log_completions = True, 
        num_loss_tokens_to_skip = 0, 
        alpha = 0.0,

        # Model Inference Params
        temperature = 0.6,
        top_p = 0.95,
        top_k = 20,
        min_p = 0.0,
        repetition_penalty = 1.0,
        presence_penalty = 1.5,

        # Recommended settings for OSCD training
        generate_from_teacher=True,
        sync_ref_model = False,
        vllm_importance_sampling_correction = False,
    )
    trainer = OSCDTrainer(
        model=model,
        ref_model=teacher_model,
        args=config,
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    trainer.train()
