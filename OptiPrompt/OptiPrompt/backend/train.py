"""
OptiPrompt: QLoRA Fine-tuning Script

This script demonstrates how to fine-tune a small LLM
using QLoRA (Quantized Low-Rank Adaptation) on a dataset of bad vs good prompts.
"""

import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer, 
    TrainingArguments,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer

def main():
    print("🚀 Starting OptiPrompt Fine-tuning Pipeline...")
    
    # 1. Prepare Dataset
    data = {
        "bad_prompt": [
            "write python code for calculator",
            "explain machine learning",
            "how to cook steak"
        ],
        "good_prompt": [
            "Act as an expert Python developer. Write a robust, object-oriented calculator class in Python with methods for addition, subtraction, multiplication, and division. Include error handling for division by zero and type checking for inputs.",
            "Act as an expert AI educator. Please provide a clear, comprehensive, and accurate explanation of machine learning. Structure your response with a brief overview, core concepts (like training data, algorithms, and models), and practical real-world applications. Ensure the tone is highly informative and easy to understand.",
            "Give me a step-by-step recipe for cooking a medium-rare ribeye steak..."
        ]
    }
    dataset = Dataset.from_dict(data)
    
    # Format prompts for training
    def format_instruction(example):
        text = f"### Instruction: Improve this prompt: {example['bad_prompt']}\n\n### Response: {example['good_prompt']}"
        return {"text": text}
    
    dataset = dataset.map(format_instruction)
    
    # 2. Setup QLoRA Configuration
    model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    
    # Configure 4-bit quantization
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )
    
    print(f"Loading model {model_id}...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        tokenizer.pad_token = tokenizer.eos_token
        
        # Load model (requires GPU)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="auto"
        )
        
        model = prepare_model_for_kbit_training(model)
        
        lora_config = LoraConfig(
            r=8,
            lora_alpha=32,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM"
        )
        
        model = get_peft_model(model, lora_config)
        
        # 3. Training Arguments
        training_args = TrainingArguments(
            output_dir="./optiprompt-finetuned",
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            learning_rate=2e-4,
            logging_steps=1,
            max_steps=10, # Short for demonstration
            optim="paged_adamw_8bit",
        )
        
        # 4. Trainer setup
        trainer = SFTTrainer(
            model=model,
            train_dataset=dataset,
            dataset_text_field="text",
            max_seq_length=256,
            args=training_args,
        )
        
        print("Starting training loop...")
        trainer.train()
        
        print("Training complete! Saving LoRA adapter...")
        trainer.save_model("./optiprompt-lora-adapter")
        
    except Exception as e:
        print("Error during training (likely missing GPU or dependencies for QLoRA):", e)
        print("For the project presentation, you can show this script to demonstrate the QLoRA pipeline implementation.")

if __name__ == "__main__":
    from datasets import load_dataset
    main()

if __name__ == "__main__":
    main()
