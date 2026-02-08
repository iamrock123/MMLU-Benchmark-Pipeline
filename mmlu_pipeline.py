
import argparse
import time
import torch
import numpy as np
import pandas as pd
import logging
import sys
import os
import matplotlib.pyplot as plt
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
from typing import List, Dict, Optional
from collections import Counter, defaultdict

# Configure Logging - Initial Basic Config, will be updated in main() with file handler
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# MMLU Categories Mapping
MMLU_CATEGORIES = {
    "STEM": [
        "abstract_algebra", "anatomy", "astronomy", "college_biology", "college_chemistry", 
        "college_computer_science", "college_mathematics", "college_medicine", "college_physics", 
        "computer_security", "conceptual_physics", "electrical_engineering", "elementary_mathematics", 
        "high_school_biology", "high_school_chemistry", "high_school_computer_science", 
        "high_school_mathematics", "high_school_physics", "high_school_statistics", 
        "machine_learning", "medical_genetics", "nutrition", "professional_medicine", "virology"
    ],
    "Humanities": [
        "formal_logic", "high_school_european_history", "high_school_us_history", 
        "high_school_world_history", "human_sexuality", "international_law", "jurisprudence", 
        "logical_fallacies", "moral_disputes", "moral_scenarios", "philosophy", "prehistory", 
        "professional_law", "world_religions"
    ],
    "Social Sciences": [
        "econometrics", "high_school_geography", "high_school_government_and_politics", 
        "high_school_macroeconomics", "high_school_microeconomics", "high_school_psychology", 
        "human_aging", "management", "marketing", "professional_psychology", "public_relations", 
        "security_studies", "sociology", "us_foreign_policy"
    ],
    "Other": [
        "business_ethics", "global_facts", "miscellaneous", "professional_accounting"
    ]
}

REVERSE_CATEGORY_MAP = {}
for cat, subsets in MMLU_CATEGORIES.items():
    for sub in subsets:
        REVERSE_CATEGORY_MAP[sub] = cat

class DataIngestion:
    @staticmethod
    def load_subset(subset_name: str, split: str = 'test', limit: Optional[int] = None):
        logger.info(f"Loading MMLU subset: {subset_name} [{split}]")
        try:
            dataset = load_dataset("cais/mmlu", subset_name, split=split)
            if limit:
                dataset = dataset.select(range(min(len(dataset), limit)))
            return dataset
        except Exception as e:
            logger.error(f"Error loading dataset {subset_name}: {e}")
            return None

class TemplateManager:
    @staticmethod
    def format_few_shot(examples: List[Dict], k: int = 5) -> str:
        prompt = ""
        for ex in examples[:k]:
            prompt += TemplateManager.format_single(ex, include_answer=True) + "\n\n"
        return prompt

    @staticmethod
    def format_single(example: Dict, include_answer: bool = False) -> str:
        question = example['question']
        choices = example['choices']
        answer_idx = example['answer']
        options = ['A', 'B', 'C', 'D']
        
        formatted = f"Question: {question}\n"
        for i, choice in enumerate(choices):
            formatted += f"{options[i]}. {choice}\n"
        formatted += "Answer:"
        
        if include_answer:
            formatted += f" {options[answer_idx]}"
            
        return formatted

class InferenceEngine:
    def __init__(self, model_name: str, device: str = None):
        if device is None:
            if torch.backends.mps.is_available():
                self.device = "mps" 
            elif torch.cuda.is_available():
                self.device = "cuda"
            else:
                self.device = "cpu"
        else:
            self.device = device
            
        logger.info(f"Loading model {model_name} on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, 
            torch_dtype=torch.float16 if self.device != "cpu" else torch.float32,
            trust_remote_code=True,
            device_map=None
        ).to(self.device)
        self.model.eval()
        self.choice_tokens = self._find_choice_tokens()

    def _find_choice_tokens(self):
        choices = ['A', 'B', 'C', 'D']
        token_map = {}
        for c in choices:
            with_space = " " + c
            tokens = self.tokenizer.encode(with_space, add_special_tokens=False)
            if len(tokens) == 1:
                token_map[c] = tokens[0]
                continue
            
            tokens = self.tokenizer.encode(c, add_special_tokens=False)
            if len(tokens) == 1:
                token_map[c] = tokens[0]
            else:
                tokens = self.tokenizer.encode(with_space, add_special_tokens=False)
                token_map[c] = tokens[-1]
        
        logger.info(f"Choice token map: {token_map}")
        return token_map

    def get_device_name(self) -> str:
        if self.device == "cuda":
            name = torch.cuda.get_device_name(0)
            mem_bytes = torch.cuda.get_device_properties(0).total_memory
            mem_gb = mem_bytes / (1024**3)
            return f"{name} ({mem_gb:.1f} GB VRAM)"
        
        elif self.device == "mps":
            try:
                import subprocess
                # Get Chip Name (e.g., Apple M1 Pro)
                cmd_chip = ["sysctl", "-n", "machdep.cpu.brand_string"]
                chip_name = subprocess.check_output(cmd_chip).decode("utf-8").strip()
                
                # Get Total Memory (Unified Memory)
                cmd_mem = ["sysctl", "-n", "hw.memsize"]
                mem_bytes = int(subprocess.check_output(cmd_mem).decode("utf-8").strip())
                mem_gb = mem_bytes / (1024**3)
                
                return f"{chip_name} ({mem_gb:.0f} GB Unified Memory)"
            except Exception:
                return "Apple Silicon (MPS)"
                
        else:
            import platform
            return f"CPU ({platform.processor()})"

    def get_logits_batch(self, prompts: List[str]):
        inputs = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
            next_token_logits = outputs.logits[:, -1, :]
        
        results = []
        is_compliant_list = []
        
        options = ['A', 'B', 'C', 'D']
        option_ids = [self.choice_tokens[opt] for opt in options]
        valid_token_ids = set(option_ids)
        
        for i in range(len(prompts)):
            # 1. Prediction constrained to A/B/C/D
            candidate_logits = next_token_logits[i, option_ids]
            best_idx = torch.argmax(candidate_logits).item()
            results.append(options[best_idx])
            
            # 2. Check global top-1 for Format Consistency
            global_top_token_id = torch.argmax(next_token_logits[i]).item()
            is_compliant = global_top_token_id in valid_token_ids
            is_compliant_list.append(is_compliant)
            
        return results, is_compliant_list

class Evaluator:
    def __init__(self):
        self.subset_metrics = {}
        self.detailed_errors = []
        self.all_predictions = []
        self.total_samples = 0
        self.total_duration = 0
        self.format_compliant_count = 0
        self.engine_device_name = "Unknown"

    def evaluate_subset(self, engine: InferenceEngine, dataset, subset_name: str, dev_dataset=None, k_shot=5, batch_size=4):
        logger.info(f"Evaluating {subset_name}...")
        self.engine_device_name = engine.get_device_name()
        
        few_shot_prompt = ""
        if dev_dataset and k_shot > 0:
            dev_examples = [item for item in dev_dataset]
            few_shot_prompt = TemplateManager.format_few_shot(dev_examples, k=k_shot)

        batch_prompts = []
        ground_truths = []
        indices = []
        
        correct = 0
        total = 0
        
        start_time = time.time()
        
        for i, example in tqdm(enumerate(dataset), total=len(dataset)):
            prompt = few_shot_prompt + TemplateManager.format_single(example, include_answer=False)
            target = ['A', 'B', 'C', 'D'][example['answer']]
            
            batch_prompts.append(prompt)
            ground_truths.append(target)
            indices.append(i)
            
            if len(batch_prompts) >= batch_size or i == len(dataset) - 1:
                predictions, compliant_list = engine.get_logits_batch(batch_prompts)
                
                for idx, pred, gt, is_compliant in zip(indices[-len(predictions):], predictions, ground_truths[-len(predictions):], compliant_list):
                    is_correct = (pred == gt)
                    if is_correct:
                        correct += 1
                    else:
                        self.detailed_errors.append({
                            "subset": subset_name,
                            "index": idx,
                            "prediction": pred,
                            "ground_truth": gt,
                            "prompt_preview": batch_prompts[predictions.index(pred)][-100:]
                        })
                    self.all_predictions.append(pred)
                    if is_compliant:
                        self.format_compliant_count += 1
                    total += 1
                
                batch_prompts = []

        duration = time.time() - start_time
        accuracy = correct / total if total > 0 else 0
        
        self.subset_metrics[subset_name] = accuracy
        self.total_samples += total
        self.total_duration += duration
        return accuracy

    def generate_report(self, result_dir, model_name="Unknown Model"):
        # 1. Error Analysis CSV
        if self.detailed_errors:
            df_errors = pd.DataFrame(self.detailed_errors)
            csv_path = os.path.join(result_dir, "error_analysis.csv")
            df_errors.to_csv(csv_path, index=False)
            logger.info(f"Saved error analysis to '{csv_path}'")

        # 2. Console Summary & Log
        summary_lines = []
        summary_lines.append(f"\n=== MMLU Benchmark Report: {model_name} ===")
        summary_lines.append(f"Hardware         : {self.engine_device_name}")
        
        # Core Accuracy
        avg_acc = np.mean(list(self.subset_metrics.values())) if self.subset_metrics else 0
        summary_lines.append(f"Core Accuracy    : {avg_acc:.2%}")
        
        # Efficiency
        tps = self.total_samples / self.total_duration if self.total_duration > 0 else 0
        summary_lines.append(f"Efficiency       : {tps:.2f} samples/sec")
        
        # Format Consistency
        consistency_rate = self.format_compliant_count / self.total_samples if self.total_samples > 0 else 0
        summary_lines.append(f"Format Consistency: {consistency_rate:.2%}")

        # Positional Bias        
        # Positional Bias
        total_preds = len(self.all_predictions)
        counts = Counter(self.all_predictions)
        bias_str = []
        for opt in ['A', 'B', 'C', 'D']:
            perc = counts.get(opt, 0) / total_preds if total_preds > 0 else 0
            bias_str.append(f"{opt}={perc:.1%}")
        summary_lines.append("Positional Bias  : " + ", ".join(bias_str))
        summary_lines.append("="*45)
        
        # Print to console
        print("\n".join(summary_lines))
        
        # Save to log file (manually to ensure it's at the end)
        for line in summary_lines:
            logger.info(line)

        # 3. Bar Chart Visualization (Horizontal)
        self._plot_bar_chart(result_dir, model_name)
        
    def _plot_bar_chart(self, result_dir, model_name):
        if not self.subset_metrics:
            return
            
        # Sort data for better visualization
        sorted_items = sorted(self.subset_metrics.items(), key=lambda x: x[1], reverse=True)
        subsets = [item[0] for item in sorted_items]
        scores = [item[1] for item in sorted_items]
        
        plt.figure(figsize=(10, 6))
        
        # Color bars by category
        colors = []
        for sub in subsets:
            cat = REVERSE_CATEGORY_MAP.get(sub, "Other")
            if cat == "STEM": colors.append('#1f77b4') # Blue
            elif cat == "Humanities": colors.append('#ff7f0e') # Orange 
            elif cat == "Social Sciences": colors.append('#2ca02c') # Green
            else: colors.append('#7f7f7f') # Grey

        y_pos = np.arange(len(subsets))
        bars = plt.barh(y_pos, scores, align='center', color=colors)
        plt.yticks(y_pos, subsets)
        plt.xlabel('Accuracy')
        plt.title(f'MMLU Performance by Subset - {model_name}')
        plt.xlim(0, 1.0)
        plt.grid(axis='x', linestyle='--', alpha=0.7)
        
        # Add value labels
        for i, v in enumerate(scores):
            plt.text(v + 0.01, i, f"{v:.1%}", va='center')

        # Add Legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='#1f77b4', label='STEM'),
            Patch(facecolor='#ff7f0e', label='Humanities'),
            Patch(facecolor='#2ca02c', label='Social Sciences'),
            Patch(facecolor='#7f7f7f', label='Other')
        ]
        plt.legend(handles=legend_elements, loc='lower right')
        
        plt.tight_layout()
        chart_path = os.path.join(result_dir, 'bar_chart.png')
        plt.savefig(chart_path)
        logger.info(f"Saved bar chart to '{chart_path}'")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="gpt2")
    parser.add_argument("--subsets", type=str, nargs="+", default=[
        "electrical_engineering", 
        "college_computer_science", 
        "college_physics", 
        "college_chemistry", 
        "management"
    ])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--k_shot", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=4)
    args = parser.parse_args()

    # Create Result Directory
    import datetime
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    safe_model_name = args.model.replace("/", "_")
    result_dir = f"results/{timestamp}_{safe_model_name}"
    os.makedirs(result_dir, exist_ok=True)
    
    # Reconfigure Logging to write to the new directory
    file_handler = logging.FileHandler(f"{result_dir}/benchmark.log")
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(file_handler)
    
    logger.info(f"Results will be saved to: {result_dir}")

    try:
        engine = InferenceEngine(args.model)
        evaluator = Evaluator()
        
        for subset in args.subsets:
            test_data = DataIngestion.load_subset(subset, split='test', limit=args.limit)
            dev_data = DataIngestion.load_subset(subset, split='dev', limit=args.k_shot)
            
            if test_data:
                evaluator.evaluate_subset(engine, test_data, subset, dev_dataset=dev_data, k_shot=args.k_shot, batch_size=args.batch_size)

        evaluator.generate_report(result_dir, args.model)
        
    except Exception as e:
        logger.critical(f"Pipeline failed: {e}", exc_info=True)

if __name__ == "__main__":
    main()
