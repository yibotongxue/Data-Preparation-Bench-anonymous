"""
Unified evaluation script for language models.

This script replaces the chain of:
  submit_eval_jobs.py -> run_subset_parallel.py -> infer/run_*.py

Key features:
1. All data processing is done in memory (no test.jsonl written to disk)
2. All samples from all benchmarks are batched for a single vLLM inference call
3. Results (predictions.json, metrics.json) are saved to disk for rejudge
4. Simplified: one GPU, one model, one config file

Usage:
    python run_eval.py \
        --model-path /path/to/model \
        --test-conf configs/en_science_sft_configs.json \
        --output-dir outputs/my_experiment \
        --prompt-format few_shot \
        --temperature 0
"""

import argparse
import json
import os
import random
import sys
from copy import deepcopy
from functools import partial
from typing import Any, Dict, List, Tuple

from tqdm import tqdm
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
from pebble import ProcessPool
from concurrent.futures import TimeoutError
import regex

# Add project root to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils import read_data
from data_processing.process_utils import *
from data_processing.answer_extraction import *
from eval.eval_script import *
from eval.python_executor import PythonExecutor
from few_shot_prompts import *


# ============================================================================
# CLI Arguments
# ============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Unified evaluation script for language models"
    )
    # Model and paths
    parser.add_argument("--model-path", type=str, required=True,
                        help="Path to the model checkpoint")
    parser.add_argument("--tokenizer-path", type=str, default=None,
                        help="Path to the tokenizer (defaults to model-path)")
    parser.add_argument("--test-conf", type=str, required=True,
                        help="Path to test config JSON file")
    parser.add_argument("--output-dir", type=str, required=True,
                        help="Output directory for results")
    
    # Prompt and evaluation settings
    parser.add_argument("--prompt-format", type=str, default="few_shot",
                        choices=["sft", "few_shot"],
                        help="Prompt format: 'sft' or 'few_shot'")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="Sampling temperature")
    parser.add_argument("--n-repeats", type=int, default=1,
                        help="Number of repeated sampling (for temperature > 0)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Overwrite existing results")
    parser.add_argument("--no-markup-question", action="store_true",
                        help="Skip adding markup to questions")
    parser.add_argument("--max-tokens-override", type=int, default=None,
                        help="Override default max_tokens for all tasks")
    
    # Execution settings
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--eval-timeout", type=int, default=15,
                        help="Timeout for evaluation in seconds")
    
    args = parser.parse_args()
    
    if args.tokenizer_path is None:
        args.tokenizer_path = args.model_path
    
    return args


# ============================================================================
# Data Processing
# ============================================================================

def markup_question(item: Dict, language: str, src: str, task: str) -> Dict:
    """Add markup instructions to the question."""
    item = deepcopy(item)
    for i in range(len(item['messages']) - 2, -1, -2):
        if language == 'zh':
            if task == 'cot':
                item['messages'][i]['content'] = (
                    f"{item['messages'][i]['content']}\n"
                    "请通过逐步推理来解答问题，并把最终答案放置于\\boxed{}中。"
                )
            elif task == 'tool':
                item['messages'][i]['content'] = (
                    f"{item['messages'][i]['content']}\n"
                    "请结合自然语言和Python程序语言来解答问题，并把最终答案放置于\\boxed{}中。"
                )
            elif task == 'sft':
                if 'mmlu' in src.lower() or 'gpqa' in src.lower():
                    item['messages'][i]['content'] = (
                        f"{item['messages'][i]['content']}\n"
                        "请通过逐步推理来解答问题，并把最终选项放置于\\boxed{}中。"
                    )
                else:
                    item['messages'][i]['content'] = (
                        f"{item['messages'][i]['content']}\n"
                        "请通过逐步推理来解答问题，并把最终答案放置于\\boxed{}中。"
                    )
        elif language == 'en':
            if task == 'cot':
                item['messages'][i]['content'] = (
                    f"{item['messages'][i]['content']}\n"
                    "Please reason step by step, and put your final answer within \\boxed{}."
                )
            elif task == 'tool':
                item['messages'][i]['content'] = (
                    f"{item['messages'][i]['content']}\n"
                    "Please integrate natural language reasoning with programs to solve the problem above, "
                    "and put your final answer within \\boxed{}."
                )
            elif task == 'sft':
                if 'mmlu' in src.lower() or 'gpqa' in src.lower():
                    item['messages'][i]['content'] = (
                        f"{item['messages'][i]['content']}\n"
                        "Please reason step by step, and put your final choice within \\boxed{}."
                    )
                else:
                    item['messages'][i]['content'] = (
                        f"{item['messages'][i]['content']}\n"
                        "Please reason step by step, and put your final answer within \\boxed{}."
                    )
    return item


def prepare_benchmark_samples(
    benchmark_name: str,
    info: Dict,
    args,
    tokenizer: AutoTokenizer
) -> List[Dict]:
    """
    Prepare all samples for a single benchmark.
    Returns a list of samples with prompts and metadata.
    """
    samples = []
    default_few_shot_prompt = info.get('few_shot_prompt', None)
    
    # Load raw data
    raw_data = read_data(info['test_path'])
    
    for i, raw_item in enumerate(tqdm(raw_data, desc=f'Processing {benchmark_name}')):
        process_fn = eval(info['process_fn'])
        raw_item['id'] = raw_item.get('id', f"{benchmark_name}-{i}")
        
        for j, processed in enumerate(process_fn(raw_item)):
            # Add metadata
            processed['dataset'] = benchmark_name
            processed['id'] = f"{benchmark_name}-test-{i}-{j}"
            assert 'answer' in processed, f"Missing 'answer' in sample: {processed}"
            
            # Apply markup if needed
            if not args.no_markup_question:
                processed = markup_question(processed, info['language'], benchmark_name, info['tasks'][0])
            
            # Store reference and clear assistant content (for generation)
            messages = processed['messages']
            assert messages[-1]['role'] == 'assistant'
            processed['reference'] = [m['content'] for m in messages if m['role'] == 'assistant']
            messages[-1]['content'] = ''
            processed['messages'] = messages
            
            samples.append(processed)
    
    return samples


def build_prompt_for_task(
    sample: Dict,
    task: str,
    prompt_format: str,
    few_shot_prompt_class: Any,
    tokenizer: AutoTokenizer
) -> str:
    """
    Build the prompt string for a sample based on task type and format.
    """
    messages = sample['messages']
    
    if task in ('cot', 'pal', 'tool'):
        if prompt_format == 'few_shot':
            # Use few-shot prompting
            prompting = few_shot_prompt_class()
            prompt = prompting.format_prompt(messages[-2]['content'], messages[-1]['content'])
        else:
            # SFT format: "User: ... Assistant:"
            prompt_parts = []
            for mess in messages:
                if mess['role'] == 'user':
                    prompt_parts.append(f"User: {mess['content'].strip()}")
                elif mess['role'] == 'assistant':
                    prompt_parts.append(mess['content'].rstrip())
            prompt = "\n\nAssistant:".join(prompt_parts)
            prompt = prompt.lstrip()
            if prompt.startswith(tokenizer.eos_token):
                prompt = prompt[len(tokenizer.eos_token):].lstrip()
    
    elif task == 'sft':
        # SFT format uses chat template
        if few_shot_prompt_class is not None and prompt_format == 'few_shot':
            prompting = few_shot_prompt_class()
            formatted_input = prompting.format_prompt(messages[-2]['content'], messages[-1]['content'])
            messages[-2]['content'] = formatted_input
        
        # Apply chat template to user message only
        prompt = tokenizer.apply_chat_template(
            [messages[-2]],
            add_generation_prompt=True,
            tokenize=False
        )
        prompt = prompt.lstrip()
        if prompt.startswith(tokenizer.eos_token):
            prompt = prompt[len(tokenizer.eos_token):].lstrip()
    
    else:
        raise NotImplementedError(f"Unknown task type: {task}")
    
    return prompt


def get_sampling_params(
    task: str,
    few_shot_prompt_class: Any,
    tokenizer: AutoTokenizer,
    temperature: float,
    max_tokens_override: int = None,
    prompt_format: str = "few_shot"
) -> SamplingParams:
    """
    Create SamplingParams for a task type.
    For SFT tasks, stop_token_ids are built from eos_token_id plus 
    a set of common special stop tokens (if they exist in the tokenizer).
    """
    if max_tokens_override is not None:
        max_tokens = max_tokens_override
    elif task == 'sft':
        max_tokens = 10240
    else:
        max_tokens = 1024

    stop_token_ids = []
    stop_words = None

    if task == 'sft':
        # 1. 总是添加 EOS token（如果存在）
        if tokenizer.eos_token_id is not None:
            stop_token_ids.append(tokenizer.eos_token_id)

        # 2. 尝试添加常见特殊停止符（这些 token 可能存在于 Qwen2.5、LLaMA3、Mistral 等模型中）
        common_stop_tokens = [
            "<|im_end|>",      # Qwen2.5 对话结束符
            "<|eot_id|>",      # LLaMA3 结束符
            "<|endoftext|>",   # 通用结束符（GPT 系列等）
            "</s>",            # 通用 EOS（可能已包含在 eos_token_id 中，但去重无害）
        ]
        for token_str in common_stop_tokens:
            token_id = tokenizer.convert_tokens_to_ids(token_str)
            if token_id is not None and token_id not in stop_token_ids:
                stop_token_ids.append(token_id)

        # 去重并转为列表或 None
        stop_token_ids = list(set(stop_token_ids)) if stop_token_ids else None
    else:
        # 非 SFT 任务：使用字符串 stop_words
        if prompt_format == 'few_shot' and few_shot_prompt_class is not None:
            prompting = few_shot_prompt_class()
            extra_stops = prompting.stop_words()
            if extra_stops:
                stop_words = extra_stops
        if task == 'tool':
            if stop_words is None:
                stop_words = []
            stop_words.append("```output")
        # 通常不需要设置 stop_token_ids，让模型自由生成

    params = SamplingParams(
        temperature=temperature,
        top_p=1.0,
        max_tokens=max_tokens,
        n=1,
        stop=stop_words,
        stop_token_ids=stop_token_ids
    )
    return params


def prepare_all_samples(
    test_conf: Dict,
    args,
    tokenizer: AutoTokenizer
) -> Tuple[List[Dict], Dict]:
    """
    Prepare all samples from all benchmarks.
    Returns (all_samples, benchmark_metadata).
    """
    all_samples = []
    benchmark_metadata = {}
    
    for benchmark_name, info in test_conf.items():
        print(f"\nPreparing benchmark: {benchmark_name}")
        
        # Get few-shot prompt class if specified
        default_few_shot = info.get('few_shot_prompt', None)
        
        for task in info['tasks']:
            few_shot_class = None
            if args.prompt_format == 'few_shot' and default_few_shot:
                try:
                    few_shot_class = eval(default_few_shot)
                except:
                    print(f"Warning: Could not load few_shot_prompt {default_few_shot}")
            
            # Prepare samples for this task
            task_samples = prepare_benchmark_samples(benchmark_name, info, args, tokenizer)
            
            for sample in task_samples:
                # Build prompt
                prompt = build_prompt_for_task(
                    sample, task, args.prompt_format, few_shot_class, tokenizer
                )
                sample['_prompt'] = prompt
                sample['_benchmark'] = benchmark_name
                sample['_task'] = task
                sample['_answer_extraction_fn'] = info['answer_extraction_fn']
                sample['_eval_fn'] = info['eval_fn']
                sample['_few_shot_class'] = few_shot_class
                sample['_sampling_params'] = get_sampling_params(
                    task, few_shot_class, tokenizer, args.temperature, args.max_tokens_override, args.prompt_format
                )
            
            all_samples.extend(task_samples)
            
            benchmark_metadata[f"{benchmark_name}/{task}"] = {
                'info': info,
                'n_samples': len(task_samples)
            }
    
    print(f"\nTotal samples prepared: {len(all_samples)}")
    return all_samples, benchmark_metadata


# ============================================================================
# Inference
# ============================================================================

def run_unified_inference(
    model: LLM,
    samples: List[Dict]
) -> List[str]:
    """
    Run unified inference on all samples.
    Uses per-sample SamplingParams.
    """
    prompts = [s['_prompt'] for s in samples]
    params = [s['_sampling_params'] for s in samples]
    
    print(f"Running inference on {len(prompts)} samples...")
    outputs = model.generate(prompts, params)
    
    # Sort by request_id to maintain order
    outputs = sorted(outputs, key=lambda x: int(x.request_id))
    
    return [output.outputs[0].text for output in outputs]


# ============================================================================
# PAL Post-processing
# ============================================================================

def postprocess_pal(samples: List[Dict]):
    """
    Post-process PAL samples by executing generated code.
    """
    if not samples:
        return
    
    print(f"Post-processing {len(samples)} PAL samples...")
    
    # Determine executor type based on few-shot prompt
    few_shot_class = samples[0].get('_few_shot_class')
    
    if few_shot_class and 'PALGSMPrompt' in str(few_shot_class):
        executor = PythonExecutor(get_answer_expr='solution()')
        codes = []
        for sample in samples:
            output = sample.get('model_output', '')
            code = "def solution():\n" + output.strip("`").replace("`", "")
            codes.append(code)
    elif few_shot_class and 'PALMathPrompt' in str(few_shot_class):
        executor = PythonExecutor(get_answer_symbol='answer')
        codes = []
        for sample in samples:
            output = sample.get('model_output', '')
            if output.count("`") == 4:
                segments = output.split("`")
                assert len(segments) == 5
                code = f"{segments[3]}\n\n{segments[1]}"
            else:
                code = "answer = '[invalid]'"
            codes.append(code)
    else:
        # Default: just return the model output as program output
        for sample in samples:
            sample['program_output'] = sample.get('model_output', '')
        return
    
    # Execute all codes
    results = executor.batch_apply(codes)
    
    for sample, (pred, err) in zip(samples, results):
        sample['program_output'] = str(pred)


# ============================================================================
# Tool Post-processing (Multi-turn)
# ============================================================================

def extract_code_from_tool_output(text: str) -> str:
    """Extract code blocks from tool output."""
    if not text.strip().endswith("`"):
        return ""
    if text.startswith("`python"):
        text = "hey\n" + text
    blocks = [block.split("`", 1)[0].strip() 
              for block in text.split("`python") if '`' in block]
    blocks = [block for block in blocks if block]
    if not blocks:
        return ""
    
    code = []
    for block in blocks[:-1]:
        for line in block.split("\n"):
            if line.startswith("    ") or line.startswith("import") or line.startswith("def "):
                code.append(line)
            elif 'print(' not in line:
                code.append(line)
    code = "\n".join(code) + "\n" + blocks[-1]
    return code.strip()


def finish_answer_prediction(text: str) -> bool:
    """Check if the answer is complete (boxed)."""
    import regex
    patt = regex.search(r"\\boxed{(?P<ans>.+)}", text)
    return patt is not None and patt.group('ans').strip()


def postprocess_tool(
    model: LLM,
    tokenizer: AutoTokenizer,
    samples: List[Dict],
    args,
    max_iters: int = 2
):
    """
    Post-process tool samples with multi-turn reasoning.
    """
    if not samples:
        return
    
    print(f"Post-processing {len(samples)} Tool samples (max {max_iters} iterations)...")
    
    executor = PythonExecutor(get_answer_from_stdout=True)
    
    # Initialize
    for sample in samples:
        sample['_prompts_history'] = [sample['_prompt']]
        sample['_model_outputs_history'] = []
        sample['_unfinished'] = True
    
    n_iters = max_iters
    while n_iters > 0:
        # Get unfinished samples
        unfinished_samples = [s for s in samples if s.get('_unfinished', False)]
        if not unfinished_samples:
            break
        
        # Prepare prompts for unfinished samples
        model_inputs = []
        for sample in unfinished_samples:
            # Reconstruct full prompt from history
            full_prompt = sample['_prompts_history'][0]
            for output in sample['_model_outputs_history']:
                full_prompt += output
            model_inputs.append(full_prompt)
        
        # Create sampling params for these samples
        params_list = []
        for sample in unfinished_samples:
            task = sample['_task']
            few_shot_class = sample.get('_few_shot_class')
            params = get_sampling_params(
                task, few_shot_class, tokenizer, args.temperature, args.max_tokens_override, args.prompt_format
            )
            params_list.append(params)
        
        # Run inference
        print(f"  Tool iteration {max_iters - n_iters + 1}: {len(unfinished_samples)} samples...")
        outputs = model.generate(model_inputs, params_list)
        outputs = sorted(outputs, key=lambda x: int(x.request_id))
        outputs_text = [o.outputs[0].text for o in outputs]
        
        # Process outputs
        codes = []
        code_indices = []
        
        for i, (sample, output) in enumerate(zip(unfinished_samples, outputs_text)):
            output = output.rstrip()
            sample['_model_outputs_history'].append(output)
            
            # Check if finished
            is_finished = finish_answer_prediction(
                ''.join(sample['_model_outputs_history'])
            )
            
            if not is_finished:
                code = extract_code_from_tool_output(
                    ''.join(sample['_model_outputs_history'])
                )
                if code:
                    codes.append(code)
                    code_indices.append(i)
            else:
                sample['_unfinished'] = False
        
        # Execute codes
        if codes:
            print(f"    Executing {len(codes)} code snippets...")
            batch_results = executor.batch_apply(codes)
            
            for idx, (exec_result, metadata) in zip(code_indices, batch_results):
                exec_result = str(exec_result).strip()
                if len(exec_result) > 100:
                    exec_result = exec_result[:50] + "..." + exec_result[-50:]
                
                # Append to prompt
                unfinished_samples[idx]['_model_outputs_history'].append(
                    f"\n`output\n{exec_result.strip()}\n`\n"
                )
        
        # Check remaining unfinished
        n_iters -= 1
    
    # Finalize model_output
    for sample in samples:
        sample['model_output'] = ''.join(sample['_model_outputs_history'])
    
    # Cleanup temp fields
    for sample in samples:
        for key in ['_prompts_history', '_model_outputs_history', '_unfinished']:
            sample.pop(key, None)


# ============================================================================
# Evaluation
# ============================================================================

def extract_program_output(pred_str: str) -> str:
    """Extract output between the last ```output\n...\n```"""
    if "`output" not in pred_str:
        return ""
    pred_str = pred_str.split("`output")[-1]
    if '`' in pred_str:
        pred_str = pred_str.split('`')[0]
    return pred_str.strip()


def evaluate_with_timeout(eval_fn, samples: List[Dict], timeout: int = 15) -> Tuple[List[int], int]:
    """
    Evaluate samples with timeout using pebble.
    Returns (labels, timeout_count).
    """
    with ProcessPool() as pool:
        timeout_cnt = 0
        iterator = pool.map(eval_fn, samples, timeout=timeout).result()
        labels = []
        while True:
            try:
                labels.append(int(next(iterator)))
            except StopIteration:
                break
            except TimeoutError:
                labels.append(0)
                timeout_cnt += 1
            except Exception as e:
                print(f"Evaluation error: {e}")
                labels.append(0)
    return labels, timeout_cnt


def extract_and_evaluate(
    samples: List[Dict],
    info: Dict,
    args
) -> List[Dict]:
    """
    Extract answers and evaluate samples for a single task.
    """
    if not samples:
        return []
    
    answer_extraction_fn = eval(info['answer_extraction_fn'])
    eval_fn_name = info['eval_fn']
    
    # Extract predictions
    print(f"  Extracting answers from {len(samples)} samples...")
    for sample in tqdm(samples, desc="Extract answers"):
        sample['prediction'] = answer_extraction_fn(sample)
    
    # For PAL, also extract program_output if available
    if samples[0].get('_task') == 'pal' and 'program_output' in samples[0]:
        for sample in samples:
            sample['program_output'] = sample.get('program_output', sample.get('model_output', ''))
    
    # For Tool, also extract program_output
    if samples[0].get('_task') == 'tool':
        for sample in samples:
            sample['program_output'] = extract_program_output(sample.get('model_output', ''))
    
    # Evaluate
    print(f"  Evaluating {len(samples)} samples...")
    eval_fn = eval(eval_fn_name)
    
    labels, timeout_cnt = evaluate_with_timeout(eval_fn, samples, args.eval_timeout)
    for sample, label in zip(samples, labels):
        sample['accuracy'] = label
    
    # For PAL/Tool, also evaluate program_output
    if samples[0].get('_task') in ('pal', 'tool') and 'program_output' in samples[0]:
        program_labels, _ = evaluate_with_timeout(
            partial(eval_fn, pred_key='program_output'),
            samples,
            args.eval_timeout
        )
        for sample, label in zip(samples, program_labels):
            sample['program_accuracy'] = label
    
    if timeout_cnt > 0:
        print(f"  Warning: {timeout_cnt} samples timed out during evaluation")
    
    return samples


# ============================================================================
# Result Saving
# ============================================================================

def save_results(
    results: List[Dict],
    benchmark_name: str,
    task: str,
    args
):
    """
    Save predictions.json and metrics.json for a benchmark/task.
    Output structure compatible with summarize_results.py.
    """
    if not results:
        return
    
    # Determine output path
    if args.n_repeats > 1:
        task_dir = os.path.join(args.output_dir, benchmark_name, "sample_logs", task)
    else:
        task_dir = os.path.join(args.output_dir, benchmark_name, "infer_logs", task)
    
    samples_dir = os.path.join(task_dir, "samples")
    os.makedirs(samples_dir, exist_ok=True)
    
    # Prepare clean results (remove internal fields)
    clean_results = []
    for r in results:
        clean_r = {k: v for k, v in r.items() if not k.startswith('_')}
        clean_results.append(clean_r)
    
    # Save predictions.json
    pred_path = os.path.join(samples_dir, "predictions.json")
    with open(pred_path, 'w', encoding='utf-8') as f:
        json.dump(clean_results, f, ensure_ascii=False, indent=2)
    
    # Compute metrics
    n_samples = len(results)
    accuracy = sum(r.get('accuracy', 0) for r in results) / n_samples if n_samples > 0 else 0
    
    metrics = {
        'n_samples': n_samples,
        'accuracy': accuracy
    }
    
    if 'program_accuracy' in results[0]:
        program_accuracy = sum(r.get('program_accuracy', 0) for r in results) / n_samples
        metrics['program_accuracy'] = program_accuracy
    
    # Save metrics.json
    metric_path = os.path.join(samples_dir, "metrics.json")
    with open(metric_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=4)
    
    print(f"  Saved results to {samples_dir}")
    print(f"    Accuracy: {accuracy * 100:.2f}%")


def check_existing_results(benchmark_name: str, task: str, args) -> bool:
    """Check if results already exist for this benchmark/task."""
    if args.n_repeats > 1:
        task_dir = os.path.join(args.output_dir, benchmark_name, "sample_logs", task)
    else:
        task_dir = os.path.join(args.output_dir, benchmark_name, "infer_logs", task)
    
    metric_path = os.path.join(task_dir, "samples", "metrics.json")
    
    if os.path.exists(metric_path):
        try:
            metrics = json.load(open(metric_path))
            if metrics.get('n_samples', 0) > 0 and not args.overwrite:
                return True
        except:
            pass
    return False


# ============================================================================
# Main
# ============================================================================

def main():
    args = parse_args()
    random.seed(args.seed)
    
    print("=" * 80)
    print("Unified Evaluation Script")
    print("=" * 80)
    print(f"Model: {args.model_path}")
    print(f"Config: {args.test_conf}")
    print(f"Output: {args.output_dir}")
    print(f"Prompt format: {args.prompt_format}")
    print(f"Temperature: {args.temperature}")
    print("=" * 80)
    
    # 1. Load tokenizer
    print("\n[1/5] Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_path,
        trust_remote_code=True
    )
    
    # 2. Prepare all samples
    print("\n[2/5] Preparing samples...")
    test_conf = read_data(args.test_conf)
    
    # Filter out already completed benchmarks
    benchmarks_to_run = {}
    for benchmark_name, info in test_conf.items():
        should_run = False
        for task in info['tasks']:
            if not check_existing_results(benchmark_name, task, args):
                should_run = True
                break
        if should_run:
            benchmarks_to_run[benchmark_name] = info
    
    if not benchmarks_to_run:
        print("All benchmarks already evaluated. Use --overwrite to re-run.")
        return
    
    print(f"Running {len(benchmarks_to_run)} benchmarks...")
    all_samples, metadata = prepare_all_samples(benchmarks_to_run, args, tokenizer)
    
    if not all_samples:
        print("No samples to evaluate.")
        return
    
    print(f"Total samples to infer: {len(all_samples)}")
    
    # 3. Load vLLM model
    print("\n[3/5] Loading vLLM model...")
    model = LLM(
        model=args.model_path,
        tokenizer=args.tokenizer_path,
        trust_remote_code=True,
        tensor_parallel_size=1
    )
    
    # 4. Run unified inference
    print("\n[4/5] Running unified inference...")
    outputs = run_unified_inference(model, all_samples)
    
    # Distribute outputs
    for sample, output in zip(all_samples, outputs):
        sample['model_output'] = output
    
    # 5. Post-processing
    print("\n[5/5] Post-processing and evaluation...")
    
    # PAL
    pal_samples = [s for s in all_samples if s['_task'] == 'pal']
    if pal_samples:
        postprocess_pal(pal_samples)
    
    # Tool
    tool_samples = [s for s in all_samples if s['_task'] == 'tool']
    if tool_samples:
        postprocess_tool(model, tokenizer, tool_samples, args)
    
    # Group by benchmark and task
    from collections import defaultdict
    grouped = defaultdict(list)
    for sample in all_samples:
        key = (sample['_benchmark'], sample['_task'])
        grouped[key].append(sample)
    
    # Evaluate and save
    for (benchmark_name, task), samples in grouped.items():
        print(f"\n{benchmark_name} / {task}:")
        info = test_conf[benchmark_name]
        results = extract_and_evaluate(samples, info, args)
        save_results(results, benchmark_name, task, args)
    
    print("\n" + "=" * 80)
    print("Evaluation complete!")
    print("=" * 80)


if __name__ == '__main__':
    main()
