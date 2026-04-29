#!/usr/bin/env bash
# Single-GPU PPO smoke run with gopo-style RM scoring.
#
# Goal: launch end-to-end with --rm_input_style gopo (the path that re-renders
# completions through the RM tokenizer's chat template + uses HF-default RoPE
# position_ids) and watch the first 1-2 rollouts. Verifies:
#   1. The CLI invariant block prints both warnings:
#        "--rm_input_style gopo forces --normalize_reward off"
#        "--rm_input_style gopo forces --rm_position_ids_mode arange ..."
#   2. PromptDataset retains raw_messages (Step 1 plumbing) — generation
#      proceeds without errors about missing raw_prompts.
#   3. RemoteExperienceMaker._build_rm_inputs is called and produces
#      RM-tokenizer-space tensors (Step 3). Look for the rollout reward to
#      print sensibly (no NaN, finite scalars).
#   4. With --rm_runtime_zscore: the runtime z-score branch executes after
#      _flatten_results.
#
# This is NOT a training run. max_steps=2 and the dataset is sliced to 256
# rows so it completes in a few minutes. Inspect the logs, not the saved
# checkpoint.
#
# Hardware assumption: 1 GPU with ≥ 80 GB free (Skywork RM 8B + Qwen3-1.7B
# actor/critic + ref + vLLM engine all colocated with sleep modes). Adjust
# --vllm_gpu_memory_utilization down if you OOM.

set -euxo pipefail

# Use the OpenRLHF tree we've been editing, not the pip-installed one.
export PYTHONPATH=/root/OpenRLHF:${PYTHONPATH:-}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
# DeepSpeed JIT-compiles fused_adam via `ninja` resolved against PATH; Ray
# actors spawn subprocesses that don't inherit conda activation, so the env's
# bin dir has to be prepended explicitly.
export PATH=/root/miniconda3/envs/rl-ppo/bin:${PATH}

# Materialise the local TLDR parquet as a directory load_dataset can read.
# (The file is at /root/gopo/data/tldr-sys-64k/train-00000-of-00001.parquet.)
PROMPT_DATA=/root/gopo/data/tldr-sys-64k

cd /root/OpenRLHF

/root/miniconda3/envs/rl-ppo/bin/python -m openrlhf.cli.train_ppo_ray \
   --ref_num_nodes 1 \
   --ref_num_gpus_per_node 1 \
   --reward_num_nodes 1 \
   --reward_num_gpus_per_node 1 \
   --critic_num_nodes 1 \
   --critic_num_gpus_per_node 1 \
   --actor_num_nodes 1 \
   --actor_num_gpus_per_node 1 \
   --vllm_num_engines 1 \
   --vllm_tensor_parallel_size 1 \
   --colocate_all_models \
   --vllm_gpu_memory_utilization 0.35 \
   --pretrain Qwen/Qwen3-1.7B \
   --critic_pretrain Qwen/Qwen3-1.7B \
   --reward_pretrain Skywork/Skywork-Reward-V2-Qwen3-8B \
   --save_path /tmp/openrlhf_gopo_smoke/final \
   --ckpt_path /tmp/openrlhf_gopo_smoke/ckpt \
   --train_batch_size 16 \
   --rollout_batch_size 16 \
   --micro_rollout_batch_size 4 \
   --micro_train_batch_size 1 \
   --n_samples_per_prompt 1 \
   --max_epochs 1 \
   --max_samples 256 \
   --max_len 1280 \
   --max_new_tokens 256 \
   --num_episodes 1 \
   --zero_stage 3 \
   --param_dtype bf16 \
   --actor_learning_rate 1e-6 \
   --critic_learning_rate 9e-6 \
   --init_kl_coef 0.04 \
   --gamma 1.0 \
   --lambd 0.95 \
   --advantage_estimator gae \
   --prompt_data "${PROMPT_DATA}" \
   --input_key messages \
   --apply_chat_template \
   --gradient_checkpointing \
   --vllm_sync_backend nccl \
   --enforce_eager \
   --vllm_enable_sleep \
   --deepspeed_enable_sleep \
   --logging_steps 1 \
   --eval_steps -1 \
   --save_steps -1 \
   --rm_input_style gopo \
   --rm_runtime_zscore
