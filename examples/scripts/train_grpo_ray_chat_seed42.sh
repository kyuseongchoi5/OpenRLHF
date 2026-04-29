#!/usr/bin/env bash
# Vanilla-GRPO arm of the PPO-vs-GRPO algorithm comparison on a single GPU.
# Mirrors gopo recipes/Qwen3-1.7B/grpo/config_chat_regular_seed42.yaml:
#   Qwen3-1.7B actor + QRM-Llama3.1-8B-v2 reward, UltraChat-200k prompts,
#   8 generations per prompt, 128 prompts/rollout (=> 1024 generations/step),
#   single optimizer pass per rollout, 500 steps, lr 1e-6 with 10-step warmup,
#   save every 25 steps (HF-format weights kept), seed 42.
#
# Algorithm switch: --advantage_estimator group_norm (vanilla GRPO,
# group-relative advantages with std-normalization, no critic).
# RM input path: --rm_input_style gopo so the RM sees byte-identical token
# ids to gopo's score_rollouts (parity-tested in tests/test_rm_input_parity.py).
#
# Single-GPU layout: actor + ref + reward + vLLM engine all colocated on
# CUDA:0 via --colocate_all_models with sleep/wake offloading.
set -euxo pipefail

export PYTHONPATH=/root/OpenRLHF:${PYTHONPATH:-}
export PATH=/root/miniconda3/envs/rl-ppo/bin:${PATH}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

cd /root/OpenRLHF

RUN_NAME=Qwen3-1.7B-ultrachat-bsz128-ts500-grpo-seed42-lr1e-6-warmup10
OUT_DIR=/root/OpenRLHF/saved_models/${RUN_NAME}

/root/miniconda3/envs/rl-ppo/bin/python -m openrlhf.cli.train_ppo_ray \
   --ref_num_nodes 1 --ref_num_gpus_per_node 1 \
   --reward_num_nodes 1 --reward_num_gpus_per_node 1 \
   --actor_num_nodes 1 --actor_num_gpus_per_node 1 \
   --vllm_num_engines 1 --vllm_tensor_parallel_size 1 \
   --colocate_all_models \
   --vllm_enable_sleep --deepspeed_enable_sleep \
   --vllm_gpu_memory_utilization 0.35 \
   --vllm_sync_backend nccl --enforce_eager \
   --pretrain Qwen/Qwen3-1.7B \
   --reward_pretrain friendshipkim/QRM-Llama3.1-8B-v2 \
   --save_path  ${OUT_DIR}/final \
   --ckpt_path  ${OUT_DIR}/ckpt \
   --train_batch_size 1024 \
   --rollout_batch_size 128 \
   --micro_train_batch_size 4 \
   --micro_rollout_batch_size 16 \
   --n_samples_per_prompt 8 \
   --max_epochs 1 \
   --max_samples 64000 \
   --num_episodes 1 \
   --max_len 3072 \
   --max_new_tokens 2048 \
   --zero_stage 3 \
   --param_dtype bf16 \
   --actor_learning_rate 1e-6 \
   --lr_warmup_ratio 0.02 \
   --advantage_estimator group_norm \
   --use_kl_loss --kl_estimator k3 \
   --init_kl_coef 0.04 \
   --eps_clip 0.2 \
   --prompt_data friendshipkim/UltraChat-200k \
   --input_key prompt --apply_chat_template \
   --gradient_checkpointing \
   --logging_steps 1 \
   --eval_dataset friendshipkim/UltraChat-200k \
   --eval_split val \
   --eval_n_samples_per_prompt 8 \
   --eval_temperature 0.6 \
   --eval_steps 25 \
   --save_steps 25 \
   --num_completions_to_log 16 \
   --save_hf_ckpt \
   --max_ckpt_num 100 \
   --seed 42 \
   --rm_input_style gopo \
   --use_wandb True \
   --wandb_project openrlhf-ppo-vs-grpo \
   --wandb_run_name ${RUN_NAME}
