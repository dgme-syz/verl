#!/usr/bin/env bash
set -euo pipefail

########################################
# 原始参数（保持不变）
########################################

model_path="/home/nfs05/model/Qwen3-0.6B"
teacher_model_path="/home/nfs05/model/Qwen3-4B"
ppo_mini_batch_size=128
ppo_micro_batch_size_per_gpu=64
project_name="main"
save_freq=200

train_batch_size=128
rollout_num=48
num_gpus=2
datetime=$(date +%Y%m%d_%H%M%S)

sample_times=16
alpha="[0.95]"
num_resample_per_sample=16

model_tag="Qwen3-0.6B-srpo"
exp_name="shenyz_bs@${train_batch_size}_n@${rollout_num}_m@${datetime}_@${model_tag}_@${num_gpus}gpus_@${sample_times}_sample_times@${num_resample_per_sample}_num_resample_per_sample@${teacher_model_path}_teacher_model_path@_alpha_0_95"
dir=./data

train_file_path="[$dir/train/train_mixed_en-zh_CN.parquet]"
test_file_path="[$dir/test/wmt24_en-zh_CN.parquet,$dir/test/challenge_set_en-zh_CN.parquet,$dir/test/flores_en2zh.parquet]"

export RAY_raylet_start_wait_time_s=120
export VLLM_USE_V1=0
export WANDB_API_KEY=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
########################################
# GPU 调度参数
########################################

poll_interval=10
dummy_hold_time=120

########################################
# 获取空闲GPU
########################################

get_free_gpus () {
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
    | awk -F',' '$2 < 800 {print $1}'
}

########################################
# 轮询 GPU
########################################

echo "Waiting for ${num_gpus} free GPUs..."

while true
do
    free_gpus=$(get_free_gpus | tr '\n' ' ')
    gpu_array=($free_gpus)

    if [ ${#gpu_array[@]} -ge ${num_gpus} ]; then
        selected=$(printf "%s\n" "${gpu_array[@]:0:$num_gpus}" | paste -sd,)
        echo "Using GPUs: $selected"
        break
    fi

    sleep ${poll_interval}
done

export CUDA_VISIBLE_DEVICES=$selected
export VERL_LOGGING_LEVEL=DEBUG
########################################
# 启动训练
########################################

# ++algorithm.rollout_correction.bypass_mode=True \
# actor_rollout_ref.rollout.calculate_log_probs=True \
# actor_rollout_ref.actor.policy_loss.loss_mode=bypass_mode \

CUDA_VISIBLE_DEVICES=$selected python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=$train_file_path \
    data.val_files=$test_file_path \
    data.train_batch_size=$train_batch_size \
    data.max_prompt_length=512 \
    data.max_response_length=512 \
    ++data.apply_chat_template_kwargs.enable_thinking=False \
    actor_rollout_ref.union.enable=True \
    actor_rollout_ref.union.alpha=$alpha \
    actor_rollout_ref.union.teacher_model_name_or_path=$teacher_model_path \
    actor_rollout_ref.union.strategy=every \
    actor_rollout_ref.union.sample_times=$sample_times \
    actor_rollout_ref.union.num_resample_per_sample=$num_resample_per_sample \
    actor_rollout_ref.model.path=$model_path \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=$ppo_mini_batch_size \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$ppo_micro_batch_size_per_gpu \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.entropy_coeff=0.0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.use_torch_compile=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=192 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=sync \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.70 \
    actor_rollout_ref.rollout.n=${rollout_num} \
    actor_rollout_ref.rollout.val_kwargs.top_k=20 \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.6 \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.95 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=192 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    ++reward_model.train_reward_manager="mt_train" \
    ++reward_model.val_reward_manager="mt_val" \
    ++ray_kwargs.ray_init.ignore_reinit_error=True \
    comet_model.n=1 \
    custom_reward_function.reward_kwargs.thinking_check=False \
    custom_reward_function.path="verl/utils/reward_score/mt_score.py" \
    custom_reward_function.name="compute_score" \
    trainer.val_before_train=True \
    trainer.logger="[console,tensorboard,wandb]" \
    trainer.project_name=$project_name \
    trainer.experiment_name="${exp_name}" \
    trainer.n_gpus_per_node=$num_gpus \
    trainer.nnodes=1 \
    trainer.default_local_dir="${exp_name}" \
    trainer.default_hdfs_dir=null \
    trainer.save_freq=$save_freq \
    trainer.test_freq=5 \
    trainer.total_epochs=50
