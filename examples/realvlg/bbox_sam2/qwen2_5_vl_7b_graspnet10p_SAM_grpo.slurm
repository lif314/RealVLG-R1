#!/bin/bash
#SBATCH -J RealVLG_GraspNet10P_SAM_7B
#SBATCH -p A800
#SBATCH -N 1
#SBATCH --gres=gpu:a800:4
#SBATCH -n 28
#SBATCH -o slurm_logs/RealVLG_GraspNet10P_SAM_7B_%j.out
#SBATCH -e slurm_logs/RealVLG_GraspNet10P_SAM_7B_%j.err

# GraspNet
set -e
mkdir -p slurm_logs

# Submit from the repository root with the training environment active.

export PYTHONUNBUFFERED=1
export RAY_DISABLE_DASHBOARD=1
export RAY_raylet_start_wait_time_s=300

echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"

# 确认 torch + GPU 可用
nvidia-smi
python -c "import torch; print('Torch:', torch.__version__); print('CUDA devices:', torch.cuda.device_count()); print('Visible:', torch.cuda.get_device_name(0))"


set -x


project_name="RealVLG_GraspNet10P_SAM_7B"
# GAE = "gae"
# GRPO = "grpo"
# REINFORCE_PLUS_PLUS = "reinforce_plus_plus"
# REMAX = "remax"
# RLOO = "rloo"
adv_estimator=grpo
experiment_name=${adv_estimator}_${project_name}
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-VL-7B-Instruct}"
OUTDIR="${OUTDIR:-$PWD/outputs/RealVLG_Benchmark/$experiment_name}"
DATA_PATH="${DATA_PATH:-$PWD}"

python3 -m verl.trainer.main \
    config=examples/config.yaml \
    algorithm.adv_estimator=${adv_estimator} \
    data.train_files="${DATA_PATH}/data/train_gs_kn_10p.parquet" \
    data.val_files="${DATA_PATH}/data/test_gs_kn.parquet" \
    data.format_prompt=./examples/format_prompt/bbox_sam_format.jinja \
    worker.reward.reward_function=./examples/reward_function/bbox_sam_mask_path.py:compute_score \
    worker.reward.reward_type=batch \
    worker.reward.use_sam_model=true \
    worker.rollout.tensor_parallel_size=1 \
    worker.actor.model.model_path="${MODEL_PATH}" \
    trainer.project_name=${project_name} \
    trainer.experiment_name=${experiment_name} \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=1 \
    trainer.max_try_make_batch=128 \
    trainer.save_freq=20 \
    trainer.val_freq=20 \
    trainer.total_epochs=10 \
    trainer.logger='["console","wandb"]' \
    trainer.save_checkpoint_path="${OUTDIR}"
