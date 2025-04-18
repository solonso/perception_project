#!/bin/bash

set -a  # Automatically export all variables
source .env

CUDA_VISIBLE_DEVICES=MIG-ef3c059a-b403-5c5a-a330-55409800a703 \
torchrun \
  --nproc_per_node=1 \
  --master_port=8855 \
    main.py \
  --wandb_entity u1999088-university-de-girona \
  --wandb_project hope1 \
  --wandb_api_key "$WANDB_API_KEY" \
  --data_dir /home/falcon/hope1/sampled_data/merged \
  --out_dir "/scratch/hope1/run/run_${TIME_DATE}" \
  --config_file /home/falcon/hope1/code/_run/config.yaml \
  --batch_size 64 \
  --encoder sima_tiny \
  --decoder atrous \
  --loss focal # available losses BCE & focal 
  --focal_gamma 2.0 \
  # --focal_alpha 0.1 0.20 0.33 0.37 \
