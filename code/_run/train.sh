#!/bin/bash
CUDA_VISIBLE_DEVICES=MIG-66b51d2d-2e55-5ef5-9a4a-5e318fab19eb \
torchrun --nproc_per_node=1 --master_port=8855 main.py \
--wandb_entity hope1 --wandb_project isim \
--wandb_api_key <<your-api-key>> \
--data_dir /home/falcon/hope1/data/ \
--out_dir /scratch/hope1/isim_simaTiny_cat_b64_1e3_1e2_e100_crf-20-10-80 \
--config_file /home/falcon/hope1/code/_run/config.yaml \
--batch_size 64 --encoder sima_tiny --decoder atrous