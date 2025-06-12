
## Data-Preprocessing

### Raw Data structure:
```bash 
.
├── test
│   ├── class_labels
│   ├── images
│   └── masks
├── train
│   ├── class_labels
│   ├── images
│   └── masks
└── val
    ├── class_labels
    ├── images
    └── masks
```
Merged data: train + val -> train_val_merged 

Raw data -> split data using: (description in scripts/split_by_type.py)
```bash
python scripts/split_by_type.py --data_dir /home/falcon/hope1/data/train_val_merged --out_dir /home/falcon/hope1/sampled_data/split/
```
```bash
.
├── train
│   ├── 1
│   │   ├── class_labels
│   │   ├── images
│   │   └── masks
│   ├── 2
│   │   ├── class_labels
│   │   ├── images
│   │   └── masks
│   └── 3
│       ├── class_labels
│       ├── images
│       └── masks
└── val
    ├── 1
    │   ├── class_labels
    │   ├── images
    │   └── masks
    ├── 2
    │   ├── class_labels
    │   ├── images
    │   └── masks
    └── 3
        ├── class_labels
        ├── images
        └── masks
```
split data -> merge data using:  (description in scripts/merge_by_split.py)
```bash
python scripts/merge_by_split.py --data_dir /home/falcon/hope1/sampled_data/split/train --out_dir /home/falcon/hope1/sampled_data/merged/train
python scripts/merge_by_split.py --data_dir /home/falcon/hope1/sampled_data/split/val --out_dir /home/falcon/hope1/sampled_data/merged/val
```
Finally,
```bash
.
├── train
│   ├── class_labels
│   ├── images
│   │   ├── multi_class
│   │   └── uni_class
│   └── masks
└── val
    ├── class_labels
    ├── images
    │   ├── multi_class
    │   └── uni_class
    └── masks
```
### Final Data Path
```bash
/home/falcon/hope1/sampled_data/merged
```




## Training
Template:
```bash
# CUDA_VISIBLE_DEVICES=MIG-66b51d2d-2e55-5ef5-9a4a-5e318fab19eb \
# torchrun --nproc_per_node=1 --master_port=8855 main.py \
# --wandb_entity hope1 --wandb_project isim \
# --wandb_api_key <<your-api-key>> \
# --data_dir /home/falcon/hope1/data/ \
# --out_dir /scratch/hope1/isim_simaTiny_cat_b64_1e3_1e2_e100_crf-20-10-80 \
# --config_file /home/falcon/hope1/code/_run/config.yaml \
# --batch_size 64 --encoder sima_tiny --decoder atrous
```
Modified train.sh: (Becareful about API key, Dont push it)
use following path to save output of runs:
```bash
"/scratch/hope1/run/" @falcon
```
```bash
CUDA_VISIBLE_DEVICES=MIG-ef3c059a-b403-5c5a-a330-55409800a703 torchrun --nproc_per_node=1 --master_port=8855 main.py --wandb_entity u1999088-university-de-girona --wandb_project hope1 --wandb_api_key <api-key here> --data_dir /home/falcon/hope1/data/ --out_dir /home/falcon/hope1/code/_run/ --config_file /home/falcon/hope1/code/_run/config.yaml --batch_size 64 --encoder sima_tiny --decoder atrous --loss focal
```
Run command to start isolated training and get standard outputs in txt file
```bash 
nohup ./train.sh > nohup.out 2>&1 0>&-
```
nohup crashing 

Use tmux:
```bash
to start session: tmux new -s <name_of_sesion>
In tmux session, run: ./train.sh > nohup.out 2>&1
To detach: Ctrl + B, then D
To reconnect: tmux attach-session -t  <name_of_sesion>
```

#### Hyperparams are stored as the name of run on wandb.
The run folder can be identified by the timestamp at the end of run folder name and wandb run name.
#### Loss IMplementation
Focal loss is added in loss.py
train.sh is updated to select loss function:
```bash
CUDA_VISIBLE_DEVICES=MIG-ef3c059a-b403-5c5a-a330-55409800a703 torchrun --nproc_per_node=1 --master_port=8855 main.py --wandb_entity u1999088-university-de-girona --wandb_project hope1 --wandb_api_key <api-key here> --data_dir /home/falcon/hope1/data/ --out_dir /home/falcon/hope1/code/_run/ --config_file /home/falcon/hope1/code/_run/config.yaml --batch_size 64 --encoder sima_tiny --decoder atrous --loss focal
```



## Testing
Test on local machine.
Converted test data to required format, same as train data preprocessing. (refer to Data-Preprocessing)
Copy run dir to local machine and evaluate.
```bash 
python eval.py --encoder sima_tiny --decoder atrous --model_path _run/run1/50_model.pth --data_dir /home/mfa/My_Data/Semeter2/hands_on_perception/data/test_out --out_dir /home/mfa/My_Data/Semeter2/hands_on_perception/data/test_results --config_file _run/run1/config.yaml --cmap_path /home/mfa/My_Data/Semeter2/hands_on_perception/data/cmap.csv --batch_size 8 --device cuda --mode qualitative
```

## ISSUES 
```bash
if wandb is not resumming session -> remove resume=True argument from wandb init and retry
```
To resolve pydensecrf installation issue:
```bash 
pip install cython
pip install git+https://github.com/lucasb-eyer/pydensecrf.git
```