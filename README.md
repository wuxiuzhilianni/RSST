![mcl_arch](RSST/assets/overall-framework.png)

# LLM-Assisted Semantic Guidance for Sparsely Annotated Remote Sensing Object Detection

## Abstract
Sparse annotation in remote sensing object detection poses significant challenges due to dense object distributions and category imbalances. Although existing Dense Pseudo-Label methods have demonstrated substantial potential in pseudo-labeling tasks, they remain constrained by selection ambiguities and inconsistencies in confidence estimation.
In this paper, we introduce an LLM-assisted semantic guidance framework tailored for sparsely annotated remote sensing object detection, exploiting the advanced semantic reasoning capabilities of large language models (LLMs) to distill high-confidence pseudo-labels. By integrating LLM-generated semantic priors, we propose a Class-Aware Dense Pseudo-Label Assignment mechanism that adaptively assigns pseudo-labels for both unlabeled and sparsely labeled data, ensuring robust supervision across varying data distributions. Additionally, we develop an Adaptive Hard-Negative Reweighting Module to stabilize the supervised learning branch by mitigating the influence of confounding background information. Extensive experiments on DOTA and HRSC2016 demonstrate that the proposed method outperforms existing single-stage detector-based frameworks, significantly improving detection performance under sparse annotations.

---

## Results and Model

### DOTA1.0

| Model Type | Model Name                     |     1%      |     2%      |     5%      |     10%     |
| :--------: | :----------------------------- | :---------: | :---------: | :---------: | :---------: |
| Supervised | Rotated FCOS                   | 49.33/41.18 | 53.69/43.46 | 59.54/48.18 | 59.77/49.79 |
|            | Rotated Retinanet              | 44.17/43.12 | 46.89/45.09 | 51.28/48.86 | 57.05/53.16 |
|            | S2ANet                         | xx.xx/40.14 | xx.xx/41.92 | xx.xx/48.78 | xx.xx/54.39 |
|            | Rotated Faster RCNN            | 45.29/45.44 | 49.83/48.31 | 58.04/51.81 | 63.24/57.75 |
|            | Oriented RCNN                  | 49.04/51.05 | 53.33/53.09 | 59.84/56.85 | 65.98/61.50 |
|            | ReDet                          | 48.87/50.72 | 52.09/52.08 | 60.15/58.01 | 65.41/61.79 |
|    Semi    | Unbaised Teacher (Faster RCNN) | 43.42/43.59 | 48.43/44.97 | 56.24/51.55 | 62.74/57.23 |
|            | Dense Teacher (FCOS)           |      -      | 58.89/47.72 | 61.65/50.82 | 69.84/58.13 |
|            | PseCo (Faster RCNN)            | 43.74/43.03 | 48.73/46.10 | 56.54/52.27 | 63.04/57.66 |
|            | SOOD (RetinaNet)               | 50.91/45.34 | 55.69/47.60 | 60.99/52.84 | 66.24/57.36 |
|            | ARSL (FCOS)                    | 49.47/43.88 | 49.51/44.39 | 56.99/51.38 | 61.06/55.61 |
|            | MCL (FCOS)                     | 48.39/41.90 | 50.53/43.75 | 59.26/51.53 | 64.54/56.17 |
|   Sparse   | Calibrated Teacher (RetinaNet) |      -      |      -      | xx.xx/55.81 |      -      |
|            | S2ANet w/PECL (RetinaNet)      | xx.xx/50.39 | xx.xx/53.81 | xx.xx/57.42 | xx.xx/62.49 |
|            | RSST (FCOS)                    | 58.80/56.64 | 63.69/59.37 | 69.35/63.95 | 71.07/65.11 |

### HRSC2016

|                   | mAP   | AP50  | AP55  | AP60  | AP65  | AP70  | AP75  | AP80  | AP85  | AP90  | AP95 |
| ----------------- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ---- |
| Rotated Retinanet | 47.96 | 82.70 | 75.30 | 73.60 | 71.30 | 60.90 | 49.90 | 36.10 | 19.50 | 5.70  | 4.50 |
| S2ANet            | 48.05 | 79.60 | 78.80 | 77.60 | 69.10 | 66.40 | 51.60 | 32.00 | 16.20 | 9.10  | 0.20 |
| Rotated FCOS      | 49.85 | 79.70 | 78.90 | 70.30 | 69.60 | 67.10 | 56.10 | 43.10 | 22.60 | 10.70 | 3.00 |
| Oriented RCNN     | 57.26 | 80.90 | 80.70 | 80.40 | 80.00 | 78.70 | 68.70 | 56.80 | 34.10 | 12.00 | 0.30 |
| ReDet             | 63.80 | 88.50 | 88.50 | 88.30 | 87.80 | 79.10 | 77.50 | 66.70 | 43.60 | 16.20 | 1.80 |
| Dense Teacher     | 64.86 | 88.00 | 87.70 | 87.40 | 86.80 | 85.50 | 75.60 | 64.20 | 50.20 | 22.40 | 8.00 |
| Ours              | 66.80 | 88.40 | 88.20 | 87.90 | 87.20 | 85.90 | 77.40 | 72.10 | 52.00 | 27.20 | 1.60 |

### Checkpoints

| Dataset  | Label Rate | mAP   | Checkpoint                                                   |
| -------- | ---------- | ----- | ------------------------------------------------------------ |
| DOTA     | 1%         | 56.64 | [rsst_dota_percent1](https://pan.baidu.com/s/15fB_klWzo23JxOI76Yl9VQ) |
| DOTA     | 2%         | 59.37 | [rsst_dota_percent2](https://pan.baidu.com/s/1uWEBx3rud5UvEXny5hu0Ag) |
| DOTA     | 5%         | 63.95 | [rsst_dota_percent5](https://pan.baidu.com/s/1hYWFZP1Vuntn0GHKQOfYWw) |
| DOTA     | 10%        | 65.11 | [rsst_dota_percent10](https://pan.baidu.com/s/1DTPUcBwZc2QckGxEQ0lzpw) |
| HRSC2016 | 10%        | 66.80 | [rsst_hrsc_percent10](https://pan.baidu.com/s/1p6vb4ctjxhf7t6sQq5tSBw) |

---

## Installation

This project is built upon MMRotate 0.3.4, which depends on [PyTorch](https://pytorch.org/), [MMCV](https://github.com/open-mmlab/mmcv), and [MMDetection](https://github.com/open-mmlab/mmdetection). Below are the quick installation steps. For more detailed instructions, please refer to the [Installation Guide](https://mmrotate.readthedocs.io/en/latest/install.html).

```shell
# Create and activate a Conda environment
conda create -n st python=3.8 -y
conda activate st

# Install PyTorch
pip install torch==1.13.1+cu116 torchvision==0.14.1+cu116 torchaudio==0.13.1 --extra-index-url https://download.pytorch.org/whl/cu116

# Install MMCV
pip install -U openmim
mim install mmcv-full==1.7.2

# Install MMDetection and MMRotate
cd /workspace/RSST/mmdetection
pip install -v -e . # MMDetection 2.28.2

cd /workspace/RSST/mmrotate
pip install -v -e . # MMRotate 0.3.4

# Install additional dependencies
pip install opencv-python-headless
pip install prettyTable
```

---

## Data Preparation

⚡The extraction code for the Baidu Netdisk file is: lwlw

### 1. Prepare Sparse DOTA Dataset

First, download the DOTA 1.0 dataset using OpenXLab:

```shell
pip install openxlab #安装

pip install -U openxlab #版本升级

openxlab login # 进行登录，输入对应的AK/SK，可在个人中心查看AK/SK

openxlab dataset info --dataset-repo OpenDataLab/DOTA_V1_dot_0 # 数据集信息及文件列表查看

openxlab dataset get --dataset-repo OpenDataLab/DOTA_V1_dot_0 #数据集下载

openxlab dataset download --dataset-repo OpenDataLab/DOTA_V1_dot_0 --source-path /README.md --target-path /path/to/local/folder #数据集文件下载
```

Next, split the DOTA dataset using the script `RSST/mmrotate/tools/data/dota/split/img_split.py`.
Set the image patch size to 1024. Use the trainval set for training, with a total of 21,046 patches.
For more details on how to split DOTA images into patches, refer to the [MMRotate Guide](https://github.com/open-mmlab/mmrotate/blob/main/tools/data/dota/README.md).


Then, generate the sparse labels using the following script: `RSST/tools/DOTA_devkit/Split_Sparse_Image_and_Label.py`. Example commands:

```shell
python /workspace/MCL/tools/DOTA_devkit/Split_Sparse_Image_and_Label.py --basepath /workspace/Dataset/OpenDataLab___DOTA_V1_dot_0/raw/DOTA_V1.0/train --outpath /workspace/Dataset/train_split --percent 0.01

python /workspace/MCL/tools/DOTA_devkit/Split_Sparse_Image_and_Label.py --basepath /workspace/Dataset/OpenDataLab___DOTA_V1_dot_0/raw/DOTA_V1.0/val --outpath /workspace/Dataset/val_split --percent 0.01
```

The label files from both train and val need to be manually merged. Alternatively, you can download the preprocessed sparse label data directly from Baidu Netdisk: [DOTA1.0 Sparse Label](https://pan.baidu.com/s/1E61_JIKl-dQK4QRR1pQ2Mw)

Finally, Use `RSST/tools/DOTA_devkit/split_labeled_and_unlabeled.py` to separate labeled and unlabeled data.

### 2. Prepare Sparse HRSC Dataset

HRSC2016 Sparse Annotation: [HRSC Sparse Label](https://pan.baidu.com/s/1MiQ8QWdMRiVuwx3w3xVsAw)


### 3. Directory Structure
Ensure your dataset is organized as follows:

```shell
/workspace/RSST

/workspace/GeoChat
├── clip-vit-large-patch14-336
│   ├── pytorch_model.bin
│   ├── tf_model.h5
├── geochat_weights
│   ├── pytorch_model-00001-of-00002.bin
│   ├── pytorch_model-00002-of-00002.bin

/workspace/Dataset
├── DOTAv1_Split
│   ├── sparse
│   │   ├── image_annotation_split_percent1
│   │   │   ├── labeled_annotation
│   │   │   ├── labeled_image
│   │   │   ├── unlabeled_annotation
│   │   │   ├── unlabeled_image
│   │   ├── image_annotation_split_percent2
│   │   ├── image_annotation_split_percent5
│   │   ├── image_annotation_split_percent10
│   └── split_ss_dota
│   │   ├── trainval
│   │   ├── test
└── HRSC2016
    ├── FullDataSet
    │   ├── Annotations_Sparse
    ├── ImageSets
    ├── Test    
    └── Train
```

---

## LLM-Assisted Semantic Prediction Module

### Steps to Use

1. Configure the GeoChat environment by following the instructions in [GeoChat/README.md](GeoChat/README.md).
2. Download the pre-trained weights for both `geochat` and `clip-vit-large-patch14-336` from Hugging Face.
3. Generate `question.jsonl` using the script:  
   `GeoChat/data/dota/generate_question_from_dota_annotation.py`
4. Generate answers using:  
   `GeoChat/geochat/eval/batch_geochat_scene.py`
5. Refine the generated answers with labeled data using:  
   `GeoChat/data/dota/modify_answer_with_labeled_data.py`
6. Convert the processed data into `.pt` format using:  
   `RSST/Assinger_Assistent/extract_jsonl_to_pt.py`

Alternatively, you can directly use the pre-generated class prompts located in the  
`RSST/Assinger_Assistent/` directory.


---

## Training
To train the model using distributed training, run the following command:

```shell
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.launch --nnodes=1 \
--node_rank=0 --master_addr="127.0.0.1" --nproc_per_node=2 --master_port=25580 \
train.py config \
--launcher pytorch \
--work-dir dir \
--resume-from pth
```

For background execution with logging:

```shell
nohup bash -c 'CUDA_VISIBLE_DEVICES=0,1 \
python -m torch.distributed.launch \
    --nnodes=1 \
    --node_rank=0 \
    --master_addr="127.0.0.1" \
    --nproc_per_node=2 \
    --master_port=25410 \
    train.py config \
    --launcher pytorch \
    --work-dir dir' \
> train.log 2>&1 &
```

---

## Testing

To evaluate the model, use the following command:

```shell
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.launch --nnodes=1 \
--node_rank=0 --master_addr="127.0.0.1" --nproc_per_node=2 --master_port=25500 \
test.py config pth \
--launcher pytorch --format-only --eval-options submission_dir=file
```

## Acknowledgement

The code is based upon: [MCL](https://github.com/facias914/sood-mcl) . Thanks for their great work!

The reproducible code of ARSL, DenseTeacher, PseCo, UnbiasedTeacher, SOOD is based upon: [ARSL](https://github.com/PaddlePaddle/PaddleDetection). [DenseTeacher](https://github.com/Megvii-BaseDetection/DenseTeacher). [PseCo](https://github.com/ligang-cs/PseCo). [UnbiasedTeacher](https://github.com/facebookresearch/unbiased-teacher). [SOOD](https://github.com/HamPerdredes/SOOD). We appreciate all the authors who implement their methods.

