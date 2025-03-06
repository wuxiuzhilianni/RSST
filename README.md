![mcl_arch](SparseTeacher/assets/overall-framework.png)

# Mitigating Epistemic Uncertainty in Dense Pseudo-Labeling for Sparsely Annotated Oriented Object Detection in Remote Sensing

## Abstract
Semi-Supervised Object Detection (SSOD) significantly reduces annotation costs by leveraging unlabeled data. However, its application in remote sensing remains challenging due to the dense distribution of objects and severe class imbalances. This work addresses the problem of Sparsely Annotated Object Detection (SAOD), where only a small fraction of objects per image are labeled. We extend the Dense Pseudo-Labeling (DPL) paradigm to SAOD and identify key issues in existing pseudo-labeling methods, including selection ambiguities and confidence inconsistencies. Notably, high-confidence predictions often fail to correspond to true foreground instances, leading to unreliable supervision. Moreover, class-wise confidence bias disproportionately favors less frequent categories, while suppressing confidence scores for majority classes, ultimately degrading detection performance. To mitigate these challenges, we introduce a **Pseudo-Label Assigner Assistant Module**, which integrates a Large Language Model (LLM) to enhance semantic consistency in pseudo-labeling. Additionally, our **Class-Driven Assignment Strategy** employs distinct assignment mechanisms for unlabeled and sparsely labeled data, ensuring adaptive supervision tailored to different data distributions. Furthermore, we propose a **Selective Negative Re-weighting Strategy** to stabilize the supervised learning branch. Extensive experiments on the DOTA and HRSC2016 datasets demonstrate that our method outperforms existing single-stage detector-based frameworks, significantly improving detection accuracy under sparse annotations.

---

## Results and Model

| Dataset  | Label Rate | mAP   | Checkpoint                                                   |
| -------- | ---------- | ----- | ------------------------------------------------------------ |
| DOTA     | 1%         | 56.64 | [sparseteacher_dota_percent1](https://pan.baidu.com/s/15fB_klWzo23JxOI76Yl9VQ) |
| DOTA     | 2%         | 59.37 | [sparseteacher_dota_percent2](https://pan.baidu.com/s/1uWEBx3rud5UvEXny5hu0Ag) |
| DOTA     | 5%         | 63.95 | [sparseteacher_dota_percent5](https://pan.baidu.com/s/1hYWFZP1Vuntn0GHKQOfYWw) |
| DOTA     | 10%        | 65.11 | [sparseteacher_dota_percent10](https://pan.baidu.com/s/1DTPUcBwZc2QckGxEQ0lzpw) |
| HRSC2016 | 10%        | 66.80 | [sparseteacher_hrsc_percent10](https://pan.baidu.com/s/1p6vb4ctjxhf7t6sQq5tSBw) |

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
cd /workspace/SparseTeacher/mmdetection
pip install -v -e . # MMDetection 2.28.2

cd /workspace/SparseTeacher/mmrotate
pip install -v -e . # MMRotate 0.3.4

# Install additional dependencies
pip install opencv-python-headless
pip install prettyTable
```

---

## Data Preparation

DOTA Sparse Annotation: [dota_sparse](https://pan.baidu.com/s/1E61_JIKl-dQK4QRR1pQ2Mw)

HRSC2016 Sparse Annotation: [hrsc_sparse](https://pan.baidu.com/s/1MiQ8QWdMRiVuwx3w3xVsAw)

Alternatively, you can construct a sparse dataset by following the procedure outlined below.

### 1. Prepare Sparse DOTA Dataset
- Run `SparseTeacher/tools/DOTA_devkit/Split_Sparse_Image_and_Label.py` to obtain the sparse DOTA dataset.
- Use `SparseTeacher/tools/DOTA_devkit/split_labeled_and_unlabeled.py` to separate labeled and unlabeled data.

For details on splitting DOTA images into patches, refer to the [MMRotate Guide](https://github.com/open-mmlab/mmrotate/blob/main/tools/data/dota/README.md).

### 2. Directory Structure
Ensure your dataset is organized as follows:

```shell
/workspace/SparseTeacher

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

## Pseudo-Label Assigner Assistant

### Steps to Use the Assigner Assistant:
1. Configure the GeoChat environment.
2. Generate `question.jsonl` using `GeoChat/data/dota/generate_question_from_dota_annotation.py`.
3. Generate answers using `GeoChat/geochat/eval/batch_geochat_scene.py`.
4. Optimize the answers with `GeoChat/data/dota/modify_answer_with_labeled_data.py`.
5. Convert the processed data to `.pt` format using `SparseTeacher/Assinger_Assistent/extract_jsonl_to_pt.py`.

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



