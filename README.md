![mcl_arch](RSST/assets/overall-framework.png)

# LLM-Assisted Semantic Guidance for Sparsely Annotated Remote Sensing Object Detection

## Abstract
Sparse annotation in remote sensing object detection poses significant challenges due to dense object distributions and category imbalances. Although existing Dense Pseudo-Label methods have demonstrated substantial potential in pseudo-labeling tasks, they remain constrained by selection ambiguities and inconsistencies in confidence estimation.
In this paper, we introduce an LLM-assisted semantic guidance framework tailored for sparsely annotated remote sensing object detection, exploiting the advanced semantic reasoning capabilities of large language models (LLMs) to distill high-confidence pseudo-labels. By integrating LLM-generated semantic priors, we propose a Class-Aware Dense Pseudo-Label Assignment mechanism that adaptively assigns pseudo-labels for both unlabeled and sparsely labeled data, ensuring robust supervision across varying data distributions. Additionally, we develop an Adaptive Hard-Negative Reweighting Module to stabilize the supervised learning branch by mitigating the influence of confounding background information. Extensive experiments on DOTA and HRSC2016 demonstrate that the proposed method outperforms existing single-stage detector-based frameworks, significantly improving detection performance under sparse annotations.

---

## Results and Model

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



