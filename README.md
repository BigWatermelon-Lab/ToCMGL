# Topology-Aware Cross-Modal Graph Learning for Multi-Source Domain Adaptation (ToCMGL)

> Abstract: Multi-Source Multimodal Domain Adaptation (MSMMDA) aims to transfer knowledge from multiple labeled source domains to an unlabeled target domain. However, existing approaches heavily rely on global visual representations which often neglect fine-grained local visual cues and their structural topological relations under domain shifts. To address this problem, we propose a novel framework called Topology-Aware Cross-Modal Graph Learning for Multi-Source Domain Adaptation (ToCMGL). Specifically, the input image is first segmented into multiple local regions, after which a topological graph is constructed based on feature correlations at the regional level. Then, we employ a graph neural network to model structural dependencies between local regions and generate topologically aware visual representations. These visual representations are further aligned with textual semantic features and integrated into a unified multimodal adaptation framework for multi-source joint adversarial learning. Experiments involving aesthetic evaluation and sentiment analysis across multiple datasets have demonstrated the effectiveness of the proposed method.

## Table of Contents
- [Introduction](#introduction)
- [Requirements](#requirements)
- [Data Prepare](#data-prepare)
- [Train](#train)
- [Test](#test)

## Introduction
<p align="center">
  <img src="intro/framework.png" alt="Overall framework of ToCMGL" width="100%">
</p>
    Overall framework of the proposed method.
    Given multiple labeled source domains and one unlabeled target domain, the source-domain visual and textual modalities are first encoded into modality-specific representations, while the target-domain image is further processed by local patch partition and topology graph construction to learn a topology-aware visual representation.
    Based on modality-specific and fused multimodal features, the model performs cross-modal fusion and feature-level adaptation through MLB, CMCFA, CDCFA, and CDAFA.
    The fused features are then fed into multi-head classifiers for label-space refinement, including target sample selection, pseudo-label generation, UACR, and MCC regularization.
    
## Requirements
- Linux
- Python 3.8
- PyTorch == 1.10.1
- TorchVision == 0.11.2
- PyTorch Geometric == 2.0.4
- transformers == 4.28.1
- opencv-python == 4.8.0.76
- CUDA 11.3
## Data Prepare
1. aesthetics
    1. [AVA](https://github.com/imfing/ava_downloader)
    2. [RPCD](https://github.com/mediatechnologycenter/aestheval)
    3. [PCCD](https://github.com/ivclab/DeepPhotoCritic-ICCV17)
2. sentiment
    1. [TumEmo](https://github.com/YangXiaocui1215/MVAN)
    2. [Twitter(T4SA)](http://www.t4sa.it/)
    3. [Yelp](https://github.com/PreferredAI/vista-net)

Change the actual configuration path in [config.py](./config.py) and [train.sh](./msmm/script/train.sh).

We use ImageNet-pretrained [ResNet-50](https://download.pytorch.org/models/resnet50-0676ba61.pth) and [BERT-base-uncased](https://huggingface.co/google-bert/bert-base-uncased) as the visual and textual backbones, respectively. 

## Train

Before training, please run the corresponding scripts to extract patch features:

```bash
python patch/preprocess_xxx_grid.py
```

The training command is as follows:

```bash
cd msmm/scripts/
bash train.sh $config.yaml [$gpu]
```

- For example, the command "bash train.sh config_AVA.yaml 0" denotes training model by using GPU 0 on AVA.

## Test

The testing command is as follows:

```bash
cd msmm/scripts/
bash test.sh $ckpt [$gpu]
```

- `$ckpt` denotes the checkpoint directory, for example **checkpoints_AVA**
