# SeeGait: Synergistic Co-evolving Representations for Multimodal Gait Recognition via Hierarchical Multi-Stage Fusion

This repository contains the code for **SeeGait**, a multimodal gait recognition framework that learns robust identity representations by enabling **skeleton** and **silhouette** modalities to interact, guide, and refine each other in a hierarchical multi-stage manner.

## News

(2026.03) Our paper has been accepted to IEEE Transactions on Information Forensics and Security (TIFS).

## Framework
![SeeGait Pipeline](pipeline.png)

## Overview

Gait recognition is a promising biometric technique for long-distance and non-contact person identification. However, its performance is often affected by challenging covariates such as **clothing changes**, **carrying conditions**, and **viewpoint variations**. Existing methods usually rely on a single modality or adopt shallow fusion strategies, which cannot fully exploit the complementarity between appearance cues and structural motion cues.

To address this issue, we propose **SeeGait**, a novel multimodal framework built upon the **Synergistic Co-evolving Representations (See)** principle. Instead of treating modalities as static inputs, SeeGait allows them to progressively interact and co-evolve across multiple semantic stages, leading to a more unified and discriminative gait representation.

## Data Preparation

Please preprocess your multimodal gait data before training.

Typical input modalities include:

- **Silhouette sequences**
- **Skeleton sequences**

You may organize the dataset into `.pkl` files following the [OpenGait](https://github.com/ShiqiYu/OpenGait)-style  data format.

## Training

Run the following command for training:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.launch --master_port=29500 --nproc_per_node=4 "./opengait/main.py" --cfgs "./configs/SeeGait/Seegait_for_sustech1k.yaml"  --phase train --log_to_file
```

## Testing

Run the following command for evaluation:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.launch --master_port=29500 --nproc_per_node=4 "./opengait/main.py" --cfgs "./configs/SeeGait/Seegait_for_sustech1k.yaml"  --phase test --log_to_file
```

## Citation

If this repository is helpful for your research, please consider citing our paper:

```
@article{du2026seegait,
  author  = {Du, Hanyue and Ben, Xianye and Lu, Xiankai and Xu, Zunxiao and Gao, Qingshuo and Wu, Qiang},
  title   = {{SeeGait}: Synergistic Co-Evolving Representations for Multimodal Gait Recognition via Hierarchical Multi-Stage Fusion},
  journal = {IEEE Transactions on Information Forensics and Security},
  year    = {2026},
  volume  = {21},
  pages   = {3630--3645},
  doi     = {10.1109/TIFS.2026.3678367}
}
```

## Acknowledgements

Here are some great resources we benefit from:

- The codebase is based on [OpenGait](https://github.com/ShiqiYu/OpenGait).
- Our skeleton data preprocessing method benefits from [FastPoseGait](https://github.com/BNU-IVC/FastPoseGait).
- We sincerely thank the authors of previous gait recognition repositories and benchmarks for making their code and datasets publicly available.

## Contact

For questions or collaborations, please contact the author:

**Hanyue Du** [Hanyue Du](https://duhanyue349.github.io/)

Email: [duhanyue349@163.com](mailto:duhanyue349@163.com)
