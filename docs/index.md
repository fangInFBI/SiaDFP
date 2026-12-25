---
title: Can SMART change points improve hard drive failure prediction beyond attention alone?
---

# Can SMART change points improve hard drive failure prediction beyond attention alone?

In the SiaDFP experiments, yes. Adding change point detection (CP-MAP) to the model that already uses 2D attention raised F1 on all three datasets, by 0.54, 2.18 and 1.37 percentage points.

This page summarizes the peer-reviewed article *SiaDFP: A Disk Failure Prediction Framework Based on Siamese Neural Network in Large-Scale Data Center* by Xiaoyu Fang, Wenbai Guan, Jiawen Li, Chenhan Cao and Bin Xia, IEEE Transactions on Services Computing 17(5), 2890-2903, 2024.

[Journal article (DOI)](https://doi.org/10.1109/TSC.2024.3394692) · [Full paper](https://www.bingoxia.cn/publication/2024-TSC-fang-SiaDFP.pdf) · [PyTorch code](https://github.com/fangInFBI/SiaDFP)

## What does SiaDFP compare?

It compares two consecutive time segments of the same hard drive's SMART readings. Two encoders with shared weights represent the segments, and the drive is flagged when the distance between the representations exceeds a threshold. 2D attention weights time steps and SMART attributes. CP-MAP uses Bayesian change point detection to mark when each attribute changed. Region Balanced Sampling selects healthy examples to handle class imbalance.

## What did change point detection add?

F1 scores from Table II of the paper:

| Dataset | Drive model | Base | Base + CP-MAP | Base + 2D attention | SiaDFP (both) |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 (Backblaze) | Seagate ST4000DM000 | 0.7483 | 0.8062 | 0.9884 | **0.9938** |
| 2 (Backblaze) | Seagate ST8000DM002 | 0.8034 | 0.8068 | 0.8915 | **0.9133** |
| 3 (Baidu) | Seagate ST31000524NS | 0.9793 | 0.9794 | 0.9823 | **0.9960** |

2D attention contributes more than CP-MAP when each is added alone. The combination scores highest. The largest gain from adding CP-MAP to the attention model is on ST8000DM002, from 0.8915 to 0.9133.

## When does it fail?

Some drives fail abruptly while their SMART readings stay stable (Figure 18). With no distribution shift to detect, SiaDFP cannot identify them.

## How far do these results generalize?

The authors resampled the data and then randomly split samples 80/20 into training and test sets (Section V-A). The scores are sample-level results. Performance on unseen drives, later dates, or a fleet with its original failure rate would need separate evaluation.

## Citation

{% raw %}
```bibtex
@article{Fang2024SiaDFP,
  author  = {Fang, Xiaoyu and Guan, Wenbai and Li, Jiawen and Cao, Chenhan and Xia, Bin},
  title   = {{SiaDFP}: A Disk Failure Prediction Framework Based on Siamese Neural Network in Large-Scale Data Center},
  journal = {IEEE Transactions on Services Computing},
  year    = {2024},
  volume  = {17},
  number  = {5},
  pages   = {2890--2903},
  doi     = {10.1109/TSC.2024.3394692}
}
```
{% endraw %}
