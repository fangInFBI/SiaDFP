# SiaDFP · Hard drive failure prediction from SMART data

> **Main repository:** [coderxor/SiaDFP](https://github.com/coderxor/SiaDFP), the address cited in the paper. · [Project page](https://coderxor.github.io/SiaDFP/)

**[IEEE Transactions on Services Computing, 2024](https://doi.org/10.1109/TSC.2024.3394692)** · [Full paper](https://www.bingoxia.cn/publication/2024-TSC-fang-SiaDFP.pdf) · [Results](#results) · [Code and data](#code-and-data) · [Citation](#citation)

Can a hard disk drive (HDD) warn us that it is about to fail? SiaDFP compares two consecutive segments of **the same drive’s SMART time series**. A Siamese neural network learns how much the drive’s behavior has changed. The paper evaluates this approach to disk failure prediction on **Backblaze** and **Baidu** data.

This repository contains the PyTorch implementation and baseline code for the study by Xiaoyu Fang, Wenbai Guan, Jiawen Li, Chenhan Cao, and Bin Xia.

## How does SiaDFP spot a failing drive?

Take a 60-day history from a Seagate ST4000DM000 drive. Compare the first 30 days with the next 30. A shift in the pattern of SMART readings can signal deterioration even when an individual reading is hard to interpret. The appropriate window varies by drive model. The 60 days describe the observed history, not the advance warning time.

| Question | What the method does |
| --- | --- |
| When did an attribute change? | CP-MAP uses Bayesian change point detection to mark changes in each SMART series. |
| Which readings matter? | 2D attention assigns weights across both time and SMART attributes. |
| How different are the two periods? | Two encoders share their weights. The model flags a drive when the distance between their representations exceeds a threshold. |
| How does training handle class imbalance? | Region Balanced Sampling selects healthy examples from different regions of each cluster. Sliding windows add examples from failing drives. |

## Architecture

![SiaDFP framework: two parameter-sharing sub-networks compare the first and second halves of a SMART window, using CP-MAP and 2D attention](assets/framework.png)

**Overall framework** (Fig. 10).

![Feature integration component: convolution, max pooling, LSTM and fully connected layers](assets/feature-integration.png)

**Feature integration component** inside each sub-network (Fig. 12).

<sub>© 2024 IEEE, reproduced from Fang et al., *IEEE Transactions on Services Computing* 17(5). Not covered by the MIT License.</sub>

## Results

![F1 scores of SiaDFP and baselines on the three datasets](assets/results-f1.png)

The chart shows the named baselines from Table II, without their attention or CP-MAP variants.

The [paper](https://www.bingoxia.cn/publication/2024-TSC-fang-SiaDFP.pdf#page=11) reports the following F1 scores in Table II. The middle column of scores shows the effect of adding 2D attention to the base architecture. The full model also includes CP-MAP.

| Dataset | Drive model | BaseSiaDFP | BaseSiaDFP + 2D attention | SiaDFP |
| --- | --- | ---: | ---: | ---: |
| 1 | Seagate ST4000DM000 | 0.7483 | 0.9884 | **0.9938** |
| 2 | Seagate ST8000DM002 | 0.8034 | 0.8915 | **0.9133** |
| 3 | Seagate ST31000524NS | 0.9793 | 0.9823 | **0.9960** |

**When did change point detection help most?** On Dataset 2, adding CP-MAP to the attention model increased F1 from 0.8915 to 0.9133, a gain of 2.18 percentage points. This was the largest gain across the three datasets.

**How should I interpret these scores?** The authors balanced samples and randomly split them 80/20 for training and testing (Section V-A). These are published sample-level results. Performance on unseen drives, later dates, or a fleet with its original failure rate requires separate evaluation. Figure 18 illustrates a failure mode. Some drives fail abruptly while their SMART readings remain stable.

## Code and data

**Original environment:** Python 3.7.6, PyTorch 1.2.0, CUDA 10.2, CentOS 7.9.2009.

- [SiaDFP](./SiaDFP): data loader (`loadData.py`), model (`SiaDFPNet.py`), and the training and evaluation entry point (`trainTest.py`).
- [baselines](./baselines): comparison methods. The traditional machine learning baselines build on [SidiLu001/disk_failure_prediction](https://github.com/SidiLu001/disk_failure_prediction).
- [dataset](./dataset): training and test arrays in `dataset/dataset-2/`. `dataset/dataset-1/` holds only `test_label.npy`.
- [Data folder on Dropbox](https://www.dropbox.com/scl/fo/ehqrmzkx9ndz5gfmfommx/h?dl=0&rlkey=fasg953wzlq01gwk0gjnimekk): the download provided with this code.

For a new experiment with raw SMART logs, see [Backblaze Drive Stats](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data). Recreating the paper's inputs requires selecting drives, building windows, and matching the sampling protocol in Section V-A.

## Citation

If you use SiaDFP in your research, please cite the [journal article](https://ieeexplore.ieee.org/abstract/document/10509773).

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

## License

The code is released under the [MIT License](./LICENSE).
