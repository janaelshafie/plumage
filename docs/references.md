# References

Papers, datasets, models and tools used in Milestones 1 and 2. This list is section 13 of the report.

## Dataset
- C. Wah, S. Branson, P. Welinder, P. Perona, S. Belongie. *The Caltech-UCSD Birds-200-2011 Dataset.* Caltech Technical Report CNS-TR-2011-001, 2011. https://www.vision.caltech.edu/datasets/cub_200_2011/
- S. Reed, Z. Akata, H. Lee, B. Schiele. *Learning Deep Representations of Fine-Grained Visual Descriptions.* CVPR 2016 (the 10 captions per image). https://arxiv.org/abs/1605.05395
- Hugging Face copies we load: `Multimodal-Fatima/CUB_train` and `Multimodal-Fatima/CUB_test`. https://huggingface.co/datasets/Multimodal-Fatima/CUB_train

## Models and methods
- K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition.* CVPR 2016 (ResNet-50). https://arxiv.org/abs/1512.03385
- torchvision ResNet-50 weights `IMAGENET1K_V2` (80.9% ImageNet top-1). https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html
- R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, D. Batra. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV 2017. https://arxiv.org/abs/1610.02391
- I. Loshchilov, F. Hutter. *Decoupled Weight Decay Regularization* (AdamW). ICLR 2019. https://arxiv.org/abs/1711.05101
- I. Loshchilov, F. Hutter. *SGDR: Stochastic Gradient Descent with Warm Restarts* (cosine learning-rate schedule). ICLR 2017. https://arxiv.org/abs/1608.03983
- J. Bergstra, Y. Bengio. *Random Search for Hyper-Parameter Optimization.* JMLR 2012. https://www.jmlr.org/papers/v13/bergstra12a.html

## Colorization and captioning models
- O. Ronneberger, P. Fischer, T. Brox. *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI 2015. https://arxiv.org/abs/1505.04597
- R. Zhang, P. Isola, A. A. Efros. *Colorful Image Colorization.* ECCV 2016. https://arxiv.org/abs/1603.08511, code and weights: https://github.com/richzhang/colorization
- R. Zhang, J.-Y. Zhu, P. Isola, X. Geng, A. S. Lin, T. Yu, A. A. Efros. *Real-Time User-Guided Image Colorization with Learned Deep Priors.* SIGGRAPH 2017. https://arxiv.org/abs/1705.02999
- D. Hasler, S. Süsstrunk. *Measuring Colorfulness in Natural Images.* SPIE 5007, 2003.
- K. Xu et al. *Show, Attend and Tell: Neural Image Caption Generation with Visual Attention.* ICML 2015. https://arxiv.org/abs/1502.03044
- A. Vaswani et al. *Attention Is All You Need.* NeurIPS 2017. https://arxiv.org/abs/1706.03762

## Benchmark papers (see `docs/benchmark.md`)
- Z. Li, Y. Yang, X. Liu, F. Zhou, S. Wen, W. Xu. *Dynamic Computational Time for Visual Attention* (DT-RAM). arXiv 2017. Gives ResNet-50 at 81.5% (224 px) and 84.5% (448 px), Tables 3 and 5. https://arxiv.org/abs/1703.10332 (tables readable at https://ar5iv.labs.arxiv.org/html/1703.10332)
- Z. Yang, T. Luo, D. Wang, Z. Hu, J. Gao, L. Wang. *Learning to Navigate for Fine-grained Classification* (NTS-Net). ECCV 2018. 87.5%, with a ResNet-50 baseline at 84.5%. https://arxiv.org/abs/1809.00287, https://openaccess.thecvf.com/content_ECCV_2018/html/Ze_Yang_Learning_to_Navigate_ECCV_2018_paper.html
- T. Xie, X. Cheng, X. Wang, M. Liu, J. Deng, T. Zhou, M. Liu. *Cut-Thumbnail: A Novel Data Augmentation for Convolutional Neural Network.* ACM MM 2021. ResNet-50 at 85.31 ± 0.21% (448 px), Table 6. https://arxiv.org/abs/2103.05342
- J. Li, D. Li, C. Xiong, S. Hoi. *BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation.* ICML 2022. The open-source captioner we ran on our test set. https://arxiv.org/abs/2201.12086, weights: https://huggingface.co/Salesforce/blip-image-captioning-base
- L. A. Hendricks, Z. Akata, M. Rohrbach, J. Donahue, B. Schiele, T. Darrell. *Generating Visual Explanations.* ECCV 2016. CUB captioning scores, Table 1. https://arxiv.org/abs/1603.08507

## Captioning metrics
- K. Papineni, S. Roukos, T. Ward, W.-J. Zhu. *BLEU: a Method for Automatic Evaluation of Machine Translation.* ACL 2002. https://aclanthology.org/P02-1040
- M. Denkowski, A. Lavie. *Meteor Universal: Language Specific Translation Evaluation for Any Target Language.* WMT 2014. https://aclanthology.org/W14-3348
- C.-Y. Lin. *ROUGE: A Package for Automatic Evaluation of Summaries.* 2004. https://aclanthology.org/W04-1013
- R. Vedantam, C. L. Zitnick, D. Parikh. *CIDEr: Consensus-based Image Description Evaluation.* CVPR 2015. https://arxiv.org/abs/1411.5726
- `pycocoevalcap` (the COCO caption evaluation code): https://github.com/salaniz/pycocoevalcap

## Tools
- PyTorch and torchvision: https://pytorch.org
- Hugging Face `datasets`: https://huggingface.co/docs/datasets
- MLflow (experiment tracking): https://mlflow.org
- scikit-learn (precision, recall, F1, confusion matrix): https://scikit-learn.org
- ImageHash (perceptual hashes for the duplicate check): https://github.com/JohannesBuchner/imagehash
- Matplotlib: https://matplotlib.org
