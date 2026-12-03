# SAM 3D Body permissibility of use for our sakes

> **[Legal standing of using a licensed neural network to train another](https://chatgpt.com/share/6b107fc4-39a0-83eb-b8b9-cb0741705308)**

Our licensing question is whether we can use SAM 3D Body in MediaPipe retraining or sample preparation while preserving the option to use the retrained model commercially and distribute its weights.

## Current decision

As of December 2, 2026, we are deferring SAM 3D Body until after the initial MediaPipe retraining round. That round will proceed independently of SAM 3D Body.

## What the SAM License covers

Meta publishes the November 19, 2025 SAM License with the code and both checkpoints. Section 1(a) grants rights to use, modify and distribute the SAM Materials, subject to the agreement. Section 1(b)(i) requires third-party distribution of SAM Materials and their derivative works under the same terms, with a copy of the agreement. Section 1(b)(iv) prohibits reverse engineering, decompilation and discovery of the materials’ underlying components. The published license leaves distillation from model outputs and training on model-assisted annotations unaddressed by name. [Repository license](LICENSE) · [ViT-H license](https://huggingface.co/facebook/sam-3d-body-vith/blob/main/LICENSE) · [DINOv3 checkpoint license](https://huggingface.co/facebook/sam-3d-body-dinov3/blob/main/LICENSE)

## Using SAM 3D Body as a teacher

Direct distillation would use SAM 3D Body predictions as training targets to teach MediaPipe to reproduce its behavior. Systematic imitation could raise a claim under the license’s reverse-engineering restriction. Whether the resulting weights qualify as a derivative work is a separate copyright question. Both questions remain open for the proposed workflow and could affect commercial deployment or the terms under which the weights can be distributed. Deliberately reproducing another model’s behavior also raises an ethical question independent of the legal classification. [SAM License §1(b)](LICENSE#L27) · [17 U.S.C. §101](https://www.copyright.gov/title17/92chap1.html#101)

## Using SAM 3D Body to prepare training samples

A narrower option is to use SAM 3D Body to find useful examples or suggest provisional annotations that people verify and correct against the source images. The purpose would be to speed up dataset preparation for improving MediaPipe on the same task. This may raise less concern about reproducing SAM 3D Body’s behavior. The distinction depends on what reaches training. Using SAM predictions at scale as the final labels can still amount to training on teacher outputs, even when the predictions were generated offline.

When we revisit this, the questions for legal review are what SAM outputs the workflow retains, which outputs enter training, how reviewers establish the final labels, and whether the resulting weights can be used commercially and distributed under our intended terms.
