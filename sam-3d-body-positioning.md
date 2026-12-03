# How SAM 3D Body places a mesh in 3D

This document explains how Meta’s SAM 3D Body model learns to reconstruct a person and estimate their position relative to a camera. It follows those estimates to the 2D overlay in our SAM 3D Body Application, which lives in the sibling `nui-ai/sam-3d-body-application` repository. The goal is to identify where calibration can change the predicted geometry, camera depth, and image alignment.

## Table of contents

- [Training targets and supervision](#training-targets-and-supervision)
- [Camera inputs for inference](#camera-inputs-for-inference)
- [Mesh geometry and camera placement](#mesh-geometry-and-camera-placement)
- [Projection in Meta’s demo and our application](#projection-in-metas-demo-and-our-application)
- [Hand size and camera calibration](#hand-size-and-camera-calibration)
- [Upstream model card and notebook](#upstream-model-card-and-notebook)

## Training targets and supervision

Meta represents the person with the Momentum Human Rig (MHR), a parametric model that generates a mesh and skeleton from pose, shape, and scale parameters. To create training targets for single images, Meta started from a rig estimate and optimized it so its projected landmarks fit 595 detected 2D points, while pose and shape priors kept the fit anatomically plausible. For multi-view recordings, Meta triangulated 3D keypoints from synchronized cameras and used them to fit the rig across views and frames. Synthetic images supplied known rig parameters. [Paper §§6–7](https://arxiv.org/html/2602.15989#S6)

During training, the network learns to predict rig parameters and keypoint locations. The paper describes losses on pose and shape, 2D landmarks in the image crop, and 3D landmarks expressed relative to the pelvis for the body or the wrist for the hand. Centering the 3D landmarks at a joint lets that loss supervise the geometry within the body or hand independently of its position relative to the camera. The paper leaves direct supervision of absolute camera translation unspecified. [Paper §4](https://arxiv.org/html/2602.15989#S4)

## Camera inputs for inference

Camera intrinsics describe how points in camera coordinates map to pixels. The camera matrix contains the focal lengths in pixels and the principal point, which is where the optical axis meets the image. `SAM3DBodyEstimator` can receive the matrix through `cam_int`, obtain it from a field-of-view estimator such as MoGe 2, or use a default based on image dimensions. The default uses the image center as the principal point and the image diagonal as the focal length. [Estimator camera input](sam_3d_body/sam_3d_body_estimator.py#L163) · [Default intrinsics](sam_3d_body/data/utils/prepare_batch.py#L63)

Meta’s command-line demo in `demo.py` configures ViTDet and MoGe 2 by default. ViTDet finds person boxes, and MoGe 2 estimates the camera intrinsics. Our SAM 3D Body Application calls the same estimator with a full webcam frame and its default configuration, which uses the frame as the person box and the default camera matrix. [Demo configuration](demo.py#L134-L152) · [Estimator input handling](sam_3d_body/sam_3d_body_estimator.py#L107-L126) · [Application inference](https://github.com/nui-ai/sam-3d-body-application/blob/main/src/sam_worker.py#L58-L92)

Meta describes MoGe 2 as an example field-of-view estimator for inference. For the 3D datasets in its new-dataset evaluation, Meta supplies ground-truth camera intrinsics. [Paper §8](https://arxiv.org/html/2602.15989#S8)

## Mesh geometry and camera placement

The body and hand decoders receive image features and information about how the crop sits in the original image. The model uses the camera matrix to express the crop position and size relative to focal length and to derive viewing rays, which describe the directions from the camera to image pixels. These inputs can influence the estimated pose and shape. [Decoder conditioning](sam_3d_body/models/meta_arch/sam3d_body.py#L245) · [Viewing rays](sam_3d_body/models/meta_arch/sam3d_body.py#L1027)

The camera head predicts an apparent scale and lateral offsets from the body decoder’s output. It converts these values to `pred_cam_t`, the translation that places the rig relative to the camera. For depth, the code uses the horizontal focal length $f_x$, crop size $b$, predicted camera scale $s$, and a fixed head factor $k$. [Camera head](sam_3d_body/models/heads/camera_head.py#L81)

$$
t_z = \frac{2 f_x}{b s k + \varepsilon}
$$

With the other terms fixed, a longer focal length places the rig farther away. Adding the translation to a predicted vertex or landmark gives that point in camera coordinates. [Camera translation](sam_3d_body/models/heads/camera_head.py#L84)

## Projection in Meta’s demo and our application

Both entry points call `SAM3DBodyEstimator.process_one_image` to get the mesh vertices, camera translation, focal length, and projected landmarks. Meta’s `demo.py` takes image files, passes the estimates to the repository’s `pyrender` visualization, and saves a composite image with landmarks, a mesh overlay, and a side view. [Estimator output](sam_3d_body/sam_3d_body_estimator.py#L191-L215) · [Demo output](demo.py#L86-L99) · [Demo visualization](tools/vis_utils.py#L94-L152)

In `nui-ai/sam-3d-body-application`, the Rust application sends each recorded webcam JPEG to a Python subprocess that runs the estimator on CPU. The subprocess adds `pred_cam_t` to the mesh vertices, divides their horizontal and vertical coordinates by depth, multiplies by the focal length, and adds the image center. It shades the projected triangles and sends the overlay and the model’s projected 2D landmarks back to Rust for display. [Application subprocess](https://github.com/nui-ai/sam-3d-body-application/blob/main/src/inference.rs#L343-L365) · [Application mesh projection](https://github.com/nui-ai/sam-3d-body-application/blob/main/src/sam_worker.py#L32-L92)

The mesh overlay in our application and the estimator’s final full-body landmark projection both use one focal length and the image center. If the supplied camera matrix has different horizontal and vertical focal lengths or an off-center principal point, the decoders can use those values during inference. Drawing the overlay and landmarks with that calibration would require both final projections to use those values as well. [Final landmark projection](sam_3d_body/models/meta_arch/sam3d_body.py#L1627) · [Application mesh projection](https://github.com/nui-ai/sam-3d-body-application/blob/main/src/sam_worker.py#L32-L45)

## Hand size and camera calibration

The body decoder predicts an initial full-body rig and locates each hand in the person crop. The hand decoder processes crops from those boxes using the same camera matrix as the body decoder. Before merging the refined wrist and finger pose, hand scale, and shape parameters, the model checks the crop size, whether the projected hand landmarks fit inside the crop, and whether the two decoders agree on the wrist position and angle. [Hand crops](sam_3d_body/models/meta_arch/sam3d_body.py#L1226-L1283) · [Hand refinement checks](sam_3d_body/models/meta_arch/sam3d_body.py#L1295-L1383) · [Rig updates](sam_3d_body/models/meta_arch/sam3d_body.py#L1541-L1595)

Meta’s demo can use a different person crop from our application, which can change where the body decoder places the hand boxes. A different camera matrix changes the viewing rays the decoders receive and the projected wrist and finger positions used in the refinement checks. Either change can influence which hand parameters go into the final rig. [Hand box coordinates](sam_3d_body/models/meta_arch/sam3d_body.py#L1683-L1719) · [Hand refinement checks](sam_3d_body/models/meta_arch/sam3d_body.py#L1295-L1383)

MHR generates the palm and finger surfaces from the final rig and derives the 3D landmarks from its vertices and joints. An underestimated hand size can therefore move both the mesh outline and the landmarks inward. [Final rig reconstruction](sam_3d_body/models/meta_arch/sam3d_body.py#L1597-L1624) · [MHR landmark mapping](sam_3d_body/models/heads/mhr_head.py#L227-L250)

In issue #148, both the projected hand mesh and the fingertip landmarks fall short of the photographed fingertips. Camera calibration can affect this result through the rig prediction and through camera placement. If a hand is closer to the camera than the torso, a focal-length error can change their projected size ratio even when much of the body aligns. [Reported hand-size mismatch](https://github.com/facebookresearch/sam-3d-body/issues/148) · [Camera depth calculation](sam_3d_body/models/heads/camera_head.py#L81)

Rerunning the same frame with a fixed checkpoint and person crop isolates the effect of changing the intrinsics on the overlay. A 3D reference would let us check the estimated hand dimensions and depth separately.

## Upstream model card and notebook

The model card lists the output fields, including `pred_vertices`, `pred_keypoints_3d`, `pred_keypoints_2d`, and `pred_cam_t`. The demo notebook shows how to run inference and render the result. [Model card](https://huggingface.co/facebook/sam-3d-body-dinov3#output-format) · [Upstream demo notebook at the fork point](https://github.com/facebookresearch/sam-3d-body/blob/b5c765a0d89d789985e186d396315e7590887b94/notebook/demo_human.ipynb)
