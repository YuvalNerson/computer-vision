# Assignment 3 — Computer Vision

Completed notebooks and Python implementations for course 83551.

| Notebook | Main results |
|---|---|
| `Transformer_Captioning.ipynb` | Captioning loss 0.02237; single-batch ViT accuracy 1.00; CIFAR-10 test accuracy 0.4997 after two epochs |
| `Self_Supervised_Learning.ipynb` | Pretrained representation classification accuracy 82.29% |
| `DDPM.ipynb` | Forward/reverse diffusion, U-Net, pretrained sampling, and classifier-free guidance |
| `CLIP_DINO.ipynb` | DINO segmentation IoU: first frame 0.499, last frame 0.504, whole video 0.610 |

The notebooks include executed outputs and all eight explicit inline-question answers. The segmentation classifier is trained only on the annotated frame 40 of the specified video 7. It uses a small MLP with dropout, weight decay, and inverse-frequency class weights calculated from that training frame.

## Running

Extract the assignment folder, open a notebook in Colab with a GPU, and run its setup cell. The setup accepts the current assignment directory, `/content/assignment3`, or the configured Google Drive directory. The implementation files must be present beside the notebooks; opening a notebook alone does not download the package. Install dependencies from `requirements.txt` when using a fresh local environment. Notebook package-install cells cover the additional Colab packages.

COCO data is not bundled. Download it with `icv83551/datasets/get_coco_dataset.sh` from that script's directory before running captioning or CLIP/DINO. The other datasets and pretrained weights are downloaded by their notebook/helper code. Dataset archives and model checkpoints are excluded from the submission archive.

## Validation

All four notebooks completed without error outputs. Independent double-precision comparisons against PyTorch attention/encoder/decoder modules agree within 7e-16. Diffusion inverse equations, deterministic timestep-zero sampling, and guidance equation/argument preservation checks also passed. Details are in `validation_results.json`.

Seeded reference checks use CPU PyTorch 2.5.1; the Colab training and sampling run uses PyTorch 2.14.1. Their random sequences differ. Original expected arrays and relative-error formulas are preserved. Two Transformer comparisons exceed the stated 1e-6 relative tolerance (decoder 4.04e-6, ViT 1.15e-6), with maximum absolute errors 3.31e-7 and 5.35e-8. The DDPM guidance comparison has relative error 2.02e-5 and maximum absolute error 2.31e-6; its independent guidance equation check passes exactly. These small numerical differences remain documented rather than changing the expected answers or loosening the original tests.

## Submission files

Run `collect_submission.ipynb` from this directory to generate `a3_code_submission.zip` for VPL. Submit the separate text file containing the link to this Assignment 3 directory in the course's Assignment 3 submission box. The generated visualization video `dino_res.mp4` is included in the repository and excluded from the code archive.
