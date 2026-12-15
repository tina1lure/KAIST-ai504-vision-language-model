# KAIST AI504 Vision-Language Model

A small visual question answering model built for AI504 Project 3. The model uses a ResNet-18 encoder and a GPT-2 decoder to predict answer tokens conditioned on an image and a question.

## Training

1. Fine-tune an ImageNet-pretrained ResNet-18 on CIFAR-10 for 6 epochs. Removing its max-pool layer preserves a 2 × 2 spatial feature map for 32 × 32 images.
2. Fine-tune GPT-2 for 4 epochs on the ELI5 training split supplied by the course.
3. Project the four image features into the GPT-2 embedding space and prepend them to the text sequence. Fine-tune the projector, GPT-2, and the last ResNet block for 12 epochs on visual instruction examples.

## Results

| Measure | Result |
| --- | ---: |
| CIFAR-10 training accuracy | 94.14% |
| Visual instruction test perplexity (course evaluator) | **9.4** |
| Course perplexity threshold | < 11.1 |

Two end-to-end runs of the course submission script on an RTX A4000 with seed 0 produced byte-identical logit arrays. The tested environment used Python 3.13.16, PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130, Datasets 3.1.0, and Transformers 4.46.2.

## Run

Set up a PyTorch environment with matching torchvision, then install the dataset and model dependencies.

```bash
python -m pip install datasets==3.1.0 transformers==4.46.2
```

Place your copy of the course-provided `studentID.py` template beside `train.py` and extract the course visual instruction dataset. The training script imports the seed function and data loaders from that template.

```bash
python train.py \
  --json_path instruct_tuning/instruct.json \
  --image_folder_path instruct_tuning/images \
  --output logits.npy
```

The script writes a `float16` array of shape `(20, 32, 50257)` in test-set order. The course evaluator expects an eight-digit filename such as `12345678.npy`.
