"""Train a ResNet-18 and GPT-2 vision-language model for AI504 Project 3."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torch import nn
from torch.utils.data import DataLoader
from transformers import GPT2LMHeadModel, GPT2Tokenizer, get_cosine_schedule_with_warmup


VLM_MAX_LENGTH = 32


def train_vision(loader, device):
    encoder = torchvision.models.resnet18(
        weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1,
    )
    # Keep a 2 by 2 feature map at the resolution of the supplied images.
    encoder.maxpool = nn.Identity()
    encoder.fc = nn.Linear(encoder.fc.in_features, 10)
    encoder.to(device)

    epochs = 6
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=3e-4)
    total_steps = epochs * len(loader)
    schedule = get_cosine_schedule_with_warmup(optimizer, len(loader) // 4, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    for epoch in range(epochs):
        encoder.train()
        correct = torch.zeros((), device=device)
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=scaler.is_enabled()):
                logits = encoder(images)
                loss = F.cross_entropy(logits, labels)
            scaler.scale(loss).backward()
            finish_step(optimizer, schedule, scaler)
            correct += (logits.detach().argmax(dim=1) == labels).sum()
        accuracy = correct.item() / len(loader.dataset)
        print(f"CIFAR-10 {epoch + 1}/{epochs} | train accuracy {accuracy:.2%}", flush=True)
    return encoder


def finish_step(optimizer, schedule, scaler):
    scaler.unscale_(optimizer)
    for group in optimizer.param_groups:
        nn.utils.clip_grad_norm_(group["params"], 1.0)
    scale_before_step = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    if scaler.get_scale() >= scale_before_step:
        schedule.step()


def train_language(loader, device):
    decoder = GPT2LMHeadModel.from_pretrained(
        "gpt2",
        revision="607a30d783dfa663caf39e06633721c8d4cfcd7e",
        use_safetensors=True,
        attn_implementation="eager",
    ).to(device)
    decoder.config.use_cache = False

    epochs = 4
    microbatch_size = 4
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=6e-5)
    total_steps = epochs * len(loader)
    schedule = get_cosine_schedule_with_warmup(optimizer, total_steps // 20, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    decoder.train()
    for epoch in range(epochs):
        epoch_loss = torch.zeros((), device=device)
        for tokens in loader:
            tokens = tokens.to(device)
            optimizer.zero_grad(set_to_none=True)
            # Accumulate over the supplied batch while keeping the vocabulary logits small.
            for microbatch in tokens.split(microbatch_size):
                with torch.autocast(device.type, dtype=torch.float16, enabled=scaler.is_enabled()):
                    logits = decoder(microbatch[:, :-1]).logits
                    loss = F.cross_entropy(logits.flatten(0, 1), microbatch[:, 1:].reshape(-1))
                    loss = loss * (len(microbatch) / len(tokens))
                scaler.scale(loss).backward()
                epoch_loss += loss.detach()
            finish_step(optimizer, schedule, scaler)
        print(f"ELI5 {epoch + 1}/{epochs} | train loss {epoch_loss.item() / len(loader):.4f}", flush=True)
    return decoder


class VisionLanguageModel(nn.Module):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.projector = nn.Sequential(
            nn.LayerNorm(encoder.fc.in_features),
            nn.Linear(encoder.fc.in_features, decoder.config.n_embd),
            nn.GELU(),
            nn.Linear(decoder.config.n_embd, decoder.config.n_embd),
        )
        self.encoder.fc = nn.Identity()

    def forward(self, images, tokens, labels=None):
        features = self.encoder
        image_map = features.maxpool(features.relu(features.bn1(features.conv1(images))))
        image_map = features.layer2(features.layer1(image_map))
        image_map = features.layer4(features.layer3(image_map))
        image_tokens = self.projector(image_map.flatten(2).transpose(1, 2))

        text_tokens = self.decoder.transformer.wte(tokens)
        inputs = torch.cat((image_tokens.to(text_tokens.dtype), text_tokens), dim=1)
        hidden = self.decoder.transformer(inputs_embeds=inputs).last_hidden_state
        hidden = hidden[:, image_tokens.size(1):]

        if labels is None:
            return self.decoder.lm_head(hidden)

        # Match the evaluator's one-token shift and omit masked rows before projecting.
        targets = labels[:, 1:]
        supervised = targets.ne(-100)
        logits = self.decoder.lm_head(hidden[:, :-1][supervised])
        total_loss = F.cross_entropy(logits, targets[supervised], reduction="sum")
        return total_loss / supervised.sum().clamp_min(1)


def train_vision_language(model, loader, device):
    model.encoder.requires_grad_(False)
    model.encoder.layer4.requires_grad_(True)
    optimizer = torch.optim.AdamW([
        {"params": model.projector.parameters(), "lr": 5e-4},
        {"params": model.encoder.layer4.parameters(), "lr": 6e-5},
        {"params": model.decoder.parameters(), "lr": 7e-5},
    ])
    epochs = 12
    total_steps = epochs * len(loader)
    schedule = get_cosine_schedule_with_warmup(optimizer, len(loader) // 2, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    model.train()
    # Keep the CIFAR-10 batch-normalization statistics on the small VLM dataset.
    model.encoder.eval()
    for epoch in range(epochs):
        epoch_loss = torch.zeros((), device=device)
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=scaler.is_enabled()):
                loss = model(
                    batch["image"].to(device),
                    batch["input_ids"].to(device),
                    batch["label"].to(device),
                )
            scaler.scale(loss).backward()
            finish_step(optimizer, schedule, scaler)
            epoch_loss += loss.detach()
        print(f"VLM {epoch + 1}/{epochs} | train loss {epoch_loss.item() / len(loader):.4f}", flush=True)


@torch.inference_mode()
def save_logits(model, loader, device, output_path):
    model.eval()
    batches = []
    for batch in loader:
        logits = model(batch["image"].to(device), batch["input_ids"].to(device))
        batches.append(logits.to(dtype=torch.float16, device="cpu").numpy())
    logits = np.concatenate(batches, axis=0)
    expected_shape = (20, VLM_MAX_LENGTH, 50257)
    if logits.shape != expected_shape or not np.isfinite(logits).all():
        raise ValueError(f"Expected finite logits of shape {expected_shape}, got {logits.shape}")
    np.save(output_path, logits)
    print(f"Saved {output_path} | {logits.shape} | {logits.dtype}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json_path", type=Path, required=True)
    parser.add_argument("--image_folder_path", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("logits.npy"))
    args = parser.parse_args()
    if args.output.suffix != ".npy":
        parser.error("--output must end in .npy")
    if not args.json_path.is_file() or not args.image_folder_path.is_dir():
        parser.error("Set --json_path and --image_folder_path to the extracted course data")

    try:
        from studentID import (
            ELI5Dataset,
            IMG_PATCH,
            LLaVADataset,
            LM_BATCH_SIZE,
            MAX_LENGTH,
            VL_BATCH_SIZE,
            get_cifar10_loaders,
            set_seed,
        )
    except ModuleNotFoundError as error:
        if error.name != "studentID":
            raise
        parser.error("Place the original course-provided studentID.py beside train.py")

    set_seed(seed=0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.add_tokens(IMG_PATCH, special_tokens=True)

    cifar_trainloader, _ = get_cifar10_loaders()
    eli5_dataset = ELI5Dataset(tokenizer, MAX_LENGTH, "train")
    eli5_loader = DataLoader(eli5_dataset, batch_size=LM_BATCH_SIZE, shuffle=True)
    llava_dataset = LLaVADataset(args.json_path, args.image_folder_path, tokenizer, is_train=True)
    llava_loader = DataLoader(llava_dataset, batch_size=VL_BATCH_SIZE, shuffle=True)

    encoder = train_vision(cifar_trainloader, device)
    decoder = train_language(eli5_loader, device)
    model = VisionLanguageModel(encoder, decoder).to(device)
    train_vision_language(model, llava_loader, device)

    test_dataset = LLaVADataset(args.json_path, args.image_folder_path, tokenizer, is_train=False)
    test_loader = DataLoader(test_dataset, batch_size=VL_BATCH_SIZE, shuffle=False)
    save_logits(model, test_loader, device, args.output)


if __name__ == "__main__":
    main()
