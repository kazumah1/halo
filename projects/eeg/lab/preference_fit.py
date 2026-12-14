"""Post-Halo DPO on synthetic protocol errors. Generate text only. Grading is a separate offline job."""

import argparse
import json
import shutil
import sys
from hashlib import file_digest
from pathlib import Path

import torch
from peft import PeftModel
from safetensors.torch import load_file, save_file
from transformers import AutoModelForImageTextToText, AutoTokenizer

from projects.eeg.lab import ministral_confirm as c
from projects.eeg.lab import preference_study as study

WEIGHT = "adapter_model.safetensors"
CONFIG = "adapter_config.json"


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def tokenize(tok, rows):
    result = []
    for row in rows:
        prompt = tok.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True)
        prefix = tok.encode(prompt, add_special_tokens=False)
        for key in ("chosen", "rejected"):
            chat = row["prompt"] + [{"role": "assistant", "content": row[key]}]
            text = tok.apply_chat_template(chat, tokenize=False)
            ids = tok.encode(text, add_special_tokens=False)
            if ids[: len(prefix)] != prefix or ids[-1] != tok.eos_token_id or not len(prefix) < len(ids) <= 1024:
                raise ValueError("Unexpected assistant boundary")
            result.append((ids, len(prefix)))
    return result


def rewards(net, batch, pad):
    width = max(len(ids) for ids, _ in batch)
    tokens = torch.tensor([ids + [pad] * (width - len(ids)) for ids, _ in batch], device="cuda")
    pos = torch.arange(width, device="cuda").unsqueeze(0)
    ends = torch.tensor([len(ids) for ids, _ in batch], device="cuda").unsqueeze(1)
    starts = torch.tensor([start for _, start in batch], device="cuda").unsqueeze(1)
    valid = pos < ends
    labels = valid[:, 1:] & (pos[:, 1:] >= starts)
    logits = net(input_ids=tokens, attention_mask=valid.long(), use_cache=False).logits
    targets = tokens[:, 1:].masked_fill(~labels, -100)
    loss = torch.nn.functional.cross_entropy(logits[:, :-1].float().transpose(1, 2), targets, reduction="none")
    return -loss.sum(dim=1).reshape(-1, 2)


def fit(source, out):
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained(c.model.MODEL, revision=c.model.REVISION, token=False)
    batches = tokenize(tok, study.preferences())
    model = AutoModelForImageTextToText.from_pretrained(
        c.model.MODEL, revision=c.model.REVISION, token=False, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda")
    # Keep dropout off for both reference and policy. Gradients remain enabled for LoRA.
    net = PeftModel.from_pretrained(model, source, is_trainable=True, local_files_only=True).eval()
    trainable = [(k, p) for k, p in net.named_parameters() if p.requires_grad]
    if len(trainable) != 364 or any("lora_" not in k for k, _ in trainable):
        raise ValueError("Unexpected trainable layers")
    params = [p for _, p in trainable]
    opt = torch.optim.AdamW(params, lr=2e-6, weight_decay=0.0)
    groups = [batches[i : i + 8] for i in range(0, len(batches), 8)]
    pad = tok.pad_token_id if tok.pad_token_id is not None else 11
    with torch.no_grad():
        ref = [rewards(net, b, pad) for b in groups]
    history = []
    for i, (b, prior) in enumerate(zip(groups, ref, strict=True)):
        opt.zero_grad(set_to_none=True)
        relative = rewards(net, b, pad) - prior
        gap = relative[:, 0] - relative[:, 1]
        loss = -torch.nn.functional.logsigmoid(0.1 * gap).mean()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        history.append(
            {"step": i + 1, "loss": loss.item(), "mean_gap": gap.detach().mean().item(), "norm": norm.item()}
        )
        if i % 8 == 0:
            sys.stdout.write(json.dumps(history[-1]) + "\n")
    net.save_pretrained(out / "dpo", safe_serialization=True, save_embedding_layers=False)
    original = load_file(source / WEIGHT)
    trained = load_file(out / "dpo" / WEIGHT)
    if set(original) != set(trained) or any(trained[k].shape != t.shape for k, t in original.items()):
        raise ValueError("Adapter changed shape")
    # Both conditions use the original adapter configuration. Halve B only so the LoRA update is halved.
    (out / "half").mkdir()
    save_file(
        {k: t * 0.5 if ".lora_B." in k else t for k, t in original.items()},
        out / "half" / WEIGHT,
        metadata={"format": "pt"},
    )
    for arm in ("half", "dpo"):
        shutil.copyfile(source / CONFIG, out / arm / CONFIG)
    (out / "fit.json").write_text(
        json.dumps(
            {"steps": history, "weights": {k: digest(out / k / WEIGHT) for k in ("half", "dpo")}},
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["fit", "sft", "dpo", "half", "check"])
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if study.freeze() != json.loads(study.LOCK.read_bytes()):
        raise ValueError("Protocol changed")
    if args.mode == "check":
        tok = AutoTokenizer.from_pretrained(args.source, local_files_only=True)
        rows = tokenize(tok, study.preferences())
        sys.stdout.write(f"{len(rows)} completion sequences verified\n")
        return
    if digest(args.source / CONFIG) != c.CONFIG or digest(args.source / WEIGHT) != c.WEIGHTS:
        raise ValueError("Wrong initial adapter")
    if args.mode == "fit":
        fit(args.source, args.out)
        return
    adapter = args.source
    sha = None
    requests = study.requests()
    if args.mode != "sft":
        adapter = args.out / args.mode
        sha = json.loads((args.out / "fit.json").read_bytes())["weights"][args.mode]
        requests = [item for item in requests if item[0]["arm"] == "varied"]
    c.generate(adapter, args.out / (args.mode + ".jsonl"), requests=requests, retrained_sha256=sha)


if __name__ == "__main__":
    main()
