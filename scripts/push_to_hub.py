from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import HfApi, login
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils.logging_utils import get_logger

logger = get_logger(__name__)


def push_lora_adapter_to_hub(
    adapter_path: Path,
    hub_model_id: str,
    base_model_name: str,
    private: bool = True,
    commit_message: str = "upload QLoRA adapter",
) -> str:
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise RuntimeError(
            "HF_TOKEN not set — get yours at https://huggingface.co/settings/tokens"
        )

    login(token=hf_token)
    api = HfApi()
    api.create_repo(
        repo_id=hub_model_id,
        repo_type="model",
        private=private,
        exist_ok=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(str(adapter_path))
    tokenizer.push_to_hub(hub_model_id, commit_message=commit_message)

    api.upload_folder(
        folder_path=str(adapter_path),
        repo_id=hub_model_id,
        repo_type="model",
        commit_message=commit_message,
        ignore_patterns=[
            "optimizer*",
            "scheduler*",
            "trainer_state*",
            "training_args*",
        ],
    )

    model_url = f"https://huggingface.co/{hub_model_id}"
    logger.info(f"adapter uploaded: {model_url}")
    return model_url


def push_merged_model_to_hub(
    base_model_name: str,
    adapter_path: Path,
    hub_model_id: str,
    private: bool = True,
) -> str:
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise RuntimeError("HF_TOKEN not set")

    login(token=hf_token)

    import torch
    from peft import PeftModel

    logger.info("loading base model for merge...")
    base = AutoModelForCausalLM.from_pretrained(
        base_model_name, torch_dtype=torch.bfloat16, device_map="cpu"
    )
    model = PeftModel.from_pretrained(base, str(adapter_path))
    logger.info("merging...")
    model = model.merge_and_unload()

    tokenizer = AutoTokenizer.from_pretrained(str(adapter_path))
    logger.info(f"pushing merged model to {hub_model_id}...")
    model.push_to_hub(hub_model_id, private=private, safe_serialization=True)
    tokenizer.push_to_hub(hub_model_id)

    model_url = f"https://huggingface.co/{hub_model_id}"
    logger.info(f"merged model uploaded: {model_url}")
    return model_url


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-path", required=True)
    parser.add_argument("--hub-model-id", required=True)
    parser.add_argument("--base-model", default="mistralai/Mistral-7B-v0.1")
    parser.add_argument("--push-merged", action="store_true")
    parser.add_argument("--public", action="store_true")
    args = parser.parse_args()

    if args.push_merged:
        url = push_merged_model_to_hub(
            args.base_model,
            Path(args.adapter_path),
            args.hub_model_id,
            private=not args.public,
        )
    else:
        url = push_lora_adapter_to_hub(
            Path(args.adapter_path),
            args.hub_model_id,
            args.base_model,
            private=not args.public,
        )
    print(f"done: {url}")
