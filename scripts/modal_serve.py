from __future__ import annotations

import os

import modal

app = modal.App("coldforge-inference")

inference_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "numpy<2",
        "vllm==0.4.0",
        "transformers>=4.40.0,<4.44.0",
        "fastapi==0.111.0",
        "uvicorn[standard]==0.29.0",
        "pydantic==2.7.0",
        "huggingface-hub==0.23.0",
        "hf-transfer>=0.1.6",
        "httpx==0.27.0",
        "python-dotenv==1.0.1",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .add_local_dir(
        ".",
        remote_path="/app",
        ignore=[".git", ".venv", "__pycache__", "tests", "artifacts"],
    )
)

model_volume = modal.Volume.from_name("coldforge-models", create_if_missing=True)

HF_MODEL_ID = os.environ.get("HF_MODEL_ID", "YOUR_HF_USERNAME/coldforge-mistral7b-awq")
MODEL_DIR = "/models"
MODEL_LOCAL_PATH = f"{MODEL_DIR}/quantized_awq"


@app.cls(
    image=inference_image,
    gpu="A10G",
    volumes={MODEL_DIR: model_volume},
    secrets=[modal.Secret.from_name("coldforge-secrets")],
    timeout=300,
)
@modal.concurrent(max_inputs=256)
class ColdforgeInference:
    @modal.enter()
    async def load(self) -> None:
        import sys

        sys.path.insert(0, "/app")

        from huggingface_hub import snapshot_download

        from inference.vllm_engine import VLLMEngine

        hf_token = os.environ.get("HF_TOKEN")

        if not os.path.exists(MODEL_LOCAL_PATH):
            print(f"cold start: downloading {HF_MODEL_ID} to volume...")
            snapshot_download(
                repo_id=HF_MODEL_ID,
                local_dir=MODEL_LOCAL_PATH,
                token=hf_token,
                ignore_patterns=["optimizer*", "scheduler*", "trainer_state*"],
            )
            model_volume.commit()
            print("model download complete, volume committed")
        else:
            print(f"warm start: model already on volume at {MODEL_LOCAL_PATH}")

        self.engine = VLLMEngine(
            model_path=MODEL_LOCAL_PATH,
            quantization="awq",
            gpu_memory_utilization=0.90,
            max_model_len=4096,
            max_num_seqs=256,
        )
        await self.engine.initialize()
        print("vllm engine ready")

    @modal.method()
    async def generate(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.1,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
    ) -> dict:
        from inference.vllm_engine import make_request

        req = make_request(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
        )
        result = await self.engine.generate(req)
        return {
            "request_id": result.request_id,
            "generated_text": result.generated_text,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "latency_ms": result.latency_ms,
            "finish_reason": result.finish_reason,
        }

    @modal.exit()
    async def shutdown(self) -> None:
        await self.engine.shutdown()


@app.function(
    image=inference_image,
    gpu="A10G",
    volumes={MODEL_DIR: model_volume},
    secrets=[modal.Secret.from_name("coldforge-secrets")],
    timeout=300,
)
@modal.concurrent(max_inputs=256)
@modal.asgi_app()
def fastapi_app():
    import sys

    sys.path.insert(0, "/app")

    os.environ["MODEL_PATH"] = MODEL_LOCAL_PATH
    os.environ["QUANTIZATION"] = "awq"
    os.environ["GPU_MEMORY_UTIL"] = "0.90"
    os.environ["MAX_BATCH_SIZE"] = "32"
    os.environ["MAX_WAIT_MS"] = "20"

    from serving.api import app as fastapi_application

    return fastapi_application


if __name__ == "__main__":
    with modal.enable_output():
        result = ColdforgeInference().generate.remote(
            prompt="What are the key obligations under an indemnification clause?",
            max_new_tokens=128,
        )
        print(result)
