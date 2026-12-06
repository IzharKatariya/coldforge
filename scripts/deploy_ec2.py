from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Optional

import paramiko

from utils.logging_utils import get_logger, setup_logging

logger = get_logger(__name__)


@dataclass
class EC2Config:
    host: str
    username: str = "ubuntu"
    key_path: str = ""
    port: int = 22
    docker_image: str = ""
    container_name: str = "coldforge_inference"
    model_path_on_host: str = "/home/ubuntu/models/quantized_awq"
    api_port: int = 8000
    deploy_timeout_s: int = 300
    readiness_poll_interval_s: float = 10.0

    @classmethod
    def from_env(cls) -> "EC2Config":
        return cls(
            host=os.environ["EC2_HOST"],
            username=os.environ.get("EC2_USER", "ubuntu"),
            key_path=os.environ["EC2_KEY_PATH"],
            docker_image=os.environ["DOCKER_IMAGE"],
            container_name=os.environ.get("CONTAINER_NAME", "coldforge_inference"),
            model_path_on_host=os.environ.get(
                "MODEL_PATH_ON_HOST", "/home/ubuntu/models/quantized_awq"
            ),
        )


class EC2Deployer:
    def __init__(self, config: EC2Config) -> None:
        self._config = config
        self._client: Optional[paramiko.SSHClient] = None

    def connect(self) -> None:
        self._client = paramiko.SSHClient()
        self._client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        self._client.connect(
            hostname=self._config.host,
            username=self._config.username,
            key_filename=self._config.key_path,
            port=self._config.port,
            timeout=30,
        )
        logger.info(f"connected to {self._config.host}")

    def disconnect(self) -> None:
        if self._client:
            self._client.close()

    def _run(self, command: str, raise_on_error: bool = True) -> tuple[str, str, int]:
        if self._client is None:
            raise RuntimeError("not connected — call connect() first")
        _, stdout, stderr = self._client.exec_command(command, timeout=120)
        exit_code = stdout.channel.recv_exit_status()
        out = stdout.read().decode().strip()
        err = stderr.read().decode().strip()
        if out:
            logger.info(f"stdout: {out}")
        if err:
            logger.warning(f"stderr: {err}")
        if raise_on_error and exit_code != 0:
            raise RuntimeError(f"command failed (exit {exit_code}): {command}")
        return out, err, exit_code

    def pull_image(self) -> None:
        self._run(f"docker pull {self._config.docker_image}")

    def stop_existing_container(self) -> None:
        self._run(
            f"docker stop {self._config.container_name} || true", raise_on_error=False
        )
        self._run(
            f"docker rm {self._config.container_name} || true", raise_on_error=False
        )

    def start_container(self) -> None:
        hf_token = os.environ.get("HF_TOKEN", "")
        cmd = (
            f"docker run -d "
            f"--name {self._config.container_name} "
            f"--gpus all "
            f"--restart unless-stopped "
            f"-p {self._config.api_port}:{self._config.api_port} "
            f"-v {self._config.model_path_on_host}:/models:ro "
            f"-e MODEL_PATH=/models "
            f"-e QUANTIZATION=awq "
            f"-e GPU_MEMORY_UTIL=0.90 "
            f"-e HF_TOKEN={hf_token} "
            f"{self._config.docker_image}"
        )
        self._run(cmd)

    def wait_for_readiness(self) -> None:
        deadline = time.time() + self._config.deploy_timeout_s
        logger.info(
            f"waiting for readiness (timeout={self._config.deploy_timeout_s}s)..."
        )

        while time.time() < deadline:
            out, _, code = self._run(
                f"curl -sf http://localhost:{self._config.api_port}/v1/ready || echo FAIL",
                raise_on_error=False,
            )
            if "FAIL" not in out and code == 0:
                logger.info("service is ready")
                return
            logger.info(
                f"not ready — retrying in {self._config.readiness_poll_interval_s}s"
            )
            time.sleep(self._config.readiness_poll_interval_s)

        raise RuntimeError(
            f"service did not become ready within {self._config.deploy_timeout_s}s"
        )

    def deploy(self) -> None:
        try:
            self.connect()
            self.pull_image()
            self.stop_existing_container()
            self.start_container()
            self.wait_for_readiness()
            logger.info(f"deploy complete — {self._config.docker_image} is live")
        finally:
            self.disconnect()


def main() -> None:
    setup_logging()
    EC2Deployer(EC2Config.from_env()).deploy()


if __name__ == "__main__":
    main()
