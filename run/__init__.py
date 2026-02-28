"""Run module initialization - environment setup for hydra-zen workflows."""

import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)


def setup_env(
    read_bashrc: bool = True,
    pythonpath: bool = True,
    dotenv: bool = True,
    cwd: bool = True,
    project_root_env_var: bool = True,
):
    """
    Set up the project root and environment variables.

    This makes it possible to run the entrypoints from anywhere.
    Requires an empty `.project-root` file in the root of the project.
    Uses a `.env` file to set environment variables (HF_TOKEN, WANDB_API_KEY, etc.).

    Execute this before HuggingFace packages are imported to ensure HF_HOME is set.
    """
    if read_bashrc:
        try:
            import subprocess

            output = subprocess.check_output(["bash", "-c", "source ~/.bashrc && env"], text=True)
            for line in output.splitlines():
                if "=" in line:
                    key, _, value = line.partition("=")
                    os.environ[key] = value
        except Exception as e:
            logger.warning(f"Failed to parse environment variables from bashrc: {e}")

    import rootutils

    root = rootutils.setup_root(
        __file__,
        indicator=".project-root",
        pythonpath=pythonpath,
        dotenv=dotenv,
        cwd=cwd,
        project_root_env_var=project_root_env_var,
    )

    return root
