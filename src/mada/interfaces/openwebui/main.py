# Copyright 2026, Lawrence Livermore National Security, LLC and MADA contributors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""
Launcher for the Open WebUI interface.

Runs Open WebUI in this process, configured to show MADA as its only model, and installs
or updates the MADA pipe function in Open WebUI's database once it has started.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path

import click

from mada.core import load_config_from_json
from mada.interfaces.openwebui.pipe import CONFIG_ENV, available_models

LOG = logging.getLogger(__name__)

PIPE_ID = "mada"
PIPE_SOURCE = '''"""
title: MADA
description: Runs MADA's agents. Installed by `mada openwebui`; change the MADA config, not this code.
"""

from mada.interfaces.openwebui.pipe import Pipe  # noqa: F401
'''

DEFAULT_DATA_DIR = "~/.mada/openwebui"

# Settings for a MADA-only Open WebUI. Values already in the environment win.
OPENWEBUI_DEFAULTS = {
    "WEBUI_NAME": "MADA",
    "ENABLE_OLLAMA_API": "False",  # no other model providers
    "ENABLE_OPENAI_API": "False",
    "BYPASS_MODEL_ACCESS_CONTROL": "True",  # every user sees the MADA model
    "ENABLE_PERSISTENT_CONFIG": "False",  # these settings, not ones saved in the database
}


def prepare_environment(config_path: Path, data_dir: Path) -> None:
    """Set the environment Open WebUI reads when it is imported."""
    data_dir.mkdir(parents=True, exist_ok=True)
    os.environ["DATA_DIR"] = str(data_dir)
    # as `open-webui serve` does: makes Open WebUI use its packaged frontend
    os.environ["FROM_INIT_PY"] = "true"
    os.environ[CONFIG_ENV] = str(config_path)
    for key, value in OPENWEBUI_DEFAULTS.items():
        os.environ.setdefault(key, value)
    if not os.environ.get("WEBUI_SECRET_KEY"):
        # what `open-webui serve` does, but kept with the data instead of the working directory
        key_file = data_dir / ".webui_secret_key"
        if not key_file.exists():
            key_file.write_bytes(base64.b64encode(secrets.token_bytes(24)))
            key_file.chmod(0o600)
        os.environ["WEBUI_SECRET_KEY"] = key_file.read_text()


async def install_pipe() -> None:
    """Add the MADA pipe to Open WebUI, or update it, and make sure it is active."""
    from open_webui.models.functions import FunctionForm, FunctionMeta, Functions

    meta = FunctionMeta(description="Runs MADA's agents")
    existing = await Functions.get_function_by_id(PIPE_ID)
    if existing is None:
        form = FunctionForm(id=PIPE_ID, name="MADA", content=PIPE_SOURCE, meta=meta)
        await Functions.insert_new_function(PIPE_ID, "pipe", form)
        LOG.info("Installed the MADA function in Open WebUI")
    elif existing.content != PIPE_SOURCE:
        await Functions.update_function_by_id(
            PIPE_ID, {"content": PIPE_SOURCE, "meta": meta.model_dump()}
        )
        LOG.info("Updated the MADA function in Open WebUI")
    if existing is None or not existing.is_active:
        await Functions.update_function_by_id(PIPE_ID, {"is_active": True})


def run_openwebui(host: str, port: int) -> None:
    """Import Open WebUI (after `prepare_environment`) and serve it."""
    try:
        import uvicorn
        from open_webui.main import app
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.split(".")[0] in ("open_webui", "uvicorn"):
            raise click.ClickException(
                "The Open WebUI interface needs the openwebui extra: pip install 'mada[openwebui]'"
            ) from exc
        raise

    startup = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(application):
        async with startup(application) as state:
            await install_pipe()
            yield state

    app.router.lifespan_context = lifespan
    uvicorn.run(app, host=host, port=port, forwarded_allow_ips="*")


def check_models(config_path: str) -> None:
    """Say which of the provider's models the model picker will offer."""
    click.echo("Checking which models the provider serves...")
    available = asyncio.run(available_models(config_path))
    if available is None:
        click.echo(
            "Warning: can't get the provider's list of models, so only the config's model is "
            "offered. See the message above; if the key is invalid or out of credit, MADA's "
            "replies will fail too."
        )
        return
    click.echo(
        f"Models in the model picker: {', '.join(available) or 'the config model only'}"
    )


def openwebui_entrypoint(config_file: str, host: str, port: int, data_dir: str) -> None:
    """Check the MADA config, then start Open WebUI with MADA as its model."""
    config_path = Path(config_file).expanduser().resolve()
    try:
        load_config_from_json(str(config_path))
    except Exception as exc:
        raise click.ClickException(f"Can't load {config_path}: {exc}") from exc
    prepare_environment(config_path, Path(data_dir).expanduser().resolve())
    check_models(str(config_path))
    click.echo(
        f"MADA in Open WebUI: http://{'localhost' if host in ('0.0.0.0', '127.0.0.1') else host}:{port}"
    )
    run_openwebui(host, port)


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.option(
    "--host",
    default="127.0.0.1",
    show_default=True,
    help="Interface to listen on; 0.0.0.0 for all.",
)
@click.option(
    "-p",
    "--port",
    type=int,
    default=8080,
    show_default=True,
    help="Port for Open WebUI.",
)
@click.option(
    "--data-dir",
    default=DEFAULT_DATA_DIR,
    show_default=True,
    help="Where Open WebUI keeps accounts, chats and settings.",
)
@click.argument("config_file", type=str)
def main(host: str, port: int, data_dir: str, config_file: str) -> None:
    """
    Run MADA in Open WebUI.

    CONFIG_FILE is the path to the MADA configuration file.
    """
    openwebui_entrypoint(config_file, host, port, data_dir)


if __name__ == "__main__":
    main()
