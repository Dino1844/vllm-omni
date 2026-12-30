# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any


def is_transformer_block_module(name: str, module: Any) -> bool:
    """Return True for direct numbered block children under `transformer_blocks`."""
    del module
    parts = name.split(".")
    return len(parts) >= 2 and "transformer_blocks" in parts[-2] and parts[-1].isdigit()
