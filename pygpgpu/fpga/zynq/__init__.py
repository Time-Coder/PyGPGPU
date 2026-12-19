"""Zynq board support for the FPGA backend: TCP protocol, agent, host client.

A Zynq-7020 board runs Linux on its ARM (PS) and the HLS kernel in its FPGA fabric (PL).
The host talks to a small agent on the board over the Ethernet port; a device obtained
from `get_device("fpga:xc7z020")` is attached with `device.connect("host:port")`, and
the agent writes the kernel's AXI-Lite control registers and copies buffers to/from DDR
through the kernel's `m_axi` ports.
"""
from __future__ import annotations

from .agent import Agent, Board, DevMemIo, LaunchError, Mmio
from .deployment import (DeployConfig, DeployError, DeployStatus, deploy, deploy_status,
                         ensure_kernel, wait_for_kernel)
from .host import ZynqClient, ZynqClientError, parse_target
from .protocol import ProtocolError, recv_message, send_message
from .register_map import RegisterMap, parse_hw_header, read_register_map, write_map_json
from .version import AGENT_FILES, agent_fingerprint

__all__ = [
    "Agent", "Board", "DevMemIo", "LaunchError", "Mmio",
    "DeployConfig", "DeployError", "DeployStatus", "deploy", "deploy_status",
    "ensure_kernel", "wait_for_kernel",
    "ZynqClient", "ZynqClientError", "parse_target",
    "ProtocolError", "recv_message", "send_message",
    "RegisterMap", "parse_hw_header", "read_register_map", "write_map_json",
    "AGENT_FILES", "agent_fingerprint",
]
