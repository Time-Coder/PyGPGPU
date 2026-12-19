"""Command-line entry point for the Zynq board agent.

Run on the Zynq's Linux::

    python3 -m pygpgpu.fpga.zynq.agent_main \\
        --control 0x40000000 --control-r 0x40010000 \\
        --ddr 0x10000000 --ddr-size 0x01000000 \\
        --map-dir /home/root/zynq_maps --port 9000

`--control` / `--control-r` are the physical base addresses of the kernel's two
AXI-Lite bundles (the build script prints them after address assignment), `--ddr` is a
scratch DDR region the kernel's `m_axi` ports can reach, and `--map-dir` holds one
`<kernel>.json` register map per compiled kernel (written by `build_bitstream.tcl`).

`/dev/mem` is used by default; the addresses must therefore be in the PS's physical
address map and not reused by other peripherals.
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import List, Optional

from .agent import Agent, Board, DevMemIo


def _int(text:str)->int:
    return int(text, 0)


def main(argv:Optional[List[str]] = None)->int:
    parser = argparse.ArgumentParser(description="PyGPGPU Zynq board agent")
    parser.add_argument("--control", required=True, type=_int,
                        help="physical base address of the control AXI-Lite bundle")
    parser.add_argument("--control-r", required=True, type=_int,
                        help="physical base address of the control_r AXI-Lite bundle")
    parser.add_argument("--ddr", required=True, type=_int,
                        help="physical base address of the DDR scratch region")
    parser.add_argument("--ddr-size", required=True, type=_int,
                        help="size in bytes of the DDR scratch region")
    parser.add_argument("--axi-size", type=_int, default=0x10000,
                        help="mapped size of each AXI-Lite window (default 64 KiB)")
    parser.add_argument("--map-dir", default=".", help="directory of <kernel>.json maps")
    parser.add_argument("--port", type=int, default=9000)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--devmem", default="/dev/mem")
    args = parser.parse_args(argv)
    try:
        control = DevMemIo(args.devmem, args.control, args.axi_size)
        control_r = DevMemIo(args.devmem, args.control_r, args.axi_size)
        ddr = DevMemIo(args.devmem, args.ddr, args.ddr_size)
    except OSError as error:
        print(f"cannot map {args.devmem}: {error}", file=sys.stderr)
        return 2
    board = Board(control=control, control_r=control_r, ddr=ddr, map_path=args.map_dir)
    agent = Agent(board, host=args.host, port=args.port, name=os.uname().nodename
                  if hasattr(os, "uname") else "zynq")
    print(f"PyGPGPU Zynq agent listening on {args.host}:{args.port} "
          f"(control={args.control:#x}, control_r={args.control_r:#x}, ddr={args.ddr:#x})")
    agent.start()
    try:
        import time
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        agent.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
