"""Vitis platform/device discovery and the device selector."""
from __future__ import annotations

import pygpgpu

from ._helpers import (
    _fake_platform_with_part,
    _make_fake_vitis,
    _reset_fpga_device_cache,
    _write_installed_devices,
)


def test_discovery_reads_platforms_from_a_vitis_root(tmp_path, monkeypatch) -> None:
    from pygpgpu.fpga.oop import discovery
    root = _make_fake_vitis(tmp_path / "Vitis", ["alpha_base", "beta_base"])
    monkeypatch.setenv("XILINX_VITIS", str(root))
    assert discovery.find_vitis_root() == str(root)
    assert [name for name, _ in discovery.find_platforms(str(root))] == [
        "alpha_base", "beta_base"]
    assert discovery.find_platforms(str(root))[0][1].endswith("alpha_base.xpfm")


def test_discovery_reports_missing_vitis_clearly(monkeypatch) -> None:
    from pygpgpu.fpga.oop import discovery
    monkeypatch.setenv("XILINX_VITIS", "")
    monkeypatch.setattr(discovery, "_WINDOWS_VITIS_ROOTS", ())
    monkeypatch.setattr(discovery, "_LINUX_VITIS_ROOTS", ())
    assert discovery.find_vitis_root() is None
    message = discovery.no_vitis_message()
    assert "Vitis" in message and "XILINX_VITIS" in message



def test_discovery_lists_only_platforms_whose_part_is_installed(tmp_path, monkeypatch) -> None:
    """A platform whose board part is not in `data/installed.devices` is skipped:
    `v++` refuses it at compile time, so it is not a usable device."""
    import json
    from pygpgpu.fpga.oop import discovery

    root = _make_fake_vitis(tmp_path / "Vitis", [])
    _fake_platform_with_part(root, "installed_base", "xc7a100t-fgg676-2")
    _fake_platform_with_part(root, "missing_base", "xcve2802-vsvh1760-2MP-e-S")
    (root / "data").mkdir(parents=True)
    (root / "data" / "installed.devices").write_text(json.dumps({
        "families": [{"name": "artix7", "devices": ["xc7a100t", "xc7a35t"]}]}))

    assert [name for name, _ in discovery.find_platforms(str(root))] == ["installed_base"]
    message = discovery.no_platform_message(str(root))
    assert "installed_base" not in message


def test_discovery_keeps_all_platforms_when_installed_devices_is_absent(tmp_path) -> None:
    """Without `installed.devices` there is no evidence a platform is unsupported."""
    from pygpgpu.fpga.oop import discovery
    root = _make_fake_vitis(tmp_path / "Vitis", ["alpha_base", "beta_base"])
    assert [name for name, _ in discovery.find_platforms(str(root))] == [
        "alpha_base", "beta_base"]


def test_no_platform_message_names_the_uninstalled_parts(tmp_path) -> None:
    import json
    from pygpgpu.fpga.oop import discovery
    root = _make_fake_vitis(tmp_path / "Vitis", [])
    _fake_platform_with_part(root, "versal_base", "xcve2802-vsvh1760-2MP-e-S")
    (root / "data").mkdir(parents=True)
    (root / "data" / "installed.devices").write_text(json.dumps({
        "families": [{"name": "artix7", "devices": ["xc7a100t"]}]}))
    message = discovery.no_platform_message(str(root))
    assert "versal_base" in message
    assert "xcve2802-vsvh1760-2MP-e-S" in message
    assert "installed" in message.lower()


def test_fpga_device_selector_matches_platform_name() -> None:
    from pygpgpu.fpga.oop.devices import Device
    device = Device("vek280_base", "/x/vek280_base.xpfm", "/vitis")
    assert device.name == "vek280_base"
    assert "amd" in device.vendor.lower()
    assert device.platform_path.endswith("vek280_base.xpfm")



def test_list_devices_and_get_device_name_report_every_fpga_platform(
        tmp_path, monkeypatch) -> None:
    """`list_devices()` lists an `fpga:<name>` entry per platform and `get_device`
    answers a Device whose `.name` is the platform name."""
    root = _make_fake_vitis(tmp_path / "Vitis", ["alpha_base", "beta_base"])
    monkeypatch.setenv("XILINX_VITIS", str(root))
    _reset_fpga_device_cache(monkeypatch)

    fpga_entries = [d for d in pygpgpu.list_devices() if d.startswith("fpga:")]
    assert fpga_entries == ["fpga:alpha_base", "fpga:beta_base"]
    assert pygpgpu.get_device("fpga:alpha_base").name == "alpha_base"
    assert pygpgpu.get_device("fpga:beta_base").name == "beta_base"
    assert pygpgpu.get_device("fpga:0").name == "alpha_base"



def test_installed_devices_become_part_level_fpga_devices(tmp_path, monkeypatch) -> None:
    """A device the installer put on this machine (`installed.devices`) is a usable
    part-level target even when no platform ships for it: `fpga:xc7z020` resolves to a
    Device whose part is that device and whose compile config names `part=`."""
    root = _make_fake_vitis(tmp_path / "Vitis", [])
    _write_installed_devices(root, {"artix7": ["xc7a200t"], "zynq": ["xc7z020"],
                                    "zynq_extra": ["xc7z020i"]})
    monkeypatch.setenv("XILINX_VITIS", str(root))
    _reset_fpga_device_cache(monkeypatch)

    fpga_entries = [d for d in pygpgpu.list_devices() if d.startswith("fpga:")]
    assert fpga_entries == ["fpga:xc7a200t", "fpga:xc7z020", "fpga:xc7z020i"]
    assert pygpgpu.get_device("fpga:xc7a200t").name == "xc7a200t"
    assert pygpgpu.get_device("fpga:xc7a200t").part == "xc7a200t"
    assert pygpgpu.get_device("fpga:xc7a200t").platform_path is None
    # An exact name beats the substring hit (`xc7z020` vs `xc7z020i`).
    assert pygpgpu.get_device("fpga:xc7z020").name == "xc7z020"
