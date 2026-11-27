from __future__ import annotations

import os
import site
import sys
from pathlib import Path


def _existing_path_strings(paths: list[Path]) -> list[str]:
    return [str(path) for path in paths if path.exists()]


def discover_torch_lib_dir() -> Path | None:
    candidates: list[Path] = []
    for root in site.getsitepackages():
        candidates.append(Path(root) / "torch" / "lib")
    user_site = site.getusersitepackages()
    if user_site:
        candidates.append(Path(user_site) / "torch" / "lib")
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def build_ascend_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(base_env or os.environ)
    toolkit_home = Path("/usr/local/Ascend/ascend-toolkit/latest")
    driver_home = Path("/usr/local/Ascend/driver/lib64")
    torch_lib_dir = discover_torch_lib_dir()

    required_files = [
        toolkit_home / "lib64" / "libhccl.so",
        driver_home / "driver" / "libascend_hal.so",
    ]
    if not all(path.exists() for path in required_files):
        return env

    ld_parts = _existing_path_strings(
        [
            torch_lib_dir,
            driver_home / "driver",
            driver_home / "common",
            driver_home / "inner",
            toolkit_home / "tools" / "aml" / "lib64",
            toolkit_home / "tools" / "aml" / "lib64" / "plugin",
            toolkit_home / "lib64",
            toolkit_home / "x86_64-linux" / "lib64",
            toolkit_home / "lib64" / "plugin" / "opskernel",
            toolkit_home / "lib64" / "plugin" / "nnengine",
            toolkit_home
            / "opp"
            / "built-in"
            / "op_impl"
            / "ai_core"
            / "tbe"
            / "op_tiling"
            / "lib"
            / "linux"
            / os.uname().machine,
        ]
    )
    current_ld = [part for part in env.get("LD_LIBRARY_PATH", "").split(":") if part]
    merged_ld: list[str] = []
    for part in ld_parts + current_ld:
        if part and part not in merged_ld:
            merged_ld.append(part)

    pythonpath_parts = _existing_path_strings(
        [
            toolkit_home / "python" / "site-packages",
            toolkit_home / "opp" / "built-in" / "op_impl" / "ai_core" / "tbe",
        ]
    )
    current_pythonpath = [part for part in env.get("PYTHONPATH", "").split(":") if part]
    merged_pythonpath: list[str] = []
    for part in pythonpath_parts + current_pythonpath:
        if part and part not in merged_pythonpath:
            merged_pythonpath.append(part)

    path_parts = _existing_path_strings(
        [
            toolkit_home / "bin",
            toolkit_home / "compiler" / "ccec_compiler" / "bin",
            toolkit_home / "tools" / "ccec_compiler" / "bin",
        ]
    )
    current_path = [part for part in env.get("PATH", "").split(":") if part]
    merged_path: list[str] = []
    for part in path_parts + current_path:
        if part and part not in merged_path:
            merged_path.append(part)

    env["LD_LIBRARY_PATH"] = ":".join(merged_ld)
    env["PYTHONPATH"] = ":".join(merged_pythonpath)
    env["PATH"] = ":".join(merged_path)
    env["ASCEND_TOOLKIT_HOME"] = str(toolkit_home)
    env["ASCEND_HOME_PATH"] = str(toolkit_home)
    env["ASCEND_AICPU_PATH"] = str(toolkit_home)
    env["ASCEND_OPP_PATH"] = str(toolkit_home / "opp")
    env["TOOLCHAIN_HOME"] = str(toolkit_home / "toolkit")
    env["_QWEN_ASCEND_ENV_READY"] = "1"
    return env


def bootstrap_ascend_env() -> None:
    if os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD") == "0":
        return
    if os.environ.get("_QWEN_ASCEND_ENV_READY") == "1":
        return

    env = build_ascend_env()
    if env == os.environ:
        return
    os.execvpe(sys.executable, [sys.executable, *sys.argv], env)
