#!/usr/bin/env python3
"""Load a Premiere UXP plugin into Adobe UXP Developer Tools via its local CLI websocket."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


DEFAULT_UDT_APP_NAME = "Adobe UXP Developer Tools"
DEFAULT_SERVICE_PORT = 14001
WEBSOCKET_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Connect to the local Adobe UXP Developer Tools websocket service and "
            "load a UXP plugin into a connected Premiere host."
        )
    )
    parser.add_argument(
        "plugin",
        help="Path to the plugin directory or its manifest.json file.",
    )
    parser.add_argument(
        "--host-app-id",
        default="premierepro",
        help="Connected host app id. Defaults to premierepro.",
    )
    parser.add_argument(
        "--host-version-prefix",
        help="Optional connected host app version prefix, for example 26.",
    )
    parser.add_argument(
        "--service-port",
        type=int,
        help="UXP Developer Tools websocket service port. Defaults to the value in app_prefs.json or 14001.",
    )
    parser.add_argument(
        "--open-devtools",
        action="store_true",
        help="Launch Adobe UXP Developer Tools before connecting.",
    )
    parser.add_argument(
        "--devtools-app-name",
        default=DEFAULT_UDT_APP_NAME,
        help=f"macOS application name used by --open-devtools. Defaults to {DEFAULT_UDT_APP_NAME!r}.",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=int,
        default=60,
        help="Connection and app discovery timeout. Defaults to 60 seconds.",
    )
    parser.add_argument(
        "--break-on-start",
        action="store_true",
        help="Pass breakOnStart=true when loading the plugin.",
    )
    parser.add_argument(
        "--unload-known-before-load",
        action="store_true",
        help=(
            "Best-effort unload plugins previously loaded by this script before loading "
            "the requested plugin. UDT does not expose reliable enumerate-all here, so "
            "this uses a local registry of known plugin sessions."
        ),
    )
    parser.add_argument(
        "--unload-registry",
        help="Optional path to the local UDT plugin unload registry JSON.",
    )
    return parser.parse_args()


def discover_service_port() -> int:
    prefs_path = (
        Path.home()
        / "Library"
        / "Application Support"
        / "Adobe"
        / "Adobe UXP Developer Tool"
        / "app_prefs.json"
    )
    try:
        payload = json.loads(prefs_path.read_text(encoding="utf-8"))
    except Exception:
        return DEFAULT_SERVICE_PORT

    port = payload.get("port")
    return int(port) if isinstance(port, int) and port > 0 else DEFAULT_SERVICE_PORT


def open_devtools_app(app_name: str) -> None:
    env = os.environ.copy()
    env.pop("ELECTRON_RUN_AS_NODE", None)
    subprocess.run(["open", "-a", app_name], check=True, env=env)


def wait_for_port(port: int, timeout_seconds: int) -> None:
    deadline = time.time() + timeout_seconds
    last_error: Exception | None = None
    while time.time() < deadline:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(1.0)
        try:
            sock.connect(("127.0.0.1", port))
            sock.close()
            return
        except Exception as error:  # pragma: no cover - best effort connection loop
            last_error = error
            time.sleep(0.5)
        finally:
            try:
                sock.close()
            except Exception:
                pass
    raise TimeoutError(f"Timed out waiting for UDT service port {port}: {last_error}")


def normalize_plugin_directory(raw_path: str) -> Path:
    path = Path(raw_path).expanduser().resolve()
    if path.is_dir():
        manifest_path = path / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"manifest.json not found in plugin directory: {path}")
        return path
    if path.is_file() and path.name == "manifest.json":
        return path.parent
    raise FileNotFoundError(f"Plugin path must be a plugin directory or manifest.json: {path}")


def default_unload_registry_path() -> Path:
    return (
        Path.home()
        / "Library"
        / "Application Support"
        / "PRPROJ-READER"
        / "udt_loaded_plugins.json"
    )


def read_plugin_manifest(plugin_directory: Path) -> dict[str, Any]:
    try:
        return json.loads((plugin_directory / "manifest.json").read_text(encoding="utf-8"))
    except Exception:
        return {}


def load_unload_registry(path: Path) -> list[dict[str, Any]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if isinstance(payload, list):
        return [entry for entry in payload if isinstance(entry, dict)]
    if isinstance(payload, dict) and isinstance(payload.get("plugins"), list):
        return [entry for entry in payload["plugins"] if isinstance(entry, dict)]
    return []


def write_unload_registry(path: Path, entries: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"plugins": entries[-100:]}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def find_nested_value(payload: Any, key_names: set[str]) -> Any:
    if isinstance(payload, dict):
        for key, value in payload.items():
            if key in key_names and value:
                return value
        for value in payload.values():
            found = find_nested_value(value, key_names)
            if found:
                return found
    if isinstance(payload, list):
        for value in payload:
            found = find_nested_value(value, key_names)
            if found:
                return found
    return None


def record_loaded_plugin(
    *,
    registry_path: Path,
    plugin_directory: Path,
    host_client_id: int,
    host_message: dict[str, Any],
    result: dict[str, Any],
) -> None:
    manifest = read_plugin_manifest(plugin_directory)
    session_id = find_nested_value(
        result,
        {"pluginSessionId", "pluginSessionID", "sessionId", "sessionID"},
    )
    entries = load_unload_registry(registry_path)
    entry = {
        "pluginDirectory": str(plugin_directory),
        "pluginId": manifest.get("id"),
        "pluginName": manifest.get("name"),
        "hostClientId": host_client_id,
        "hostApp": host_message.get("app"),
        "loadedAt": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "loadResult": result,
    }
    if session_id:
        entry["pluginSessionId"] = str(session_id)
    entries = [
        old
        for old in entries
        if old.get("pluginDirectory") != entry["pluginDirectory"]
        and old.get("pluginId") != entry.get("pluginId")
    ]
    entries.append(entry)
    write_unload_registry(registry_path, entries)


class SimpleWebSocket:
    def __init__(self, host: str, port: int, path: str) -> None:
        self.host = host
        self.port = port
        self.path = path
        self.sock: socket.socket | None = None

    def connect(self, timeout_seconds: int) -> None:
        sock = socket.create_connection((self.host, self.port), timeout=timeout_seconds)
        sock.settimeout(timeout_seconds)

        key = base64.b64encode(os.urandom(16)).decode("ascii")
        request = (
            f"GET {self.path} HTTP/1.1\r\n"
            f"Host: {self.host}:{self.port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n"
            "\r\n"
        )
        sock.sendall(request.encode("ascii"))
        response = self._recv_http_response(sock)
        if "101" not in response.splitlines()[0]:
            raise ConnectionError(f"WebSocket upgrade failed: {response}")

        expected_accept = base64.b64encode(
            hashlib.sha1((key + WEBSOCKET_GUID).encode("ascii")).digest()
        ).decode("ascii")
        if f"Sec-WebSocket-Accept: {expected_accept}" not in response:
            raise ConnectionError("WebSocket accept header mismatch.")

        self.sock = sock

    def _recv_http_response(self, sock: socket.socket) -> str:
        chunks: list[bytes] = []
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            chunks.append(chunk)
            joined = b"".join(chunks)
            if b"\r\n\r\n" in joined:
                return joined.decode("utf-8", errors="replace")
        raise ConnectionError("Incomplete HTTP handshake response from UDT service.")

    def close(self) -> None:
        if self.sock is None:
            return
        try:
            self._send_frame(0x8, b"")
        except Exception:
            pass
        try:
            self.sock.close()
        finally:
            self.sock = None

    def send_json(self, payload: dict[str, Any]) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_frame(0x1, data)

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        if self.sock is None:
            raise ConnectionError("WebSocket is not connected.")

        first_byte = 0x80 | (opcode & 0x0F)
        mask_bit = 0x80
        length = len(payload)
        header = bytearray([first_byte])
        if length < 126:
            header.append(mask_bit | length)
        elif length < (1 << 16):
            header.append(mask_bit | 126)
            header.extend(length.to_bytes(2, "big"))
        else:
            header.append(mask_bit | 127)
            header.extend(length.to_bytes(8, "big"))

        mask = os.urandom(4)
        header.extend(mask)
        masked_payload = bytes(payload[index] ^ mask[index % 4] for index in range(length))
        self.sock.sendall(bytes(header) + masked_payload)

    def recv_json(self, timeout_seconds: int) -> dict[str, Any]:
        if self.sock is None:
            raise ConnectionError("WebSocket is not connected.")
        self.sock.settimeout(timeout_seconds)
        while True:
            opcode, payload = self._recv_frame()
            if opcode == 0x1:
                return json.loads(payload.decode("utf-8"))
            if opcode == 0x8:
                raise ConnectionError("UDT service closed the websocket connection.")
            if opcode == 0x9:
                self._send_frame(0xA, payload)
                continue

    def _recv_exact(self, size: int) -> bytes:
        assert self.sock is not None
        chunks: list[bytes] = []
        remaining = size
        while remaining > 0:
            chunk = self.sock.recv(remaining)
            if not chunk:
                raise ConnectionError("Unexpected websocket EOF.")
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def _recv_frame(self) -> tuple[int, bytes]:
        header = self._recv_exact(2)
        first, second = header[0], header[1]
        opcode = first & 0x0F
        masked = (second & 0x80) != 0
        length = second & 0x7F
        if length == 126:
            length = int.from_bytes(self._recv_exact(2), "big")
        elif length == 127:
            length = int.from_bytes(self._recv_exact(8), "big")

        masking_key = self._recv_exact(4) if masked else b""
        payload = self._recv_exact(length)
        if masked:
            payload = bytes(
                payload[index] ^ masking_key[index % 4] for index in range(length)
            )
        return opcode, payload


class UdtCliClient:
    def __init__(self, port: int, timeout_seconds: int) -> None:
        self.port = port
        self.timeout_seconds = timeout_seconds
        self.ws = SimpleWebSocket("127.0.0.1", port, "/socket/cli")
        self.next_request_id = 0
        self.connected_apps: dict[int, dict[str, Any]] = {}

    def connect(self) -> None:
        self.ws.connect(self.timeout_seconds)
        self._wait_until_ready()

    def close(self) -> None:
        self.ws.close()

    def _wait_until_ready(self) -> None:
        deadline = time.time() + self.timeout_seconds
        while time.time() < deadline:
            try:
                message = self.ws.recv_json(max(1, int(deadline - time.time())))
            except TimeoutError:
                break
            command = message.get("command")
            if command == "didAddRuntimeClient":
                self.connected_apps[int(message["id"])] = message
            elif command == "didRemoveRuntimeClient":
                self.connected_apps.pop(int(message["id"]), None)
            elif command == "didCompleteConnection":
                return
        raise TimeoutError("Timed out waiting for UDT websocket readiness.")

    def describe_connected_apps(self) -> list[dict[str, Any]]:
        descriptions: list[dict[str, Any]] = []
        for client_id, message in sorted(self.connected_apps.items()):
            app = message.get("app") or {}
            descriptions.append(
                {
                    "clientId": client_id,
                    "appId": app.get("appId"),
                    "appName": app.get("appName"),
                    "appVersion": app.get("appVersion"),
                }
            )
        return descriptions

    def wait_for_host(
        self,
        *,
        host_app_id: str,
        host_version_prefix: str | None,
    ) -> tuple[int, dict[str, Any]]:
        existing = self._find_host(host_app_id, host_version_prefix)
        if existing is not None:
            return existing

        deadline = time.time() + self.timeout_seconds
        while time.time() < deadline:
            try:
                message = self.ws.recv_json(max(1, int(deadline - time.time())))
            except TimeoutError:
                break
            command = message.get("command")
            if command == "didAddRuntimeClient":
                client_id = int(message["id"])
                self.connected_apps[client_id] = message
                match = self._matches_host(message, host_app_id, host_version_prefix)
                if match:
                    return client_id, message
            elif command == "didRemoveRuntimeClient":
                self.connected_apps.pop(int(message["id"]), None)

        connected = self.describe_connected_apps()
        connected_summary = json.dumps(connected, ensure_ascii=False)
        raise TimeoutError(
            f"Timed out waiting for connected host app {host_app_id!r} on UDT port {self.port}. "
            f"Connected apps seen by UDT: {connected_summary}. "
            "Make sure Adobe UXP Developer Tools is open and Premiere Pro has finished launching."
        )

    def _matches_host(
        self,
        message: dict[str, Any],
        host_app_id: str,
        host_version_prefix: str | None,
    ) -> bool:
        app = message.get("app") or {}
        if app.get("appId") != host_app_id:
            return False
        if host_version_prefix and not str(app.get("appVersion") or "").startswith(host_version_prefix):
            return False
        return True

    def _find_host(
        self,
        host_app_id: str,
        host_version_prefix: str | None,
    ) -> tuple[int, dict[str, Any]] | None:
        for client_id, message in self.connected_apps.items():
            if self._matches_host(message, host_app_id, host_version_prefix):
                return client_id, message
        return None

    def send_with_reply(self, payload: dict[str, Any], *, timeout_seconds: int | None = None) -> dict[str, Any]:
        self.next_request_id += 1
        request_id = self.next_request_id
        message = dict(payload)
        message["requestId"] = request_id
        self.ws.send_json(message)

        deadline = time.time() + (timeout_seconds if timeout_seconds is not None else self.timeout_seconds)
        while time.time() < deadline:
            try:
                inbound = self.ws.recv_json(max(1, int(deadline - time.time())))
            except TimeoutError:
                break
            command = inbound.get("command")
            if command == "reply" and inbound.get("requestId") == request_id:
                return inbound
            if command == "didAddRuntimeClient":
                self.connected_apps[int(inbound["id"])] = inbound
            elif command == "didRemoveRuntimeClient":
                self.connected_apps.pop(int(inbound["id"]), None)

        raise TimeoutError(f"Timed out waiting for UDT reply to request {request_id}.")

    def unload_plugin_session(
        self,
        *,
        host_client_id: int,
        plugin_session_id: str,
        timeout_seconds: int = 5,
    ) -> dict[str, Any]:
        return self.send_with_reply(
            {
                "command": "proxy",
                "clientId": host_client_id,
                "message": {
                    "command": "Plugin",
                    "action": "unload",
                    "params": {
                        "pluginSessionId": plugin_session_id,
                    },
                },
            },
            timeout_seconds=timeout_seconds,
        )

    def unload_plugin_by_path(
        self,
        *,
        host_client_id: int,
        plugin_directory: Path,
        timeout_seconds: int = 5,
    ) -> dict[str, Any]:
        return self.send_with_reply(
            {
                "command": "proxy",
                "clientId": host_client_id,
                "message": {
                    "command": "Plugin",
                    "action": "unload",
                    "params": {
                        "provider": {
                            "type": "disk",
                            "path": str(plugin_directory),
                        }
                    },
                },
            },
            timeout_seconds=timeout_seconds,
        )

    def load_plugin(
        self,
        *,
        host_client_id: int,
        plugin_directory: Path,
        break_on_start: bool,
    ) -> dict[str, Any]:
        return self.send_with_reply(
            {
                "command": "proxy",
                "clientId": host_client_id,
                "message": {
                    "command": "Plugin",
                    "action": "load",
                    "params": {
                        "provider": {
                            "type": "disk",
                            "path": str(plugin_directory),
                        }
                    },
                    "breakOnStart": break_on_start,
                    "isPlaygroundPlugin": False,
                },
            }
        )


def best_effort_unload_known_plugins(
    *,
    client: UdtCliClient,
    host_client_id: int,
    registry_path: Path,
    keep_plugin_directory: Path,
) -> list[dict[str, Any]]:
    entries = load_unload_registry(registry_path)
    attempts: list[dict[str, Any]] = []
    retained: list[dict[str, Any]] = []

    for entry in entries[-20:]:
        raw_directory = entry.get("pluginDirectory")
        if not raw_directory:
            continue
        try:
            plugin_directory = Path(raw_directory).expanduser().resolve()
        except Exception:
            plugin_directory = Path(str(raw_directory))
        if plugin_directory == keep_plugin_directory:
            retained.append(entry)
            continue

        session_id = entry.get("pluginSessionId")
        attempt: dict[str, Any] = {
            "pluginDirectory": str(plugin_directory),
            "pluginId": entry.get("pluginId"),
            "pluginSessionId": session_id,
            "status": "skipped",
        }
        try:
            if session_id:
                response = client.unload_plugin_session(
                    host_client_id=host_client_id,
                    plugin_session_id=str(session_id),
                    timeout_seconds=1,
                )
            else:
                response = client.unload_plugin_by_path(
                    host_client_id=host_client_id,
                    plugin_directory=plugin_directory,
                    timeout_seconds=1,
                )
            attempt["status"] = "sent"
            attempt["response"] = response
            if response.get("error"):
                retained.append(entry)
            else:
                attempt["status"] = "unloaded"
        except Exception as error:
            attempt["status"] = "failed"
            attempt["error"] = str(error)
            retained.append(entry)
        attempts.append(attempt)

    write_unload_registry(registry_path, retained)
    return attempts


def main() -> int:
    args = parse_args()
    plugin_directory = normalize_plugin_directory(args.plugin)
    service_port = args.service_port or discover_service_port()
    registry_path = (
        Path(args.unload_registry).expanduser().resolve()
        if args.unload_registry
        else default_unload_registry_path()
    )

    if args.open_devtools:
        try:
            open_devtools_app(args.devtools_app_name)
        except subprocess.CalledProcessError as error:
            print(
                f"[udt_plugin_loader] Failed to open UXP Developer Tools app "
                f"{args.devtools_app_name!r}: {error}",
                file=sys.stderr,
            )
            return 1

    try:
        wait_for_port(service_port, args.timeout_seconds)
    except TimeoutError as error:
        print(
            f"[udt_plugin_loader] {error}. "
            "Open Adobe UXP Developer Tools manually and confirm its websocket service is running, "
            "or pass --service-port if app_prefs.json points to the wrong port.",
            file=sys.stderr,
        )
        return 1

    client = UdtCliClient(service_port, args.timeout_seconds)
    try:
        try:
            client.connect()
            host_client_id, host_message = client.wait_for_host(
                host_app_id=args.host_app_id,
                host_version_prefix=args.host_version_prefix,
            )
            unload_attempts: list[dict[str, Any]] = []
            if args.unload_known_before_load:
                unload_attempts = best_effort_unload_known_plugins(
                    client=client,
                    host_client_id=host_client_id,
                    registry_path=registry_path,
                    keep_plugin_directory=plugin_directory,
                )
            result = client.load_plugin(
                host_client_id=host_client_id,
                plugin_directory=plugin_directory,
                break_on_start=args.break_on_start,
            )
            if not result.get("error"):
                record_loaded_plugin(
                    registry_path=registry_path,
                    plugin_directory=plugin_directory,
                    host_client_id=host_client_id,
                    host_message=host_message,
                    result=result,
                )
        except TimeoutError as error:
            print(f"[udt_plugin_loader] {error}", file=sys.stderr)
            return 1
    finally:
        client.close()

    payload = {
        "servicePort": service_port,
        "pluginDirectory": str(plugin_directory),
        "unloadRegistry": str(registry_path),
        "unloadKnownBeforeLoad": bool(args.unload_known_before_load),
        "unloadAttempts": unload_attempts,
        "hostClientId": host_client_id,
        "hostApp": host_message.get("app"),
        "result": result,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if not result.get("error") else 1


if __name__ == "__main__":
    raise SystemExit(main())
