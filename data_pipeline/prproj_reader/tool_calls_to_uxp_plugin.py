#!/usr/bin/env python3
"""Convert a tool_calls.json plan into a standalone Premiere UXP plugin bundle."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Any


HELPER_FILES = (
    "extendscript_file_bridge.js",
    "official_uxp_toolkit.js",
    "reconstruction_tools.js",
    "tool_call_runner.js",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a generated tool_calls.json file into a standalone Premiere "
            "UXP plugin bundle with manifest.json, index.html, and main.js."
        )
    )
    parser.add_argument("input", help="Path to the tool_calls.json file.")
    parser.add_argument(
        "-o",
        "--output-dir",
        help=(
            "Output plugin directory. Defaults to <input stem>.uxp-plugin next to the input file."
        ),
    )
    parser.add_argument(
        "--plugin-id",
        help=(
            "Optional UXP plugin id. Defaults to a sanitized id derived from the input filename."
        ),
    )
    parser.add_argument(
        "--plugin-name",
        help=(
            "Optional plugin display name. Defaults to '<project name> Tool Call Plugin'."
        ),
    )
    parser.add_argument(
        "--entrypoint-label",
        help="Optional panel label. Defaults to the plugin display name.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the output directory if it already exists.",
    )
    parser.add_argument(
        "--min-version",
        default="25.6.0",
        help="Premiere Pro minimum version in the generated manifest. Defaults to 25.6.0.",
    )
    parser.add_argument(
        "--indent",
        type=int,
        default=2,
        help="JSON indentation for generated files. Defaults to 2.",
    )
    return parser.parse_args()


def sanitize_slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug or "tool-call-plugin"


def sanitize_plugin_id(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9.]+", ".", value).strip(".")
    cleaned = re.sub(r"\.{2,}", ".", cleaned)
    return cleaned or "org.prproducer.premiere.toolcall.generated"


def load_document(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        document = json.load(handle)
    if not isinstance(document, dict) or not isinstance(document.get("toolCalls"), list):
        raise ValueError("Input file must be a tool_calls.json object containing toolCalls.")
    return document


def derive_plugin_name(document: dict[str, Any], fallback_stem: str) -> str:
    project = document.get("project") or {}
    raw_name = str(project.get("name") or fallback_stem).strip()
    if raw_name.lower().endswith(".prproj"):
        raw_name = raw_name[:-7]
    raw_name = raw_name or fallback_stem
    return f"{raw_name} Tool Call Plugin"


def build_manifest(
    *,
    plugin_id: str,
    plugin_name: str,
    entrypoint_label: str,
    shortname: str,
    min_version: str,
    indent: int,
) -> str:
    manifest = {
        "id": plugin_id,
        "name": plugin_name,
        "shortname": shortname,
        "version": "1.0.0",
        "main": "index.html",
        "host": {
            "app": "premierepro",
            "minVersion": min_version,
        },
        "manifestVersion": 5,
        "entrypoints": [
            {
                "id": f"{shortname}-panel",
                "type": "panel",
                "minimumSize": {
                    "width": 420,
                    "height": 520,
                },
                "maximumSize": {
                    "width": 2200,
                    "height": 2200,
                },
                "preferredDockedSize": {
                    "width": 420,
                    "height": 620,
                },
                "preferredFloatingSize": {
                    "width": 520,
                    "height": 760,
                },
                "label": {
                    "default": entrypoint_label,
                },
            }
        ],
        "requiredPermissions": {
            "localFileSystem": "fullAccess",
        },
    }
    return json.dumps(manifest, ensure_ascii=True, indent=indent) + "\n"


def build_index_html(plugin_name: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8">
  <title>{escape_html(plugin_name)}</title>
  <style>
    body {{
      margin: 0;
      padding: 12px;
      background: #2b2b2b;
      color: #f2f2f2;
      font-family: sans-serif;
      font-size: 13px;
    }}

    #app {{
      display: block;
    }}

    .card {{
      display: block;
      margin-bottom: 10px;
      padding: 10px;
      border: 1px solid #5a5a5a;
      background: #353535;
    }}

    h1 {{
      margin: 0 0 8px 0;
      font-size: 18px;
    }}

    .subtle {{
      color: #d0d0d0;
      line-height: 1.4;
    }}

    .path {{
      margin-top: 8px;
      padding: 8px;
      border: 1px solid #676767;
      background: #222222;
      color: #c9d7ff;
      font-size: 12px;
      word-break: break-all;
    }}

    button {{
      display: inline-block;
      padding: 8px 12px;
      border: 1px solid #8d8d8d;
      background: #4f8cff;
      color: #ffffff;
      font-size: 14px;
      cursor: pointer;
    }}

    button:disabled {{
      opacity: 0.55;
    }}

    .meta {{
      line-height: 1.6;
    }}

    .meta span {{
      color: #c9d7ff;
    }}

    .status {{
      color: #7fd98b;
      font-weight: bold;
    }}

    .log {{
      min-height: 220px;
      max-height: 360px;
      overflow: auto;
      padding: 8px;
      border: 1px solid #676767;
      background: #141414;
      font-family: monospace;
      font-size: 12px;
      white-space: pre-wrap;
    }}

    .info {{ color: #f2f2f2; }}
    .ok {{ color: #7fd98b; }}
    .warn {{ color: #ffcc66; }}
    .error {{ color: #ff7c7c; }}
  </style>
</head>
<body>
  <div id="app">
    <div class="card">
      <h1>{escape_html(plugin_name)}</h1>
      <div class="subtle">
        基于嵌入的 tool_calls.json 顺序执行重建流程，直接在 Premiere 中还原工程结构。
      </div>
      <div class="path" id="targetProjectPath"></div>
    </div>

    <div class="card">
      <div class="meta">
        <div>目标工程: <span id="mediaDir"></span></div>
        <div>参考结构: <span id="referencePath"></span></div>
        <div class="status" id="statusText">等待执行</div>
      </div>
    </div>

    <div class="card">
      <button id="buildButton">执行重建</button>
    </div>

    <div class="card">
      <div class="log" id="log"></div>
    </div>
  </div>

  <script src="tool_calls_data.js"></script>
  <script src="main.js"></script>
</body>
</html>
"""


def build_main_js(plugin_name: str) -> str:
    plugin_name_json = json.dumps(plugin_name, ensure_ascii=True)
    return f"""const {{ storage }} = require("uxp");
const localFileSystem = storage.localFileSystem;

let runnerModule = null;

const PLUGIN_NAME = {plugin_name_json};
let button;
let logEl;
let statusEl;
let targetProjectPathEl;
let activeRunner = null;
let autoRunStarted = false;
const AUTO_RUN_ON_LOAD = true;
const AUTO_RUN_DELAY_MS = 250;

function getRunnerModule() {{
  if (!runnerModule) {{
    runnerModule = require("./tool_call_runner.js");
  }}
  return runnerModule;
}}

function getToolCallDocument() {{
  const documentPayload = globalThis.__TOOL_CALL_DOCUMENT__;
  if (!documentPayload || typeof documentPayload !== "object") {{
    throw new Error("Embedded tool-call document is missing from globalThis.__TOOL_CALL_DOCUMENT__.");
  }}
  return documentPayload;
}}

function getAutomationConfig() {{
  const toolCallDocument = getToolCallDocument();
  if (!toolCallDocument.automation || typeof toolCallDocument.automation !== "object") {{
    return null;
  }}
  return toolCallDocument.automation;
}}

function normalizeError(error) {{
  if (!error) {{
    return "Unknown error";
  }}
  if (error.message) {{
    return error.message;
  }}
  return String(error);
}}

function serializeError(error) {{
  return {{
    message: normalizeError(error),
    stack: error && error.stack ? error.stack : null
  }};
}}

function splitNativePath(nativePath) {{
  const normalized = String(nativePath || "").replace(/\\\\/g, "/");
  const index = normalized.lastIndexOf("/");
  if (index <= 0 || index === normalized.length - 1) {{
    return null;
  }}
  return {{
    folderPath: normalized.slice(0, index),
    fileName: normalized.slice(index + 1)
  }};
}}

function makeFileUrls(nativePath) {{
  const normalizedPath = String(nativePath || "").replace(/\\\\/g, "/");
  if (!normalizedPath) {{
    return [];
  }}
  if (/^[a-z]+:/i.test(normalizedPath)) {{
    return [normalizedPath];
  }}

  const encoded = encodeURI(normalizedPath);
  const withLeadingSlash = encoded.startsWith("/") ? encoded : `/${{encoded}}`;
  return [`file://${{withLeadingSlash}}`, `file:${{withLeadingSlash}}`, withLeadingSlash];
}}

async function resolveFolderByPath(nativePath) {{
  if (!localFileSystem || typeof localFileSystem.getEntryWithUrl !== "function") {{
    return null;
  }}

  const candidates = makeFileUrls(nativePath);
  for (const candidate of candidates) {{
    try {{
      const entry = await localFileSystem.getEntryWithUrl(candidate);
      if (entry && entry.isFolder) {{
        return entry;
      }}
    }} catch (_error) {{
      // Try next candidate.
    }}
  }}
  return null;
}}

async function writeAutomationStatus(stage, extra = {{}}) {{
  const automation = getAutomationConfig();
  if (!automation || typeof automation.statusFilePath !== "string" || !automation.statusFilePath.trim()) {{
    return false;
  }}

  const toolCallDocument = getToolCallDocument();
  const payload = {{
    stage,
    pluginName: PLUGIN_NAME,
    updatedAt: new Date().toISOString(),
    sourceJsonPath: toolCallDocument.sourceJsonPath || null,
    targetProjectPath: toolCallDocument.targetProjectPath || null,
    automation: {{
      statusFilePath: automation.statusFilePath || null,
      videoOutputPath: automation.videoOutputPath || null,
      selectedSequenceAlias: automation.selectedSequenceAlias || null,
      selectedSequenceName: automation.selectedSequenceName || null,
      presetFile: automation.presetFile || null
    }},
    ...extra
  }};

  try {{
    const split = splitNativePath(automation.statusFilePath);
    if (!split) {{
      throw new Error(`Invalid automation status path: ${{automation.statusFilePath}}`);
    }}

    const folder = await resolveFolderByPath(split.folderPath);
    if (!folder || typeof folder.createFile !== "function") {{
      throw new Error(`Could not resolve automation status folder: ${{split.folderPath}}`);
    }}

    const file = await folder.createFile(split.fileName, {{ overwrite: true }});
    await file.write(`${{JSON.stringify(payload, null, 2)}}\\n`);
    return true;
  }} catch (error) {{
    console.warn(`${{PLUGIN_NAME}} automation status write failed:`, error && error.stack ? error.stack : error);
    try {{
      console.log(`${{PLUGIN_NAME}} __AUTOMATION_STATUS__ ${{JSON.stringify(payload)}}`);
    }} catch (_logError) {{
      // Best-effort diagnostic path only.
    }}
    return false;
  }}
}}

function initPanel() {{
  button = document.getElementById("buildButton");
  logEl = document.getElementById("log");
  statusEl = document.getElementById("statusText");
  targetProjectPathEl = document.getElementById("targetProjectPath");
  const targetProjectEl = document.getElementById("mediaDir");
  const referencePathEl = document.getElementById("referencePath");

  const missing = [
    ["buildButton", button],
    ["log", logEl],
    ["statusText", statusEl],
    ["mediaDir", targetProjectEl],
    ["referencePath", referencePathEl],
    ["targetProjectPath", targetProjectPathEl]
  ]
    .filter(([, element]) => !element)
    .map(([id]) => id);

  if (missing.length > 0) {{
    console.error(`Panel init failed; missing DOM nodes: ${{missing.join(", ")}}`);
    return;
  }}

  const toolCallDocument = getToolCallDocument();
  const sourcePath = toolCallDocument.sourceJsonPath || "embedded://tool_calls.json";
  const targetProjectPath = toolCallDocument.targetProjectPath || "-";
  const toolCallCount = Array.isArray(toolCallDocument.toolCalls) ? toolCallDocument.toolCalls.length : 0;

  targetProjectEl.textContent = targetProjectPath;
  referencePathEl.textContent = sourcePath;
  targetProjectPathEl.textContent =
    `该插件会按顺序执行 ${{toolCallCount}} 个 tool call，目标工程路径: ${{targetProjectPath}}`;

  log("面板已初始化。");
  console.log(`${{PLUGIN_NAME}} initialized.`);
  void writeAutomationStatus("panel_initialized", {{
    toolCallCount,
    statusText: "等待执行"
  }});

  button.addEventListener("click", () => {{
    console.log(`${{PLUGIN_NAME}} run button clicked.`);
    log("已点击执行重建，开始运行。");
    runBuild().catch((error) => {{
      console.error(`${{PLUGIN_NAME}} execution failed:`, error && error.stack ? error.stack : error);
      log(`失败: ${{error && error.message ? error.message : String(error)}}`, "error");
      statusEl.textContent = "执行失败";
    }});
  }});

  if (AUTO_RUN_ON_LOAD && !autoRunStarted) {{
    autoRunStarted = true;
    statusEl.textContent = "准备自动执行…";
    setTimeout(() => {{
      log("面板已自动触发重建执行。");
      runBuild().catch((error) => {{
        console.error(`${{PLUGIN_NAME}} auto execution failed:`, error && error.stack ? error.stack : error);
        log(`自动执行失败: ${{error && error.message ? error.message : String(error)}}`, "error");
        statusEl.textContent = "自动执行失败";
      }});
    }}, AUTO_RUN_DELAY_MS);
  }}
}}

if (document.readyState === "loading") {{
  document.addEventListener("DOMContentLoaded", initPanel);
}} else {{
  initPanel();
}}

function log(message, level = "info") {{
  if (!logEl) {{
    console.log(`[${{level}}] ${{message}}`);
    return;
  }}

  const line = document.createElement("div");
  line.className = level;
  const timestamp = new Date().toLocaleTimeString("en-US", {{ hour12: false }});
  line.textContent = `[${{timestamp}}] ${{message}}`;
  logEl.appendChild(line);
  logEl.scrollTop = logEl.scrollHeight;
}}

async function runBuild() {{
  if (button && button.disabled) {{
    throw new Error("重建任务已在执行中。");
  }}
  button.disabled = true;
  try {{
    log("正在加载执行模块…");

    const {{ createToolCallRunner }} = getRunnerModule();
    const toolCallDocument = getToolCallDocument();
    const embeddedPath = toolCallDocument.sourceJsonPath || "embedded://tool_calls.json";
    const toolCallCount = Array.isArray(toolCallDocument.toolCalls) ? toolCallDocument.toolCalls.length : 0;

    await writeAutomationStatus("started", {{
      toolCallCount,
      startedAt: new Date().toISOString(),
      statusText: "正在执行"
    }});

    activeRunner = createToolCallRunner({{
      log(entry) {{
        log(entry.message, entry.level);
      }},
      onStatus(text) {{
        statusEl.textContent = text;
      }}
    }});

    activeRunner.loadDocument(toolCallDocument, embeddedPath);
    statusEl.textContent = "正在执行…";
    log(`准备执行内嵌 plan: ${{embeddedPath}}`);

    const report = await activeRunner.runLoadedFile();
    if (!report.success) {{
      throw new Error(
        `tool call 执行失败，step=${{report.failedStep}}, tool=${{report.failedTool}}, ` +
        `error=${{report.error && report.error.message ? report.error.message : "unknown"}}`
      );
    }}

    log(
      `执行完成，共完成 ${{report.completedSteps}} / ${{report.totalSteps}} 步，` +
      `warnings=${{report.warnings.length}}。`,
      "ok"
    );
    statusEl.textContent = "执行完成";
    await writeAutomationStatus("completed", {{
      completedAt: new Date().toISOString(),
      statusText: "执行完成",
      report
    }});
    return report;
  }} catch (error) {{
    await writeAutomationStatus("failed", {{
      failedAt: new Date().toISOString(),
      statusText: statusEl ? statusEl.textContent : null,
      error: serializeError(error),
      report:
        activeRunner && typeof activeRunner.getState === "function"
          ? activeRunner.getState().report || null
          : null
    }});
    throw error;
  }} finally {{
    button.disabled = false;
  }}
}}
"""


def build_tool_calls_data_js(document: dict[str, Any], indent: int) -> str:
    payload = json.dumps(document, ensure_ascii=True, indent=indent)
    return (
        f"globalThis.__TOOL_CALL_DOCUMENT__ = {payload};\n"
        "if (typeof module !== 'undefined') {\n"
        "  module.exports = globalThis.__TOOL_CALL_DOCUMENT__;\n"
        "}\n"
    )


def build_readme(
    *,
    plugin_name: str,
    input_path: Path,
    output_dir: Path,
) -> str:
    return (
        f"# {plugin_name}\n\n"
        "This plugin bundle was generated from a tool_calls.json file.\n\n"
        f"- Source tool-calls: `{input_path}`\n"
        f"- Plugin directory: `{output_dir}`\n\n"
        "Load this folder in UXP Developer Tool by selecting `manifest.json`.\n"
    )


def escape_html(value: str) -> str:
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def write_text(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def resolve_paths(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    input_path = Path(args.input).resolve()
    if args.output_dir:
        output_dir = Path(args.output_dir).resolve()
    else:
        output_dir = input_path.with_suffix("")
        output_dir = output_dir.with_name(f"{output_dir.name}.uxp-plugin")
    template_dir = (Path(__file__).resolve().parent.parent / "premiere-uxp-mcp").resolve()
    return input_path, output_dir, template_dir


def ensure_output_dir(path: Path, overwrite: bool) -> None:
    if path.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output directory already exists: {path}. Use --overwrite to replace it."
            )
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def copy_helper_files(template_dir: Path, output_dir: Path) -> None:
    for filename in HELPER_FILES:
        source = template_dir / filename
        if not source.exists():
            raise FileNotFoundError(f"Missing helper file: {source}")
        shutil.copy2(source, output_dir / filename)


def main() -> None:
    args = parse_args()
    input_path, output_dir, template_dir = resolve_paths(args)
    document = load_document(input_path)

    fallback_stem = sanitize_slug(input_path.stem).replace("-", " ").title().replace(" ", "")
    plugin_name = args.plugin_name or derive_plugin_name(document, fallback_stem)
    shortname = sanitize_slug(plugin_name)[:64]
    plugin_id = sanitize_plugin_id(
        args.plugin_id or f"org.prproducer.premiere.toolcall.{sanitize_slug(input_path.stem)}"
    )
    entrypoint_label = args.entrypoint_label or plugin_name

    ensure_output_dir(output_dir, args.overwrite)
    copy_helper_files(template_dir, output_dir)

    write_text(
        output_dir / "manifest.json",
        build_manifest(
            plugin_id=plugin_id,
            plugin_name=plugin_name,
            entrypoint_label=entrypoint_label,
            shortname=shortname,
            min_version=args.min_version,
            indent=args.indent,
        ),
    )
    write_text(output_dir / "index.html", build_index_html(plugin_name))
    write_text(output_dir / "main.js", build_main_js(plugin_name))
    write_text(
        output_dir / "tool_calls_data.js",
        build_tool_calls_data_js(document, args.indent),
    )
    write_text(
        output_dir / "README.generated.md",
        build_readme(
            plugin_name=plugin_name,
            input_path=input_path,
            output_dir=output_dir,
        ),
    )

    print(f"Generated UXP plugin bundle: {output_dir}")
    print(f"Manifest: {output_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
