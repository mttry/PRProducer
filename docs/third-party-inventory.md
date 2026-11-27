# 第三方组件清单（Third-party component inventory）

适用项目：**PRProducer: Automated Video Creation with a Human-Like Creative Workflow**
仓库版本：open-source release v0.1（2026-11-25）
本项目许可证：**Apache-2.0**（见 [`LICENSE`](../LICENSE)）

填写口径：列明直接依赖与传递依赖的全部第三方组件；数据、模型权重不计入代码清单，
其加载框架（PyTorch、Transformers、FFmpeg 等）单独列出，见文末。

* 仓库**不内嵌任何第三方源码**（已核对版权头、`vendored/`、`third_party/` 与打包产物），
  所有组件由包管理器安装或作为外部独立程序调用。
* 引入方式四选一：源码复制 / 静态链接 / 动态链接 / 独立程序间通信。
  本项目**没有**源码复制与静态链接的组件。
* 运行时依赖已执行 `pip-audit`（2026-11-25），无已知漏洞；训练栈标注为「未扫描」。
* 开始使用日期按开源仓库建立日计；研究阶段的实际使用早于此日期。

| 序号 | 组件名称 | 版本 | 来源（仓库/包管理器URL） | 许可证 | 引入方式 | 是否修改 | 是否随项目分发 | 用途/所属模块 | 已知安全问题 | 开始使用日期 | 终止使用日期 | 备注 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | numpy | 2.5.5 | https://pypi.org/project/numpy/ | BSD-3-Clause | 动态链接 | 否 | 否 | 数值与几何计算 | 无 | 2026-11-25 | N/A | 含编译扩展 |
| 2 | Pillow | 13.0.0 | https://pypi.org/project/pillow/ | MIT-CMU (HPND) | 动态链接 | 否 | 否 | 图像读写、alpha 合成 | 无 | 2026-11-25 | N/A | 含编译扩展 |
| 3 | requests | 2.34.2 | https://pypi.org/project/requests/ | Apache-2.0 | 动态链接 | 否 | 否 | HTTP 客户端（模型 API、素材下载） | 无 | 2026-11-25 | N/A |  |
| 4 | ijson | 3.6.0 | https://pypi.org/project/ijson/ | BSD-3-Clause AND ISC | 动态链接 | 否 | 否 | 工程文件流式解析 | 无 | 2026-11-25 | N/A | 含编译扩展 |
| 5 | tqdm | 4.70.1 | https://pypi.org/project/tqdm/ | MPL-2.0 AND MIT | 动态链接 | 否 | 否 | 进度显示 | 无 | 2026-11-25 | N/A |  |
| 6 | fontTools | 4.68.0 | https://pypi.org/project/fonttools/ | MIT | 动态链接 | 否 | 否 | 字体实例化与度量 | 无 | 2026-11-25 | N/A |  |
| 7 | jsonschema | 4.26.0 | https://pypi.org/project/jsonschema/ | MIT | 动态链接 | 否 | 否 | 评审输出 schema 校验 | 无 | 2026-11-25 | N/A |  |
| 8 | psd-tools | 1.27.0 | https://pypi.org/project/psd-tools/ | MIT | 动态链接 | 否 | 否 | PSD 图层读取 | 无 | 2026-11-25 | N/A |  |
| 9 | pytest | 9.2.0 | https://pypi.org/project/pytest/ | MIT | 动态链接 | 否 | 否 | 单元测试（仅开发） | 无 | 2026-11-25 | N/A | 不参与运行时 |
| 10 | attrs | 26.1.0 | https://pypi.org/project/attrs/ | MIT | 动态链接 | 否 | 否 | jsonschema / psd-tools 依赖 | 无 | 2026-11-25 | N/A | pip 传递依赖 |
| 11 | certifi | 2026.11.20 | https://pypi.org/project/certifi/ | MPL-2.0 | 动态链接 | 否 | 否 | CA 证书包 | 无 | 2026-11-25 | N/A | pip 传递依赖 |
| 12 | charset-normalizer | 3.5.3 | https://pypi.org/project/charset-normalizer/ | MIT | 动态链接 | 否 | 否 | requests 依赖 | 无 | 2026-11-25 | N/A | pip 传递依赖 |
| 13 | idna | 3.20 | https://pypi.org/project/idna/ | BSD-3-Clause | 动态链接 | 否 | 否 | requests 依赖 | 无 | 2026-11-25 | N/A | pip 传递依赖 |
| 14 | urllib3 | 2.8.0 | https://pypi.org/project/urllib3/ | MIT | 动态链接 | 否 | 否 | requests 依赖 | 无 | 2026-11-25 | N/A | pip 传递依赖 |
| 15 | jsonschema-specifications | 2025.9.1 | https://pypi.org/project/jsonschema-specifications/ | MIT | 动态链接 | 否 | 否 | jsonschema 依赖 | 无 | 2026-11-25 | N/A | pip 传递依赖 |
| 16 | referencing | 0.37.0 | https://pypi.org/project/referencing/ | MIT | 动态链接 | 否 | 否 | jsonschema 依赖 | 无 | 2026-11-25 | N/A | pip 传递依赖 |
| 17 | rpds-py | 2026.9.1 | https://pypi.org/project/rpds-py/ | MIT | 动态链接 | 否 | 否 | jsonschema 依赖 | 无 | 2026-11-25 | N/A | pip 传递依赖；含编译扩展 |
| 18 | iniconfig | 2.3.1 | https://pypi.org/project/iniconfig/ | MIT | 动态链接 | 否 | 否 | pytest 依赖 | 无 | 2026-11-25 | N/A | pip 传递依赖 |
| 19 | packaging | 26.4 | https://pypi.org/project/packaging/ | Apache-2.0 OR BSD-2-Clause | 动态链接 | 否 | 否 | pytest 依赖 | 无 | 2026-11-25 | N/A | pip 传递依赖 |
| 20 | pluggy | 1.7.0 | https://pypi.org/project/pluggy/ | MIT | 动态链接 | 否 | 否 | pytest 依赖 | 无 | 2026-11-25 | N/A | pip 传递依赖 |
| 21 | Pygments | 2.21.0 | https://pypi.org/project/Pygments/ | BSD-2-Clause | 动态链接 | 否 | 否 | pytest 依赖 | 无 | 2026-11-25 | N/A | pip 传递依赖 |
| 22 | PyTorch | 2.9.0（NPU 构建 torch-npu 2.9.0.post2） | https://pypi.org/project/torch/ | BSD-3-Clause | 动态链接 | 否 | 否 | 模型推理与训练 | 未扫描 | 2026-11-25 | N/A | 训练环境，含编译扩展 |
| 23 | Transformers | 5.12.1 | https://pypi.org/project/transformers/ | Apache-2.0 | 动态链接 | 否 | 否 | Qwen 模型加载与模板 | 未扫描 | 2026-11-25 | N/A | 训练环境 |
| 24 | PEFT | 0.20.0 | https://pypi.org/project/peft/ | Apache-2.0 | 动态链接 | 否 | 否 | LoRA 微调 PREditor | 未扫描 | 2026-11-25 | N/A | 训练环境 |
| 25 | ms-swift | 4.5.3 | https://pypi.org/project/ms-swift/ | Apache-2.0 | 动态链接 | 否 | 否 | SFT 训练入口 | 未扫描 | 2026-11-25 | N/A | 训练环境 |
| 26 | DeepSpeed | 0.19.6 | https://pypi.org/project/deepspeed/ | Apache-2.0 | 动态链接 | 否 | 否 | ZeRO-2 分布式训练 | 未扫描 | 2026-11-25 | N/A | 仅训练时使用 |
| 27 | vLLM | 0.18.0（Ascend 构建） | https://pypi.org/project/vllm/ | Apache-2.0 | 动态链接 | 否 | 否 | 部署 PREditor 服务（独立进程监听端口） | 未扫描 | 2026-11-25 | N/A | 训练环境 |
| 28 | qwen-vl-utils | 未锁定 | https://pypi.org/project/qwen-vl-utils/ | Apache-2.0 | 动态链接 | 否 | 否 | 视频/图像预处理 | 未扫描 | 2026-11-25 | N/A | 可选依赖；发布前需锁定版本 |
| 29 | qwen-omni-utils | 未锁定 | https://pypi.org/project/qwen-omni-utils/ | Apache-2.0 | 动态链接 | 否 | 否 | 全模态推理辅助 | 未扫描 | 2026-11-25 | N/A | 可选依赖；发布前需锁定版本 |
| 30 | decord | 未锁定 | https://pypi.org/project/decord/ | Apache-2.0 | 动态链接 | 否 | 否 | 视频解码 | 未扫描 | 2026-11-25 | N/A | 可选依赖；发布前需锁定版本 |
| 31 | PyAV | 未锁定 | https://pypi.org/project/av/ | BSD-3-Clause | 动态链接 | 否 | 否 | 视频封装与解码 | 未扫描 | 2026-11-25 | N/A | 可选依赖；发布前需锁定版本 |
| 32 | tiktoken | 未锁定 | https://pypi.org/project/tiktoken/ | MIT | 动态链接 | 否 | 否 | token 计数 | 未扫描 | 2026-11-25 | N/A | 可选依赖；发布前需锁定版本 |
| 33 | rembg | 未锁定 | https://pypi.org/project/rembg/ | MIT | 动态链接 | 否 | 否 | 图像抠像后备路径 | 未扫描 | 2026-11-25 | N/A | 可选依赖；主路径为外部 matting 环境 |
| 34 | onnxruntime | 未锁定 | https://pypi.org/project/onnxruntime/ | MIT | 动态链接 | 否 | 否 | rembg 推理后端 | 未扫描 | 2026-11-25 | N/A | 可选依赖；rembg 的传递依赖 |
| 35 | Playwright | 未锁定 | https://pypi.org/project/playwright/ | Apache-2.0 | 动态链接 | 否 | 否 | C2V 无头浏览器渲染 | 未扫描 | 2026-11-25 | N/A | 可选依赖；需另行下载浏览器二进制 |
| 36 | FFmpeg / ffprobe | 8.1 | https://ffmpeg.org/ | LGPL-2.1-or-later；启用 libx264 等外部库时为 GPL-2.0-or-later | 独立程序间通信 | 否 | 否 | 预览渲染、媒体探测 | 未扫描 | 2026-11-25 | N/A | 以命令行业务调用，未链接进代码；分发其 GPL 构建会引入 GPL 义务 |
| 37 | Adobe Premiere Pro / Media Encoder / UXP Developer Tool | 2026 | https://www.adobe.com/ | 专有商业许可 | 独立程序间通信 | 否 | 否 | 打开工程、导出预览、脚本化效果 | 不适用 | 2026-11-25 | N/A | 通过 UXP 插件与脚本交互，需自备 Adobe 许可 |

## 非代码资源（按口径不计入代码清单）

| 名称 | 版本 | 许可证 | 说明 |
|---|---|---|---|
| Google Fonts（22 个 OFL 字体家族） | 见 assets/fonts/*/sources.json | SIL OFL 1.1 | 字体数据，由 scripts/fetch_fonts.py 下载并由 FFmpeg 读取；加载框架见第 36 行 |
| Qwen3.5-9B 基座权重 | 9B | Apache-2.0 | 模型权重，由使用者从官方渠道获取；加载框架见第 22、23 行 |
| bge-m3 嵌入权重 | — | MIT | 模型权重，供素材目录检索使用 |
| rembg U2-Net / IS-Net 权重 | — | Apache-2.0 / MIT | rembg 首次运行时下载 |
| CreativePR 数据集 | 不随项目分发 | 不适用（含第三方授权素材，不可再分发） | 仅发布构建代码，数据不随仓库分发 |
| OpenAI / Gemini / DeepSeek / Pixabay / Pexels API | 供应商控制 | 供应商服务条款 | 网络服务，无代码分发，仅经 requests 调用 |

## 结论

* 本项目代码以 Apache-2.0 发布，不含 GPL/AGPL 代码。
* 第三方组件均为包管理器安装或外部程序调用，无源码内嵌，不触发许可证传染。
* 唯一需关注的是 **FFmpeg**：仅调用用户自装的可执行文件时不产生额外义务；
  若随产品分发启用 libx264 等 GPL 组件的二进制，则整个产物需按 GPL-2.0 处理。
