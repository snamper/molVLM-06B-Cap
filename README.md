# SmolVLM-0.6B-Cap 启动与部署

本仓库提供一个最小可用的 HTTP 推理服务，加载并调用 Hugging Face 上的 `Jax-dan/SmolVLM-0.6B-Cap` 来做图片字幕（中英文）。

## 1) 本地启动（Mac/Windows）

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate

pip install -r requirements.txt

cp .env.example .env  # Windows 可手动复制
PORT=18003 HOST=0.0.0.0 /opt/anaconda3/envs/py312/bin/python scripts/serve.py
```

启动后可直接打开网页界面：

- `http://127.0.0.1:8000/`

常见问题：

- 如果提示缺少 `num2words`，可用 `conda install -n py312 -c conda-forge num2words`（或在你的环境里安装同名包）。
- 如果启动时报 OpenMP 重复初始化（`KMP_DUPLICATE_LIB_OK`），可临时用 `KMP_DUPLICATE_LIB_OK=TRUE` 运行（建议后续排查环境里多份 OpenMP 依赖）。

健康检查：

```bash
curl http://127.0.0.1:18003/health
```

请求示例（multipart 上传图片）：

```bash
curl -X POST "http://127.0.0.1:18003/v1/caption" \
  -F "image=@/path/to/your.jpg" \
  -F "prompt=请用中文描述这张图片，只输出中文。"
```

或直接运行自测脚本：

```bash
python scripts/client_test.py --url http://127.0.0.1:18003/v1/caption --image /path/to/your.jpg
```

快速本地 Demo（不启服务，直接跑你贴的那段逻辑）：

```bash
python scripts/demo_caption.py --image /path/to/your.jpg --prompt "请描述这张图片"
```

## 2) Docker 部署（CPU 基线）

```bash
docker build -t smolvlm-cap:latest .
docker run --rm -p 8000:8000 \
  -e MODEL_ID=Jax-dan/SmolVLM-0.6B-Cap \
  smolvlm-cap:latest
```

GPU 部署通常需要基于 CUDA 的镜像与对应的 PyTorch 安装方式（与宿主机驱动、CUDA 版本相关），建议在你明确目标环境后再改 Dockerfile。

## 3) API 说明

- `GET /health`：健康检查
- `POST /v1/caption`：上传图片生成字幕（`multipart/form-data`）
- `POST /v1/caption_base64`：传 base64 图片生成字幕（`application/json`）
- `POST /v1/analyze`：上传图片返回 OCR/描述/分类/安全风险（`multipart/form-data`，返回 `data.list`）
- `POST /v1/chat/completions`：OpenAI 风格接口（支持 `image_url` 的 `data:base64`）

参数：

- `prompt`：提示词（建议包含“用中文/只输出中文”等约束）
- `lang`：可选，`zh`/`en`，服务端会自动加语言约束前缀

响应结构遵循：

```json
{ "code": 0, "message": "ok", "data": { "caption": "...", "list": [{"caption":"..."}] } }
```

分析接口示例（multipart 上传图片）：

```bash
curl -X POST "http://127.0.0.1:8000/v1/analyze" \
  -F "image=@/path/to/your.jpg" \
  -F "lang=zh" \
  -F "max_new_tokens=256"
```

OpenAI 风格调用示例（bash，data:base64）：

```bash
B64=$(python3 - <<'PY'
import base64
with open('/path/to/your.jpg','rb') as f:
    print(base64.b64encode(f.read()).decode())
PY
)

curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"smolvlm-0.6b-cap\",\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/jpeg;base64,$B64\"}},{\"type\":\"text\",\"text\":\"请用中文描述这张图片，只输出中文。\"}]}],\"max_tokens\":128}"
```

## 4) 配置项（环境变量）

- `MODEL_ID`：HF repo id 或本地模型目录，默认 `Jax-dan/SmolVLM-0.6B-Cap`
- `MAX_NEW_TOKENS`：默认最大生成长度
- `DEFAULT_PROMPT`：未传 prompt 时使用
- `CONCURRENCY`：并发数（默认 1，避免显存/内存暴涨）
- `DTYPE`：可选 `bf16`/`fp16`/`fp32`，为空则按设备自动选择
