# 部署说明（单端口：API + Web）

本项目对外只需要暴露一个端口即可：同一个 FastAPI 进程同时提供：

- Web 页面：`GET /`
- 静态资源：`/static/*`
- 推理接口：`/v1/caption`、`/v1/caption_base64`、`/v1/analyze`
- 系统信息：`GET /v1/system`（显示 CUDA/MPS/CPU 与显存占用）
- 显存回收：`POST /v1/release`

默认端口建议：`18003`。

---

## 1. 本机直接启动（推荐）

使用项目自带脚本启动，避免不同平台/代理环境下 `uvicorn` 启动参数解析差异：

```bash
KMP_DUPLICATE_LIB_OK=TRUE PORT=18003 HOST=0.0.0.0 /opt/anaconda3/envs/py312/bin/python scripts/serve.py
```

访问：

- Web：`http://127.0.0.1:18003/`
- 健康检查：`http://127.0.0.1:18003/health`
- 系统信息：`http://127.0.0.1:18003/v1/system`

---

## 2. 常用接口调用（用于验证）

### 2.1 图片分析（推荐：前端页面用的就是它）

`mode=fast` 更快；`max_image_side` 越小越快。

```bash
curl -X POST "http://127.0.0.1:18003/v1/analyze" \
  -F "image=@/path/to/image.jpg" \
  -F "lang=zh" \
  -F "mode=fast" \
  -F "max_image_side=256" \
  -F "max_new_tokens=48" | python3 -m json.tool
```

### 2.2 显存回收

```bash
curl -s -X POST "http://127.0.0.1:18003/v1/release" | python3 -m json.tool
```

---

## 3. 反向代理（对外服务推荐）

对外只暴露一个域名/端口，由反向代理转发到本服务即可。

### 3.1 Nginx 示例

```nginx
server {
  listen 80;
  server_name your.domain.com;

  client_max_body_size 25m;

  location / {
    proxy_pass http://127.0.0.1:18003;
    proxy_http_version 1.1;
    proxy_set_header Host $host;
    proxy_set_header X-Real-IP $remote_addr;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    proxy_set_header X-Forwarded-Proto $scheme;
  }
}
```

注意：上传图片属于大请求，建议适当调大 `client_max_body_size`。

---

## 4. Linux + NVIDIA GPU 部署建议

### 4.1 运行环境

- Linux 主机安装 NVIDIA Driver
- 安装与 Driver 匹配的 CUDA（或使用带 CUDA 的 PyTorch 发行版）
- 验证：`python -c "import torch; print(torch.cuda.is_available())"`

部署后通过 `GET /v1/system` 验证：

- `device.active == "cuda"`
- `cuda.devices[0].name` 存在
- `cuda.devices[0].allocated_memory / reserved_memory / free_memory / total_memory` 返回数值

### 4.2 性能建议（重要）

- 将前端默认 `max_image_side` 控制在 `256~512`，显著降低视觉 token 和显存/耗时
- 将 `mode` 设为 `fast` 以优先稳定与速度
- 适当降低 `max_new_tokens`（例如 `24~64`）
- 如需更快：优先换更强 GPU 或更小模型/量化

---

## 5. Docker 部署（可选）

说明：仓库内若已有 Dockerfile/compose，请以现有为准。这里给出通用思路：

- 容器内启动命令保持单端口：`PORT=18003 HOST=0.0.0.0 python scripts/serve.py`
- 对外映射：`-p 18003:18003`
- GPU 场景：使用 NVIDIA Container Toolkit，并运行时加 `--gpus all`

---

## 6. 端口与环境变量

- `PORT`：对外端口（默认 `18003`）
- `HOST`：监听地址（默认 `0.0.0.0`）
- `KMP_DUPLICATE_LIB_OK`：Mac/部分环境避免 OpenMP 冲突（默认脚本会设置）

