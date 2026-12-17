# Portfolio Agent 部署指南

[返回项目介绍](../README.md) · 以下命令均在仓库根目录执行，首次克隆除外。

## 快速开始

### 0. 环境要求

- Docker Desktop（含 Compose v2）
- Git
- 一个 OpenAI-compatible 的 LLM API key（本文以 DeepSeek 为例）
- 可选：`cloudflared`，用于把本地服务暴露到公网

### 1. 获取代码

```bash
git clone https://github.com/shuai-wk/portfolio-agent.git
cd portfolio-agent
```

### 2. 配置环境变量

```bash
cp .env.example .env
```

修改 `POSTGRES_PASSWORD`，填入 `LLM_API_KEY` 和 `LLM_MODEL`，按服务商设置 `LLM_BASE_URL`。如需登录 `/admin`，另设 `ADMIN_PASSWORD`。模型配置见[接入真实模型](#接入真实模型)。

### 3. 准备本地数据

```bash
cp -r data.example data
```

把你的真实资料写成 Markdown 放进 `data/documents/*.md`。每个文件会按标题切块后入库，建议按主题拆分，例如：

```text
data/documents/
├── 01_profile.md
├── 02_education.md
├── 03_internship_knowledge_graph.md
├── 04_internship_agent.md
├── 05_project_detection.md
├── 06_skills.md
└── 07_patents_awards.md
```

`data/` 已加入 `.gitignore`，你的资料不会进入 GitHub。

### 4. 启动服务

```bash
docker compose up --build -d
docker compose ps
```

六个服务应启动，`postgres`、`redis`、`embedding`、`backend` 和 `frontend` 应通过健康检查，`worker` 应处于运行状态。首次构建会下载镜像并安装依赖，需要几分钟。

首次启动 `embedding` 服务时还会下载 `BAAI/bge-small-zh-v1.5` 模型权重。模型缓存保存在
`hf_cache` 卷中，后续启动不需要重复下载。

### 5. 导入索引

```bash
docker compose run --rm backend python -m scripts.seed
```

看到 `Seeded N documents ...` 即表示索引已写入 PostgreSQL。

### 6. 本地验证

```bash
curl http://localhost:8000/health
```

期望返回：

```json
{"status":"ok"}
```

浏览器打开 http://localhost:3000，输入问题即可。

多轮会话接口：

```text
POST /api/conversations
GET  /api/conversations
GET  /api/conversations/{conversation_id}/messages
POST /api/conversations/{conversation_id}/ask
POST /api/conversations/{conversation_id}/ask/stream
```

匿名访客通过 HttpOnly Cookie 识别。需要在其他浏览器恢复同一访客时，可传
`X-Visitor-Token` 请求头。

### 停止

```bash
docker compose down
```

## 公网访问（Cloudflare Tunnel）

目标：把本机的前端 `localhost:3000` 暴露成一个公网 HTTPS 地址，用于临时演示。

### 临时 Quick Tunnel（无需账号）

Windows 下载并启动：

```powershell
Invoke-WebRequest -Uri "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe" -OutFile cloudflared.exe
.\cloudflared.exe --version
.\cloudflared.exe tunnel --url http://localhost:3000 --no-autoupdate --protocol http2
```

macOS / Linux：

```bash
cloudflared tunnel --url http://localhost:3000 --no-autoupdate --protocol http2
```

终端会输出类似内容：

```text
Your quick Tunnel has been created! Visit it at:
https://<random>.trycloudflare.com
```

把这个地址发给别人即可。首次可能需要等几秒到几十秒才能访问。

说明：

- `--protocol http2` 用于 QUIC/UDP 被网络拦截的环境。如果日志里 `UDP Connectivity` 为 FAIL，就保留这个参数。
- Quick Tunnel 不需要 Cloudflare 账号，但地址是临时的，重启后会变化，也没有 uptime 保证。
- 电脑休眠、Docker 停止或 `cloudflared` 退出，链接就会失效。
- 停止：在运行 `cloudflared` 的终端按 `Ctrl+C`，或在 Windows 执行 `Stop-Process -Name cloudflared`。

### 稳定 Named Tunnel（可选，需要域名）

如果需要固定域名，使用 Cloudflare 账号和已接入 Cloudflare 的域名：

```bash
cloudflared tunnel login
cloudflared tunnel create portfolio-agent
cloudflared tunnel route dns portfolio-agent agent.example.com
```

创建 `%USERPROFILE%\.cloudflared\config.yml`：

```yaml
tunnel: portfolio-agent
credentials-file: C:\Users\<you>\.cloudflared\<tunnel-id>.json
ingress:
  - hostname: agent.example.com
    service: http://localhost:3000
  - service: http_status:404
```

启动：

```bash
cloudflared tunnel run portfolio-agent
```

长期公开时建议再加 Cloudflare Access、限流或访问口令，避免陌生人消耗你的 LLM 额度。

## 数据与隐私

仓库只包含代码和合成示例，不包含个人资料。个人语料放在本地的 `data/documents/*.md`，`data/` 已加入 `.gitignore`。

- 数据存在你本机的 PostgreSQL 和 `data/` 目录。
- 启用隧道后，访客请求和响应经过 Cloudflare。使用外部模型时，问题、入选的资料和对话上下文会发送给模型服务商。
- `.env` 里的 API key 不会被提交。
- `eval/corpus/` 是合成评测样例，不含个人数据。

公开部署前请确认：你愿意让访客通过提问看到哪些信息（例如电话、邮箱、政治面貌等）。

## 接入真实模型

后端通过 OpenAI-compatible 接口调用 LLM。缺少密钥或模型名时，问答接口返回 HTTP 503。以下为配置示例。

```bash
LLM_BASE_URL=https://api.openai.com/v1
LLM_API_KEY=sk-...
LLM_MODEL=gpt-4o-mini
LLM_MAX_TOKENS=1024
```

也可以换成 DashScope、智谱、DeepSeek 或本地 Ollama 等兼容接口，只要 `LLM_BASE_URL`
和模型名对应即可。

Embedding 默认由独立的 `embedding` 服务提供，业务后端通过 TEI `/embed` 接口调用 BGE。

```bash
EMBEDDING_PROVIDER=bge
EMBEDDING_MODEL=BAAI/bge-small-zh-v1.5
EMBEDDING_DIM=512
EMBEDDING_BASE_URL=http://localhost:8080
```

更换 embedding 模型后需要重新导入索引，让新的向量维度生效：

```bash
docker compose run --rm backend python -m scripts.seed
```

密钥只放在 `.env` 或服务器环境变量里，`.env` 已被 gitignore。不要把 key 发到公开聊天或提交到仓库。

## 常见问题

### 容器显示 Exited (137)

Docker Desktop 重启或资源不足时可能发生。重新拉起：

```bash
docker compose up -d
docker compose ps
```

### Cloudflare 隧道报 QUIC / UDP 失败

使用 HTTP/2：

```bash
cloudflared tunnel --url http://localhost:3000 --no-autoupdate --protocol http2
```

### 问答没有来源或说“不知道”

1. 确认 `data/documents/` 里有 Markdown 文件。
2. 重新导入：

```bash
docker compose run --rm backend python -m scripts.seed
```

3. 确认 `docker compose ps` 中 backend 是 healthy。

### 端口被占用

在 `.env` 中修改 `BACKEND_PORT` 或 `FRONTEND_PORT`，再重新启动。
