# 阶段 5 · 后台任务、缓存与请求重试

## 启动与验证

在仓库根目录执行。后端会先运行可重复的版本 4 迁移，Worker 在后端健康检查通过后启动并共用后端镜像。

```bash
docker compose up -d --build --wait
docker compose ps
docker compose logs --tail 30 worker
```

仅在需要实际调用配置的聊天模型时执行以下命令，会产生模型费用。脚本新建临时租户并启动只处理该租户的 Worker 子进程。它使用合成资料，验证普通回答、流式回答、幂等重放、锁竞争、Redis、跨会话偏好和摘要。测试结束会清理临时数据。

```bash
docker compose exec backend python -m scripts.verify_live
```

单独运行 Python 后端时，需要在相同的数据库、租户和模型配置下启动 `uv run python -m app.worker`。在没有单独 Worker 的本地开发环境中可以用 `BACKGROUND_JOBS=false` 选择同步处理。

## 请求语义

会话问答 `/api/conversations/{id}/ask` 和其 `/stream` 路径接收相同的请求体。

```json
{"question":"这个项目如何检索？","client_message_id":"turn-20261213-01"}
```

- 客户端为每个新问题生成一个稳定的编号，网络重试沿用同一个编号。编号最长 128 个字符，后缀 `:assistant` 留给回答。省略编号时每次请求都作为新问题。
- 校验访客归属后，使用 PostgreSQL 会话级 advisory lock 串行保护同一租户、会话和编号。同一编号正在处理或对应不同问题时返回 HTTP 409。已完成的相同请求复用回答、来源和追踪编号，不重复调用模型或发布任务。SSE 重放时完整回答作为一个 token 事件发送。
- 生成失败后可以用原编号重试。首次正文之前的暂时性失败按指数退避重试，SSE 会发出 `warning`。一旦已经输出正文，发生异常时只发送 `error`，不重新生成或保存半截回答。上下文被裁剪时会出现 `context_truncated`。
- 旧版单轮问答仍可使用缓存和模型重试。它没有访客会话，也没有持久化幂等或后台记忆任务。

## 持久化与恢复

每个完成的会话回答与两个任务在同一个 PostgreSQL 事务中提交。任务表只引用源消息，不另存提示词。记忆任务执行抽取与合并，摘要任务检查是否需要增量压缩。新记忆和摘要在后台提交后才对后续请求生效。

Worker 按配置租户使用 `FOR UPDATE SKIP LOCKED` 领取任务。领取事务在调用模型之前结束。任务租约为 5 分钟，进程退出后可重新领取。完成操作校验领取次数，旧 Worker 不能覆盖更新的任务状态。任务失败后分别等待 2 秒和 4 秒，最多处理 3 次。摘要连续失败时使用限长摘录。记忆任务失败时只记录异常类型。按至少一次投递设计，进程中断可能造成重复模型调用，记忆时间戳和摘要版本约束负责避免重复写入。

在数据库中可以按租户查询各类任务状态。

```sql
SELECT tenant_id, kind, state, count(*), min(available_at) AS earliest
FROM background_jobs
GROUP BY tenant_id, kind, state;
```

## 运行配置

| 变量 | 默认值 | 行为 |
| --- | --- | --- |
| `BACKGROUND_JOBS` | true | 启用后台记忆和摘要 |
| `LLM_TIMEOUT_SECONDS` | 30 | 聊天 SDK 的请求超时，抽取和摘要最长设置 12 秒，并非整个多次重试的总时限 |
| `LLM_RETRIES` | 1 | 同模型额外重试次数，支持 0 到 3，首个退避间隔 0.25 秒 |
| `LLM_FALLBACK_MODEL` | 空 | 当前只使用 Flash，未配置备用模型时重试耗尽返回 HTTP 503 或 SSE 错误 |
| `EMBEDDING_CACHE_SECONDS` | 600 | 查询向量 TTL，设为 0 可禁用 |
| `REDIS_URL` | Compose 内部地址 | 直接运行 Python 时若未设置则跳过缓存 |

Redis 只缓存查询向量，缓存键按租户、向量模型配置和问题摘要区分。冷缓存用带租约的 Redis 锁减少重复计算，获取锁后再次检查缓存。锁竞争等待不超过 0.5 秒，随后可以直接计算。Redis 不可用时也直接调用向量模型。不会缓存回答、原始问题或长期记忆内容。
