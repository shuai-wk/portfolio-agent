"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { ApiError, request } from "../api-client";
import { Icon, Logo } from "../graphics";
import "./admin.css";

type Visitor = { id: string; last_seen_at: string; conversations: number };
type Memory = {
  id: string;
  dedupe_key: string;
  content: string;
  structured_value: { value?: string };
  confidence: number;
  expires_at: string;
  updated_at: string;
};
type Event = {
  id: number;
  event_type: string;
  actor_type: string;
  dedupe_key: string;
  created_at: string;
};
type Trace = {
  request_id: string;
  conversation_id: string;
  title: string;
  created_at: string;
  tokens_used: number;
  token_budget: number;
  truncated: boolean;
  fallback_used: boolean;
};
type Overview = { memories: Memory[]; events: Event[]; traces: Trace[] };
type Item = { kind: string; id?: string; tokens?: number; reason?: string };
type Snapshot = Trace & {
  included_items: Item[];
  dropped_items: Item[];
  prompt_version: string;
  context_snapshot: string;
  provider_usage?: Record<string, number>;
  notices?: string[];
};
const labels: Record<string, string> = {
  role: "职业",
  domain: "行业",
  language: "回答语言",
  style: "回答风格",
  focus: "关注方向",
  goal: "目标",
  constraint: "约束",
  created: "新增",
  updated: "编辑",
  deleted: "删除",
  accessed: "召回",
  merged: "合并",
  superseded: "替换",
  expired: "过期",
  system: "系统指令",
  question: "当前问题",
  history: "历史消息",
  document: "作品集资料",
  summary: "会话摘要",
  memory: "长期记忆",
  budget: "预算不足",
  clipped: "部分裁剪",
  empty: "内容为空",
  duplicate: "重复",
  pending_summary: "等待摘要",
  summarized: "已摘要",
};
const date = (time: string) => new Date(time).toLocaleString("zh-CN", { hour12: false });
const visitorsPath = "admin/visitors";
const tabs = ["用户画像", "记忆时间线", "上下文追踪"];

function TracePanel({ trace }: { trace: Snapshot }) {
  return (
    <section className="sheet">
      <h2>上下文回放</h2>
      <p>
        {trace.prompt_version} · {date(trace.created_at)}
      </p>
      <p>请求编号 {trace.request_id}</p>
      <progress max={trace.token_budget} value={trace.tokens_used} />
      <p>
        输入预算估算 {trace.tokens_used} / {trace.token_budget} tokens
      </p>
      {trace.truncated && <div className="notice">上下文已裁剪</div>}
      {trace.fallback_used && <div className="notice">摘要已降级</div>}
      {trace.notices?.includes("fallback_used") && <div className="notice">使用了备用模型</div>}
      <p>
        模型用量　
        {Object.entries(trace.provider_usage ?? {})
          .map(([key, n]) => key + " " + n)
          .join(" · ") || "未返回"}
      </p>
      {[trace.included_items, trace.dropped_items].map((items, index) => (
        <details key={index} open={index === 0}>
          <summary>
            {index ? "舍弃 / 裁剪" : "已纳入"} · {items.length}
          </summary>
          {items.map((item, i) => (
            <div className="item" key={i}>
              <strong>{labels[item.kind] ?? item.kind}</strong>
              <small>{item.id}</small>
              <span>
                {item.reason ? (labels[item.reason] ?? item.reason) : item.tokens + " tokens"}
              </span>
            </div>
          ))}
        </details>
      ))}
      <details>
        <summary>查看当时的完整提示词</summary>
        <pre>{trace.context_snapshot}</pre>
      </details>
    </section>
  );
}

export default function Admin() {
  const [visitors, setVisitors] = useState<Visitor[]>();
  const [id, setId] = useState("");
  const [query, setQuery] = useState("");
  const [overview, setOverview] = useState<Overview>();
  const [snapshot, setSnapshot] = useState<Snapshot>();
  const [tab, setTab] = useState(0);
  const [editing, setEditing] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(true);
  const [filter, setFilter] = useState("");
  const base = visitorsPath + "/" + id;
  const visible = visitors?.filter((v) => v.id.includes(query.trim().toLowerCase()));
  const traces = overview?.traces ?? [];
  const sessions = new Map(traces.map((t) => [t.conversation_id, t.title]));

  function clear() {
    setVisitors(undefined);
    setId("");
    setOverview(undefined);
    setSnapshot(undefined);
    setEditing("");
    setFilter("");
    setQuery("");
    setTab(0);
  }
  async function run(action: () => Promise<void>, login = false) {
    setBusy(true);
    setError("");
    try {
      await action();
    } catch (e) {
      const status = e instanceof ApiError ? e.status : 0;
      if (status === 401) {
        clear();
        if (login) setError("管理员密码不正确。");
        else if (visitors) setError("登录已过期，请重新登录。");
      } else
        setError(
          (
            {
              422: "请使用 1 至 64 个字符，避免敏感信息和特殊符号。",
              429: "尝试次数过多，请一分钟后重试。",
              503: "请检查后端管理员密码和 Redis 配置。",
              404: "记录已失效，请刷新。",
            } as Record<number, string>
          )[status] ?? "请求失败，请稍后重试。",
        );
    } finally {
      setBusy(false);
    }
  }
  async function select(next: string) {
    setId(next);
    setEditing("");
    setFilter("");
    setOverview(undefined);
    setSnapshot(undefined);
    if (next) setOverview(await (await request(visitorsPath + "/" + next)).json());
  }
  async function refresh() {
    const rows: Visitor[] = await (await request(visitorsPath)).json();
    setVisitors(rows);
    await select(rows.find((v) => v.id === id)?.id ?? rows[0]?.id ?? "");
  }
  useEffect(() => {
    const timer = setTimeout(() => void run(refresh), 0);
    return () => clearTimeout(timer);
    // Check the existing HttpOnly session only on entry.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  function change(memory?: Memory, value?: string) {
    const edit = value !== undefined;
    if (
      !edit &&
      !window.confirm(
        memory
          ? "删除这条长期记忆？历史对话和快照仍会保留。"
          : "重置该访客的全部长期记忆？历史对话和快照仍会保留。",
      )
    )
      return;
    void run(async () => {
      await request(
        base + "/memories" + (memory ? "/" + memory.id : ""),
        edit ? "PATCH" : "DELETE",
        edit ? { value } : undefined,
      );
      await select(id);
    });
  }

  if (!visitors)
    return (
      <main className="login">
        <form
          className="sheet"
          onSubmit={(e) => {
            e.preventDefault();
            const password = new FormData(e.currentTarget).get("password");
            e.currentTarget.reset();
            void run(async () => {
              await request("admin/session", "POST", { password });
              await refresh();
            }, true);
          }}
        >
          <div className="brand">
            <Logo />
            Portfolio Agent
          </div>
          <h1>管理员登录</h1>
          <p>登录后可管理访客记忆、回放对话上下文。</p>
          <input
            required
            name="password"
            type="password"
            autoComplete="current-password"
            placeholder="管理员密码"
            aria-label="管理员密码"
          />
          {error && (
            <div className="notice" role="alert">
              {error}
            </div>
          )}
          <button className="primary" disabled={busy}>
            {busy ? "正在连接…" : "登录控制台"}
          </button>
          <Link href="/">返回作品集助手</Link>
        </form>
      </main>
    );

  return (
    <main className="console">
      <header>
        <div className="brand">
          <Logo />
          Agent 控制台
        </div>
        <button disabled={busy} className="secondary" onClick={() => void run(refresh)}>
          <Icon name="retry" size={15} />
          刷新
        </button>
        <button
          disabled={busy}
          onClick={() =>
            void run(async () => {
              await request("admin/session", "DELETE");
              clear();
            })
          }
        >
          退出登录
        </button>
      </header>
      <div className="workspace">
        <aside className="sheet">
          <h2>匿名访客 · {visitors.length}</h2>
          <label className="search">
            <Icon name="search" />
            <input
              value={query}
              placeholder="搜索访客编号"
              onChange={(e) => setQuery(e.target.value)}
            />
          </label>
          <nav>
            {visible?.map((v) => (
              <button
                key={v.id}
                disabled={busy}
                className={v.id === id ? "selected" : ""}
                onClick={() => void run(() => select(v.id))}
              >
                <strong>
                  访客 {v.id.slice(0, 8)} · {v.conversations} 个会话
                </strong>
                <small>{date(v.last_seen_at)}</small>
              </button>
            ))}
          </nav>
          {!visible?.length && <p>没有匹配的访客</p>}
        </aside>
        <section>
          {error && (
            <div className="notice" role="alert">
              {error}
            </div>
          )}
          {id && (
            <>
              <small>访客编号　{id}</small>
              <div className="tabs">
                {tabs.map((title, i) => (
                  <button
                    key={i}
                    disabled={busy}
                    className={i === tab ? "active" : ""}
                    onClick={() => {
                      setTab(i);
                      setEditing("");
                      setSnapshot(undefined);
                    }}
                  >
                    {title}
                  </button>
                ))}
              </div>
            </>
          )}
          {busy && <p role="status">正在加载…</p>}
          {!id && !busy && <p>暂无访客，开始对话后可在此查看记录。</p>}
          {overview && tab === 0 && (
            <div className="sheet">
              <div className="row">
                <h2>长期记忆 · {overview.memories.length}</h2>
                <button className="danger" disabled={busy} onClick={() => change()}>
                  重置全部记忆
                </button>
              </div>
              {!overview.memories.length && <p>该访客尚无有效的长期记忆。</p>}
              {overview.memories.map((m) => (
                <article key={m.id}>
                  <div className="row">
                    <strong>{labels[m.dedupe_key] ?? "记忆"}</strong>
                    {m.structured_value.value && (
                      <button disabled={busy} onClick={() => setEditing(m.id)}>
                        编辑
                      </button>
                    )}
                    <button disabled={busy} className="danger" onClick={() => change(m)}>
                      删除
                    </button>
                  </div>
                  {editing === m.id ? (
                    <form
                      className="row"
                      onSubmit={(e) => {
                        e.preventDefault();
                        change(m, String(new FormData(e.currentTarget).get("value")));
                      }}
                    >
                      <input
                        name="value"
                        required
                        maxLength={64}
                        aria-label="记忆内容"
                        defaultValue={m.structured_value.value}
                      />
                      <button disabled={busy}>保存</button>
                      <button type="button" disabled={busy} onClick={() => setEditing("")}>
                        取消
                      </button>
                    </form>
                  ) : (
                    <p>{m.structured_value.value ?? m.content}</p>
                  )}
                  <small>
                    置信度 {Math.round(m.confidence * 100)}%　更新于 {date(m.updated_at)}　到期于{" "}
                    {date(m.expires_at)}
                  </small>
                </article>
              ))}
            </div>
          )}
          {overview && tab === 1 && (
            <div className="sheet">
              <h2>记忆事件</h2>
              <p>最多显示最近 100 条记录</p>
              {overview.events.map((e) => (
                <article className="event" key={e.id}>
                  <strong>
                    {labels[e.event_type] ?? e.event_type} · {labels[e.dedupe_key] ?? "记忆"}
                  </strong>
                  <p>
                    {date(e.created_at)}　{e.actor_type === "admin" ? "管理员" : "系统"}
                  </p>
                </article>
              ))}
              {!overview.events.length && <p>尚无记忆事件。</p>}
            </div>
          )}
          {overview && tab === 2 && (
            <>
              <div className="sheet">
                <select
                  aria-label="选择会话"
                  value={filter}
                  onChange={(e) => {
                    setFilter(e.target.value);
                    setSnapshot(undefined);
                  }}
                  disabled={busy}
                >
                  <option value="">全部会话 · 最近 100 次请求</option>
                  {Array.from(sessions).map(([key, title]) => (
                    <option key={key} value={key}>
                      {title} · {key.slice(0, 6)}
                    </option>
                  ))}
                </select>
                {!traces.length && <p>暂无上下文快照。</p>}
                <nav>
                  {traces
                    .filter((t) => !filter || filter === t.conversation_id)
                    .map((t) => (
                      <button
                        key={t.request_id}
                        className={snapshot?.request_id === t.request_id ? "selected" : ""}
                        disabled={busy}
                        onClick={() =>
                          void run(async () => {
                            setSnapshot(
                              await (
                                await request(
                                  base + "/traces/" + t.conversation_id + "/" + t.request_id,
                                )
                              ).json(),
                            );
                          })
                        }
                      >
                        <strong>{t.title}</strong>
                        <small>
                          {date(t.created_at)} · {t.tokens_used} / {t.token_budget} tokens{" "}
                          {t.truncated && "· 已裁剪"}
                        </small>
                      </button>
                    ))}
                </nav>
              </div>
              {snapshot && <TracePanel trace={snapshot} />}
            </>
          )}
        </section>
      </div>
    </main>
  );
}
