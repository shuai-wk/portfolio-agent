"use client";

import { useEffect, useRef, useState } from "react";
import { ApiError, ask, request, type Conversation, type Message, type Source } from "./api-client";
import { Icon, Logo, Mascot } from "./graphics";
import { Answer } from "./answer";

const prompts = [
  ["folder", "项目作品", "有哪些代表性的项目？"],
  ["layers", "技术能力", "最擅长哪些技术栈？"],
  ["case", "实习经历", "实习期间解决过哪些问题？"],
] as const;
const storageKey = "portfolio.current";
function remember(id?: string) {
  try {
    if (id) localStorage.setItem(storageKey, id);
    else localStorage.removeItem(storageKey);
  } catch {
    // The sidebar still works when browser storage is disabled.
  }
}

function lastConversation() {
  try {
    return localStorage.getItem(storageKey);
  } catch {
    return null;
  }
}

function failed(text: string): Message {
  return { id: "failed", role: "assistant", content: "", failure: text };
}
function problem(error: unknown) {
  if (error instanceof ApiError) {
    if (error.status === 422) return "问题超出上下文预算，请缩短后重新发送。";
    if (error.status === 409) return "这条消息正在处理中，请稍后再试。";
    if (error.status === 404) return "会话已失效，请新建对话。";
    if (error.status === 503) return "模型暂时不可用，请稍后重试。";
  }
  return "连接中断，请检查网络后重试。";
}

export default function Chat() {
  const [list, setList] = useState<Conversation[]>([]);
  const [current, setCurrent] = useState<Conversation>();
  const [messages, setMessages] = useState<Message[]>([]);
  const [status, setStatus] = useState<"loading" | "offline" | "ready" | "busy">("loading");
  const [text, setText] = useState("");
  const [query, setQuery] = useState("");
  const [collapsed, setCollapsed] = useState(false);
  const [drawer, setDrawer] = useState(false);
  const [source, setSource] = useState<Source>();
  const help = useRef<HTMLDialogElement>(null);
  const reference = useRef<HTMLDialogElement>(null);
  const input = useRef<HTMLTextAreaElement>(null);
  const scroll = useRef<HTMLDivElement>(null);
  const follow = useRef(true);
  const active = useRef<AbortController | null>(null);
  const ready = status === "ready";
  const busy = status === "busy";
  const filtered = list.filter((c) => c.title.toLowerCase().includes(query.trim().toLowerCase()));

  async function load(selected?: Conversation) {
    active.current?.abort();
    const controller = new AbortController();
    active.current = controller;
    const signal = controller.signal;
    setStatus("loading");
    setDrawer(false);
    setMessages([]);
    setCurrent(selected);
    follow.current = true;
    try {
      let next = selected;
      if (!next) {
        const rows: Conversation[] = await (
          await request("conversations", "GET", undefined, signal)
        ).json();
        if (signal.aborted) return;
        setList(rows);
        const last = lastConversation();
        next = rows.find((row) => row.id === last);
        setCurrent(next);
      }
      if (next) {
        const rows: Message[] = await (
          await request("conversations/" + next.id + "/messages", "GET", undefined, signal)
        ).json();
        if (signal.aborted) return;
        if (rows.at(-1)?.role === "user") rows.push(failed("上次回答未完成。"));
        setMessages(rows);
        remember(next.id);
      }
      setStatus("ready");
    } catch {
      if (!signal.aborted) setStatus("offline");
    }
  }

  useEffect(() => {
    const timer = setTimeout(() => void load(), 0);
    return () => {
      clearTimeout(timer);
      active.current?.abort();
    };
  }, []);
  useEffect(() => {
    const el = scroll.current;
    if (el && follow.current) el.scrollTop = el.scrollHeight;
  }, [messages]);

  function start() {
    active.current?.abort();
    remember();
    setDrawer(false);
    setQuery("");
    setText("");
    setMessages([]);
    setCurrent(undefined);
    if (status !== "ready") void load();
    input.current?.focus();
  }

  async function send(question: string, retry = false) {
    if (!ready || !question.trim() || question.length > 4000) return;
    const controller = new AbortController();
    active.current = controller;
    const key = crypto.randomUUID?.() ?? crypto.getRandomValues(new Uint32Array(4)).join("-");
    const user: Message = retry
      ? messages[messages.length - 2]
      : {
          id: key,
          role: "user",
          content: question.trim(),
          client_message_id: key,
        };
    const history = retry ? messages.slice(0, -2) : messages;
    const answer: Message = {
      id: "pending",
      role: "assistant",
      content: "",
      steps: [],
      metadata: {},
    };
    const render = () => setMessages([...history, user, { ...answer }]);
    setStatus("busy");
    if (!retry) setText("");
    follow.current = true;
    render();
    try {
      const chat: Conversation =
        current ??
        (await (
          await request(
            "conversations",
            "POST",
            { title: Array.from(user.content).slice(0, 36).join("") },
            controller.signal,
          )
        ).json());
      if (controller.signal.aborted) throw new Error();
      setCurrent(chat);
      setList((prev) => [chat, ...prev.filter((c) => c.id !== chat.id)]);
      remember(chat.id);
      await ask(chat.id, user, controller.signal, (event, data) => {
        if (event === "step" && data.message) answer.steps = [...answer.steps!, data.message];
        if (event === "token") answer.content += data.token ?? "";
        if (data.sources) answer.metadata = { ...answer.metadata, sources: data.sources };
        if (["warning", "context_truncated", "fallback_used"].includes(event)) {
          const notices = [...(answer.metadata?.context?.notices ?? []), event];
          answer.metadata = { ...answer.metadata, context: { notices } };
        }
        if (event === "done") {
          answer.id = data.assistant_message_id ?? key + "-reply";
          answer.content = data.answer ?? answer.content;
          if (data.context) answer.metadata = { ...answer.metadata, context: data.context };
        }
        render();
      });
    } catch (err) {
      answer.failure = controller.signal.aborted ? "已停止生成。" : problem(err);
      answer.id = key + "-failed";
      render();
    } finally {
      setStatus("ready");
    }
  }

  return (
    <div className={"shell " + (collapsed ? "compact " : "") + (drawer ? "drawer" : "")}>
      {drawer && (
        <button aria-label="关闭侧栏" className="scrim" onClick={() => setDrawer(false)} />
      )}
      <aside className="sidebar">
        <div className="brand">
          <Logo />
          Portfolio Agent
          <button
            className="plain"
            title="收起侧栏"
            aria-label="收起侧栏"
            onClick={() => {
              if (drawer) setDrawer(false);
              else setCollapsed(true);
            }}
          >
            <Icon name="panel" />
          </button>
        </div>
        <button className="primary" onClick={start} disabled={busy || status === "loading"}>
          <Icon name="new" />
          新建对话
        </button>
        <label className="search">
          <Icon name="search" size={17} />
          <input placeholder="搜索对话" value={query} onChange={(e) => setQuery(e.target.value)} />
        </label>
        <h2>最近对话</h2>
        <nav>
          {filtered.map((c) => (
            <button
              className={current?.id === c.id ? "selected" : ""}
              key={c.id}
              disabled={busy}
              onClick={() => void load(c)}
            >
              <Icon name="chat" size={17} />
              <span>{c.title}</span>
            </button>
          ))}
          {!filtered.length && (
            <p>{query ? "没有匹配的对话" : status === "loading" ? "正在加载…" : "暂无历史对话"}</p>
          )}
        </nav>
        <button className="identity" onClick={() => help.current?.showModal()}>
          <span>
            <Icon name="user" size={20} />
          </span>
          匿名访客
          <Icon name="lock" size={15} />
        </button>
      </aside>

      <main className="chat">
        <header>
          <button
            className="plain open"
            aria-label="展开侧栏"
            onClick={() => {
              if (window.matchMedia("(max-width: 760px)").matches) setDrawer(true);
              else setCollapsed(false);
            }}
          >
            <Icon name="panel" size={20} />
          </button>
          <h1>{current?.title ?? "新对话"}</h1>
          <span className={"state " + status}>
            {status === "offline" ? "连接失败" : status === "loading" ? "连接中" : "助手在线"}
          </span>
          <button className="guide" onClick={() => help.current?.showModal()}>
            <Icon name="info" size={17} />
            使用说明
          </button>
        </header>
        <div
          className="scroll"
          ref={scroll}
          onScroll={(e) => {
            const el = e.currentTarget;
            follow.current = el.scrollHeight - el.scrollTop - el.clientHeight < 90;
          }}
        >
          {status === "offline" ? (
            <div className="empty">
              暂时无法读取会话。
              <button className="secondary" onClick={() => void load(current)}>
                重新连接
              </button>
            </div>
          ) : status === "loading" ? (
            <div className="empty">正在加载对话…</div>
          ) : messages.length ? (
            <section className="thread wrap">
              {messages.map((m, i) =>
                m.role === "user" ? (
                  <div className="question" key={m.id}>
                    {m.content}
                  </div>
                ) : (
                  <Answer
                    key={m.id}
                    message={m}
                    pending={busy && i === messages.length - 1}
                    openSource={(item) => {
                      setSource(item);
                      reference.current?.showModal();
                    }}
                    retry={
                      ready && i === messages.length - 1 && m.failure
                        ? () => void send(messages[i - 1].content, true)
                        : undefined
                    }
                  />
                ),
              )}
            </section>
          ) : (
            <section className="welcome wrap">
              <Mascot />
              <h2>
                你好，我是<span>作品集助手</span>
              </h2>
              <p>我会根据真实的作品集资料，帮你了解作者的项目、技能和经历。</p>
              <div className="prompts">
                {prompts.map(([icon, title, prompt]) => (
                  <button key={icon} onClick={() => void send(prompt)}>
                    <span className={icon}>
                      <Icon name={icon} size={21} />
                    </span>
                    <Icon name="launch" size={17} />
                    <strong>{title}</strong>
                    <small>{prompt}</small>
                  </button>
                ))}
              </div>
            </section>
          )}
        </div>
        <footer className="wrap">
          <form
            onSubmit={(e) => {
              e.preventDefault();
              void send(text);
            }}
          >
            <textarea
              ref={input}
              rows={1}
              value={text}
              aria-label="输入问题"
              placeholder="关于这份作品集，你想了解什么？"
              onChange={(e) => setText(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                  e.preventDefault();
                  void send(text);
                }
              }}
            />
            <div className="controls">
              <span className="model">
                <Icon name="bolt" size={15} />
                DeepSeek Flash
              </span>
              <small className={text.length > 4000 ? "danger" : ""}>
                {text.length > 3600 ? text.length + " / 4000" : "Shift + Enter 换行"}
              </small>
              {busy ? (
                <button
                  key="stop"
                  type="button"
                  aria-label="停止生成"
                  onClick={() => active.current?.abort()}
                >
                  <Icon name="stop" size={19} />
                </button>
              ) : (
                <button
                  key="send"
                  type="submit"
                  aria-label="发送"
                  disabled={!ready || !text.trim() || text.length > 4000}
                >
                  <Icon name="send" size={22} />
                </button>
              )}
            </div>
          </form>
          <p>回答由 AI 生成，请以引用资料为准</p>
        </footer>
      </main>
      <dialog ref={help}>
        <button className="plain" aria-label="关闭" onClick={() => help.current?.close()}>
          <Icon name="close" />
        </button>
        <h2>使用说明</h2>
        <p>
          选择一个话题，或直接输入问题。按 Enter 发送，按 Shift + Enter
          换行。点击回答里的数字可以查看原文。
        </p>
        <h3>会话与隐私</h3>
        <p>
          使用浏览器 Cookie 识别匿名访客。新建对话会保留已有会话和长期偏好。清除 Cookie
          或更换浏览器后，当前身份不会自动恢复。
        </p>
        <p>
          对话会发送给模型服务。系统可能保存你明确表达的职业背景和回答偏好，管理员可查看和管理记忆与上下文。请勿提交敏感信息。
        </p>
      </dialog>
      <dialog ref={reference}>
        <button className="plain" aria-label="关闭" onClick={() => reference.current?.close()}>
          <Icon name="close" />
        </button>
        <h2>{String(source?.metadata.title || source?.metadata.source || "参考资料")}</h2>
        <p>{source?.content}</p>
      </dialog>
    </div>
  );
}
