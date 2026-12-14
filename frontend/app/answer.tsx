import { useState } from "react";
import ReactMarkdown from "react-markdown";
import type { Message, Source } from "./api-client";
import { Icon, Logo } from "./graphics";

const notices: Record<string, string> = {
  context_truncated: "上下文超出预算，部分资料或历史已裁剪。",
  fallback_used: "主模型暂时不可用，本次回答使用了备用模型。",
  warning: "模型请求遇到问题，已自动重试。",
};

export function Answer({
  message,
  retry,
  pending,
  openSource,
}: {
  message: Message;
  retry?: () => void;
  pending: boolean;
  openSource: (source: Source) => void;
}) {
  const [copied, setCopied] = useState(false);
  const sources = message.metadata?.sources ?? [];
  const context = message.metadata?.context;
  const flags = new Set(context?.notices);
  if (context?.truncated) flags.add("context_truncated");
  const markdown = message.content.replace(/\[(\d+)\](?!\()/g, (match, n) =>
    sources[Number(n) - 1] ? match + "(#ref-" + n + ")" : match,
  );
  return (
    <article className="answer">
      <div className="author">
        <Logo />
        作品集助手
      </div>
      {!!message.steps?.length && (
        <details className="steps">
          <summary>{pending ? message.steps.at(-1) : "处理步骤 · " + message.steps.length}</summary>
          {message.steps.map((s, i) => (
            <div key={i}>{s}</div>
          ))}
        </details>
      )}
      {Array.from(flags).map(
        (flag) =>
          notices[flag] && (
            <div className="notice" key={flag}>
              {notices[flag]}
            </div>
          ),
      )}
      <div className="markdown">
        <ReactMarkdown
          components={{
            a: ({ href, children }) => {
              const index = Number(href?.match(/^#ref-(\d+)$/)?.[1]);
              const source = sources[index - 1];
              return source ? (
                <button
                  className="citation"
                  aria-label={"查看来源 " + index}
                  onClick={() => openSource(source)}
                >
                  {index}
                </button>
              ) : (
                <a href={href} target="_blank" rel="noreferrer">
                  {children}
                </a>
              );
            },
            img: () => null,
          }}
        >
          {markdown}
        </ReactMarkdown>
        {pending && <span className="pulse">•••</span>}
      </div>
      {!!sources.length && (
        <details className="sources">
          <summary>参考资料 · {sources.length}</summary>
          {sources.map((source, i) => (
            <button key={i} onClick={() => openSource(source)}>
              <Icon name="file" size={16} />
              <span>
                {i + 1}. {String(source.metadata.title || source.metadata.source || source.content)}
              </span>
              <Icon name="launch" size={14} />
            </button>
          ))}
        </details>
      )}
      {message.failure ? (
        <div className="notice" role="alert">
          {message.failure}
          {retry && (
            <button onClick={retry}>
              <Icon name="retry" size={15} />
              重试
            </button>
          )}
        </div>
      ) : (
        !pending && (
          <button
            className="plain"
            title={copied ? "已复制" : "复制回答"}
            aria-label="复制回答"
            onClick={async () => {
              try {
                await navigator.clipboard.writeText(message.content);
                setCopied(true);
                setTimeout(() => setCopied(false), 1800);
              } catch {
                window.alert("浏览器无法访问剪贴板，请手动选择文字复制。");
              }
            }}
          >
            <Icon name={copied ? "check" : "copy"} size={16} />
          </button>
        )
      )}
    </article>
  );
}
