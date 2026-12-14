export type Source = { id: number; content: string; metadata: { title?: string; source?: string } };
export type Usage = { truncated?: boolean; notices?: string[] };
export type Message = {
  id: string;
  role: string;
  content: string;
  client_message_id?: string;
  metadata?: { sources?: Source[]; context?: Usage };
  steps?: string[];
  failure?: string;
};
export type Conversation = { id: string; title: string };
type Payload = {
  token?: string;
  message?: string;
  sources?: Source[];
  answer?: string;
  error?: string;
  context?: Usage;
  assistant_message_id?: string;
};

export class ApiError extends Error {
  constructor(public status: number) {
    super("HTTP " + status);
  }
}

export async function request(path: string, method = "GET", data?: object, signal?: AbortSignal) {
  const response = await fetch("/api/" + path, {
    method,
    signal,
    cache: "no-store",
    ...(data && { headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) }),
  });
  if (!response.ok) throw new ApiError(response.status);
  return response;
}

export async function ask(
  id: string,
  message: Message,
  signal: AbortSignal,
  receive: (event: string, data: Payload) => void,
) {
  const res = await request(
    "conversations/" + id + "/ask/stream",
    "POST",
    {
      question: message.content,
      client_message_id: message.client_message_id,
    },
    signal,
  );
  if (!res.body) throw new Error("没有收到回答");
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  try {
    while (true) {
      const { value, done } = await reader.read();
      buffer += value ?? "";
      const blocks = buffer.split(/\r?\n\r?\n/);
      buffer = blocks.pop() ?? "";
      if (done && buffer) blocks.push(buffer);
      for (const block of blocks) {
        const lines = block.split(/\r?\n/);
        const event = lines
          .find((line) => line.startsWith("event:"))
          ?.slice(6)
          .trim();
        const data = lines
          .filter((line) => line.startsWith("data:"))
          .map((line) => line.slice(5))
          .join("\n");
        if (!event || !data) continue;
        const payload: Payload = JSON.parse(data);
        if (event === "error") throw new ApiError(payload.error?.includes("预算") ? 422 : 503);
        receive(event, payload);
        if (event === "done") return;
      }
      if (done) throw new Error("连接中断");
    }
  } finally {
    await reader.cancel().catch(() => {});
  }
}
