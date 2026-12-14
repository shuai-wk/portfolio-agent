import { NextRequest } from "next/server";

const id = "[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}";
const visitor = "admin/visitors/" + id;
const allowed = [
  /^(GET|POST) conversations$/,
  new RegExp("^GET conversations/" + id + "/messages$"),
  new RegExp("^POST conversations/" + id + "/ask/stream$"),
  /^(POST|DELETE) admin\/session$/,
  /^GET admin\/visitors$/,
  new RegExp("^GET " + visitor + "(/traces/" + id + "/" + id + ")?$"),
  new RegExp("^(PATCH|DELETE) " + visitor + "/memories/" + id + "$"),
  new RegExp("^DELETE " + visitor + "/memories$"),
];

async function proxy(req: NextRequest, ctx: { params: Promise<{ path: string[] }> }) {
  const path = (await ctx.params).path.join("/");
  if (!allowed.some((pattern) => pattern.test(req.method + " " + path))) {
    return new Response(null, { status: 404 });
  }
  const origin = req.headers.get("origin");
  if (req.method !== "GET" && origin && URL.parse(origin)?.host !== req.headers.get("host")) {
    return new Response(null, { status: 403 });
  }
  const headers = new Headers();
  const name = path.startsWith("admin/") ? "portfolio_admin" : "portfolio_visitor";
  const cookie = req.cookies.get(name);
  if (cookie) headers.set("Cookie", name + "=" + encodeURIComponent(cookie.value));
  const key = process.env.BACKEND_API_KEY;
  if (key) headers.set("Authorization", "Bearer " + key);
  let body;
  if (req.method === "POST" || req.method === "PATCH") {
    if (req.headers.get("content-type")?.split(";")[0] !== "application/json") {
      return new Response(null, { status: 415 });
    }
    headers.set("Content-Type", "application/json");
    body = await req.text();
  }
  const base = process.env.BACKEND_URL ?? "http://localhost:8000";
  try {
    const res = await fetch(base + "/api/" + path, {
      method: req.method,
      headers,
      body,
      cache: "no-store",
      redirect: "error",
      signal: req.signal,
    });
    const outgoing = new Headers({
      "Cache-Control": "private, no-store",
      "X-Accel-Buffering": "no",
      "Content-Type": res.headers.get("content-type") ?? "application/json",
    });
    for (const item of res.headers.getSetCookie()) {
      if (item.startsWith(name + "=")) outgoing.append("Set-Cookie", item);
    }
    return new Response(res.body, { status: res.status, headers: outgoing });
  } catch {
    return new Response(null, { status: 502 });
  }
}

export { proxy as GET, proxy as POST, proxy as PATCH, proxy as DELETE };
