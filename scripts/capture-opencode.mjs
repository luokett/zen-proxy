#!/usr/bin/env node
// Re-capture opencode's harness preamble + tool manifest from the locally
// installed CLI, so a CLI upgrade does not silently stale the fingerprint
// zen-proxy presents to the free tier.
//
// How: start a loopback mock of the inference endpoint, point an isolated
// opencode config (temp HOME/XDG, no credentials) at it, run one trivial
// agent turn, and record the first agent-shaped request's system prompt
// and tools. Writes agent-preamble.txt, agent-tools.json and
// agent-capture.json (version stamp auto-UA is bound by) into --out
// (default: repo root). Manual tool: run it after upgrading opencode,
// review the diff, commit.
//
// Usage: node scripts/capture-opencode.mjs [--out <dir>] [--model <id>]
import fs from "node:fs"
import os from "node:os"
import path from "node:path"
import http from "node:http"
import { execFileSync, spawn } from "node:child_process"
import { fileURLToPath, pathToFileURL } from "node:url"

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..")
const PREAMBLE_MARKER = "You are an AI agent running in OpenCode"

export function parseVersion(text) {
  return String(text ?? "").match(/(\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?)/)?.[1] ?? ""
}

export function findOpencode(env = process.env) {
  const explicit = env.ZEN_OPENCODE_BIN ?? env.OPENCODE_BIN
  if (explicit) return explicit
  const names = process.platform === "win32" ? ["opencode.exe", "opencode.cmd", "opencode"] : ["opencode"]
  const dirs = [...String(env.PATH ?? "").split(path.delimiter).filter(Boolean),
    path.join(os.homedir(), ".opencode", "bin"), path.join(os.homedir(), ".local", "bin")]
  for (const dir of dirs) {
    for (const name of names) {
      const candidate = path.join(dir, name)
      try {
        fs.accessSync(candidate, fs.constants.X_OK)
        return candidate
      } catch {}
    }
  }
  return null
}

function sseReply(res, model, responses) {
  res.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache" })
  if (responses) {
    const response = { id: "resp_capture", object: "response", created_at: Math.floor(Date.now() / 1000), status: "completed", model, output: [], usage: { input_tokens: 10, output_tokens: 1, total_tokens: 11 } }
    res.end(`event: response.completed\ndata: ${JSON.stringify({ type: "response.completed", response })}\n\n`)
  } else {
    const chunk = (delta, finish) => `data: ${JSON.stringify({ id: "chatcmpl-capture", object: "chat.completion.chunk", created: Math.floor(Date.now() / 1000), model, choices: [{ index: 0, delta, finish_reason: finish }] })}\n\n`
    res.end(chunk({ role: "assistant", content: "ok" }, null) + chunk({}, "stop") + "data: [DONE]\n\n")
  }
}

export async function capture({ bin = findOpencode(), model = "big-pickle", timeoutMs = 30000, env = process.env } = {}) {
  if (!bin) throw new Error("opencode binary not found (set OPENCODE_BIN or install opencode)")
  const version = parseVersion(execFileSync(bin, ["--version"], { encoding: "utf8", timeout: 5000, shell: process.platform === "win32" && /\.(cmd|bat)$/i.test(bin) }))
  if (!version) throw new Error(`could not read opencode version from ${bin}`)

  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "zen-capture-"))
  const dirs = Object.fromEntries(["home", "config", "data", "state", "cache", "proj"].map((d) => [d, path.join(tmp, d)]))
  for (const d of Object.values(dirs)) fs.mkdirSync(d, { recursive: true })

  let captured = null
  let notify = null
  const server = http.createServer((req, res) => {
    const chunks = []
    req.on("data", (c) => chunks.push(c))
    req.on("end", () => {
      let body = null
      try { body = JSON.parse(Buffer.concat(chunks).toString("utf8")) } catch {}
      const sys = body?.messages?.find((m) => m?.role === "system")?.content ?? body?.instructions ?? ""
      const tools = Array.isArray(body?.tools) ? body.tools : []
      if (!captured && typeof sys === "string" && sys.startsWith(PREAMBLE_MARKER) && tools.length) {
        captured = { preamble: sys, tools }
        notify?.()
      }
      sseReply(res, typeof body?.model === "string" ? body.model : model, String(req.url).includes("/responses"))
    })
  })

  let child = null
  let stderr = ""
  try {
    const port = await new Promise((resolve, reject) => {
      server.once("error", reject)
      server.listen(0, "127.0.0.1", () => resolve(server.address().port))
    })
    fs.writeFileSync(path.join(dirs.config, "opencode.json"), JSON.stringify({
      model: `opencode/${model}`,
      update: "disable",
      providers: { opencode: { settings: { baseURL: `http://127.0.0.1:${port}/inference/openai/v1` } } },
    }, null, 2))
    const childEnv = {
      ...env, HOME: dirs.home, XDG_DATA_HOME: dirs.data, XDG_STATE_HOME: dirs.state,
      XDG_CACHE_HOME: dirs.cache, OPENCODE_CONFIG_DIR: dirs.config,
      OPENCODE_DISABLE_AUTOUPDATE: "1", OPENCODE_DISABLE_MODELS_FETCH: "1",
      OPENCODE_DISABLE_FILEWATCHER: "1", NO_COLOR: "1", TERM: "dumb",
    }
    for (const k of ["OPENCODE_API_KEY", "OPENCODE_PASSWORD", "OPENCODE_SERVER_PASSWORD", "ZEN_KEY", "PROXY_KEY"]) delete childEnv[k]
    child = spawn(bin, ["run", "--standalone", "-m", `opencode/${model}`, "hello"], {
      cwd: dirs.proj, env: childEnv, stdio: ["ignore", "pipe", "pipe"],
      shell: process.platform === "win32" && /\.(cmd|bat)$/i.test(bin),
    })
    child.stdout.on("data", () => {})
    child.stderr.on("data", (d) => { if (stderr.length < 4000) stderr += d })
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error(`capture timed out after ${timeoutMs}ms${stderr ? ` — ${stderr.trim().slice(0, 500)}` : ""}`)), timeoutMs)
      notify = () => { clearTimeout(timer); resolve() }
      child.once("error", (e) => { clearTimeout(timer); reject(e) })
      child.once("exit", (code) => {
        clearTimeout(timer)
        if (captured) resolve()
        else reject(new Error(`opencode exited (${code}) before an agent request${stderr ? ` — ${stderr.trim().slice(0, 500)}` : ""}`))
      })
    })
    if (!captured) throw new Error("opencode sent no agent-shaped request")
    return { version, ...captured }
  } finally {
    server.close()
    if (child && child.exitCode === null) {
      child.kill("SIGTERM")
      await new Promise((r) => setTimeout(r, 250))
      if (child.exitCode === null) child.kill("SIGKILL")
    }
    fs.rmSync(tmp, { recursive: true, force: true })
  }
}

async function main() {
  const args = process.argv.slice(2)
  let outDir = REPO_ROOT
  let model = process.env.OPENCODE_CAPTURE_MODEL || "big-pickle"
  for (let i = 0; i < args.length; i++) {
    if (args[i] === "--out") outDir = path.resolve(args[++i] ?? "")
    else if (args[i] === "--model") model = args[++i] ?? ""
    else if (args[i] === "--help" || args[i] === "-h") { console.log("usage: node scripts/capture-opencode.mjs [--out <dir>] [--model <id>]"); return }
    else { console.error(`unknown argument: ${args[i]}`); process.exitCode = 2; return }
  }
  const bin = findOpencode()
  if (!bin) throw new Error("opencode binary not found (set OPENCODE_BIN or install opencode)")
  console.log(`capturing harness from ${bin} …`)
  const got = await capture({ bin, model })
  fs.mkdirSync(outDir, { recursive: true })
  fs.writeFileSync(path.join(outDir, "agent-preamble.txt"), got.preamble)
  fs.writeFileSync(path.join(outDir, "agent-tools.json"), JSON.stringify(got.tools, null, 2) + "\n")
  fs.writeFileSync(path.join(outDir, "agent-capture.json"),
    JSON.stringify({ version: got.version, capturedAt: new Date().toISOString() }, null, 2) + "\n")
  console.log(`opencode v${got.version}: ${got.tools.length} tools, ${got.preamble.length} preamble chars → ${outDir}`)
}

if (process.argv[1] && pathToFileURL(path.resolve(process.argv[1])).href === import.meta.url) {
  main().catch((err) => { console.error(`capture-opencode: ${err?.message ?? err}`); process.exit(1) })
}
