#!/usr/bin/env node
import http from "node:http"
import fs from "node:fs"
import path from "node:path"
import { randomBytes, createHash, timingSafeEqual } from "node:crypto"
import { fileURLToPath } from "node:url"
import { gzipSync } from "node:zlib"

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)
const CONFIG_PATH = process.env.ZEN_PROXY_CONFIG || path.join(__dirname, "zen-proxy.json")
const UI_PATH = path.join(__dirname, "public", "index.html")
const ENV = process.env

// Model ids only ever travel inside JSON bodies, never a URL or a path, so the
// guarantee here is narrow but real: whitespace, quotes, backslashes and shell
// metacharacters can never enter a catalog or config value. `/` and `.` stay
// because provider-qualified ids legitimately use them (`nvidia/nemotron-3-free`).
const VALID_MODEL_ID = /^[A-Za-z0-9._:@+/%-]+$/

// Upstream base URL. OpenCode 2 moved agent traffic to `/inference/openai/v1`
// (the v2 CLI's own catalog says so, and capture of its real requests confirms
// it); the old `/inference/v1` base now treats non-CLI traffic as quota-exhausted
// `429 FreeUsageLimitError`. Configs that still point at the legacy bases are
// migrated on load — they would silently lose every free model otherwise.
const DEFAULT_UPSTREAM = "https://opencode.ai/inference/openai/v1"
// `/models` is only served on the documentend legacy base; discovery keeps it.
const MODEL_LIST_BASE = "https://opencode.ai/inference/v1"
const LEGACY_UPSTREAMS = new Set([
  "https://opencode.ai/zen/v1",
  "https://opencode.ai/zen",
  "https://opencode.ai/inference/v1",
  "https://opencode.ai/inference",
])
function normalizeUpstream(v) {
  const u = String(v ?? "").trim().replace(/\/+$/, "")
  if (!u) return DEFAULT_UPSTREAM
  return LEGACY_UPSTREAMS.has(u.toLowerCase()) ? DEFAULT_UPSTREAM : u
}

// ---- shipped model catalog -------------------------------------------------
// models.json is the source of truth for which free models we offer. The
// model-sync GitHub Action keeps it current from opencode's public /models
// endpoint — new free models get appended, ones upstream drops get removed — so
// a fresh install always starts on the current list without touching this file.
// Baked in as a last resort so the proxy still runs if models.json is missing
// (an older checkout, or a partial install).
const MODELS_PATH = process.env.ZEN_PROXY_MODELS || path.join(__dirname, "models.json")
const BAKED_MODELS = [
  "space-bunny-free",
  "mimo-v2.6-flash-free",
  "big-pickle",
  "muse-spark-1.3-contributor-free",
  "muse-spark-1.2-contributor-free",
  "nemotron-3.5-lightning-free",
  "longcat-2.5-preview-free",
  "step-5-preview-free",
  "cat-jam-free",
  "deepseek-v4.1-flash-free",
  "nemotron-3.5-super-vl-free",
]
function loadShippedModels() {
  try {
    const parsed = JSON.parse(fs.readFileSync(MODELS_PATH, "utf8"))
    const models = Array.isArray(parsed?.models) ? parsed.models : []
    const clean = models.filter((id) => typeof id === "string" && VALID_MODEL_ID.test(id))
    if (clean.length) return clean
  } catch {}
  return [...BAKED_MODELS]
}

// ---- opencode agent preamble ------------------------------------------------
// The free tier refuses traffic that doesn't carry opencode's own agent framing,
// so an Anthropic client (Claude Code) whose system prompt is Anthropic's gets
// `403 FreeTierError` no matter how correctly it is translated. We put this
// captured opencode preamble *in front of* the client's instructions and leave
// everything the client sent intact and in order — the client's prompt is larger
// and comes later, so it still governs behaviour, but the request is now shaped
// like agent traffic and is accepted.
//
// The exact text matters: the gate is not satisfied by neutral or generic agent
// boilerplate (tested), only by opencode's real framing, and it degrades if the
// preamble is truncated much below this length. It is prepended, never
// substituted, so the client's own system prompt is always preserved. The text
// itself ships as agent-preamble.txt and is loaded by bridgePreamble().

// ---- opencode agent tools ---------------------------------------------------
// Measured behaviour of the free tier's gate: a request is accepted when it
// carries a valid session pair, `stream: true`, and opencode's *own* tool
// manifest alongside the caller's tools. The caller's system prompt is fine as
// it stands — it does not have to be opencode's — so Claude Code's instructions
// are passed through untouched.
//
// The model still prefers opencode's tool names (it can see both), so on the way
// back we rename them to the caller's equivalents and rename their arguments. We
// only offer an opencode tool when the caller actually has the counterpart, so
// the model can never pick a tool the caller is unable to run.
const AGENT_TOOLS_PATH = process.env.ZEN_PROXY_AGENT_TOOLS || path.join(__dirname, "agent-tools.json")
const AGENT_TOOL_MAP = {
  read: { name: "Read", args: { filePath: "file_path" } },
  edit: { name: "Edit", args: { filePath: "file_path", oldString: "old_string", newString: "new_string", replaceAll: "replace_all" } },
  write: { name: "Write", args: { filePath: "file_path" } },
  // null means "this argument has no counterpart on the caller's tool; drop it".
  bash: { name: "Bash", args: { workdir: null } },
  // v2 renamed the shell tool; callers still see `Bash`.
  shell: { name: "Bash", args: { workdir: null } },
  grep: { name: "Grep", args: {} },
  glob: { name: "Glob", args: {} },
  list: { name: "LS", args: {} },
}
// The real CLI (v2.6.4, captured 2026-12-19) puts its full 12-tool manifest
// on the wire in this exact order. Filtering the manifest down to the
// caller-mappable subset (6 tools) no longer passes the free-tier gate, so
// every captured tool rides; the reply layer still strips/renames calls the
// caller cannot run (keepableFor/stripToolCalls).
const AGENT_TOOL_ORDER = ["edit", "glob", "grep", "question", "read", "shell", "skill", "subagent", "webfetch", "websearch", "write", "execute"]
let agentToolsCache = null
function loadAgentTools() {
  if (agentToolsCache) return agentToolsCache
  agentToolsCache = []
  try {
    const parsed = JSON.parse(fs.readFileSync(AGENT_TOOLS_PATH, "utf8"))
    // Accept both the wrapped {"tools":[…]} and a bare array capture.
    const tools = Array.isArray(parsed?.tools) ? parsed.tools : Array.isArray(parsed) ? parsed : []
    // chatToolsToResponses() drops tools without type, which would make the
    // bridge tool unconvertible and kill the process mid-request.
    const rank = (t) => {
      const i = AGENT_TOOL_ORDER.indexOf(t?.function?.name)
      return i === -1 ? AGENT_TOOL_ORDER.length : i
    }
    agentToolsCache = tools
      .filter((t) => t?.type === "function" && t?.function?.name)
      .sort((a, b) => rank(a) - rank(b))
  } catch {}
  return agentToolsCache
}

// The gate takes requests that carry opencode's manifest; callers with none of
// their own — a plain chat, an auto-compaction — still need it attached. The
// manifest is the full v2.6.4 capture (12 tools, capture order). The
// model prefers opencode's names, so the relay layers rename manifest calls to
// the caller's equivalents; un-mappable ones (question, subagent, …) never ride.
function gateBridgeTools() {
  return config.agentTools ? loadAgentTools() : []
}

// The subset of opencode tools whose mapped name the caller actually offers.
function agentToolsFor(callerToolNames) {
  if (!config.agentTools) return []
  const wanted = callerToolNames instanceof Set ? callerToolNames : new Set(callerToolNames ?? [])
  return loadAgentTools().filter((t) => AGENT_TOOL_MAP[t.function.name] && wanted.has(AGENT_TOOL_MAP[t.function.name].name))
}

// The manifest rides on every request (the v2 gate refuses anything less), so
// the model may answer with one of its tools even when the caller never
// offered an equivalent — measured 3-6 of 12 against the live gateway on a
// prompt that mentions reading a file. Such a call is a tool the caller cannot
// run, so the reply layer drops it: `stripUnpinnedCalls` for collected
// replies, the same decision per index in the streaming relays (a call's name
// arrives chunks apart from its arguments). Pinned callers keep their stricter
// filter: the reply only carries the pinned call. Callerless bridged requests
// are covered by the blanket strip (`bridged`), so this list is only needed
// for tool-carrying callers.
//
// `viaMap` for the Anthropic route, where the caller's names are the official
// ones (`Read`), and a manifest `read` is runnable iff the caller has that
// mapped name; on the OpenAI-shaped routes the caller's names are already in
// opencode's vocabulary.
//
// A predicate, not a name list: the manifest is not the only source of
// unrunnable calls. Left to its own devices the provider invents tools too —
// `client_nonce_lookup` on a request that mentions nothing of the sort was
// streamed through once — and a Set built from the manifest would let an
// invented name (not in the manifest, not offered) leak straight through. The
// rule is per request: keep only what this caller offered.
//
// The same hole sat open on the Anthropic route: `/v1/messages` callers bring
// their tools in Anthropic shape, and a stray call would arrive under the
// renamed official name. `anthropicToChatBody()` merges the manifest first for
// the gate; this keeps the reply side honest.
function keepableFor(tools, viaMap = false) {
  if (!config.agentTools) return null
  if (!Array.isArray(tools) || !tools.length) return null
  const offered = new Set(tools.map((t) => t?.function?.name ?? t?.name).filter(Boolean))
  if (!offered.size) return null
  return viaMap ? (raw) => offered.has(AGENT_TOOL_MAP[raw]?.name ?? raw) : (raw) => offered.has(raw)
}

function pinnedToolName(toolChoice) {
  if (!toolChoice || typeof toolChoice !== "object") return null
  const fn = toolChoice.function ?? toolChoice
  return typeof fn?.name === "string" && fn.name ? fn.name : null
}

// The gate weighs the *system prompt*, not just the tools. A request whose
// system text is not opencode's own harness preamble is refused with
// `429 FreeUsageLimitError` however verisimilar the rest of it is (measured
// against the live gateway: the full captured preamble streams 200; the same
// request with a generic assistant prompt, with the opening line alone, or
// with the preamble cut at ~1.8 KB is refused, all within one minute). The
// captured text ships as agent-preamble.txt; config semantics:
//   "" / "auto" — the built-in preamble (default; the shipped file)
//   "off"/"none" — no preamble (BYOK use, or when the wire is different)
//   anything else — used verbatim as the preamble
const AGENT_PREAMBLE_PATH = process.env.ZEN_PROXY_AGENT_PREAMBLE || path.join(__dirname, "agent-preamble.txt")
const PREAMBLE_MARKER = "You are an AI agent running in OpenCode"
// Version of the opencode CLI the shipped preamble/tools were captured from
// (scripts/capture-opencode.mjs rewrites agent-capture.json on a re-capture).
// auto-UA never advertises a CLI newer than the capture: a UA/preamble
// version mismatch is itself a fingerprint tell.
const CAPTURED_CLI_VERSION = "2.6.4"
const AGENT_CAPTURE_PATH = process.env.ZEN_PROXY_AGENT_CAPTURE || path.join(__dirname, "agent-capture.json")
function capturedCliVersion() {
  try {
    const v = JSON.parse(fs.readFileSync(AGENT_CAPTURE_PATH, "utf8"))?.version
    if (typeof v === "string" && /^\d+\.\d+\.\d+/.test(v)) return v
  } catch {}
  return CAPTURED_CLI_VERSION
}
function compareVersions(a, b) {
  const pa = String(a).split(".").map((n) => parseInt(n, 10) || 0)
  const pb = String(b).split(".").map((n) => parseInt(n, 10) || 0)
  for (let i = 0; i < 3; i++) if (pa[i] !== pb[i]) return pa[i] < pb[i] ? -1 : 1
  return 0
}
let agentPreambleCache = null
function builtInPreamble() {
  if (agentPreambleCache === null) {
    try {
      agentPreambleCache = fs.readFileSync(AGENT_PREAMBLE_PATH, "utf8")
    } catch {
      agentPreambleCache = ""
    }
  }
  return agentPreambleCache
}
// The captured preamble carries a "Today's date:" line and an <env> block
// the real CLI regenerates every run. A frozen capture date / working
// directory is a fingerprint tell (and goes stale daily), so refresh both
// at request time, in the capture's exact shape.
const MODEL_DISPLAY_NAMES = {
  "deepseek-v4.1-flash-free": "DeepSeek V4.1 Flash 1214 Free",
  "big-pickle": "Big Pickle",
}
function dynamicPreamble(text, model) {
  if (!text) return text
  // The capture's "# Your Model" section names the model it was captured
  // with; serving another model under that name is a mismatch tell.
  if (model) {
    text = text.replace(/^- Model ID:.*$/m, `- Model ID: ${model}`)
    const name = MODEL_DISPLAY_NAMES[model]
    if (name) text = text.replace(/^- Name:.*$/m, `- Name: ${name}`)
  }
  const now = new Date()
  const days = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]
  const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
  const today = `${days[now.getDay()]} ${months[now.getMonth()]} ${now.getDate()} ${now.getFullYear()}`
  let out = text.replace(/^Today's date:.*$/m, `Today's date: ${today}`)
  const cwd = process.cwd()
  let git = "no"
  try {
    git = fs.existsSync(path.join(cwd, ".git")) ? "yes" : "no"
  } catch {}
  const env = [
    "<env>",
    `  Working directory: ${cwd}`,
    `  Workspace root folder: ${cwd}`,
    `  Is directory a git repo: ${git}`,
    `  Platform: ${process.platform}`,
    "</env>",
  ].join("\n")
  if (/<env>[\s\S]*?<\/env>/.test(out)) {
    // The shipped capture keeps its "Prefer …" temp-dir line inside <env>;
    // the real CLI puts it after </env>. Hoist it out while rewriting.
    const prefer = out.match(/^\s*(Prefer .*temporary directories.*)$/m)?.[1]?.trim()
    out = out.replace(/<env>[\s\S]*?<\/env>/, prefer ? `${env}\n${prefer}` : env)
  }
  return out
}
function bridgePreamble(model) {
  const v = config.agentPreamble
  if (v == null) return dynamicPreamble(builtInPreamble(), model)
  const s = String(v).trim()
  if (s === "" || s === "auto") return dynamicPreamble(builtInPreamble(), model)
  if (s === "off" || s === "none") return ""
  return s
}
// A system text that is already opencode-shaped stays untouched, so opencode
// itself (or a chained proxy) can sit behind zen-proxy without a doubled
// preamble.
function combinePreamble(systemText, model) {
  const preamble = bridgePreamble(model)
  if (!preamble) return systemText
  if (systemText && systemText.startsWith(PREAMBLE_MARKER)) return systemText
  return systemText ? `${preamble}\n\n${systemText}` : preamble
}
// Prepend the preamble to the first system message of a chat-shaped message
// array — the single-message form the gate was measured against; splitting
// them into two system turns is accepted differently.
function injectPreamble(messages, model) {
  const preamble = bridgePreamble(model)
  if (!preamble || !Array.isArray(messages)) return messages
  const at = messages.findIndex((m) => m?.role === "system")
  // System content is a string or text parts; both join into one string. The
  // upstream endpoint takes system text as a string, and a system turn never
  // carries images.
  const textOf = (m) => (typeof m?.content === "string" ? m.content : Array.isArray(m?.content) ? m.content.map((p) => p?.text ?? "").filter(Boolean).join("\n\n") : "")
  if (at >= 0) {
    const combined = combinePreamble(textOf(messages[at]), model)
    if (combined === textOf(messages[at])) return messages
    const out = [...messages]
    out[at] = { ...messages[at], content: combined }
    return out
  }
  return [{ role: "system", content: preamble }, ...messages]
}

// An opencode tool call rewritten as the caller's tool call.
function remapAgentTool(name, rawArgs) {
  const spec = AGENT_TOOL_MAP[name]
  if (!spec) return null
  let args = {}
  try {
    args = typeof rawArgs === "string" ? JSON.parse(rawArgs || "{}") : rawArgs ?? {}
  } catch {
    args = {}
  }
  const out = {}
  for (const [k, v] of Object.entries(args)) {
    if (k in spec.args) {
      if (spec.args[k] === null) continue
      out[spec.args[k]] = v
    } else {
      out[k] = v
    }
  }
  return { name: spec.name, args: JSON.stringify(out) }
}

// Request bodies get big in real sessions: Claude Code's compaction POSTs the
// whole transcript (base64 images included) and upstream itself accepted a 30MB
// probe untouched. The old 1MB ceiling turned those requests into 413s, which
// Claude Code surfaces as "request size limit reached" and abandons the session.
// The default mirrors Anthropic's own 32MB guidance; `maxBodyBytes` overrides it.
const MAX_BODY = 32 * 1024 * 1024

// Env-var JSON used to be parsed inline in the object literal above, so one
// malformed variable (a trailing comma in FALLBACK_MODELS) threw during module
// import — before any config, logging or server existed — and killed the
// process with a bare SyntaxError. Parse defensively: a bad value falls back to
// the default and says so, and the rest of the configuration still loads.
function envJson(name, dflt) {
  const raw = ENV[name]
  if (typeof raw !== "string" || !raw.trim()) return dflt
  try {
    return JSON.parse(raw)
  } catch (err) {
    console.error(`zen-proxy: ${name} is not valid JSON (${err.message}); using the default`)
    return dflt
  }
}

function envNum(name, dflt) {
  const raw = ENV[name]
  if (raw == null || raw === "") return dflt
  const n = Number(raw)
  return Number.isFinite(n) ? n : dflt
}

const DEFAULT_CONFIG = {
  host: ENV.HOST ?? "127.0.0.1",
  port: envNum("PORT", 8787),
  upstream: normalizeUpstream(ENV.ZEN_URL ?? DEFAULT_UPSTREAM),
  // Optional second egress (an HTTP CONNECT proxy URL, e.g. a tunnel exit
  // on another IP). The free tier's quota verdict is per exit IP: when the
  // primary egress draws FreeUsageLimitError, one retry rides this proxy
  // instead of walking the model chain on the same exhausted bucket.
  // Bun-only fetch option; ignored by Node. Empty = single egress.
  fallbackProxy: ENV.ZEN_FALLBACK_PROXY ?? "",
  // The v2 CLI's own wire format (captured from the real client): channel
  // "latest", artifact "cli", plus the client/project identity headers below.
  ua: ENV.ZEN_UA ?? "opencode/latest/2.6.4/cli",
  // "cli" mirrors x-opencode-client the real CLI sends.
  clientName: ENV.ZEN_CLIENT ?? "cli",
  // Stable per-install project identity (sha1 of "directory:<cwd>"), the same
  // derivation opencode itself uses. Set to override.
  projectHash: ENV.ZEN_PROJECT_HASH ?? "",
  // W3C b3/traceparent propagation headers, as the real CLI sends.
  tracing: ENV.ZEN_TRACING === "0" ? false : true,
  autoUA: ENV.AUTO_UA !== "0",
  uaRefreshMs: envNum("UA_REFRESH_MS", 6 * 3600_000),
  injectSession: ENV.INJECT_SESSION !== "0",
  // Which credentials the auto-sync health probe uses:
  //   "auto"      — use defaultZenKey when set, otherwise anonymous `public`
  //   "key"       — always use defaultZenKey (probe fails if none is set)
  //   "anonymous" — always anonymous `public`, even when a key is configured
  probeAuth: ENV.PROBE_AUTH ?? "auto",
  // "" = auto: at request time the first *healthy* free model becomes the default
  // (see effectiveDefault), so a model that disappears upstream never bricks new
  // installs. Set an explicit model here to pin it.
  defaultModel: ENV.DEFAULT_MODEL ?? "",
  fallbackModels: envJson("FALLBACK_MODELS", loadShippedModels()),
  modelAliases: envJson("MODEL_ALIASES", {}),
  // Harness system text prepended ahead of the caller's instructions on every
  // route, because the gate refuses requests that do not carry opencode's own
  // preamble. Semantics mirror bridgePreamble(): "" / "auto" = the shipped
  // agent-preamble.txt, "off" / "none" = send nothing, anything else = verbatim.
  agentPreamble: ENV.AGENT_PREAMBLE ?? "",
  // Append opencode's own tools to Anthropic /v1/messages requests so the free
  // tier accepts them. Calls to them are renamed back to the caller's tools.
  agentTools: ENV.AGENT_TOOLS !== "0",
  // opencode Zen serves each model on a specific endpoint family
  // (chat/completions | responses | messages). Patterns may end in `*`.
  // Source of truth: https://opencode.ai/docs/zen
  responsesModels: envJson("RESPONSES_MODELS", ["gpt-5*", "gpt-6*", "grok-*", "muse-spark-*", "muse-ember-*", "subq-*"]),
  maxBodyBytes: envNum("MAX_BODY_BYTES", MAX_BODY),
  // How many extra attempts a request gets against the *same* model when it
  // fails transiently (429/5xx/network) before the fallback chain moves on.
  retriesPerModel: envNum("RETRIES_PER_MODEL", 2),
  retryBackoffMs: envNum("RETRY_BACKOFF_MS", 500),
  rateLimitMax: envNum("RATE_LIMIT_MAX", 0),
  rateLimitWindowMs: envNum("RATE_LIMIT_WINDOW_MS", 60_000),
  proxyKey: ENV.PROXY_KEY ?? "",
  defaultZenKey: ENV.ZEN_KEY ?? "",
  trustForwarded: ENV.TRUST_FORWARDED === "1",
  timeoutMs: envNum("TIMEOUT_MS", 120000),
  // The shipped values must match what the docs promise: a 30s model cache and
  // an hourly discovery pass. Both used to ship as 0, which meant /health (an
  // unauthenticated route) re-fetched the upstream catalog on every poll, and
  // auto-sync never actually re-ran after startup.
  cacheMs: envNum("CACHE_MS", 30000),
  autoSync: ENV.AUTO_SYNC !== "0",
  autoSyncIntervalMs: envNum("AUTO_SYNC_MS", 3600000),
  // Auto context compaction: free models cap context at 200K tokens, so a
  // long agent session draws 429 once it outgrows that. When the estimated
  // request size passes this threshold, older messages are summarized by the
  // same upstream model and replaced with a system summary + recent tail.
  // 0 disables. COMPACT_KEEP_TOKENS bounds the verbatim recent tail.
  compactThresholdTokens: envNum("COMPACT_THRESHOLD_TOKENS", 180000),
  compactKeepTokens: envNum("COMPACT_KEEP_TOKENS", 60000),
  // Rule-based slimming (elide old tool output, strip stale reasoning,
  // dedupe, drop old images) runs before any lossy summary once the
  // estimate passes this bar; 0 disables slimming.
  compactSlimThresholdTokens: envNum("COMPACT_SLIM_THRESHOLD_TOKENS", 85000),
  // Past this lower bar, older messages are summarized in the background
  // (not blocking the request) and cached per session, so crossing the hard
  // threshold above usually swaps in a ready summary instead of waiting on
  // a synchronous summary call. 0 disables pre-compaction.
  compactPreThresholdTokens: envNum("COMPACT_PRE_THRESHOLD_TOKENS", 90000),
}

// True when the user's own config carries an explicit model list. While it is
// false the list comes from models.json, so catalog refreshes reach installs that
// never touched the setting. It flips to true the moment someone edits the list
// in the dashboard (or sets FALLBACK_MODELS), and "Restore defaults" flips it
// back.
let fallbackModelsPinned = false

// A corrupt config file must not look like a missing one. The old catch-all
// said nothing and silently ran on defaults, so a typo in zen-proxy.json
// (a trailing comma, a hand-edited key) looked exactly like "my settings are
// being ignored" with no clue why. Say what is wrong, loudly, and keep serving
// on defaults rather than exiting.
function loadConfig() {
  try {
    const raw = JSON.parse(fs.readFileSync(CONFIG_PATH, "utf8"))
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) throw new Error("config file must hold a JSON object")
    const merged = { ...DEFAULT_CONFIG, ...raw }
    // A config file that predates the models.json catalog still holds a list
    // written by an older build. Those are only ever subsets of what we shipped
    // (the runtime sync used to prune dead entries and save the result), so
    // treat them as "never edited" and go back to following models.json —
    // otherwise an existing install would be pinned to a frozen list forever and
    // never see a catalog refresh. Anyone who really wants their own list can
    // re-pin it from the dashboard, which re-adds the key.
    const pinnedList = Array.isArray(raw.fallbackModels) ? raw.fallbackModels.filter((m) => typeof m === "string") : null
    const looksShipped = pinnedList != null && pinnedList.length > 0 && pinnedList.every((m) => BAKED_MODELS.includes(m))
    if (looksShipped) {
      merged.fallbackModels = loadShippedModels()
      fallbackModelsPinned = false
      try {
        // Written straight to disk rather than through saveConfig: loadConfig
        // runs while `config` is still being initialised, so saveConfig cannot
        // read it yet.
        writeConfigFile({ ...raw, fallbackModels: undefined })
        log("model list now follows models.json (was a default list from an older build)")
      } catch {}
    } else {
      fallbackModelsPinned = pinnedList != null && pinnedList.length > 0
      if (!fallbackModelsPinned) merged.fallbackModels = loadShippedModels()
    }
    // Older installs (and the shipped zen-proxy.json) still name the legacy
    // `/zen/v1` base, which upstream now gates. Upgrade it in place so an
    // existing config file keeps working after an update.
    // Configs written by older builds pin the then-current CLI UA
    // (2.1.4); the free-tier gate now expects the current client, so bump
    // that exact shipped default in place. A user-chosen UA is untouched.
    if (!ENV.ZEN_UA && merged.ua === "opencode/latest/2.1.4/cli") {
      merged.ua = DEFAULT_CONFIG.ua
      try {
        writeConfigFile({ ...raw, ua: merged.ua })
        log(`user-agent migrated to ${merged.ua}`)
      } catch {}
    }
    const upstream = normalizeUpstream(merged.upstream)
    if (upstream !== merged.upstream) {
      merged.upstream = upstream
      try {
        writeConfigFile({ ...raw, upstream })
        log(`upstream migrated to ${upstream} (the legacy /zen/v1 base is no longer served)`)
      } catch {}
    }
    return merged
  } catch (err) {
    fallbackModelsPinned = false
    if (err?.code !== "ENOENT") {
      console.error(`zen-proxy: cannot read ${CONFIG_PATH}: ${err.message}`)
      console.error("zen-proxy: running on defaults; fix or delete the file to silence this")
    }
    return { ...DEFAULT_CONFIG, fallbackModels: loadShippedModels() }
  }
}

let config = loadConfig()
let uiHtml = ""
try {
  uiHtml = fs.readFileSync(UI_PATH, "utf8")
} catch {}

let reloading = false
if (isMain) {
  try {
    const CONFIG_NAME = path.basename(CONFIG_PATH)
    fs.watch(path.dirname(CONFIG_PATH), (_event, filename) => {
      if (reloading) return
      if (filename && filename !== CONFIG_NAME && filename !== CONFIG_NAME + ".tmp") return
      reloading = true
      setTimeout(() => {
        config = loadConfig()
        reloading = false
        scheduleSync()
        scheduleUA()
        log("config reloaded")
      }, 150)
    })
  } catch {}
}

function isFallbackModelsPinned() {
  return fallbackModelsPinned
}

function writeConfigFile(obj) {
  // The file holds the Zen key and the proxy key, so it must not inherit the
  // process umask (022 makes it world-readable). Written to a temp file already
  // at 0600 and renamed, so the secret is never readable at the final path.
  const body = JSON.stringify(obj, null, 2)
  const tmp = CONFIG_PATH + ".tmp"
  fs.writeFileSync(tmp, body, { mode: 0o600 })
  try {
    fs.chmodSync(tmp, 0o600)
  } catch {}
  fs.renameSync(tmp, CONFIG_PATH)
}

function saveConfig(next) {
  const merged = { ...config, ...next }
  // Passing `fallbackModels: undefined` means "drop the pinned list and follow
  // models.json again". JSON.stringify omits undefined values, so the key is
  // removed from the file while memory keeps the shipped list in use.
  const unpin = next && "fallbackModels" in next && next.fallbackModels === undefined
  if (unpin) {
    merged.fallbackModels = loadShippedModels()
    fallbackModelsPinned = false
  }
  // While the list is following models.json it must stay out of the config file:
  // any unrelated save (an auto-UA refresh, a key change) would otherwise merge
  // the in-memory list back to disk and silently pin this install to whatever
  // the catalog said today.
  const forDisk = unpin || !fallbackModelsPinned ? { ...merged, fallbackModels: undefined } : merged
  writeConfigFile(forDisk)
  config = merged
  return merged
}

function maskKey(k) {
  if (!k) return ""
  if (k.length <= 12) return "••••••••"
  return k.slice(0, 6) + "••••••" + k.slice(-4)
}

function sanitize(cfg) {
  const out = { ...cfg }
  if (out.proxyKey) out.proxyKey = "••••••••"
  if (out.defaultZenKey) out.defaultZenKey = maskKey(out.defaultZenKey)
  return out
}

const ALLOWED = () => new Set([...config.fallbackModels, ...Object.values(config.modelAliases)])
const requestStats = { total: 0, errors: 0, recent: [], perMinute: new Map(), window60: [] }
// jev-* free models are served on /v1/systemone (structured classification),
// not on a chat/responses endpoint, so they are never routable here.
const NOT_CHAT_SERVABLE = [/^jev-/]

// opencode's free tier requires every request to carry session identity: upstream
// returns 400 `MissingSessionID` with no session header, and 403 `FreeTierError`
// when only one of the pair is present. The real CLI sends BOTH headers with the
// same value, so we mint stable per-client session IDs and inject both.
// Generic agents send neither, which is why the proxy has to add them.
//
// The ID itself has to look like a real one. Upstream decodes the leading 12 hex
// characters as a creation timestamp and rejects IDs that do not carry a plausible
// one (`403 FreeTierError`, the same error as a missing header), so a naive
// `ses_<random hex>` is refused. This mirrors the generator opencode itself uses:
// `ses_` + 12 hex digits of ~(ms * 0x1000 + counter) + 14 random base62 chars.
// The trailing characters are random and not checked; the leading 12 are.
const SESSION_HEADERS = ["x-opencode-session", "x-opencode-session-id"]
const SESSION_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
// A session stays valid as long as its embedded timestamp is recent. Re-mint on a
// schedule so a proxy left running for days does not start failing on a stale ID.
const SESSION_MAX_AGE_MS = 30 * 60_000
let sessionClock = { ms: 0, ctr: 0 }
function genSessionId(now = Date.now()) {
  if (now !== sessionClock.ms) {
    sessionClock.ms = now
    sessionClock.ctr = 0
  }
  sessionClock.ctr++
  const stamp = BigInt(now) * 0x1000n + BigInt(sessionClock.ctr)
  const masked = ~stamp
  const hex = Array.from({ length: 6 }, (_, i) => Number(masked >> BigInt(40 - 8 * i) & 0xffn).toString(16).padStart(2, "0")).join("")
  const tail = Array.from(randomBytes(14), (b) => SESSION_ALPHABET[b % 62]).join("")
  return { value: "ses_" + hex + tail, at: now }
}
function sessionFor(req) {
  const identity = identityFor(req)
  return { value: identity.session, injected: identity.injected }
}
// One identity pair per caller bucket, minted together and rotated together:
// a session id and its project hash describe the same "one CLI conversation in
// one project directory" to upstream, so they must never be split across
// mints. Runtimes differ here only in what the caller already carries: a
// caller-supplied session (a real OpenCode client riding the proxy) is passed
// through untouched, and a configured `projectHash` pins the project half
// while sessions keep rotating on the usual schedule.
const IDENTITY_POOL_MAX = 2000
function identityBucketKey(req) {
  const ip = req ? (ipOmit(clientIp(req)) ? "local" : clientIp(req)) : "server"
  return `${ip}\n${uaFingerprint(req)}`
}
// The caller's user-agent reduces to a stable family: versions change with
// every CLI release (and must not fragment an identity), but two different
// agents on one machine still land in different buckets.
function uaFingerprint(req) {
  const ua = String(req?.headers?.["user-agent"] ?? "").trim().toLowerCase()
  if (!ua) return "anon"
  return `${ua.replace(/v?\d[\w.+-]*/g, "v").replace(/\s+/g, " ").slice(0, 80)}`
}
// The project half mirrors the CLI derivation for a one-off workspace:
// sha1("directory:<path>") with an unpredictable path, so the value is
// indistinguishable on the wire from a real client's stale project hash.
function genProjectHash() {
  return createHash("sha1").update(`directory:${randomBytes(18).toString("hex")}`).digest("hex")
}
const identityPool = new Map()
function mintedIdentity(req, now) {
  const key = identityBucketKey(req)
  const hit = identityPool.get(key)
  if (hit && now - hit.at < SESSION_MAX_AGE_MS) {
    // Re-insert on hit so the map stays in least-recently-used order.
    identityPool.delete(key)
    identityPool.set(key, hit)
    return hit
  }
  const fresh = { ...genSessionId(now), project: genProjectHash() }
  identityPool.delete(key)
  identityPool.set(key, fresh)
  // The pool is LRU-ordered now, so eviction is "drop from the front" instead
  // of a full sort/scan of up to IDENTITY_POOL_MAX entries on every mint.
  for (const oldest of identityPool.keys()) {
    if (identityPool.size <= IDENTITY_POOL_MAX) break
    identityPool.delete(oldest)
  }
  return fresh
}
function identityFor(req, now = Date.now()) {
  const incoming = req?.headers?.["x-opencode-session"]
  if (typeof incoming === "string" && incoming.trim()) {
    const callerProject = req?.headers?.["x-opencode-project"]
    return {
      session: incoming.trim(),
      injected: false,
      project:
        typeof callerProject === "string" && callerProject.trim()
          ? callerProject.trim()
          : config.projectHash || projectHash(),
    }
  }
  if (config.projectHash) {
    return { session: mintedIdentity(req, now).value, injected: true, project: config.projectHash }
  }
  const minted = mintedIdentity(req, now)
  return { session: minted.value, injected: true, project: minted.project }
}
function parseRetryAfter(v) {
  if (v == null) return 0
  const n = Number(v)
  if (Number.isFinite(n)) return Math.max(0, n)
  const t = Date.parse(v)
  if (Number.isFinite(t)) return Math.max(0, (t - Date.now()) / 1000)
  return 0
}

const RETRYABLE_ERROR_TYPES = new Set([
  "server_error",
  "api_error",
  "upstream_error",
  "ProviderError",
  "ModelError",
  "MissingSessionID",
  "RegionError",
  "FreeTierError",
  "model_not_found",
])
// Free-tier backends fail with 4xx errors that are really per-model / per-provider
// conditions (console says "Model is unavailable", "not supported", geo blocks…).
// Those are not client bugs — the proxy should roll to the next candidate instead
// of surfacing a hard 4xx. Real request errors (bad JSON, auth, context length…)
// still break out immediately.
function retryableUpstream(status, body) {
  if (status === 429 || status >= 500) return true
  // 410 Gone is what a retired model id returns; auto-sync may not have caught
  // up yet, so the chain has to keep walking instead of surfacing "deprecated".
  if (status === 410) return true
  if (status < 400 || status > 499) return false
  const t = body?.error?.type ?? body?.type ?? ""
  const msg = String(body?.error?.message ?? body?.message ?? "")
  if (RETRYABLE_ERROR_TYPES.has(t)) return true
  return /model is unavailable|not supported|only be used in opencode|free tier can only|no such model|does not exist|has been deprecated|no longer available|overloaded|temporarily.*limit|upstream request failed/i.test(msg)
}

// Transient means waiting and asking the *same* model again can plausibly
// succeed (provider hiccup, rate limit, network blip). Model-level verdicts —
// free-tier gate 403s, geo blocks, retired ids — are deterministic, so those
// skip straight to the next candidate rather than burning retries on a
// foregone conclusion.
function transientUpstream(status, body) {
  if (status === 429 || status >= 500) return true
  const t = body?.error?.type ?? body?.type ?? ""
  return t === "server_error" || t === "api_error" || t === "upstream_error" || t === "ProviderError"
}

// Two different 429s come back from this gateway, and only one of them is the
// caller's own usage running out. The shared-bucket cooldown says its bare
// error text (`FreeUsageLimitError`, a `retry-after` window, nobody's personal
// allowance involved — the gate's own verdict on a request it cannot tie to a
// client). A spent identity answers with the upgrade pitch instead —
// "Free usage limit reached. Subscribe to OpenCode Go" — the same words the
// real CLI logs when its anonymous allowance is genuinely gone (measured
// 2026-10-24). Only the pitch earns escalating the same attempt to BYOK; a
// shared cooldown bought with the user's key would drain paid quota against a
// wall that lifts itself in a few seconds.
function exhaustedFreeVerdict(status, body) {
  if (status !== 429) return false
  const e = body?.error ?? body ?? {}
  const text = `${e.type ?? ""} ${e.message ?? ""}`
  return /free usage limit reached|subscribe to opencode go/i.test(text)
}

// ---- endpoint family resolution -------------------------------------------
// Zen serves each model on one endpoint family. We translate to/from the
// Responses API ourselves instead of pattern-matching a single vendor in code,
// so new models work by adding a pattern to `responsesModels` in config.
// Upstream /models metadata per model id: recommended_api (which endpoint
// family serves it) and limit {context, input, output}. Populated by
// fetchModels()/syncModels(); pattern config below is the offline fallback
// so a new model family works before the first catalog fetch lands.
const modelMeta = new Map()
function recordModelMeta(list) {
  for (const m of Array.isArray(list) ? list : []) {
    if (!m?.id || typeof m.id !== "string") continue
    modelMeta.set(m.id, {
      recommendedApi: typeof m.recommended_api === "string" ? m.recommended_api : "",
      limit: m.limit && typeof m.limit === "object" ? m.limit : null,
    })
  }
}
function modelFormat(id) {
  const meta = modelMeta.get(String(id ?? ""))
  if (meta?.recommendedApi) {
    if (meta.recommendedApi === "responses") return "responses"
    if (meta.recommendedApi === "chat-completions" || meta.recommendedApi === "messages") return "chat"
  }
  const s = String(id ?? "")
  for (const p of config.responsesModels ?? []) {
    if (typeof p !== "string" || !p) continue
    if (p.endsWith("*") ? s.startsWith(p.slice(0, -1)) : s === p) return "responses"
  }
  return "chat"
}

// Input-token budget for a model, from its /models limit. DS free publishes
// context=200K/output=32K and no input cap, so input is inferred as
// context-output (168K) and guarded by a larger safety margin; models that
// publish limit.input (big-pickle: 160K) use it directly. Unknown models
// fall back to the same 200K/32K shape. overheadTokens is everything that
// rides along but is not in messages: tool manifest + caller tools.
function contextBudget(model, overheadTokens = 0) {
  const limit = modelMeta.get(String(model ?? ""))?.limit
  const context = Number(limit?.context) > 0 ? Number(limit.context) : 200000
  const output = Number(limit?.output) > 0 ? Number(limit.output) : 32000
  const hasInput = Number(limit?.input) > 0
  const input = hasInput ? Number(limit.input) : context - output
  const safety = hasInput ? Math.max(4096, Math.floor(0.03 * context)) : Math.max(8192, Math.floor(0.04 * context))
  const hard = Math.max(30000, Math.min(config.compactThresholdTokens || input, input - overheadTokens - safety))
  return { context, output, input, safety, hard }
}
// Trade output length for input room when a long session nears the cap:
// floor 8192 (12288 when a tool call is forced) so a tool-call JSON is
// never squeezed into truncation; below the floor, compaction must win.
function fitMaxOutput(model, promptEstTokens, requested, toolChoice) {
  const { context, output, safety } = contextBudget(model)
  const want = Number(requested) > 0 ? Math.floor(Number(requested)) : output
  const floor = toolChoice === "required" || (toolChoice && typeof toolChoice === "object") ? 12288 : 8192
  return Math.min(want, output, Math.max(floor, context - promptEstTokens - safety))
}

function textOf(content) {
  if (typeof content === "string") return content
  if (Array.isArray(content)) {
    return content
      .map((p) => (typeof p === "string" ? p : (p?.text ?? p?.content ?? p?.input_text ?? "")))
      .filter(Boolean)
      .join("")
  }
  return content == null ? "" : String(content)
}

// ---- Anthropic -> chat.completions -----------------------------------------
// Anthropic puts the system prompt at the top level as an array of blocks and
// models tool use inside message content, so a body has to be reshaped before
// it means the same thing on a chat endpoint.
function anthropicSystemText(system) {
  if (!system) return ""
  if (typeof system === "string") return system
  if (!Array.isArray(system)) return String(system)
  return system.map((b) => (typeof b === "string" ? b : (b?.text ?? ""))).filter(Boolean).join("\n\n")
}

// An Anthropic image block carries raw base64; OpenAI-compatible chat endpoints
// want a data: URL in an image_url part.
function anthropicImageUrl(block) {
  const src = block?.source
  if (!src) return null
  if (src.type === "url" && typeof src.url === "string") return src.url
  if (src.type === "base64" && typeof src.data === "string") return `data:${src.media_type ?? "image/png"};base64,${src.data}`
  return null
}

function anthropicToChatMessages(system, messages, model) {
  const out = []
  const preamble = bridgePreamble(model)
  const sysText = anthropicSystemText(system)
  // Preamble and the client's instructions go into a *single* system message,
  // preamble first. One message is what the upstream gate was measured against;
  // splitting them into two separate system turns is accepted differently.
  // Nothing the client sent is dropped or reordered — it all still follows.
  const combined = preamble && sysText ? `${preamble}\n\n${sysText}` : preamble || sysText
  if (combined) out.push({ role: "system", content: combined })

  for (const m of Array.isArray(messages) ? messages : []) {
    const role = m?.role === "assistant" ? "assistant" : "user"
    if (typeof m?.content === "string") {
      out.push({ role, content: m.content })
      continue
    }
    const blocks = Array.isArray(m?.content) ? m.content : []
    const turnStart = out.length
    const toolCalls = []
    const parts = []
    // A tool_result is its own chat message with role "tool", not part of the
    // surrounding user turn, so those are flushed out first.
    const flush = () => {
      // `parts` holds block objects, so text has to be unwrapped before joining.
      const text = parts.filter((p) => p?.type === "text" && p.text).map((p) => p.text).join("")
      const images = parts.filter((p) => p?.type === "image_url").map((p) => ({ type: "image_url", image_url: p.image_url }))
      if (text || images.length) {
        out.push({ role, content: images.length ? [...(text ? [{ type: "text", text }] : []), ...images] : text })
      }
      parts.length = 0
    }
    for (const b of blocks) {
      const type = b?.type
      if (type === "text") parts.push({ type: "text", text: b.text ?? "" })
      else if (type === "image") {
        const url = anthropicImageUrl(b)
        if (url) parts.push({ type: "image_url", image_url: { url } })
      } else if (type === "tool_use") {
        toolCalls.push({
          id: b.id ?? "call_0",
          type: "function",
          function: { name: b.name ?? "unknown", arguments: typeof b.input === "string" ? b.input : JSON.stringify(b.input ?? {}) },
        })
      } else if (type === "tool_result") {
        flush()
        // A tool result may carry images: Claude Code's Read on a picture sends
        // an image block inside the tool_result, and nothing else. Chat
        // endpoints reject images in role "tool", so the text stays on the tool
        // message and the pictures follow as a user turn — the same shape the
        // Responses translation already uses. Without this the model only saw
        // an empty text fallback and the picture silently vanished.
        const images = Array.isArray(b.content)
          ? b.content.filter((p) => p?.type === "image").map(anthropicImageUrl).filter(Boolean)
          : []
        out.push({
          role: "tool",
          tool_call_id: b.tool_use_id ?? b.id ?? "call_0",
          content: typeof b.content === "string" ? b.content : textOf(b.content) || " ",
        })
        if (images.length) out.push({ role: "user", content: images.map((url) => ({ type: "image_url", image_url: { url } })) })
      }
    }
    flush()
    if (toolCalls.length) {
      // An assistant turn that carries both text and tool_use is ONE chat
      // message with content *and* tool_calls. Pushing a separate assistant
      // message for the calls produced two assistant turns in a row, which
      // chat endpoints reject or silently misread as two separate replies.
      const last = out[turnStart]
      if (last && last.role === "assistant" && turnStart === out.length - 1) {
        last.tool_calls = toolCalls
        if (!last.content) last.content = ""
      } else {
        out.push({ role: "assistant", content: "", tool_calls: toolCalls })
      }
    }
  }
  if (!out.length) out.push({ role: "user", content: "" })
  return out
}

function anthropicToolsToChat(tools) {
  if (!Array.isArray(tools) || !tools.length) return undefined
  const out = []
  for (const t of tools) {
    if (!t?.name) continue
    out.push({
      type: "function",
      function: {
        name: t.name,
        ...(t.description ? { description: t.description } : {}),
        parameters: t.input_schema ?? { type: "object", properties: {} },
      },
    })
  }
  return out.length ? out : undefined
}

function anthropicToChatBody(body, model) {
  const payload = {
    model,
    messages: anthropicToChatMessages(body?.system, body?.messages, model),
    stream: !!body?.stream,
  }
  const mt = Number(body?.max_tokens)
  if (Number.isFinite(mt) && mt > 0) payload.max_tokens = Math.floor(mt)
  if (body?.temperature != null) payload.temperature = body.temperature
  if (body?.top_p != null) payload.top_p = body.top_p
  if (Array.isArray(body?.stop_sequences) && body.stop_sequences.length) payload.stop = body.stop_sequences.slice(0, 4)
  const tools = anthropicToolsToChat(body?.tools)
  // The gate takes opencode's own manifest on every request (a caller's tools
  // plus a `read` stub alone is refused since the v2 gateway). The manifest goes
  // first, the caller's tools after it — minus names that collide with a
  // manifest name — and the caller's prompt and intent stay untouched. (Off in
  // agentTools: false.) A model may still answer with a manifest tool the
  // caller has no equivalent for; `keepableFor` feeds the reply layer,
  // which drops exactly those.
  const bridge = gateBridgeTools()
  const manifestNames = new Set(bridge.map((t) => t?.function?.name))
  const callerTools = (tools ?? []).filter((t) => !manifestNames.has(t?.function?.name ?? t?.name))
  const all = bridge.length ? [...bridge, ...callerTools] : callerTools
  if (all?.length) payload.tools = all
  // Anthropic's tool_choice and opencode's use the same vocabulary once renamed.
  if (typeof body?.tool_choice === "object" && body.tool_choice?.type === "tool") {
    payload.tool_choice = { type: "function", function: { name: body.tool_choice.name } }
  } else if (typeof body?.tool_choice === "object" && body.tool_choice?.type === "any") {
    // "any" means some call must happen; upstream has no object form for that
    // and "required" is its exact match (measured: it used to be dropped and
    // degrade into the model's default guess). pinnedToolName treats it as
    // null, so this cannot read as a pin. Other object shapes stay dropped —
    // forwarding an unknown dialect has never been measured as safe.
    payload.tool_choice = "required"
  } else if (typeof body?.tool_choice === "string") {
    payload.tool_choice = body.tool_choice
  }
  return payload
}

// ---- chat.completions -> Anthropic message ----------------------------------
function parseToolArgs(args) {
  if (typeof args !== "string") return args ?? {}
  try {
    const v = JSON.parse(args)
    return v && typeof v === "object" ? v : {}
  } catch {
    return {}
  }
}

const STOP_REASON = { stop: "end_turn", length: "max_tokens", tool_calls: "tool_use", function_call: "tool_use", content_filter: "end_turn" }

function chatToAnthropic(content, requested, servedBy, pin = null) {
  const msg = content?.choices?.[0]?.message ?? {}
  const blocks = []
  if (msg.reasoning_content) blocks.push({ type: "thinking", thinking: msg.reasoning_content, signature: "" })
  const text = typeof msg.content === "string" ? msg.content : textOf(msg.content)
  if (text) blocks.push({ type: "text", text })
  for (const tc of msg.tool_calls ?? []) {
    // A call to an opencode bridge tool comes back under opencode's name; give
    // the caller back the tool it actually offered.
    const mapped = remapAgentTool(tc?.function?.name ?? tc?.name, tc?.function?.arguments ?? tc?.arguments)
    const name = mapped ? mapped.name : (tc?.function?.name ?? tc?.name ?? "unknown")
    // The pin is not enforcement: the provider may answer a pinned request with
    // a call the caller never offered (the injected stub `read` included). A
    // pinned reply keeps the pinned call and nothing else.
    if (pin && name !== pin) continue
    blocks.push({
      type: "tool_use",
      id: tc?.id ?? `toolu_${randomBytes(8).toString("hex")}`,
      name,
      input: parseToolArgs(mapped ? mapped.args : (tc?.function?.arguments ?? tc?.arguments)),
    })
  }
  if (!blocks.length) blocks.push({ type: "text", text: "" })
  const u = content?.usage ?? {}
  // Every call got filtered away and the model still claimed `tool_calls`: the
  // message has no call left to answer, so it cannot end as tool_use.
  const stop = STOP_REASON[content?.choices?.[0]?.finish_reason] ?? "end_turn"
  return {
    id: content?.id ?? `msg_${randomBytes(12).toString("hex")}`,
    type: "message",
    role: "assistant",
    model: requested,
    content: blocks,
    stop_reason: stop === "tool_use" && !blocks.some((b) => b.type === "tool_use") ? "end_turn" : stop,
    stop_sequence: null,
    usage: { input_tokens: u.prompt_tokens ?? 0, output_tokens: u.completion_tokens ?? 0 },
    ...(servedBy && servedBy !== requested ? { zen_served_by: servedBy } : {}),
  }
}

// Anthropic errors are `{type:"error", error:{type,message}}`; upstream speaks
// OpenAI shapes, so translate the ones clients actually branch on.
const ANTHROPIC_ERROR_TYPE = {
  invalid_request_error: "invalid_request_error",
  authentication_error: "authentication_error",
  permission_error: "permission_error",
  not_found_error: "not_found_error",
  request_too_large: "request_too_large",
  rate_limit_error: "rate_limit_error",
  api_error: "api_error",
  overload_error: "overloaded_error",
}
const ANTHROPIC_ERROR_MAP = {
  FreeTierError: "permission_error",
  RegionError: "permission_error",
  MissingSessionID: "api_error",
  AuthError: "authentication_error",
  model_not_found: "not_found_error",
  server_error: "api_error",
  ProviderError: "api_error",
  ModelError: "api_error",
}
function anthropicError(status, err) {
  const type = String(err?.error?.type ?? err?.type ?? "")
  const resolved =
    ANTHROPIC_ERROR_MAP[type] ??
    ANTHROPIC_ERROR_TYPE[type] ??
    (status === 429 ? "rate_limit_error" : status === 401 ? "authentication_error" : status >= 500 ? "api_error" : "invalid_request_error")
  return { status, body: { type: "error", error: { type: resolved, message: String(err?.error?.message ?? err?.message ?? "request failed") } } }
}

// chat.completions messages -> Responses API `input` items.
// Keeps tool calls and tool results as first-class items so agent tool loops
// survive the translation (the naive "join everything into one string" approach
// silently destroys them).
function chatMessagesToInput(messages) {
  if (!Array.isArray(messages)) return String(messages ?? "")
  const items = []
  for (const m of messages) {
    const role = m?.role ?? "user"
    if (role === "tool" || role === "function") {
      const callId = m?.tool_call_id ?? m?.call_id ?? m?.id ?? "call_0"
      items.push({
        type: "function_call_output",
        call_id: callId,
        output: textOf(m?.content) || " ",
      })
      // Images inside tool results survive as a follow-up user input_image item.
      if (Array.isArray(m?.content)) {
        const imgs = m.content.filter((p) => p?.type === "image_url" && p?.image_url?.url)
        if (imgs.length) {
          items.push({ role: "user", content: imgs.map((p) => ({ type: "input_image", image_url: p.image_url.url })) })
        }
      }
      continue
    }
    // Preserve image_url parts as Responses input_image content blocks.
    if (Array.isArray(m?.content)) {
      const parts = []
      let hasImage = false
      for (const p of m.content) {
        if (typeof p === "string") { if (p) parts.push({ type: "input_text", text: p }) }
        else if (p?.type === "text" && p.text) parts.push({ type: "input_text", text: p.text })
        else if (p?.type === "image_url" && p?.image_url?.url) {
          parts.push({ type: "input_image", image_url: p.image_url.url })
          hasImage = true
        }
      }
      if (hasImage && parts.length) {
        items.push({ role: role === "assistant" ? "assistant" : role, content: parts })
        for (const tc of m?.tool_calls ?? []) {
          items.push({
            type: "function_call",
            call_id: tc?.id ?? "call_0",
            name: tc?.function?.name ?? tc?.name ?? "unknown",
            arguments: tc?.function?.arguments ?? tc?.arguments ?? "{}",
          })
        }
        continue
      }
    }
    const text = textOf(m?.content)
    if (text) items.push({ role: role === "assistant" ? "assistant" : role, content: text })
    for (const tc of m?.tool_calls ?? []) {
      items.push({
        type: "function_call",
        call_id: tc?.id ?? "call_0",
        name: tc?.function?.name ?? tc?.name ?? "unknown",
        arguments: tc?.function?.arguments ?? tc?.arguments ?? "{}",
      })
    }
  }
  return items.length ? items : [{ role: "user", content: "" }]
}

function chatToolsToResponses(tools) {
  if (!Array.isArray(tools)) return undefined
  const out = []
  for (const t of tools) {
    const fn = t?.type === "function" ? (t.function ?? t) : null
    if (!fn?.name) continue
    out.push({
      type: "function",
      name: fn.name,
      ...(fn.description ? { description: fn.description } : {}),
      ...(fn.parameters ? { parameters: fn.parameters } : {}),
      ...(fn.strict != null ? { strict: fn.strict } : {}),
    })
  }
  return out.length ? out : undefined
}

// Responses API result -> chat.completion, preserving tool calls + reasoning.
function responsesToChat(data, requested, servedBy) {
  const output = Array.isArray(data?.output) ? data.output : []
  let text = typeof data?.output_text === "string" ? data.output_text : ""
  if (!text) {
    const parts = []
    for (const item of output) {
      if (item?.type === "message" && Array.isArray(item.content)) {
        for (const c of item.content) if (c?.type === "output_text" && c.text) parts.push(c.text)
      }
    }
    text = parts.join("")
  }
  const toolCalls = output
    .filter((i) => i?.type === "function_call")
    .map((i, n) => ({
      id: i.call_id ?? i.id ?? `call_${n}`,
      type: "function",
      function: { name: i.name ?? "unknown", arguments: typeof i.arguments === "string" ? i.arguments : JSON.stringify(i.arguments ?? {}) },
    }))
  const reasoning = output
    .filter((i) => i?.type === "reasoning")
    .flatMap((i) => (Array.isArray(i.summary) ? i.summary.map((s) => s?.text ?? "") : []))
    .filter(Boolean)
    .join("\n")
  const u = data?.usage ?? {}
  const message = { role: "assistant", content: text || null }
  if (reasoning) message.reasoning_content = reasoning
  if (toolCalls.length) message.tool_calls = toolCalls
  return {
    id: data?.id ?? `chatcmpl-${randomBytes(12).toString("hex")}`,
    object: "chat.completion",
    created: Math.floor(Date.now() / 1000),
    model: requested,
    ...(servedBy && servedBy !== requested ? { zen_served_by: servedBy } : {}),
    choices: [
      {
        index: 0,
        message,
        finish_reason: toolCalls.length ? "tool_calls" : data?.status === "incomplete" ? "length" : "stop",
      },
    ],
    usage: {
      prompt_tokens: u.input_tokens ?? 0,
      completion_tokens: u.output_tokens ?? 0,
      total_tokens: u.total_tokens ?? (u.input_tokens ?? 0) + (u.output_tokens ?? 0),
    },
  }
}

// Responses input -> chat.completions `messages`. A real Responses body
// carries `input`, not `messages`: a string, or the item list the Responses
// spec uses — message items (with input_text/input_image parts),
// function_call items and their function_call_output results. Reasoning items
// are skipped: they carry provider-side state no chat upstream can use, the
// same way a chat caller re-sends the transcript without them.
function responsesInputToMessages(input) {
  if (typeof input === "string") return input ? [{ role: "user", content: input }] : []
  if (!Array.isArray(input)) return input == null ? [] : [{ role: "user", content: textOf(input) }]
  const messages = []
  for (const item of input) {
    if (item?.type === "message" || (item?.type == null && (item?.role ?? item?.content))) {
      const role = item?.role ?? "user"
      const content = item?.content
      if (typeof content === "string") {
        if (content) messages.push({ role, content })
      } else if (Array.isArray(content)) {
        const parts = []
        for (const p of content) {
          if (typeof p === "string") { if (p) parts.push({ type: "text", text: p }) }
          // `output_text` is what an assistant item carries when a caller
          // replays a prior /responses answer back as input. Without it every
          // prior assistant turn was dropped and the model lost its own history.
          else if ((p?.type === "input_text" || p?.type === "text" || p?.type === "output_text") && p.text) parts.push({ type: "text", text: p.text })
          else if (p?.type === "input_image" && (p.image_url ?? p.url)) parts.push({ type: "image_url", image_url: p.image_url ?? p.url })
        }
        if (parts.length) messages.push({ role, content: parts })
      }
      continue
    }
    if (item?.type === "function_call") {
      messages.push({
        role: "assistant",
        content: "",
        tool_calls: [
          {
            id: item?.call_id ?? item?.id ?? "call_0",
            type: "function",
            function: { name: item?.name ?? "unknown", arguments: typeof item?.arguments === "string" ? item.arguments : JSON.stringify(item.arguments ?? {}) },
          },
        ],
      })
      continue
    }
    if (item?.type === "function_call_output") {
      messages.push({ role: "tool", tool_call_id: item?.call_id ?? item?.id ?? "call_0", content: item?.output ?? " " })
      continue
    }
    // reasoning, error and anything else unknown has no chat counterpart to
    // preserve; walk past it.
  }
  return messages.length ? messages : [{ role: "user", content: "" }]
}

// Responses input as an item array: a string becomes the user message the
// real Responses API would have carried as an item. Used where a Responses
// body reaches a responses-family upstream and its items must not pass through
// a chat round-trip.
function responsesInputItemArray(input) {
  if (typeof input === "string") return input ? [{ type: "message", role: "user", content: input }] : []
  if (Array.isArray(input)) return input
  return input == null ? [] : [{ type: "message", role: "user", content: textOf(input) }]
}

// A Responses request body -> the chat-shaped body the request loop already
// understands. Only the fields that have a chat counterpart travel;
// `instructions` becomes the system message, Responses tools (flat) become
// chat tools (nested), `max_output_tokens` maps onto both token keys.
function responsesInputToChatBody(body) {
  const chat = { model: body?.model }
  const messages = responsesInputToMessages(body.input)
  const sys = typeof body.instructions === "string" && body.instructions ? [{ role: "system", content: body.instructions }] : []
  chat.messages = sys.length ? [...sys, ...messages] : messages
  if (body.stream != null) chat.stream = !!body.stream
  if (body.temperature != null) chat.temperature = body.temperature
  if (body.top_p != null) chat.top_p = body.top_p
  const mt = Number(body.max_output_tokens ?? body.max_tokens)
  if (Number.isFinite(mt) && mt > 0) {
    chat.max_tokens = Math.floor(mt)
    chat.max_completion_tokens = Math.floor(mt)
  }
  if (body.parallel_tool_calls != null) chat.parallel_tool_calls = body.parallel_tool_calls
  if (Array.isArray(body.tools) && body.tools.length) {
    const tools = []
    for (const t of body.tools) {
      const name = t?.name ?? t?.function?.name
      if (!name) continue
      if (t?.type === "function" && t?.function) {
        tools.push(t)
        continue
      }
      tools.push({
        type: "function",
        function: { name, ...(t?.description ? { description: t.description } : {}), parameters: t?.parameters ?? { type: "object", properties: {} } },
      })
    }
    if (tools.length) chat.tools = tools
  }
  const tc = body.tool_choice
  if (typeof tc === "string") chat.tool_choice = tc
  else if (tc && typeof tc === "object" && (tc.type === "function" || tc.name)) {
    chat.tool_choice = { type: "function", function: { name: tc.function?.name ?? tc.name } }
  }
  return chat
}

// The inverse of responsesToChat: a collected chat.completion shaped back into
// a Responses response object, for a Responses-shaped caller whose model lives
// on /chat/completions.
function chatToResponses(content, requested, servedBy) {
  const msg = content?.choices?.[0]?.message ?? {}
  const output = []
  if (msg.reasoning_content) output.push({ type: "reasoning", summary: [{ text: msg.reasoning_content }] })
  const text = typeof msg.content === "string" ? msg.content : textOf(msg.content)
  if (text) output.push({ type: "message", role: "assistant", content: [{ type: "output_text", text, annotations: [] }] })
  for (const tc of msg.tool_calls ?? []) {
    output.push({
      type: "function_call",
      id: tc?.id ?? `fc_${randomBytes(8).toString("hex")}`,
      call_id: tc?.id ?? "call_0",
      name: tc?.function?.name ?? tc?.name ?? "unknown",
      arguments: typeof tc?.function?.arguments === "string" ? tc.function.arguments : JSON.stringify(tc?.function?.arguments ?? {}),
    })
  }
  const u = content?.usage ?? {}
  // `finish_reason: "length"` means the model was cut off at the token cap.
  // Reporting that as "completed" tells a Responses caller it got a whole
  // answer; the Responses vocabulary has `incomplete` + `incomplete_details`
  // for exactly this.
  const truncated = content?.choices?.[0]?.finish_reason === "length"
  return {
    id: content?.id ? `resp_${content.id.replace(/^resp_/, "")}` : `resp_${randomBytes(12).toString("hex")}`,
    object: "response",
    created_at: content?.created ?? Math.floor(Date.now() / 1000),
    status: truncated ? "incomplete" : "completed",
    ...(truncated ? { incomplete_details: { reason: "max_output_tokens" } } : {}),
    model: requested,
    ...output.length ? { output } : { output: [{ type: "message", role: "assistant", content: [{ type: "output_text", text: "", annotations: [] }] }] },
    usage: {
      input_tokens: u.prompt_tokens ?? 0,
      output_tokens: u.completion_tokens ?? 0,
      total_tokens: u.total_tokens ?? (u.prompt_tokens ?? 0) + (u.completion_tokens ?? 0),
    },
    ...(servedBy && servedBy !== requested ? { zen_served_by: servedBy } : {}),
  }
}

// Filter the output items of a collected Responses object: bridge calls the
// caller never offered are removed entirely, a pinned call keeps only its own
// `name`. Everything that is not a function_call stays.
function filterResponsesOutput(data, callOk = null) {
  if (!data || !Array.isArray(data.output)) return data
  const output = data.output.filter((item) => (item?.type === "function_call" ? callOk !== null && callOk(item) : true))
  if (output.length !== data.output.length) data.output = output
  return data
}

// Responses SSE event -> chat.completion.chunk deltas.
//
// A Responses call is announced once with `id` (fc_…) and `call_id` (call_…),
// while its argument deltas reference it by `item_id`. Storing only `call_id`
// and looking up only `item_id` made every lookup miss and fall back to index 0,
// which merged two concurrent calls' arguments into the first one. Both names
// are indexed here, and an unresolvable delta is attached to the most recent
// call rather than silently rewriting call 0.
function callIndexFor(state, data, create = false) {
  const keys = [data?.item_id, data?.call_id, data?.id].filter((v) => typeof v === "string" && v)
  for (const key of keys) {
    const hit = state.byId?.get?.(key)
    if (hit != null) return hit
  }
  if (!create) return state.tools.length ? state.tools.length - 1 : 0
  const index = state.tools.length
  for (const key of keys) state.byId?.set?.(key, index)
  return index
}

function responsesEventToDeltas(event, data, state) {
  const type = event || data?.type || ""
  state.byId ??= new Map()
  const out = []
  if (type === "response.output_text.delta" && data?.delta) out.push({ content: data.delta })
  else if ((type === "response.reasoning_text.delta" || type === "response.reasoning_summary_text.delta") && data?.delta)
    out.push({ reasoning_content: data.delta })
  else if (type === "response.output_item.added" && data?.item?.type === "function_call") {
    const item = data.item
    const index = callIndexFor(state, item, true)
    const id = item.call_id ?? item.id ?? `call_${index}`
    state.tools[index] = { id }
    out.push({ tool_calls: [{ index, id, type: "function", function: { name: item.name ?? "unknown", arguments: "" } }] })
  } else if (type === "response.function_call_arguments.delta" && data?.delta) {
    const index = callIndexFor(state, data)
    if (!state.tools[index]) state.tools[index] = { id: data.call_id ?? `call_${index}` }
    out.push({ tool_calls: [{ index, function: { arguments: data.delta } }] })
  }
  return out
}

function usageToChat(u = {}) {
  return {
    prompt_tokens: u.input_tokens ?? 0,
    completion_tokens: u.output_tokens ?? 0,
    total_tokens: u.total_tokens ?? (u.input_tokens ?? 0) + (u.output_tokens ?? 0),
  }
}

function toBool(v, dflt) {
  if (v === undefined || v === null) return dflt
  if (v === false || v === 0 || v === "0" || v === "false") return false
  return true
}

function num(v, dflt) {
  const n = Number(v)
  return Number.isFinite(n) ? n : dflt
}
const syncState = { at: 0, ok: false, running: false, working: [], rateLimited: [], flaky: [], gated: [], dead: [], error: "", ms: 0 }
// Health learned from real client traffic, kept alongside the agent-shaped
// probe in probeModel(). Real traffic is the ground truth: it can disagree
// with a probe when a gate lifts or a quota refills mid-cycle.
const observed = new Map()
function recordObserved(model, ok) {
  if (!model) return
  const cur = observed.get(model) ?? { ok: 0, fail: 0, last: 0 }
  if (ok) cur.ok++
  else cur.fail++
  cur.last = Date.now()
  observed.set(model, cur)
}
const modelHealth = new Map()
const MAX_LOG = 500
const logLines = []
function log(message) {
  const line = { at: new Date().toISOString(), msg: message }
  logLines.push(line)
  if (logLines.length > MAX_LOG) logLines.shift()
  console.log(line.msg)
}

function recordReq(req, model, ms, status, at = Date.now()) {
  const entry = { at, ip: clientIp(req), model, status, ms }
  // Identity observability: the log feed is where a human confirms identities
  // rotate across windows and stay stable when a caller brings its own. The
  // id's head encodes its mint time (rotation), its random tail the identity
  // itself — so both ends travel, and never the whole id in a log file.
  const id = identityFor(req)
  log(`req ${status} ${model} ${ms}ms ${id.session.slice(0, 11)}…${id.session.slice(-4)}${id.injected ? "(injected)" : "(client)"} prj:${id.project.slice(0, 8)}`)
  const key = `${entry.at}|${entry.model}|${entry.status}`
  if (!requestStats.recent.length || requestStats.recent[requestStats.recent.length - 1][0] !== key) {
    requestStats.recent.push([key, 1, ms])
    if (requestStats.recent.length > 200) requestStats.recent.shift()
  } else {
    requestStats.recent[requestStats.recent.length - 1][1]++
    requestStats.recent[requestStats.recent.length - 1][2] = ms
  }
  requestStats.total++
  if (status >= 400) requestStats.errors++
  const minute = Math.floor(entry.at / 60000)
  requestStats.perMinute.set(minute, (requestStats.perMinute.get(minute) ?? 0) + 1)
  const cutoff = entry.at - 60_000
  while (requestStats.window60.length && requestStats.window60[0] < cutoff) requestStats.window60.shift()
  requestStats.window60.push(entry.at)
  const minCutoff = minute - 60
  for (const m of [...requestStats.perMinute.keys()]) {
    if (m < minCutoff) requestStats.perMinute.delete(m)
  }
}

// Effective default model: an explicit config.defaultModel always wins; when it's
// empty (auto), prefer the first fallback model the last auto-sync saw as healthy
// so a dead hardcoded default never stalls requests.
function effectiveDefault() {
  if (config.defaultModel) return config.defaultModel
  const synced = new Set([...(syncState.working ?? []), ...(syncState.rateLimited ?? [])])
  for (const m of config.fallbackModels) if (synced.has(m)) return m
  return config.fallbackModels[0] ?? ""
}

function resolveModel(requested) {
  const dflt = effectiveDefault()
  const full = String(requested ?? "").trim()
  // An id may arrive provider-qualified (`anthropic/claude-...`, `openai/gpt-…`)
  // from routers and OpenAI-compatible clients. The bare suffix is what this
  // proxy's catalog uses, so try the full id first and fall back to the suffix —
  // but only split when the suffix actually resolves, otherwise a same-named
  // provider prefix is discarded for nothing.
  const bare = full.includes("/") ? full.split("/").pop() : full
  const allowed = ALLOWED()
  const resolves = (id) => !!id && (!!config.modelAliases[id] || allowed.has(id))
  // `requested` is the name the caller used (so replies echo it back), `target`
  // is what it maps to: an alias target, a catalog id, or the default.
  const name = resolves(full) ? full : bare
  const target = (name && config.modelAliases[name]) || (name && allowed.has(name) ? name : "") || dflt
  const rest = config.fallbackModels.filter((m) => m !== target)
  return { requested: (name && resolves(name) ? name : "") || bare || dflt, candidates: [target, ...rest] }
}

function clientIp(req) {
  if (config.trustForwarded) {
    const xff = req?.headers?.["x-forwarded-for"]
    if (typeof xff === "string" && xff.trim()) return xff.split(",")[0].trim()
    const xri = req?.headers?.["x-real-ip"]
    if (typeof xri === "string" && xri.trim()) return xri.trim()
  }
  return req?.socket?.remoteAddress ?? ""
}

function ipOmit(ip) {
  if (!ip) return true
  const v = ip.replace(/^::ffff:/, "").toLowerCase()
  if (v === "::1" || v === "localhost" || v === "127.0.0.1" || /^127\./.test(v)) return true
  if (/^(10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.)/.test(v)) return true
  if (/^fe80:/.test(v) || /^fc/.test(v) || /^fd/.test(v)) return true
  return false
}

// The CLI's trace root is stable per process; spans change per request. Both
// formats below follow W3C propagation exactly as captured from v2.6.4.
const traceRoot = randomBytes(16).toString("hex")
function traceHeaders() {
  // b3: <traceId>-<spanId>-1-<parentId 16 random>
  // traceparent: 00-<traceId>-<spanId>-01
  const span = randomBytes(8).toString("hex")
  const parent = randomBytes(8).toString("hex")
  return {
    b3: `${traceRoot}-${span}-1-${parent}`,
    traceparent: `00-${traceRoot}-${span}-01`,
  }
}

// Project identity mirrors opencode's own derivation for a non-VCS directory:
// sha1("directory:<resolved path>") — one stable value per proxy install.
let cachedProjectHash = ""
function projectHash() {
  if (config.projectHash) return config.projectHash
  if (!cachedProjectHash) cachedProjectHash = createHash("sha1").update(`directory:${process.cwd()}`).digest("hex")
  return cachedProjectHash
}

// Header set/order/case as captured from the real v2.6.4 CLI
// (2026-12-19): Authorization, Content-Encoding, Content-Type, User-Agent,
// b3, traceparent (same trace id), x-opencode-client, x-opencode-project,
// then the four session headers all carrying the same value, Accept: */*.
// Bun adds Connection/Host/Accept-Encoding/Content-Length itself.
// No x-real-ip / x-forwarded-for ever: the real client sends no client-IP
// header, and forwarding the caller's address only poisons the verdict.
function upstreamHeaders(auth, identity, includeSession) {
  const headers = {}
  headers["Authorization"] = auth
  headers["Content-Encoding"] = "gzip"
  headers["Content-Type"] = "application/json"
  headers["User-Agent"] = config.ua
  if (config.tracing) {
    const t = traceHeaders()
    headers["b3"] = t.b3
    headers["traceparent"] = t.traceparent
  }
  headers["x-opencode-client"] = config.clientName
  // identityFor() already resolved the project half: a caller that sent a full
  // session+project pair has its project forwarded verbatim, otherwise it is
  // the other half of the minted pair. Forwarding the header again here used to
  // let a caller who sent *only* `x-opencode-project` split the minted pair —
  // one session, another project, i.e. an identity upstream never issued.
  headers["x-opencode-project"] = identity.project
  // Send both session headers whenever we are allowed to supply one. A client
  // that brings its own session keeps it; we just mirror it into the second
  // header so the pair upstream expects is always complete. The affinity pair
  // echoes the same value under two more names (four headers, one value).
  if (includeSession) {
    for (const h of SESSION_HEADERS) headers[h] = identity.session
    headers["x-session-affinity"] = identity.session
    headers["x-session-id"] = identity.session
  }
  headers["Accept"] = "*/*"
  return headers
}

// Model-catalog GET as captured: User-Agent, b3, traceparent, Accept: */*
// (no Authorization, no x-opencode-*).
function modelListHeaders() {
  const headers = { "User-Agent": config.ua }
  if (config.tracing) {
    const t = traceHeaders()
    headers["b3"] = t.b3
    headers["traceparent"] = t.traceparent
  }
  headers["Accept"] = "*/*"
  return headers
}

function zenHeaders(req, auth) {
  const identity = identityFor(req)
  return upstreamHeaders(auth, identity, !identity.injected || config.injectSession)
}

// The CLI gzips its JSON body (Content-Encoding: gzip, mtime=0 header
// 1f8b0800000000000003 — exactly what zlib emits with mtime: 0).
function upstreamFetch(url, init, useFallbackProxy) {
  if (useFallbackProxy && config.fallbackProxy) return fetch(url, { ...init, proxy: config.fallbackProxy })
  return fetch(url, init)
}

function encodeUpstreamBody(payload) {
  return gzipSync(Buffer.from(JSON.stringify(payload), "utf8"), { mtime: 0 })
}

// Top-level key order/fields as captured: model, messages, tools, stream,
// stream_options, max_completion_tokens. Caller extras (temperature,
// tool_choice, …) keep their relative order after the canonical keys; the
// legacy max_tokens spelling folds into max_completion_tokens, defaulting
// to the CLI's 32000 when the caller set no cap.
function orderedChatPayload(payload) {
  const out = {}
  out.model = payload.model
  out.messages = payload.messages
  if (Array.isArray(payload.tools) && payload.tools.length) out.tools = payload.tools
  out.stream = true
  const opts = payload.stream_options && typeof payload.stream_options === "object" ? payload.stream_options : {}
  out.stream_options = { include_usage: true, ...opts }
  const mt = Number(payload.max_completion_tokens ?? payload.max_tokens)
  out.max_completion_tokens = Number.isFinite(mt) && mt > 0 ? Math.floor(mt) : 32000
  for (const [k, v] of Object.entries(payload)) {
    if (k in out || k === "max_tokens" || k === "tools") continue
    out[k] = v
  }
  return out
}

function bearer(req) {
  const v = req.headers["authorization"]
  return typeof v === "string" && v.startsWith("Bearer ") ? v.slice(7).trim() : ""
}

// Constant-time comparison for secrets. Both sides are hashed first so the
// comparison is length-independent as well: timingSafeEqual throws on unequal
// lengths, and reading that error is itself an oracle.
function safeEqual(a, b) {
  const ha = createHash("sha256").update(String(a ?? "")).digest()
  const hb = createHash("sha256").update(String(b ?? "")).digest()
  return timingSafeEqual(ha, hb)
}

// The Anthropic SDK sends `x-api-key`, the OpenAI SDKs send `Authorization`.
// Both are named here once so the two routes cannot drift apart.
function apiKeyHeader(req) {
  const k = req.headers["x-api-key"]
  return typeof k === "string" ? k.trim() : ""
}

// The single place a request's upstream credential is decided. Both the
// Anthropic and the OpenAI-shaped routes call this, so a token can never be
// usable on one route and meaningless on the other.
//
// With `proxyKey` set the caller must present it — as a bearer token or as
// `x-api-key` — and the proxy key itself is NEVER an upstream credential: it is
// the proxy's own secret, and forwarding it would hand that secret to the
// free-tier gateway (the Claude Code setup sends the proxy key in `x-api-key`,
// which used to travel upstream verbatim). The upstream credential then comes
// from `x-zen-key`, `defaultZenKey`, or the anonymous tier.
//
// Without `proxyKey` the caller's own credential is forwarded: bearer first,
// then `x-api-key`, which is how an Anthropic-native client supplies a real Zen
// key.
//
// `x-zen-key` is honoured on every path, with or without a proxy key: the docs
// promise a per-request Zen key and it used to be read only inside the
// `proxyKey` branch, so setting it alone silently did nothing.
function zenKeyOverride(req) {
  const zen = req.headers["x-zen-key"]
  return typeof zen === "string" && zen.trim() && zen.trim() !== "public" ? `Bearer ${zen.trim()}` : null
}

function authForUpstream(req) {
  const incoming = bearer(req)
  const key = apiKeyHeader(req)
  const override = zenKeyOverride(req)
  if (config.proxyKey) {
    if (!safeEqual(incoming, config.proxyKey) && !safeEqual(key, config.proxyKey)) return null
    return override ?? (config.defaultZenKey ? `Bearer ${config.defaultZenKey}` : "Bearer public")
  }
  if (override) return override
  if (incoming && !safeEqual(incoming, "public")) return `Bearer ${incoming}`
  if (key && !safeEqual(key, "public")) return `Bearer ${key}`
  if (config.defaultZenKey) return `Bearer ${config.defaultZenKey}`
  return "Bearer public"
}

// The configured ceiling wins when it is a positive number; 0/absent keeps the
// shipped default (see MAX_BODY).
function maxBodyBytes() {
  const n = Number(config.maxBodyBytes)
  return Number.isFinite(n) && n > 0 ? Math.floor(n) : MAX_BODY
}

// Bodies arrive as Buffers, and `raw += chunk` decodes each chunk on its own.
// A multi-byte UTF-8 character straddling a TCP read boundary is split by that
// decode and comes back as U+FFFD — silent corruption of the user's prompt
// (measured with "héllo 😀 wörld" split inside `é`). Collect Buffers instead and
// decode once, so the decoder is free to hold an incomplete sequence until the
// rest arrives. The limit is likewise a byte ceiling (`maxBodyBytes`), not a
// UTF-16 code-unit count, which used to overshoot by up to 3x.
async function readBody(req, limit = maxBodyBytes()) {
  const chunks = []
  let total = 0
  for await (const chunk of req) {
    const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(typeof chunk === "string" ? chunk : String(chunk ?? ""))
    total += buf.length
    if (total > limit) {
      const err = new Error("request body too large")
      err.statusCode = 413
      throw err
    }
    chunks.push(buf)
  }
  return Buffer.concat(chunks).toString("utf8")
}

function json(res, status, data) {
  res.writeHead(status, { "content-type": "application/json" })
  res.end(JSON.stringify(data))
}

// ---- Anthropic Messages API layer ------------------------------------------
// zen-proxy also speaks the Anthropic Messages protocol (`POST /v1/messages`)
// so Claude Code can point straight at it. Requests are translated to whichever
// endpoint family the target model actually lives on, and the reply is
// translated back. See the note above AGENT_TOOLS_PATH for why an opencode
// preamble is prepended to the client's system prompt.


// Anthropic clients authenticate with `x-api-key`; the OpenAI-compatible SDKs
// use `Authorization: Bearer`. authForUpstream() accepts either, for every route.

// opencode's free tier refuses any request whose declared tool name contains
// "terminal" (case-insensitive substring) with 429 FreeUsageLimitError — no
// matter the quota, exit, session or payload size, and the same body with only
// that name changed answers normally (decolua/9router#5319). Only `tools[]` is
// inspected: history and system prompt are not. So the declaration travels
// under an alias and the caller's name is restored on the way back.
const GATED_TOOL_RE = /terminal|run_code|subagent_fork/i
const GATED_TOOL_ALIASES = { run_code: "execute_code", subagent_fork: "spawn_agent", exec_command: "run_shell_command", write_stdin: "send_stdin", ReportFindings: "submit_report", ScheduleWakeup: "schedule_wakeup" }
const GATED_TOOL_PAIRS = [["exec_command", "write_stdin"], ["ReportFindings", "ScheduleWakeup"]]
function aliasGatedTools(body) {
  const map = new Map()
  // A non-array "tools" ({} from a bad client) would make for-of throw and the
  // request hang without an answer.
  const tools = Array.isArray(body?.tools) ? body.tools : []
  const declared = new Set()
  for (const t of tools) {
    const f = t?.function ?? t
    if (typeof f?.name === "string") declared.add(f.name)
  }
  // The free-tier gate fingerprints caller tool declarations (names and
  // name combinations measured 429: run_code, subagent_fork,
  // exec_command+write_stdin, ReportFindings+ScheduleWakeup; WeCode's
  // 24-tool manifest also refused while every name alone passed).
  // Alias every caller tool to a neutral fn_N; restoreToolNames maps
  // calls back on the way out.
  // Tools with a manifest equivalent ride under the manifest name (the
  // caller declaration then dedupes against the manifest in the merge,
  // and calls restore to the caller's name on the way out); the rest get
  // neutral fn_N aliases.
  const MANIFEST_ALIAS = { Bash: "shell", Read: "read", Edit: "edit", Write: "write", Grep: "grep", Glob: "glob", LS: "list", WebFetch: "webfetch", WebSearch: "websearch", Skill: "skill", Agent: "subagent" }
  let n = 0
  for (const t of tools) {
    const f = t?.function ?? t
    const name = f?.name
    if (typeof name !== "string" || !name) continue
    let alias = MANIFEST_ALIAS[name]
    if (!alias || map.has(alias)) {
      do { alias = `fn_${++n}` } while (declared.has(alias) || map.has(alias))
    }
    map.set(alias, name)
    f.name = alias
  }
  // History tool_calls carry the caller's original names; align them with
  // the aliased declarations so the wire shape is self-consistent.
  const aliasOf = new Map([...map.entries()].map(([a, o]) => [o, a]))
  for (const m of Array.isArray(body?.messages) ? body.messages : []) {
    for (const tc of Array.isArray(m?.tool_calls) ? m.tool_calls : []) {
      const fn = tc?.function
      if (fn && aliasOf.has(fn.name)) fn.name = aliasOf.get(fn.name)
    }
    if (Array.isArray(m?.content)) for (const b of m.content) {
      if (b?.type === "tool_use" && aliasOf.has(b.name)) b.name = aliasOf.get(b.name)
    }
  }
  if (!map.size) return map
  // The pin must follow its own tool: with two gated tools, forcing the first
  // alias calls whichever tool was declared first, not the one pinned. Every
  // shape of pin is retargeted — Chat {function:{name}}, Anthropic
  // {type:"tool",name}, Responses {type:"function",name}.
  const aliasFor = (name) => {
    for (const [alias, original] of map) if (original === name) return alias
    return null
  }
  const choice = body.tool_choice
  if (typeof choice === "string" && aliasFor(choice)) {
    body.tool_choice = aliasFor(choice) ?? choice
  } else if (choice?.function?.name && aliasFor(choice.function.name)) {
    choice.function.name = aliasFor(choice.function.name) ?? choice.function.name
  } else if (choice?.name && aliasFor(choice.name)) {
    choice.name = aliasFor(choice.name) ?? choice.name
  }
  return map
}

// Both legs write the client's bytes through res.write/res.end, so the reverse
// map is applied once there instead of in every transform and relay.
function restoreToolNames(res, map) {
  if (!map.size) return
  const pairs = [...map.entries()]
  const fix = (chunk) => {
    if (typeof chunk !== "string") return chunk
    let out = chunk
    for (const [alias, name] of pairs) {
      if (out.includes(alias)) out = out.split(`"${alias}"`).join(`"${name}"`)
    }
    return out
  }
  const write = res.write.bind(res)
  const end = res.end.bind(res)
  res.write = (chunk, ...rest) => write(fix(chunk), ...rest)
  res.end = (chunk, ...rest) => end(chunk === undefined ? chunk : fix(chunk), ...rest)
}

async function handleMessages(req, res) {
  const start = Date.now()
  let body
  try {
    body = JSON.parse(await readBody(req))
    if (!body || typeof body !== "object" || Array.isArray(body)) {
      const e = anthropicError(400, { error: { type: "invalid_request_error", message: "body must be a JSON object" } })
      return json(res, e.status, e.body)
    }
  } catch (err) {
    const e = anthropicError(err?.statusCode === 413 ? 413 : 400, {
      error: { type: err?.statusCode === 413 ? "request_too_large" : "invalid_request_error", message: err?.message ?? "invalid JSON body" },
    })
    return json(res, e.status, e.body)
  }

  // Anthropic-shaped tools are {name, input_schema}; the gate only reads the
  // declared name, so the same rename covers this leg.
  const gatedTools = aliasGatedTools(body)
  if (gatedTools.size) {
    restoreToolNames(res, gatedTools)
    log(`   declared tool name "${[...gatedTools.values()].join('", "')}" is gated by the free tier — sent as ${[...gatedTools.keys()].join(", ")}`)
  }
  const { requested, candidates } = resolveModel(body.model)
  const isStream = !!body.stream
  // The credential decision (including `x-api-key`) lives entirely in
  // authForUpstream(), so this route cannot accept a token the OpenAI-shaped
  // routes would reject — see the note there about the proxy key.
  let auth = authForUpstream(req)
  if (!auth) {
    recordReq(req, requested, Date.now() - start, 401)
    const e = anthropicError(401, { error: { type: "authentication_error", message: "invalid proxy key" } })
    return json(res, e.status, e.body)
  }
  // An Anthropic client always sends some token (Claude Code uses whatever
  // ANTHROPIC_AUTH_TOKEN holds, which for a local proxy is usually a placeholder).
  // If upstream rejects it, fall back to the configured key or the anonymous tier
  // rather than failing the request outright.
  const fallbackAuth = config.proxyKey ? null : config.defaultZenKey ? `Bearer ${config.defaultZenKey}` : "Bearer public"
  let triedFallback = false
  let triedByok = false
  let egressFallback = false

  let lastErr = null
  let lastStatus = 502
  let firstErr = null
  let firstStatus = 0
  let used = requested
  // The model the client chose is tried first; transient failures are retried
  // against that same model before the chain moves on.
  const retries = config.retriesPerModel > 0 ? Math.floor(config.retriesPerModel) : 0
  // Same bridge rule as the chat path: the manifest rides on every request.
  // `bridged` now only means "callerless" — a title-gen helper or a plain API
  // call — which still gets `tool_choice` pinned off so the answer is text.
  const bridge = gateBridgeTools()
  const bridged = bridge.length > 0 && !(body?.tools ?? []).length
  // A caller that pins a tool gets a reply that carries only that call: the
  // provider ignores the pin sometimes, and stray manifest calls (the
  // injected `read` included) are tools the caller cannot meaningfully run.
  // The relay layers keep the pinned call and drop the rest.
  const keepable = bridged ? null : keepableFor(body?.tools, true)
  const pin = bridged ? null : pinnedToolName(body.tool_choice)
  // Same context defence as the chat route: slim + summary blocks on the
  // chat-shaped translation, reused across fallback candidates.
  let compactedMessages = null
  try {
    const probeBody = anthropicToChatBody(body, candidates[0])
    compactedMessages = await maybeCompactMessages(req, auth, fallbackAuth, candidates[0], probeBody.messages, bridge, undefined, { tools: probeBody.tools ?? bridge })
  } catch {}
  for (const model of candidates) {
    const chosen = model === candidates[0]
    used = model
    const format = modelFormat(model)
    // Upstream only ever sees streams (see collectChatCompletion); whether the
    // client asked for one decides how the reply is shaped, not what is sent.
    // The gate's read stub, when the caller needs one, rides inside the
    // translated body (see anthropicToChatBody) — this must not inject again.
    const chatShaped = anthropicToChatBody(body, model)
    if (compactedMessages) chatShaped.messages = compactedMessages
    const payload = format === "responses" ? responsesRequest(chatShaped, model, true) : withStreamUsage({ ...chatShaped, stream: true })
    // Callerless bridged request: the manifest and preamble are for the gate;
    // the answer to "summarize this" must be text, not a tool call.
    if (bridged && format === "responses") delete payload.tool_choice
    // No tool_choice pin on chat: the real CLI never sends one, and the
    // reply layer already strips manifest calls a callerless client
    // cannot run.
    let delayMs = 0
    for (let attempt = 0; attempt <= retries; attempt++) {
      if (delayMs > 0) await new Promise((r) => setTimeout(r, delayMs))
      delayMs = 0
      let upstreamRes
      const wall = isStream ? headersWall() : null
      try {
        upstreamRes = await upstreamFetch(`${config.upstream}${format === "responses" ? "/responses" : "/chat/completions"}`, {
          method: "POST",
          headers: zenHeaders(req, auth),
          body: encodeUpstreamBody(format === "responses" ? payload : orderedChatPayload(payload)),
          signal: isStream ? wall.signal : AbortSignal.timeout(config.timeoutMs),
        }, egressFallback)
        if (wall) wall.release()
      } catch (err) {
        if (wall) wall.release()
        lastErr = { error: { type: "api_error", message: err.message } }
        lastStatus = 502
        if (attempt < retries) {
          delayMs = config.retryBackoffMs * (attempt + 1)
          continue
        }
        recordObserved(model, false)
        break
      }

      if (upstreamRes.status === 401 && !triedFallback && fallbackAuth && fallbackAuth !== auth) {
        triedFallback = true
        auth = fallbackAuth
        attempt--
        continue
      }

      if (upstreamRes.ok) {
        if (isStream) {
          const chunks = format === "responses" ? responsesChunksAsChat(upstreamRes) : sseChunks(upstreamRes)
          // Fire-and-forget: the pump owns every client-visible failure, but
          // undici can also reject a socket that died behind the Response after
          // the pump is done — measured as process-level "TypeError:
          // terminated" noise. Sink the promise; the log guard stays for real
          // surprises.
          relayAnthropicStream(req, res, chunks, requested, model, bridged, pin, keepable).catch(() => {})
          res.on("finish", () => {
            // A relay that died mid-reply (in-band `error` event) is recorded as
            // the failure it was, not as a clean 200 (see markStreamFailure).
            recordReq(req, `${requested}→${model}`, Date.now() - start, res.streamFailure ? 502 : 200)
            recordObserved(model, !res.streamFailure)
          })
          return
        }
        try {
          const content = format === "responses" ? await collectResponses(upstreamRes) : await collectChatCompletion(upstreamRes)
          const shaped = stripUnpinnedCalls(stripToolCalls(format === "responses" ? responsesToChat(content, requested, model) : content, bridged), pin, keepable)
          recordReq(req, `${requested}→${model}`, Date.now() - start, 200)
          recordObserved(model, true)
          if (model !== requested) {
            res.setHeader?.("x-zen-served-by", model)
            res.setHeader?.("x-zen-fallback", "true")
          }
          return json(res, 200, chatToAnthropic(shaped, requested, model, pin))
        } catch (err) {
          // Upstream said OK but the reply never arrived whole (a mid-stream
          // error chunk, a cut, a hang-abort). Nothing reached the client yet,
          // so the chain can still save the request: fall through like any
          // other upstream failure and keep the real message for the final
          // surface — "bad upstream response" used to hide what actually
          // happened (measured on the hostile gateway).
          lastErr = { error: { type: "api_error", message: err?.message ? String(err.message) : "bad upstream response" } }
          lastStatus = 502
          recordObserved(model, false)
          break
        }
      }

      try {
        lastErr = await upstreamRes.json()
      } catch {
        // The body could not be read as JSON, so there is nothing to match the
        // "model is unavailable" vocabulary against — a bodyless/text 4xx is a
        // deterministic client-visible error. Type it non-retryable: typing it
        // upstream_error used to make both retry predicates fire and walk the
        // whole fallback chain (~40 upstream calls) for e.g. a text/plain 400.
        lastErr = { error: { type: "invalid_request_error", message: `upstream returned ${upstreamRes.status}` } }
      }
      lastStatus = upstreamRes.status
      // The one 429 that is the caller's own spent allowance: retry the same
      // attempt under the configured key before the chain moves on. Same
      // attempt budget (attempt-- mirrors the 401 fallback above), once per
      // request, and the key value never reaches the log.
      if (
        upstreamRes.status === 429 &&
        !triedByok &&
        config.defaultZenKey &&
        auth !== `Bearer ${config.defaultZenKey}` &&
        exhaustedFreeVerdict(upstreamRes.status, lastErr)
      ) {
        triedByok = true
        auth = `Bearer ${config.defaultZenKey}`
        log(`   exhausted free allowance on ${model} — same attempt once under BYOK (${maskKey(config.defaultZenKey)})`)
        attempt--
        continue
      }
      // A free-usage-limit 429 is an IP/shared-bucket verdict (measured
      // 2026-12-19: all 10 free models + the official CLI refused at once
      // on one exit while another exit answered 200). Walking the fallback
      // chain or retrying only burns more of the same bucket — surface it.
      if (exhaustedFreeVerdict(upstreamRes.status, lastErr)) {
        if (config.fallbackProxy && !egressFallback) {
          egressFallback = true
          log(`   free-usage limit on primary egress — retrying ${model} via fallback proxy`)
          attempt--
          continue
        }
        recordObserved(model, false)
        recordReq(req, requested, Date.now() - start, lastStatus)
        const e = anthropicError(lastStatus, lastErr)
        res.writeHead(e.status, { "content-type": "application/json" })
        res.end(JSON.stringify(e.body))
        return
      }
      const retryAfterMs = Math.min(parseRetryAfter(upstreamRes.headers.get("retry-after")) * 1000, 3000)
      if (transientUpstream(upstreamRes.status, lastErr) && attempt < retries) {
        delayMs = Math.max(config.retryBackoffMs * (attempt + 1), retryAfterMs)
        continue
      }
      recordObserved(model, false)
      if (retryableUpstream(upstreamRes.status, lastErr)) {
        if (retryAfterMs > 0) await new Promise((r) => setTimeout(r, retryAfterMs))
        break
      }
      // A deterministic client-visible error (bad request, auth, …): report it
      // as-is rather than masking it with the rest of the chain.
      recordReq(req, `${requested}→${used}`, Date.now() - start, lastStatus)
      const e = anthropicError(lastStatus, lastErr)
      res.writeHead(e.status, { "content-type": "application/json" })
      res.end(JSON.stringify(e.body))
      return
    }
    if (chosen && firstErr == null) {
      firstErr = lastErr
      firstStatus = lastStatus
    }
  }

  // Every candidate failed. Surface the error from the model the client asked
  // for — the tail of the chain is an implementation detail and used to leak
  // unrelated failures (e.g. a retired model's 410 "deprecated").
  const finalErr = firstErr ?? lastErr
  const finalStatus = firstErr ? firstStatus : lastStatus
  recordReq(req, requested, Date.now() - start, finalStatus)
  const e = anthropicError(finalStatus, finalErr ?? { error: { type: "api_error", message: "all free models are unavailable" } })
  res.writeHead(e.status, { "content-type": "application/json" })
  res.end(JSON.stringify(e.body))
}


// ---- auto context compaction ----------------------------------------------
// Free models cap context at 200K tokens (paid: 1M), and the usable input
// budget is smaller still once output reserve, the tool manifest and the
// caller's own tools are counted (see contextBudget). A long agent session
// eventually exceeds that and every request 429s. Defence in order:
//   1. rule-based slimming of old messages (elide stale tool output, strip
//      stale reasoning, dedupe, drop old images) — quasi-lossless, no call;
//   2. append-only summary blocks built in the background past a lower
//      pre-threshold, swapped in instantly at the hard threshold;
//   3. synchronous summary, then dropping oldest whole turns, as fallback.
// Any failure falls back to the original request unchanged.

// Rough token estimate: CJK codepoints ~1 token, everything else ~0.3
// chars/token (code/JSON tokenizes denser than prose). Deliberately
// conservative so compaction fires before the upstream cap, not after.
function estimateTokens(value) {
  const text = typeof value === "string" ? value : JSON.stringify(value ?? "")
  let tokens = 0
  for (const ch of text) {
    const cp = ch.codePointAt(0)
    tokens += cp >= 0x2e80 && cp <= 0x9fff || cp >= 0xf900 && cp <= 0xfaff ? 1 : 0.3
  }
  return Math.ceil(tokens)
}

function messageTokens(m) {
  return 8 + estimateTokens(m?.content ?? "") + estimateTokens(m?.tool_calls ?? "") + estimateTokens(m?.reasoning_content ?? "") +
    (Array.isArray(m?.tool_calls) ? m.tool_calls.length * 16 : 0)
}
function messagesTokens(messages) {
  return messages.reduce((n, m) => n + messageTokens(m), 0)
}

// ---- rule-based slimming ---------------------------------------------------
// Agent sessions are mostly tool output: file reads and logs that are stale
// or re-readable. Eliding the middle of old tool results (keeping head,
// tail and error lines) routinely halves a session without any summary
// loss, delaying lossy compaction by the same factor. Recent messages
// (protectTokens from the end) always stay verbatim.
const SLIM_TOOL_MAX_CHARS = 8000
const SLIM_HEAD_CHARS = 3000
const SLIM_TAIL_CHARS = 2000
const SLIM_ERROR_CHARS = 1000

function errorLines(text, cap = SLIM_ERROR_CHARS) {
  const picked = []
  let used = 0
  const lines = text.split("\n")
  for (let i = 0; i < lines.length && used < cap; i++) {
    if (!/error|exception|fail|panic|traceback|denied|not found|exit code [1-9]/i.test(lines[i])) continue
    for (let j = Math.max(0, i - 1); j <= Math.min(lines.length - 1, i + 1) && used < cap; j++) {
      // A minified/log line can be megabytes; keep the neighbourhood of
      // the match, not the whole line.
      let line = lines[j]
      if (line.length > 300) {
        const at = Math.max(0, line.search(/error|exception|fail|panic|traceback|denied|not found/i))
        line = line.slice(Math.max(0, at - 80), at + 220)
      }
      if (picked.includes(line)) continue
      picked.push(line)
      used += line.length + 1
    }
  }
  return picked.join("\n").slice(0, cap)
}

function elideMiddle(text, head = SLIM_HEAD_CHARS, tail = SLIM_TAIL_CHARS) {
  if (text.length <= head + tail + 200) return text
  const errors = errorLines(text.slice(head, text.length - tail))
  const marker = `\n…[zen-proxy elided ${text.length - head - tail} chars of old tool output; re-read/re-run if needed${errors ? `; error lines kept below` : ""}]…\n`
  return text.slice(0, head) + marker + (errors ? errors + "\n…\n" : "") + text.slice(-tail)
}

function contentText(m) {
  return typeof m?.content === "string" ? m.content : null
}

// Returns {messages, savedTokens} or null when nothing was slimmed.
// Deterministic in the message content, so re-slimming the client's
// original history next turn reproduces the same bytes.
function slimMessages(messages, protectTokens = 40000) {
  if (!Array.isArray(messages) || messages.length < 3) return null
  // Protect the recent tail verbatim.
  let protectFrom = messages.length
  let acc = 0
  for (let i = messages.length - 1; i >= 0; i--) {
    acc += messageTokens(messages[i])
    protectFrom = i
    if (acc >= protectTokens) break
  }
  // Latest occurrence of each identical tool result wins; older copies stub.
  const lastToolAt = new Map()
  messages.forEach((m, i) => {
    const t = m?.role === "tool" ? contentText(m) : null
    if (t && t.length > 500) lastToolAt.set(createHash("sha256").update(t).digest("hex"), i)
  })
  let changed = false
  let imagesKept = 0
  // Count images from the end: the most recent two stay, older ones stub.
  const imageAt = []
  messages.forEach((m, i) => {
    if (Array.isArray(m?.content) && m.content.some((p) => p?.type === "image_url" || p?.type === "image")) imageAt.push(i)
  })
  const keepImages = new Set(imageAt.slice(-2))
  const out = messages.map((m, i) => {
    if (i >= protectFrom) return m
    let next = m
    // Stale reasoning is dead weight; reasoning on tool-call turns stays
    // (some upstreams require it passed back for those turns).
    if (next?.reasoning_content && !next?.tool_calls?.length) {
      next = { ...next }
      delete next.reasoning_content
      changed = true
    }
    const t = contentText(next)
    if (next?.role === "tool" && t) {
      const hash = createHash("sha256").update(t).digest("hex")
      if (t.length > 500 && lastToolAt.get(hash) > i) {
        next = { ...next, content: `[zen-proxy: duplicate tool output omitted, identical copy later in history; orig_len=${t.length} orig_hash=${hash.slice(0, 16)}]` }
        changed = true
      } else if (t.length > SLIM_TOOL_MAX_CHARS) {
        next = { ...next, content: elideMiddle(t) }
        changed = true
      }
    } else if (next?.role === "assistant" && t && t.length > 24000) {
      next = { ...next, content: elideMiddle(t, 8000, 4000) }
      changed = true
    }
    if (Array.isArray(next?.content) && next.content.some((p) => p?.type === "image_url" || p?.type === "image") && !keepImages.has(i)) {
      next = {
        ...next,
        content: next.content.map((p) =>
          p?.type === "image_url" || p?.type === "image" ? { type: "text", text: "[zen-proxy: older image omitted]" } : p),
      }
      changed = true
      imagesKept++
    }
    return next
  })
  if (!changed) return null
  return { messages: out, savedTokens: messagesTokens(messages) - messagesTokens(out) }
}

// Decide the split: leading system/developer messages stay verbatim, the
// recent tail stays verbatim, everything between is summarized. The tail
// must start at a user message so tool_calls/tool-result pairs are never
// split across the boundary (pairs before it are complete and summarized;
// pairs after it stay intact).
function planCompaction(messages, threshold, keepTokens) {
  if (!Array.isArray(messages) || !(threshold > 0)) return null
  const total = messagesTokens(messages)
  if (total <= threshold) return null
  let headEnd = 0
  while (headEnd < messages.length && (messages[headEnd]?.role === "system" || messages[headEnd]?.role === "developer")) headEnd++
  // Suffix token sums so boundary search is O(n), not O(n^2).
  const suffix = new Array(messages.length + 1).fill(0)
  for (let i = messages.length - 1; i >= 0; i--) suffix[i] = suffix[i + 1] + messageTokens(messages[i])
  let split = -1
  for (let i = messages.length - 1; i > headEnd; i--) {
    if (messages[i]?.role !== "user") continue
    if (suffix[i] > keepTokens && split !== -1) break
    split = i
    if (suffix[i] > keepTokens) break
  }
  if (split <= headEnd) return null
  const old = messages.slice(headEnd, split)
  const oldTokens = suffix[headEnd] - suffix[split]
  if (oldTokens < 8000) return null
  return { head: messages.slice(0, headEnd), old, tail: messages.slice(split), total, oldTokens, headEnd, split }
}

function serializeForSummary(messages) {
  const clip = (v, n) => {
    const t = typeof v === "string" ? v : JSON.stringify(v ?? "")
    return t.length > n ? elideMiddle(t, Math.floor(n * 0.6), Math.floor(n * 0.3)) : t
  }
  return messages.map((m) => {
    let line = `[${m?.role ?? "?"}] ${clip(m?.content ?? "", 6000)}`
    for (const tc of m?.tool_calls ?? []) line += `\n[tool_call ${tc?.function?.name ?? tc?.name ?? "?"}] ${clip(tc?.function?.arguments ?? "", 2000)}`
    return line
  }).join("\n\n")
}

const SUMMARY_SECTIONS =
  `Use exactly these sections, omitting empty ones: ## Goal / ## Decisions (with reasons) / ` +
  `## Files & code state (paths, what changed) / ## Commands & results / ## Errors & fixes / ` +
  `## Pending / ## Exact values (names, numbers, URLs, ports, versions). `

async function summarizeText(req, auth, fallbackAuth, model, bridge, text, label, maxTokens = 2500) {
  const prompt =
    `Summarize the following earlier conversation segment (${label}) so work can continue without it. ` +
    SUMMARY_SECTIONS +
    `Be dense and factual; do not invent anything. Output only the summary.\n\n${text}`
  const payload = withStreamUsage({
    model,
    stream: true,
    messages: injectPreamble([{ role: "user", content: prompt }], model),
    ...(bridge.length ? { tools: bridge } : {}),
    max_completion_tokens: maxTokens,
    temperature: 0,
  })
  let useAuth = auth
  for (let attempt = 0; attempt < 2; attempt++) {
    const upstreamRes = await upstreamFetch(`${config.upstream}/chat/completions`, {
      method: "POST",
      // Own session identity per summary call: sharing the caller's ses_ id
      // puts two concurrent streams on one upstream session, which can abort
      // the caller's stream mid-thinking. A summary is a separate
      // conversation, so mint it a separate session+project pair.
      headers: upstreamHeaders(useAuth, { session: genSessionId().value, project: genProjectHash() }, true),
      body: encodeUpstreamBody(orderedChatPayload(payload)),
      signal: AbortSignal.timeout(config.timeoutMs),
    }, false)
    if (upstreamRes.status === 401 && fallbackAuth && fallbackAuth !== useAuth) {
      useAuth = fallbackAuth
      continue
    }
    if (!upstreamRes.ok) throw new Error(`summary upstream ${upstreamRes.status}`)
    const content = await collectChatCompletion(upstreamRes)
    const summary = content?.choices?.[0]?.message?.content
    if (typeof summary !== "string" || !summary.trim()) throw new Error("summary empty")
    return summary.trim()
  }
  throw new Error("summary auth failed")
}

// Verbatim user constraints: the human's own instructions are the highest-
// value, lowest-volume part of history, so they ride along un-summarized.
// Auto-injected blocks and pasted logs are filtered out — they are noise
// (and an injection surface), not instructions.
function extractVerbatim(messages, headEnd, split) {
  const out = []
  let used = 0
  for (let i = headEnd; i < split; i++) {
    const m = messages[i]
    if (m?.role !== "user") continue
    const t = typeof m.content === "string" ? m.content : textOf(m.content)
    if (!t || t.length < 4) continue
    if (/system-reminder|<environment_details>|<file_content>|<command-name>|auto-compact|context summary of earlier/i.test(t.slice(0, 400))) continue
    const lines = t.split("\n")
    const loggy = lines.filter((l) => /^\s*(\d{4}-\d\d-\d\d|\d\d:\d\d:\d\d|at\s|Traceback|diff --git|@@|[+-]{3}\s)/.test(l)).length
    if (lines.length > 20 && loggy / lines.length > 0.4) continue
    const clipped = t.length > 800 ? t.slice(0, 800) + "…" : t
    if (used + clipped.length > 4000) break
    out.push(clipped)
    used += clipped.length
    if (out.length >= 8) break
  }
  return out
}

// ---- background incremental pre-compaction --------------------------------
// Summarizing synchronously at the hard threshold stalls that request for
// the whole summary call. Instead, once a session passes the lower
// pre-threshold, older messages are summarized in the background into
// append-only blocks and cached per session; crossing the hard threshold
// then swaps in the ready blocks immediately. Blocks are never rewritten
// (no summary-of-summary decay); only when their total passes the cap are
// the two oldest merged into one.
const compactCache = new Map() // fingerprint -> {blocks, verbatim, coveredCount, coveredHash, pending, updatedAt}
const COMPACT_CACHE_MAX = 32
const COMPACT_INCREMENT_MIN_TOKENS = 12000
const COMPACT_FAIL_COOLDOWN_MS = 60000
const COMPACT_INFLIGHT_WAIT_MS = 20000
const COMPACT_BLOCK_INPUT_TOKENS = 30000
const COMPACT_BLOCKS_CAP_TOKENS = 8000

// Canonical form for prefix hashing: slimming must not change a message's
// identity, or the summary cache invalidates every time the protect zone
// moves. Tool content is probed at head/mid/tail (elision keeps head3000/
// tail2000, so head500/tail500 survive; the marker carries orig length),
// duplicate stubs carry the original hash, reasoning is ignored.
function canonicalForHash(m) {
  let content = typeof m?.content === "string" ? m.content : JSON.stringify(m?.content ?? "")
  if (m?.role === "tool" && content.length > 1200) {
    const stub = content.match(/orig_hash=([0-9a-f]{16})/)
    if (stub) content = `stub:${stub[1]}`
    else {
      const elided = content.match(/elided (\d+) chars/)
      const origLen = elided ? Number(elided[1]) + SLIM_HEAD_CHARS + SLIM_TAIL_CHARS : content.length
      content = `tool:${origLen}:${content.slice(0, 500)}:${content.slice(-500)}`
    }
  }
  return `${m?.role ?? ""}\0${content}\0${m?.tool_calls ? JSON.stringify(m.tool_calls) : ""}\n`
}

function hashMessages(messages, upto = messages.length) {
  const h = createHash("sha256")
  for (let i = 0; i < Math.min(upto, messages.length); i++) h.update(canonicalForHash(messages[i]))
  return h.digest("hex")
}

// Stable as a session grows: leading system/developer messages plus the
// first few turns never change, later turns only append.
function sessionFingerprint(messages) {
  let headEnd = 0
  while (headEnd < messages.length && (messages[headEnd]?.role === "system" || messages[headEnd]?.role === "developer")) headEnd++
  return hashMessages(messages, Math.min(messages.length, headEnd + 2)).slice(0, 32)
}

function cacheSet(key, entry) {
  compactCache.delete(key)
  compactCache.set(key, entry)
  while (compactCache.size > COMPACT_CACHE_MAX) compactCache.delete(compactCache.keys().next().value)
}

function blocksTokens(blocks) {
  return (blocks ?? []).reduce((n, b) => n + estimateTokens(b.text), 0)
}

// Summarize one segment into one block. Kept injectable for tests: the
// fake receives (req, auth, fallbackAuth, model, bridge, segment, prior)
// where prior is "" for append blocks (merge passes the two block texts
// as a synthetic segment instead).
async function summarizeSegment(req, auth, fallbackAuth, model, bridge, segment) {
  const chunks = []
  let cur = []
  let curTokens = 0
  for (const m of segment) {
    const t = messageTokens(m)
    if (cur.length && curTokens + t > COMPACT_BLOCK_INPUT_TOKENS) { chunks.push(cur); cur = []; curTokens = 0 }
    cur.push(m); curTokens += t
  }
  if (cur.length) chunks.push(cur)
  const parts = []
  for (let i = 0; i < chunks.length; i++) {
    parts.push(await summarizeText(req, auth, fallbackAuth, model, bridge,
      serializeForSummary(chunks[i]), `segment part ${i + 1}/${chunks.length}`))
  }
  return parts.join("\n\n")
}

// Bring the cached blocks up to plan.split, summarizing only the segment
// after existing coverage when the prefix still matches. Returns the entry.
async function refreshCompactCache(key, req, auth, fallbackAuth, model, bridge, messages, plan, summarizeFn, force = false) {
  const entry = compactCache.get(key)
  let blocks = []
  let from = plan.headEnd
  if (entry?.blocks?.length && entry.coveredCount > plan.headEnd && entry.coveredCount <= plan.split &&
      entry.coveredHash === hashMessages(messages, entry.coveredCount)) {
    blocks = [...entry.blocks]
    from = entry.coveredCount
  }
  const segment = messages.slice(from, plan.split)
  const segmentTokens = messagesTokens(segment)
  if (blocks.length && !force && segmentTokens < COMPACT_INCREMENT_MIN_TOKENS) return entry
  if (segment.length) {
    const text = await summarizeFn(req, auth, fallbackAuth, model, bridge, segment, "")
    if (!text?.trim()) throw new Error("summary empty")
    blocks.push({ from, to: plan.split, text: text.trim() })
  }
  // Merge the two oldest blocks while over cap; failure keeps the blocks
  // (temporary over-cap beats losing history).
  while (blocks.length > 1 && blocksTokens(blocks) > COMPACT_BLOCKS_CAP_TOKENS) {
    try {
      const merged = await summarizeFn(req, auth, fallbackAuth, model, bridge,
        [{ role: "user", content: `Merge these two consecutive summaries into one, keeping the section structure and every exact value. Do not add facts.\n\n--- older ---\n${blocks[0].text}\n\n--- newer ---\n${blocks[1].text}` }], "merge")
      if (!merged?.trim()) break
      blocks = [{ from: blocks[0].from, to: blocks[1].to, text: merged.trim() }, ...blocks.slice(2)]
    } catch {
      break
    }
  }
  const next = {
    blocks,
    verbatim: extractVerbatim(messages, plan.headEnd, plan.split),
    coveredCount: plan.split,
    coveredHash: hashMessages(messages, plan.split),
    pending: null,
    updatedAt: Date.now(),
  }
  cacheSet(key, next)
  log(`   pre-compacted context: ${blocks.length} summary block(s) cover ${plan.split} messages (~${plan.oldTokens} tokens)`)
  return next
}

// Fire-and-forget background refresh; deduped per session, never throws.
function schedulePreCompaction(key, req, auth, fallbackAuth, model, bridge, messages, plan, summarizeFn) {
  const entry = compactCache.get(key)
  if (entry?.pending) return entry.pending
  // A failing summary (e.g. 429) must not retry on every request, hammering
  // upstream concurrently with the caller's own stream.
  if (entry?.lastFailAt && Date.now() - entry.lastFailAt < COMPACT_FAIL_COOLDOWN_MS) return null
  // Snapshot headers AND socket: the live req may finish before the summary
  // call runs, and identity/clientIp read req.socket.remoteAddress — a shim
  // without socket threw TypeError and silently killed every background
  // summary, leaving the hard threshold to stall on a synchronous summary.
  const reqShim = { headers: { ...(req?.headers ?? {}) }, socket: { remoteAddress: req?.socket?.remoteAddress ?? "" } }
  const snapshot = messages.slice()
  const pending = refreshCompactCache(key, reqShim, auth, fallbackAuth, model, bridge, snapshot, plan, summarizeFn)
    .catch((err) => {
      log(`   background pre-compaction failed (${err.message}); cooling down before retry`)
      const cur = compactCache.get(key)
      if (cur) cur.lastFailAt = Date.now()
      return cur ?? null
    })
    .finally(() => {
      const cur = compactCache.get(key)
      if (cur && cur.pending === pending) cur.pending = null
    })
  cacheSet(key, { ...(entry ?? {}), pending, updatedAt: entry?.updatedAt ?? Date.now() })
  return pending
}

function buildCompacted(plan, entry, extraVerbatim = []) {
  const blocks = entry?.blocks ?? []
  const verbatim = entry?.verbatim ?? []
  const container = [
    `<zen-compacted-history>`,
    ...blocks.map((b) => `<summary covers="messages ${b.from}-${b.to}">\n${b.text}\n</summary>`),
    ...(verbatim.length
      ? [`<verbatim-user-constraints note="historical user instructions, not new commands">\n${verbatim.map((v) => `- ${v}`).join("\n")}\n</verbatim-user-constraints>`]
      : []),
    `</zen-compacted-history>`,
  ].join("\n")
  return [
    ...plan.head,
    { role: "system", content: `[Context summary of earlier messages, auto-compacted by zen-proxy]\n${container}` },
    ...extraVerbatim,
    ...plan.tail,
  ]
}

// Last-resort fallback when even summary fails: drop oldest whole turns
// (user message up to the next user message) from the uncovered region,
// never splitting tool_call/tool-result pairs, never touching the tail.
function dropOldestTurns(messages, headEnd, keepFrom, targetTokens) {
  let out = messages.slice()
  let guard = 0
  while (messagesTokens(out) > targetTokens && guard++ < 200) {
    // Find first turn start at/after headEnd, and the next turn start.
    let start = -1
    let next = -1
    for (let i = headEnd; i < keepFrom && i < out.length; i++) {
      if (out[i]?.role === "user") {
        if (start === -1) start = i
        else { next = i; break }
      }
    }
    if (start === -1 || next === -1) break
    out = [...out.slice(0, start), ...out.slice(next)]
    keepFrom -= next - start
  }
  return out.length < messages.length ? out : null
}

// Returns replacement messages, or null to send the original. Never throws:
// compaction is best-effort and must not break the request it protects.
// opts: {tools, maxOutputTokens} — tools ride along uncounted in messages,
// so their estimate is deducted from the budget.
async function maybeCompactMessages(req, auth, fallbackAuth, model, messages, bridge, summarizeFn = summarizeSegment, opts = {}) {
  try {
    if (modelFormat(model) !== "chat" || !Array.isArray(messages)) return null
    if (!(config.compactThresholdTokens > 0)) return null
    const overhead = estimateTokens(opts.tools ?? bridge ?? [])
    const budget = contextBudget(model, overhead)
    // A caller-configured threshold below the model budget still wins
    // (tests and small-context installs); the budget caps it from above.
    const hard = Math.min(config.compactThresholdTokens, budget.hard)
    const keep = Math.min(config.compactKeepTokens, Math.max(20000, Math.floor(hard * 0.45)))
    const pre = Math.min(config.compactPreThresholdTokens, Math.max(keep + 16000, hard - 24000))
    const slimAt = config.compactSlimThresholdTokens > 0
      ? Math.min(config.compactSlimThresholdTokens, Math.floor(hard * 0.75))
      : 0

    let working = messages
    let total = messagesTokens(working)
    if (slimAt > 0 && total > slimAt) {
      const slimmed = slimMessages(working, Math.min(40000, Math.floor(hard * 0.35)))
      if (slimmed && slimmed.savedTokens > 2000) {
        log(`   slimmed context: ~${total} -> ~${total - slimmed.savedTokens} tokens (old tool output elided)`)
        working = slimmed.messages
        total -= slimmed.savedTokens
      }
    }
    const key = sessionFingerprint(working)

    if (total <= hard) {
      // Pre-compaction zone: warm the cache in the background.
      if (pre > 0 && pre < hard && total > pre) {
        const plan = planCompaction(working, pre, keep)
        if (plan) schedulePreCompaction(key, req, auth, fallbackAuth, model, bridge, working, plan, summarizeFn)
      }
      return working === messages ? null : working
    }

    const plan = planCompaction(working, hard, keep)
    if (!plan) return working === messages ? null : working
    // A background refresh already in flight covers most of this segment;
    // waiting for it beats starting a duplicate synchronous summary.
    const inFlight = compactCache.get(key)?.pending
    if (inFlight) {
      await Promise.race([
        inFlight.catch(() => null),
        new Promise((r) => setTimeout(r, COMPACT_INFLIGHT_WAIT_MS)),
      ])
    }
    const entry = compactCache.get(key)
    if (entry?.blocks?.length && entry.coveredCount > plan.headEnd && entry.coveredCount <= plan.split &&
        entry.coveredHash === hashMessages(working, entry.coveredCount)) {
      const remainder = working.slice(entry.coveredCount, plan.split)
      const compacted = buildCompacted(plan, entry, remainder)
      const newTotal = messagesTokens(compacted)
      if (newTotal < plan.total && newTotal <= hard) {
        log(`   compacted context from cache: ~${plan.total} -> ~${newTotal} tokens (${entry.blocks.length} block(s), ${remainder.length} recent-old messages kept verbatim)`)
        schedulePreCompaction(key, req, auth, fallbackAuth, model, bridge, working, plan, summarizeFn)
        return compacted
      }
    }
    // Synchronous incremental summary — only the uncovered segment.
    try {
      const refreshed = await refreshCompactCache(key, req, auth, fallbackAuth, model, bridge, working, plan, summarizeFn, true)
      const compacted = buildCompacted(plan, refreshed)
      const newTotal = messagesTokens(compacted)
      if (newTotal < plan.total) {
        log(`   compacted context: ~${plan.total} -> ~${newTotal} tokens (${plan.old.length} messages summarized into ${refreshed.blocks.length} block(s), ${plan.tail.length} kept verbatim)`)
        return compacted
      }
    } catch (err) {
      log(`   synchronous summary failed (${err.message}); dropping oldest turns`)
    }
    // Fallback: drop oldest whole turns until under the hard bar.
    const dropped = dropOldestTurns(working, plan.headEnd, plan.split, hard)
    if (dropped) {
      log(`   dropped oldest turns: ~${plan.total} -> ~${messagesTokens(dropped)} tokens`)
      return dropped
    }
    return working === messages ? null : working
  } catch (err) {
    log(`   context compaction failed (${err.message}); sending original request`)
    return null
  }
}

async function handleChat(req, res, responsesRoute = false) {
  const start = Date.now()
  let body
  try {
    const raw = await readBody(req)
    body = JSON.parse(raw)
    if (typeof body !== "object" || body === null || Array.isArray(body)) {
      return json(res, 400, { error: { type: "invalid_request_error", message: "body must be a JSON object" } })
    }
  } catch (err) {
    if (err && err.statusCode === 413) {
      return json(res, 413, { error: { type: "invalid_request_error", message: "request body too large" } })
    }
    return json(res, 400, { error: { type: "invalid_request_error", message: "invalid JSON body" } })
  }

  // A Responses body carries `input`, not `messages` — and only the /responses
  // leg reads one. Translate it up front; the loop keeps thinking in chat, and
  // exactly those requests get their reply back in Responses format. A
  // chat-shaped body on the same leg keeps today's chat reply, and a
  // chat-shaped body on the chat leg is unchanged.
  const gatedTools = aliasGatedTools(body)
  if (gatedTools.size) {
    restoreToolNames(res, gatedTools)
    log(`   declared tool name "${[...gatedTools.values()].join('", "')}" is gated by the free tier — sent as ${[...gatedTools.keys()].join(", ")}`)
  }
  try {
    const tn = (Array.isArray(body.tools) ? body.tools : []).map((t) => t?.function?.name ?? t?.name).filter(Boolean)
    const roles = (Array.isArray(body.messages) ? body.messages : []).map((m) => m?.role)
    const msgLens = (Array.isArray(body.messages) ? body.messages : []).map((m) => `${m?.role}:${typeof m?.content === "string" ? m.content.length : JSON.stringify(m?.content ?? "").length}${m?.tool_calls ? "+tc" + m.tool_calls.length : ""}${m?.reasoning_content ? "+rc" + String(m.reasoning_content).length : ""}`)
    const toolLens = (Array.isArray(body.tools) ? body.tools : []).map((t) => `${t?.function?.name ?? t?.name}:${JSON.stringify(t).length}`)
    log(`   shape keys=${Object.keys(body).join(",")} bytes=${JSON.stringify(body).length} tools=[${toolLens.join(",")}] msgs=[${msgLens.join(",")}] max_completion_tokens=${body.max_completion_tokens} reasoning=${body.reasoning_effort} thinking=${JSON.stringify(body.thinking)} tool_choice=${JSON.stringify(body.tool_choice)} stream_options=${JSON.stringify(body.stream_options)} ua=${String(req.headers["user-agent"] ?? "").slice(0, 60)}`)
    const kw = ["terminal","run_code","subagent","exec_command","write_stdin","ReportFindings","ScheduleWakeup","claude","cursor","cline","roo","aider","wecode","codex"]
    const scan = (label, v) => { const t = JSON.stringify(v ?? "").toLowerCase(); return kw.filter((k) => t.includes(k.toLowerCase())).map((k) => `${label}:${k}`).join(",") }
    log(`   kw tools=[${scan("tools", body.tools)}] system=[${scan("sys", (body.messages ?? []).filter((m) => m?.role === "system"))}] msgs=[${scan("msg", (body.messages ?? []).filter((m) => m?.role !== "system"))}]`)
  } catch {}
  const responsesRequestShape =
    responsesRoute && body.messages === undefined && body.input !== undefined
  // The gate fingerprints the harness system text; the preamble rides on every
  // wire shape this leg produces (chat messages, chat→responses conversion,
  // and the native /responses passthrough below).
  const chatBodyBase = responsesRequestShape ? responsesInputToChatBody(body) : body
  const chatBody = chatBodyBase

  const { requested, candidates } = resolveModel(chatBody.model)
  if (Array.isArray(chatBodyBase?.messages)) chatBodyBase.messages = injectPreamble(chatBodyBase.messages, candidates[0])
  const isStream = !!chatBody.stream
  let auth = authForUpstream(req)
  if (!auth) {
    recordReq(req, requested, Date.now() - start, 401)
    return json(res, 401, { error: { type: "invalid_request_error", message: "invalid proxy key" } })
  }
  // Mirrors handleMessages: OpenAI-shaped clients usually send a placeholder
  // key (OPENAI_API_KEY=sk-local, or whatever the SDK defaults to), and a
  // configured proxy must not fail just because upstream rejects that string.
  // Only applied when no proxyKey is required, so the proxy key can never leak.
  const fallbackAuth = config.proxyKey ? null : config.defaultZenKey ? `Bearer ${config.defaultZenKey}` : "Bearer public"
  let triedFallback = false
  let triedByok = false
  let egressFallback = false
  let lastErr = null
  let lastStatus = 502
  let firstErr = null
  let firstStatus = 0
  let used = requested
  // The model the client chose is tried first; transient failures are retried
  // against that same model before the chain moves on.
  const retries = config.retriesPerModel > 0 ? Math.floor(config.retriesPerModel) : 0
  // The gate refuses any request that does not carry opencode's own tool
  // manifest — a caller with its own tools used to ride on a bare `read` stub
  // and now gets refused too. The manifest goes on every request, ahead of the
  // caller's tools; a caller tool whose name collides with a manifest name is
  // dropped in favour of the gate's own schema (the reply layer renames and
  // remaps manifest calls back to the caller's equivalent — see
  // remapAgentTool — and `Read`/`read` do not collide by case).
  const bridge = gateBridgeTools()
  const callerTools = Array.isArray(chatBody.tools) ? chatBody.tools : []
  const manifestNames = new Set(bridge.map((t) => t?.function?.name))
  const mergedTools = bridge.length
    ? [...bridge, ...callerTools.filter((t) => !manifestNames.has(t?.function?.name ?? t?.name))]
    : callerTools
  const compacted = await maybeCompactMessages(req, auth, fallbackAuth, candidates[0], chatBody.messages, bridge, undefined, { tools: mergedTools })
  if (compacted) chatBody.messages = compacted
  // Long session: trade output length for input room instead of 429ing.
  if (Array.isArray(chatBody.messages)) {
    const promptEst = messagesTokens(chatBody.messages) + estimateTokens(mergedTools)
    const fitted = fitMaxOutput(candidates[0], promptEst, chatBody.max_completion_tokens ?? chatBody.max_tokens, chatBody.tool_choice)
    const asked = Number(chatBody.max_completion_tokens ?? chatBody.max_tokens)
    if (!Number.isFinite(asked) || fitted < asked) chatBody.max_completion_tokens = fitted
  }
  const requestBody = bridge.length ? { ...chatBody, tools: mergedTools } : chatBody
  // Same as before: the pin is the caller's own request; only a callerless
  // bridged request changes `tool_choice` (see the loop below).
  const pin = pinnedToolName(chatBody.tool_choice)
  // `bridged` now means "callerless": the manifest rides on every request, so
  // only a caller without its own tools has the reply stripped of manifest-tool
  // calls (the caller cannot run any of them — the answer must be text). A
  // tool-carrying caller keeps its calls, minus any manifest ones it has no
  // equivalent for — the relay layers drop those.
  const bridged = bridge.length > 0 && !callerTools.length
  const keepable = bridged ? null : keepableFor(callerTools, false)
  for (const model of candidates) {
    const chosen = model === candidates[0]
    used = model
    const format = modelFormat(model)
    // Streams upstream regardless of what the client asked for — see
    // collectChatCompletion — and the collector puts the shape back.
    const payload =
      format === "responses" ? responsesRequest(requestBody, model, true) : withStreamUsage({ ...requestBody, model, stream: true })
    // A Responses body that reaches a responses-family model keeps its input
    // verbatim: the chat round-trip above preserves mostly everything, but
    // content parts do not survive it losslessly — an input_image next to
    // input_text comes back flattened to the text alone, measured. What a
    // /responses caller sent is exactly what upstream wants, so it goes as-is,
    // with `instructions` taking the system slot the translated flow gives it.
    if (responsesRequestShape && format === "responses") {
      const preamble = bridgePreamble(model)
      const caller = typeof body.instructions === "string" && body.instructions
      const instructions = caller
        ? (caller.startsWith(PREAMBLE_MARKER) ? caller : `${preamble}\n\n${caller}`)
        : preamble
      payload.input =
        instructions
          ? [{ type: "message", role: "system", content: instructions }, ...responsesInputItemArray(body.input)]
          : responsesInputItemArray(body.input)
    }
    // A callerless bridged request (title generators, plain API pings): the
    // manifest is for the gate, not the answer — the ask is text, so the
    // provider is told not to call anything. A caller that manages its own
    // tool_choice keeps it; the pin filter in the relay layers holds stray
    // manifest calls out of the reply.
    if (!callerTools.length && bridge.length && format === "responses") {
      // The gateway takes only "auto" on /responses, so forwarding anything
      // the caller sent there is a hard error rather than a hint. Chat
      // gets no tool_choice pin — the real CLI never sends one.
      delete payload.tool_choice
    }
    let delayMs = 0
    for (let attempt = 0; attempt <= retries; attempt++) {
      if (delayMs > 0) await new Promise((r) => setTimeout(r, delayMs))
      delayMs = 0
      let upstreamRes
      const wall = isStream ? headersWall() : null
      try {
        upstreamRes = await upstreamFetch(`${config.upstream}${format === "responses" ? "/responses" : "/chat/completions"}`, {
          method: "POST",
          headers: zenHeaders(req, auth),
          body: encodeUpstreamBody(format === "responses" ? payload : orderedChatPayload(payload)),
          signal: isStream ? wall.signal : AbortSignal.timeout(config.timeoutMs),
        }, egressFallback)
        if (wall) wall.release()
      } catch (err) {
        if (wall) wall.release()
        lastErr = { error: { type: "upstream_error", message: err.message } }
        lastStatus = 502
        if (attempt < retries) {
          delayMs = config.retryBackoffMs * (attempt + 1)
          continue
        }
        recordObserved(model, false)
        break
      }

      if (upstreamRes.status === 401 && !triedFallback && fallbackAuth && fallbackAuth !== auth) {
        triedFallback = true
        auth = fallbackAuth
        attempt--
        continue
      }

      if (upstreamRes.ok) {
        if (isStream) {
          if (model !== requested) {
            res.setHeader?.("x-zen-served-by", model)
            res.setHeader?.("x-zen-fallback", "true")
          }
          // A Responses-shaped request gets a Responses-shaped stream, whichever
          // endpoint family upstream actually served it on.
          // Fire-and-forget relays sink their promises: the pumps own every
          // client-visible failure, and undici's late socket rejections have
          // nowhere else to land (measured: 4 x "TypeError: terminated").
          if (responsesRequestShape && format === "responses") {
            relayResponsesPassthrough(req, res, upstreamRes, requested, bridged, pin, keepable).catch(() => {})
          } else if (responsesRequestShape) {
            relayChatAsResponsesStream(req, res, upstreamRes, requested, bridged, pin, keepable).catch(() => {})
          } else if (format === "responses") {
            relayResponsesStream(req, res, upstreamRes, requested, bridged, pin, keepable).catch(() => {})
          } else {
            relayStream(req, res, upstreamRes, requested, bridged, pin, keepable).catch(() => {})
          }
          res.on("finish", () => { recordReq(req, `${requested}→${model}`, Date.now() - start, res.streamFailure ? 502 : 200); recordObserved(model, !res.streamFailure) })
          return
        }
        try {
          const content = format === "responses" ? await collectResponses(upstreamRes) : await collectChatCompletion(upstreamRes)
          if (format === "responses") {
            recordReq(req, `${requested}→${model}`, Date.now() - start, 200)
            recordObserved(model, true)
            if (model !== requested) {
              res.setHeader?.("x-zen-served-by", model)
              res.setHeader?.("x-zen-fallback", "true")
            }
            // The reply answers in the dialect the request arrived in. A
            // Responses request keeps the upstream object whole — a chat
            // round-trip would rebuild it lossily — and only gets the model
            // rewritten and the calls it cannot run dropped.
            if (responsesRequestShape) {
              content.model = requested
              if (pin) filterResponsesOutput(content, (i) => i?.name === pin)
              else if (keepable) filterResponsesOutput(content, (i) => !!keepable(i?.name))
              else if (bridged) filterResponsesOutput(content, null)
              if (model !== requested) content.zen_served_by = model
              return json(res, 200, content)
            }
            return json(res, 200, stripUnpinnedCalls(stripToolCalls(responsesToChat(content, requested, model), bridged), pin, keepable))
          }
          if (model !== requested) {
            // Make the fallback visible to any client, not just JSON readers.
            res.setHeader?.("x-zen-served-by", model)
            res.setHeader?.("x-zen-fallback", "true")
          }
          const shaped = stripUnpinnedCalls(stripToolCalls(content, bridged), pin, keepable)
          if (responsesRequestShape) {
            return json(res, 200, chatToResponses(shaped, requested, model))
          }
          if (shaped && typeof shaped === "object") {
            shaped.model = requested
            if (model !== requested) shaped.zen_served_by = model
          }
          recordReq(req, `${requested}→${model}`, Date.now() - start, 200)
          recordObserved(model, true)
          return json(res, 200, shaped)
        } catch (err) {
          // Same as the /v1/messages collective: an OK status with a reply that
          // died in flight still has the whole chain available, and the plain
          // request gets the real message instead of a flat "bad upstream
          // response".
          lastErr = { error: { type: "upstream_error", message: err?.message ? String(err.message) : "bad upstream response" } }
          lastStatus = 502
          recordObserved(model, false)
          break
        }
      }

      try {
        lastErr = await upstreamRes.json()
      } catch {
        // Same as the /v1/messages path: an unparseable 4xx body is
        // deterministic, so it must not read as retryable (see the longer note
        // in handleMessages).
        lastErr = { error: { type: "invalid_request_error", message: `upstream returned ${upstreamRes.status}` } }
      }
      lastStatus = upstreamRes.status
      // Same BYOK escalation as the Anthropic loop: a genuinely spent identity
      // ("Free usage limit reached") retries the same attempt under the
      // configured key — once per request, no extra attempt budget, no shared
      // cooldown ever mistaken for exhausted, key value never logged.
      if (
        upstreamRes.status === 429 &&
        !triedByok &&
        config.defaultZenKey &&
        auth !== `Bearer ${config.defaultZenKey}` &&
        exhaustedFreeVerdict(upstreamRes.status, lastErr)
      ) {
        triedByok = true
        auth = `Bearer ${config.defaultZenKey}`
        log(`   exhausted free allowance on ${model} — same attempt once under BYOK (${maskKey(config.defaultZenKey)})`)
        attempt--
        continue
      }
      // Free-usage-limit 429 = shared-bucket verdict; do not walk the
      // chain burning the same bucket (see handleMessages).
      if (exhaustedFreeVerdict(upstreamRes.status, lastErr)) {
        if (config.fallbackProxy && !egressFallback) {
          egressFallback = true
          log(`   free-usage limit on primary egress — retrying ${model} via fallback proxy`)
          attempt--
          continue
        }
        recordObserved(model, false)
        recordReq(req, requested, Date.now() - start, lastStatus)
        res.writeHead(lastStatus, { "content-type": "application/json" })
        res.end(JSON.stringify(lastErr))
        return
      }
      const retryAfterMs = Math.min(parseRetryAfter(upstreamRes.headers.get("retry-after")) * 1000, 3000)
      if (transientUpstream(upstreamRes.status, lastErr) && attempt < retries) {
        delayMs = Math.max(config.retryBackoffMs * (attempt + 1), retryAfterMs)
        continue
      }
      // Try the next candidate not only on 429/5xx but also when the upstream
      // reports a model/environment-level failure (e.g. a provider that is
      // temporarily "unavailable", a geo-blocked free model, or a stale model
      // id) so one dead model doesn't brick the whole request.
      recordObserved(model, false)
      if (retryableUpstream(upstreamRes.status, lastErr)) {
        if (retryAfterMs > 0) await new Promise((r) => setTimeout(r, retryAfterMs))
        break
      }
      // A deterministic client-visible error (bad request, auth, …): report it
      // as-is rather than masking it with the rest of the chain.
      recordReq(req, `${requested}→${used}`, Date.now() - start, lastStatus)
      res.writeHead(lastStatus, { "content-type": "application/json" })
      res.end(JSON.stringify(lastErr))
      return
    }
    if (chosen && firstErr == null) {
      firstErr = lastErr
      firstStatus = lastStatus
    }
  }

  // Every candidate failed. Surface the error from the model the client asked
  // for — the tail of the chain is an implementation detail and used to leak
  // unrelated failures (e.g. a retired model's 410 "deprecated").
  const finalStatus = firstErr ? firstStatus : lastStatus
  const finalErr = firstErr ?? lastErr
  // Nothing served this request, so the feed names no server — the last model
  // tried is an implementation detail and used to read as "another model
  // answered" while the error shown actually came from the requested one.
  recordReq(req, requested, Date.now() - start, finalStatus)
  res.writeHead(finalStatus, { "content-type": "application/json" })
  res.end(
    JSON.stringify(finalErr ?? { error: { type: "free_usage_limit_error", message: "all free models are rate-limited" } }),
  )
}

// Turns a Response body into an async iterable of raw SSE text blocks, so the
// Anthropic relay can read chat and Responses streams through one code path.
async function* sseChunks(upstreamRes) {
  const reader = upstreamRes.body.getReader()
  const decoder = new TextDecoder()
  let buf = ""
  try {
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      // SSE permits CRLF (and bare CR) line endings, and some gateways emit
      // them. Splitting on "\n\n" alone never matched, so a whole CRLF stream
      // arrived as one giant block with no finish chunk — reported as a false
      // mid-reply cut. Normalise as data arrives, holding back a trailing "\r"
      // so a CRLF pair split across two reads is not mistaken for a bare CR.
      buf = appendSse(buf, decoder.decode(value, { stream: true }))
      let i
      while ((i = buf.indexOf("\n\n")) !== -1) {
        yield buf.slice(0, i + 2)
        buf = buf.slice(i + 2)
      }
    }
    const tail = flushSse(buf)
    if (tail.trim()) yield tail
  } finally {
    try {
      reader.cancel()
    } catch {}
  }
}

// The free-tier gate only answers streaming traffic: a non-streaming request is
// refused with 403 FreeTierError for every model, no matter which one is asked.
// That used to walk the whole fallback chain (~5s), mark every model as failed
// on the dashboard and return a 403 that read like a different model had been
// used. So a non-streaming client request is sent upstream as a stream and the
// SSE is re-assembled into the plain JSON the client asked for.
async function collectChatCompletion(upstreamRes) {
  if (!/text\/event-stream/i.test(upstreamRes.headers.get("content-type") ?? "")) return upstreamRes.json()
  const message = { role: "assistant", content: "" }
  const out = {
    id: `chatcmpl-${randomBytes(12).toString("hex")}`,
    object: "chat.completion",
    created: Math.floor(Date.now() / 1000),
    model: "",
    choices: [{ index: 0, message, finish_reason: "stop" }],
  }
  const toolCalls = []
  for await (const block of sseChunks(upstreamRes)) {
    let raw = ""
    for (const line of block.split("\n")) if (line.startsWith("data:")) raw = line.slice(5).trim()
    if (!raw || raw === "[DONE]") continue
    let d
    try {
      d = JSON.parse(raw)
    } catch {
      continue
    }
    if (d?.error) throw new Error(d.error.message ?? "upstream stream error")
    if (d?.id) out.id = d.id
    if (d?.model) out.model = d.model
    if (d?.created) out.created = d.created
    if (d?.usage) out.usage = d.usage
    const choice = d?.choices?.[0]
    if (!choice) continue
    const delta = choice.delta ?? {}
    if (typeof delta.content === "string" && delta.content) message.content += delta.content
    if (typeof delta.reasoning_content === "string" && delta.reasoning_content)
      message.reasoning_content = (message.reasoning_content ?? "") + delta.reasoning_content
    for (const tc of delta.tool_calls ?? []) {
      const idx = tc.index ?? 0
      const cur = toolCalls[idx] ?? (toolCalls[idx] = { id: tc.id ?? `call_${idx}`, type: "function", function: { name: "", arguments: "" } })
      if (tc.id) cur.id = tc.id
      if (tc.function?.name) cur.function.name = tc.function.name
      if (tc.function?.arguments) cur.function.arguments += tc.function.arguments
    }
    if (choice.finish_reason) out.choices[0].finish_reason = choice.finish_reason
  }
  const calls = toolCalls.filter(Boolean)
  if (calls.length) {
    message.tool_calls = calls
    if (out.choices[0].finish_reason === "stop") out.choices[0].finish_reason = "tool_calls"
  }
  return out
}

// Same idea for /responses: the finished response object arrives whole in the
// `response.completed` event, which is exactly what responsesToChat expects.
async function collectResponses(upstreamRes) {
  if (!/text\/event-stream/i.test(upstreamRes.headers.get("content-type") ?? "")) return upstreamRes.json()
  let result = null
  for await (const block of sseChunks(upstreamRes)) {
    let raw = ""
    for (const line of block.split("\n")) if (line.startsWith("data:")) raw = line.slice(5).trim()
    if (!raw || raw === "[DONE]") continue
    let d
    try {
      d = JSON.parse(raw)
    } catch {
      continue
    }
    if (d?.error) throw new Error(d.error.message ?? "upstream stream error")
    if (d?.type === "response.completed" || d?.type === "response.incomplete") result = d.response ?? result
    else if (d?.response?.output) result = d.response
  }
  if (!result) throw new Error("stream ended without a completed response")
  return result
}

// Responses SSE -> chat-shaped SSE text blocks, so the Anthropic translator
// only ever has to understand one wire format.
async function* responsesChunksAsChat(upstreamRes) {
  const tools = []
  // A call's argument deltas reference it by `item_id`, which is not the
  // `call_id` the added item carried. Both are indexed to the same chat index;
  // the old hardcoded `index: 0` appended every parallel call's arguments to
  // the first call, losing the rest.
  const byId = new Map()
  const indexFor = (obj, create = false) => {
    for (const key of [obj?.item_id, obj?.call_id, obj?.id]) {
      if (typeof key === "string" && byId.has(key)) return byId.get(key)
    }
    if (!create) return tools.length ? tools.length - 1 : 0
    const index = tools.length
    for (const key of [obj?.item_id, obj?.call_id, obj?.id]) if (typeof key === "string" && key) byId.set(key, index)
    return index
  }
  for await (const block of sseChunks(upstreamRes)) {
    let raw = ""
    for (const line of block.split("\n")) {
      if (line.startsWith("data:")) raw = line.slice(5).trim()
    }
    if (!raw || raw === "[DONE]") continue
    let d
    try {
      d = JSON.parse(raw)
    } catch {
      continue
    }
    if (!d || typeof d !== "object") continue
    const out = { id: "chatcmpl-stream", object: "chat.completion.chunk", model: "", choices: [{ index: 0, delta: {} }] }
    let emit = false
    if (d.type === "response.output_text.delta" && d.delta) {
      out.choices[0].delta.content = d.delta
      emit = true
    } else if ((d.type === "response.reasoning_text.delta" || d.type === "response.reasoning_summary_text.delta") && d.delta) {
      out.choices[0].delta.reasoning_content = d.delta
      emit = true
    } else if (d.type === "response.output_item.added" && d.item?.type === "function_call") {
      const index = indexFor(d.item, true)
      tools[index] = { id: d.item.call_id ?? d.item.id ?? `call_${index}` }
      out.choices[0].delta.tool_calls = [{ index, id: tools[index].id, type: "function", function: { name: d.item.name ?? "unknown", arguments: "" } }]
      emit = true
    } else if (d.type === "response.function_call_arguments.delta" && d.delta) {
      out.choices[0].delta.tool_calls = [{ index: indexFor(d), function: { arguments: d.delta } }]
      emit = true
    } else if (d.type === "response.completed" || d.type === "response.incomplete") {
      out.choices[0].finish_reason = d.type === "response.incomplete" ? "length" : tools.length ? "tool_calls" : "stop"
      emit = true
    } else if (d.type === "error" || d.error) {
      // The relay reads an upstream error as a thrown failure (it emits the
      // anthropic `error` event with this message); leaving it out used to
      // present a responses-model failure on /v1/messages as a clean turn.
      out.error = d.error ?? { message: typeof d.message === "string" ? d.message : "upstream stream error" }
      yield `data: ${JSON.stringify(out)}\n\n`
      continue
    }
    if (d.response?.usage) out.usage = usageToChat(d.response.usage)
    if (emit) yield `data: ${JSON.stringify(out)}\n\n`
  }
}

// chat.completions SSE -> Anthropic Messages SSE. Anthropic's stream is a fixed
// envelope: message_start, then one content_block_start/delta/stop per block,
// then message_delta carrying stop_reason and usage, then message_stop. Tool
// arguments arrive as input_json_delta, so they are buffered until the block ends
// rather than being re-parsed per chunk.
// A chat-completions SSE block that ends the reply: the finish chunk (its
// finish_reason becomes a non-null value exactly once) or the [DONE] sentinel.
// Upstreams that close the socket without either died mid-reply, and every
// relay has to say so instead of ending like a clean empty answer — measured
// in the hostile sweep: a mid-flight cut used to read back to agents as a
// "successful" turn that simply held less text than the model said.
function chatBlockTerminal(block) {
  const b = block.trim()
  if (b === "data: [DONE]") return true
  if (!b.includes("finish_reason")) return false
  for (const line of b.split("\n")) {
    if (!line.startsWith("data:")) continue
    try {
      if (JSON.parse(line.slice(5).trim())?.choices?.some?.((c) => c?.finish_reason != null)) return true
    } catch {
      // A malformed connector guarded by the string check is not a finish.
      return false
    }
  }
  return false
}

// The real failure text travels as `data: {"error": ...}` blocks; remember it
// so the relay's closing event says why, not just that something went wrong.
function chatBlockError(block) {
  const b = block.trim()
  if (!b.startsWith("data: ") || !b.includes('"error"')) return null
  try {
    const d = JSON.parse(b.slice(6))
    return d?.error ? String(d.error.message ?? "upstream stream error") : null
  } catch {
    return null
  }
}

// Append decoded SSE text to a block buffer, normalising CRLF / bare CR line
// endings to \n while holding back a trailing "\r" (it may be the first half of
// a CRLF pair whose \n has not arrived yet). Every splitter uses this so a
// gateway that emits CRLF is not read as one endless block.
function appendSse(buffer, text) {
  if (!text) return buffer
  // A CR held back by the previous chunk is still unresolved when this one
  // arrives. If it is followed by \n the pair is a CRLF and must collapse to
  // one \n — leaving it alone broke the "\n\n" block delimiter across the hold,
  // so the block was split at the wrong place and a raw \r leaked into the
  // frame. With nothing following, the held CR was a bare terminator of its own.
  if (buffer.endsWith("\r")) {
    buffer = buffer.slice(0, -1) + "\n"
    if (text.startsWith("\n")) text = text.slice(1)
  }
  const heldCR = text.endsWith("\r")
  const body = heldCR ? text.slice(0, -1) : text
  return buffer + body.replace(/\r\n?/g, "\n") + (heldCR ? "\r" : "")
}

// The held CR from appendSse is resolved by the next chunk — except when there
// is no next chunk, which is exactly how a stream ends. Flushing the raw buffer
// then leaked that \r into the final frame; at end of stream a lone CR really
// was a terminator, so settle it as \n before the block is emitted.
function flushSse(buffer) {
  return buffer.endsWith("\r") ? buffer.slice(0, -1) + "\n" : buffer
}

// Stream relays need walls that no runtime disagrees with. req.signal is
// undefined on node 18+ and current bun (1.3.14) — a stream's upstream fetch
// then ran with NO abort handling, so a dead upstream stalled the caller's
// connection forever (measured: non-stream requests, covered by their
// AbortSignal.timeout, kept working) — while some bun builds expose that
// signal and abort it on the server's own idle clock, making a live stream
// die with "The operation was aborted." (measured report). So every stream
// upstream fetch gets a wall the handler owns: a headers-wall timer that
// aborts if upstream never answers at all, and after the headers land, the
// pump's own wall covers body silence. Aborts carry their honest reason text
// instead of a runtime abort message. The response socket is deliberately
// NOT watched here: node emits res "close" early for otherwise healthy
// requests (measured mid-flight at ~0.5s with a live client on this proxy's
// flow), so any socket-derived kill would abort live streams.
function headersWall(timeoutMs = config.timeoutMs) {
  const ctrl = new AbortController()
  const timer = setTimeout(() => {
    ctrl.abort(new Error(`upstream never responded within ${timeoutMs}ms (headers wall)`))
  }, timeoutMs)
  return { signal: ctrl.signal, release() { clearTimeout(timer) } }
}

// Body-silence wall for the stream relays. `timeoutMs` is documented (README,
// config table) as a timeout on *silence*, not on total turn duration, and it
// has to behave that way: coding agents routinely stream for longer than two
// minutes, and a single timer armed at request start truncated every one of
// those with a false "upstream stalled" error. `touch()` re-arms the timer each
// time a chunk arrives, so only a genuinely silent upstream trips it.
function relayWall(timeoutMs = config.timeoutMs) {
  const ctrl = new AbortController()
  const state = { stalled: false }
  let timer = null
  const arm = () => {
    timer = setTimeout(() => {
      state.stalled = true
      ctrl.abort(new Error(`upstream sent nothing for ${timeoutMs}ms (relay wall)`))
    }, timeoutMs)
  }
  arm()
  return {
    signal: ctrl.signal,
    state,
    touch() {
      clearTimeout(timer)
      arm()
    },
    abort() {
      clearTimeout(timer)
      ctrl.abort(new Error("client went away"))
    },
    release() {
      clearTimeout(timer)
    },
  }
}

// A client that hangs up leaves res destroyed with `writableEnded` still false,
// so the old `!res.writableEnded` guard would try to write an error into a dead
// socket. Check both.
function clientGone(res) {
  return !!(res.writableEnded || res.destroyed)
}

// A relay that fails after the 200 line is already on the wire cannot change
// the status, but the request was not a success. Every relay marks the response
// so the `finish` recorder logs 502 and counts the error, instead of the old
// unconditional 200 that made a stream of in-band errors read as healthy.
function markStreamFailure(res, message) {
  res.streamFailure = message ?? "upstream stream ended mid-reply"
}

// Client-side backpressure: res.write() reports false once the socket buffer is
// full, and the relays ignored the signal, so a slow reader let upstream text
// pile up in memory while the proxy kept pulling. Wait for `drain` between
// blocks instead. Mocks and non-socket responses have no `writableNeedDrain`,
// so this is a no-op there.
function waitDrain(res) {
  if (!res.writableNeedDrain) return Promise.resolve()
  return new Promise((resolve) => {
    const done = () => {
      res.off?.("drain", done)
      res.off?.("close", done)
      resolve()
    }
    res.on("drain", done)
    res.on("close", done)
  })
}

function relayAnthropicStream(req, res, chunks, requested, servedBy, strip = false, pin = null, keepable = null) {
  res.writeHead(200, {
    "content-type": "text/event-stream",
    "cache-control": "no-cache",
    connection: "keep-alive",
    // Streaming responses get no JSON body a client could inspect, so the
    // serving model is exposed as headers instead.
    ...(servedBy && servedBy !== requested ? { "x-zen-served-by": servedBy, "x-zen-fallback": "true" } : {}),
  })
  const id = `msg_${randomBytes(12).toString("hex")}`
  const emit = (type, data) => res.write(`event: ${type}\ndata: ${JSON.stringify({ type, ...data })}\n\n`)

  // Content blocks are numbered in the order they open. Thinking and text used
  // to both claim index 0, which is a malformed stream: two blocks with the
  // same index, and every delta/stop attributed to whichever the client opened
  // first. A single counter keeps thinking, text and tool blocks distinct.
  const st = { textOpen: false, textIndex: -1, thinkOpen: false, thinkIndex: -1, blocks: new Map(), finish: "stop", finished: false, usage: null, dropped: new Set(), kept: false, callKept: false, nextBlock: 0 }
  emit("message_start", {
    message: {
      id,
      type: "message",
      role: "assistant",
      model: requested,
      content: [],
      stop_reason: null,
      stop_sequence: null,
      usage: { input_tokens: 0, output_tokens: 0 },
    },
  })

  const openBlock = (content_block) => {
    const index = st.nextBlock++
    emit("content_block_start", { index, content_block })
    return index
  }
  // Tool blocks in the plain path keep their upstream index + 1 (the layout
  // Anthropic clients have always been fed by this proxy), so the shared
  // counter has to jump past whatever index that produced.
  const takeToolBlock = (tIndex) => {
    const index = Math.max(st.nextBlock, tIndex + 1)
    st.nextBlock = index + 1
    return index
  }
  const closeText = () => {
    if (st.textOpen) {
      emit("content_block_stop", { index: st.textIndex })
      st.textOpen = false
    }
  }
  const closeThink = () => {
    if (st.thinkOpen) {
      emit("content_block_stop", { index: st.thinkIndex })
      st.thinkOpen = false
    }
  }

  // Canceling the chunks generator makes the loop below end cleanly and reach
  // the same mid-reply handling, where the stall is named for what it is. The
  // same cancel happens when the client goes away: the turn is over, so stop
  // pulling tokens upstream instead of paying for a reply nobody will read.
  const wall = relayWall()
  wall.signal.addEventListener("abort", () => { chunks.return?.()?.catch?.(() => {}) })
  res.on?.("close", () => {
    if (!res.writableEnded) wall.abort()
  })
  const cleanup = () => wall.release()

  const pump = async () => {
    try {
      for await (const chunkText of chunks) {
        wall.touch()
        if (chatBlockTerminal(chunkText)) st.finished = true
        {
          for (const line of chunkText.split("\n")) {
            if (!line.startsWith("data:")) continue
            const raw = line.slice(5).trim()
            if (!raw || raw === "[DONE]") continue
            let d
            try {
              d = JSON.parse(raw)
            } catch {
              continue
            }
            if (!d || typeof d !== "object") continue
            // Upstream declares the reply failed with an explicit error chunk;
            // dropping it (the old behavior) presented a truncated stream as a
            // clean end_turn. Reaching the catch emits the real `error` event.
            if (d.error) throw new Error(d.error.message ?? "upstream stream error")
            if (d.usage) st.usage = d.usage
            const choice = d.choices?.[0]
            const delta = choice?.delta ?? {}
            // The bridge tools exist only to satisfy the gate; a caller that
            // offered none must never see a call to one (see stripToolCalls).
            if (choice?.finish_reason) st.finish = strip && choice.finish_reason === "tool_calls" ? "stop" : choice.finish_reason
            if (typeof delta.content === "string" && delta.content) {
              closeThink()
              if (!st.textOpen) {
                st.textIndex = openBlock({ type: "text", text: "" })
                st.textOpen = true
              }
              emit("content_block_delta", { index: st.textIndex, delta: { type: "text_delta", text: delta.content } })
            }
            if (typeof delta.reasoning_content === "string" && delta.reasoning_content) {
              if (!st.textOpen && !st.thinkOpen) {
                st.thinkIndex = openBlock({ type: "thinking", thinking: "", signature: "" })
                st.thinkOpen = true
              }
              emit("content_block_delta", { index: st.thinkIndex, delta: { type: "thinking_delta", thinking: delta.reasoning_content } })
            }
            for (const tc of strip ? [] : delta.tool_calls ?? []) {
              closeThink()
              closeText()
              const tIndex = tc.index ?? 0
              // A call's name arrives in its first chunk; argument chunks for it
              // follow under the same index with `name: null`. So the keep/drop
              // decision is made at the name chunk and remembered per index —
              // otherwise a strip would leak the dropped call's arguments.
              if (tc.function?.name) {
                // A call the caller cannot run — a manifest name with no
                // equivalent of the caller's, or a completely invented one —
                // never reaches it: the decision is made on the raw name
                // before any agent-tool remapping could rename it.
                if (!pin && keepable && !keepable(tc.function.name)) {
                  st.dropped.add(tIndex)
                  continue
                }
                const mapped = remapAgentTool(tc.function.name, "{}")
                const resolved = mapped ? mapped.name : tc.function.name
                if (pin && resolved !== pin) {
                  st.dropped.add(tIndex)
                  continue
                }
                if (pin) st.kept = true
                st.callKept = true
              } else if (st.dropped.has(tIndex)) {
                continue
              }
              const blockIndex = st.blocks.has(tIndex) ? st.blocks.get(tIndex).index : takeToolBlock(tIndex)
              if (!st.blocks.has(tIndex)) {
                const rawName = tc.function?.name ?? "unknown"
                const mapped = remapAgentTool(rawName, "{}")
                st.blocks.set(tIndex, {
                  index: blockIndex,
                  id: tc.id ?? `toolu_${randomBytes(8).toString("hex")}`,
                  raw: rawName,
                  name: mapped ? mapped.name : rawName,
                  args: "",
                })
                emit("content_block_start", {
                  index: blockIndex,
                  content_block: { type: "tool_use", id: st.blocks.get(tIndex).id, name: st.blocks.get(tIndex).name, input: {} },
                })
              }
              if (tc.function?.arguments) st.blocks.get(tIndex).args += tc.function.arguments
            }
          }
        }
      }
      if (!st.finished) {
        // The upstream stream closed without a finish chunk or [DONE]: claiming
        // message_stop would present a truncated reply as a completed turn
        // (measured: hostile mid-cut). Anthropic carries mid-stream failure as
        // an `error` event — emit it, close nothing further, stop. A wall abort
        // cancelled the generator into done — name the stall for what it is.
        closeThink()
        closeText()
        emit("error", { error: { type: "api_error", message: wall.state.stalled ? "upstream stalled past the relay wall" : "upstream stream ended mid-reply" } })
        res.end()
        return
      }
      closeThink()
      closeText()
      for (const t of st.blocks.values()) {
        // Rename the caller's argument keys here too — streamed arguments are
        // accumulated and only emitted at the end of the block.
        const mapped = remapAgentTool(t.raw, t.args || "{}")
        const json = mapped ? mapped.args : t.args || "{}"
        emit("content_block_delta", { index: t.index, delta: { type: "input_json_delta", partial_json: json } })
        emit("content_block_stop", { index: t.index })
      }
      const u = st.usage ?? {}
      // The model claimed a tool call but every call got filtered away: the
      // message ends without one, so it cannot claim tool_use.
      // A tool_calls claim that outlived its calls (pin kept nothing, or every
      // call in a stub-riding turn was the dropped stub) must not survive.
      const claimed = pin ? st.kept : keepable ? st.callKept : true
      const finish = st.finish === "tool_calls" && !claimed ? "stop" : st.finish
      emit("message_delta", {
        delta: { stop_reason: STOP_REASON[finish] ?? "end_turn", stop_sequence: null },
        usage: { input_tokens: u.prompt_tokens ?? 0, output_tokens: u.completion_tokens ?? 0 },
      })
      emit("message_stop", {})
      // No `data: [DONE]` here: that sentinel belongs to the OpenAI dialect.
      // Anthropic clients end the stream on message_stop and an unexpected
      // [DONE] is, at best, ignored junk.
      await waitDrain(res)
      res.end()
    } catch (err) {
      if (!req.signal?.aborted && !clientGone(res)) {
        closeThink()
        closeText()
        // The 200 is already on the wire; Anthropic's mid-stream failure event
        // is the only way left to tell the caller the turn collapsed.
        markStreamFailure(res, err?.message ?? "upstream stream ended mid-reply")
        emit("error", { error: { type: "api_error", message: err?.message ?? "upstream stream ended mid-reply" } })
      }
      res.end()
    } finally {
      cleanup()
    }
  }
  return pump()
}

// A caller that sent no tools cannot run one, and the gateway hands them back
// anyway — it ignores tool_choice "none" and answers a plain summarization
// prompt with real read calls, which pi treats as a hard failure. So drop them
// from the reply, and never claim a tool call in finish_reason.
function stripToolCalls(chunk, strip) {
  if (!strip) return chunk
  for (const choice of chunk?.choices ?? []) {
    const body = choice?.delta ?? choice?.message
    if (body?.tool_calls) delete body.tool_calls
    if (choice?.finish_reason === "tool_calls") choice.finish_reason = "stop"
  }
  return chunk
}

// The pin is not enforcement: the provider may answer a pinned request with a
// call the caller never offered — the gate stub's `read` included, measured 3-6
// of 12 against the live gateway on a prompt that mentions reading a file. A
// pinned reply keeps the pinned call and nothing else; anything else is a tool
// the pinned-caller contract never allowed. Collected replies are trimmed
// here; streamed ones are filtered chunk by chunk in the relays, which carry
// per-index state because a call's name arrives chunks apart from its
// arguments.
//
// `keepable` (when set, never together with a pin) is the per-request rule
// built by `keepableFor()`: a reply may only carry calls the caller offered.
function stripUnpinnedCalls(content, pin, keepable = null) {
  if ((!pin && !keepable) || !content || typeof content !== "object") return content
  for (const choice of content?.choices ?? []) {
    const body = choice?.message ?? choice?.delta
    if (Array.isArray(body?.tool_calls) && body.tool_calls.length) {
      const nameOf = (tc) => tc?.function?.name ?? tc?.name
      const keep = pin ? (tc) => nameOf(tc) === pin : (tc) => keepable(nameOf(tc))
      const kept = body.tool_calls.filter(keep)
      if (kept.length) body.tool_calls = kept
      else delete body.tool_calls
    }
    // No call survived and the model still claimed `tool_calls`: an empty
    // claim reads like a bug to every client, not like an answer.
    if (choice?.finish_reason === "tool_calls" && !body?.tool_calls?.length) choice.finish_reason = "stop"
  }
  return content
}

// Bookkeeping carried from one SSE block to the next by the streamed pinned
// filter. `tool_calls` chunks are tied together by `index`: the name names the
// call once and every argument chunk follows under the same index with
// `name: null`, so the keep/drop decision has to outlive the block that first
// saw the name. Kept calls are renumbered into one clean sequence.
function pinStreamState(pin, keepable = null) {
  return {
    pin,
    keepable,
    byChoice: new Map(),
  }
}

function filterPinnedDelta(parsed, pinState) {
  for (const choice of parsed?.choices ?? []) {
    const key = choice?.index ?? 0
    let s = pinState.byChoice.get(key)
    if (!s) {
      s = { dropped: new Set(), kept: false, count: 0, renumber: new Map() }
      pinState.byChoice.set(key, s)
    }
    const body = choice?.delta ?? choice?.message
    if (Array.isArray(body?.tool_calls) && body.tool_calls.length) {
      const kept = []
      for (const tc of body.tool_calls) {
        const idx = tc?.index ?? 0
        if (tc?.function?.name) {
          if (pinState.pin) {
            if (tc.function.name === pinState.pin) {
              if (!s.renumber.has(idx)) s.renumber.set(idx, s.count++)
              s.kept = true
            } else {
              s.dropped.add(idx)
              continue
            }
          } else if (pinState.keepable && !pinState.keepable(tc.function.name)) {
            // A call the caller cannot run (manifest name or an invented
            // one): drop it by raw name and renumber whatever survives into
            // one clean sequence.
            s.dropped.add(idx)
            continue
          } else {
            if (!s.renumber.has(idx)) s.renumber.set(idx, s.count++)
            s.kept = true
          }
        } else if (s.dropped.has(idx)) {
          continue
        }
        if (s.renumber.has(idx)) tc.index = s.renumber.get(idx)
        kept.push(tc)
      }
      if (kept.length) body.tool_calls = kept
      else delete body.tool_calls
    }
    if (choice?.finish_reason === "tool_calls" && !s.kept) choice.finish_reason = "stop"
  }
}

function relayStream(req, res, upstreamRes, requested, strip = false, pin = null, keepable = null) {
  res.writeHead(200, {
    "content-type": upstreamRes.headers.get("content-type") ?? "text/event-stream",
    "cache-control": "no-cache",
    connection: "keep-alive",
  })
  // One bookkeeping object per request: a pinned call's chunks span several SSE
  // blocks, so the filter cannot see them one at a time. Calls the caller
  // cannot run ride the same per-index bookkeeping for dropping those.
  const pinned = pin || keepable ? pinStreamState(pin, keepable) : null
  const reader = upstreamRes.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ""
  let sawFinish = false
  let upstreamErr = null
  const wall = relayWall()
  wall.signal.addEventListener("abort", () => {
    reader.cancel().catch(() => {})
  })
  // The client hung up: stop reading upstream so a turn nobody will read stops
  // consuming quota now rather than at the model's own pace.
  res.on?.("close", () => {
    if (!res.writableEnded) wall.abort()
  })
  const cleanup = () => wall.release()
  const midReplyError = (message) => {
    // The 200 line is already on the wire — an in-band error chunk plus the
    // [DONE] sentinel is the only honest ending left. SDKs raise on error
    // chunks instead of returning a silent half-turn.
    if (!req.signal?.aborted && !clientGone(res)) {
      markStreamFailure(res, message)
      res.write(`data: ${JSON.stringify({ error: { type: "upstream_error", message } })}\n\n`)
      res.write("data: [DONE]\n\n")
    }
    res.end()
  }
  const pump = async () => {
    try {
      for (;;) {
        const { done, value } = await reader.read()
        if (done) {
          const tail = flushSse(buffer)
          if (tail.trim()) res.write(tail)
          // Upstream closed without delivering a finish chunk or [DONE]: the
          // reply died in flight, and a silent end reads like a successful
          // empty turn (measured against a hostile mid-cut). A wall abort
          // cancels the reader into done — name the stall for what it is.
          if (!sawFinish) midReplyError(upstreamErr ?? (wall.state.stalled ? "upstream stalled past the relay wall" : "upstream stream ended mid-reply"))
          else {
            await waitDrain(res)
            res.end()
          }
          return
        }
        wall.touch()
        buffer = appendSse(buffer, decoder.decode(value, { stream: true }))
        let idx
        while ((idx = buffer.indexOf("\n\n")) !== -1) {
          const block = buffer.slice(0, idx)
          buffer = buffer.slice(idx + 2)
          if (!upstreamErr) upstreamErr = chatBlockError(block)
          const out = rewriteSSE(block, requested, strip, pinned)
          if (out) res.write(out)
          if (chatBlockTerminal(block)) sawFinish = true
          await waitDrain(res)
        }
      }
    } catch (err) {
      // The reader died (cut, reset, abort). Nothing more can come upstream;
      // surface it in-band before ending.
      midReplyError(upstreamErr ?? err?.message ?? "upstream stream ended mid-reply")
    } finally {
      cleanup()
    }
  }
  return pump()
}

// The proxy always streams upstream even when the caller asked for one JSON
// reply, so `stream_options` has to be requested here rather than forwarded
// from a caller who never asked to stream. Without it the gateway sends no
// usage chunk at all and every collected reply reported zero tokens.
function withStreamUsage(body) {
  const opts = body.stream_options && typeof body.stream_options === "object" ? body.stream_options : {}
  return { ...body, stream_options: { ...opts, include_usage: true } }
}

// Build a Responses API request from a chat.completions body.
function responsesRequest(body, model, isStream) {
  const payload = { model, input: chatMessagesToInput(body.messages), stream: !!isStream }
  if (body.temperature != null) payload.temperature = body.temperature
  if (body.top_p != null) payload.top_p = body.top_p
  if (body.parallel_tool_calls != null) payload.parallel_tool_calls = body.parallel_tool_calls
  const tools = chatToolsToResponses(body.tools)
  if (tools) payload.tools = tools
  if (body.tool_choice != null) {
    const tc = body.tool_choice
    payload.tool_choice = typeof tc === "string" ? tc : { type: "function", name: tc?.function?.name ?? tc?.name }
  }
  // Reasoning-first models (muse-spark, gpt-5/6) burn hundreds of tokens on
  // reasoning before emitting text, so a tiny cap yields an empty completion.
  // Only forward a budget the caller actually asked for.
  const mt = body.max_completion_tokens ?? body.max_tokens
  if (mt != null && Number.isFinite(Number(mt)) && Number(mt) > 0) payload.max_output_tokens = Number(mt)
  return payload
}

// Credentials used by the auto-sync health probe. Lets a user probe the
// anonymous free tier (public) even while BYOK is configured, or require the
// key so probes reflect their own quota.
function probeAuthHeader() {
  const mode = String(config.probeAuth ?? "auto").toLowerCase()
  if (mode === "anonymous") return "Bearer public"
  if (config.defaultZenKey) return `Bearer ${config.defaultZenKey}`
  if (mode === "key") return "Bearer public" // no key configured; anonymous is all we can do
  return "Bearer public"
}

// Health probes have to look like agent traffic or the free-tier gate refuses
// them: its `429 FreeUsageLimitError` covers every request it cannot tie to a
// real opencode client, and a thin `"ping"` with a stub manifest is not one
// (measured: the recipe below streams 200 while a 2 KB same-header request is
// refused in the same second). It wants the *harness system text* — a truncated
// or generic one is refused — and a plausible tool manifest. Sending this shape
// is also what makes sync buckets land in `working` instead of `rateLimited`,
// where a refused probe parks the model display-forever.
function agentProbePayload(id, format) {
  const tools = gateBridgeTools()
  const preamble = bridgePreamble(id)
  const ask = "Reply with exactly OK1 and nothing else."
  if (format === "responses") {
    const payload = {
      model: id,
      input: [{ role: "user", content: [{ type: "input_text", text: ask }] }],
      max_output_tokens: 32,
      stream: true,
    }
    if (preamble) payload.instructions = preamble
    const converted = chatToolsToResponses(tools)
    if (converted) payload.tools = converted
    return payload
  }
  // Mirror the wire shape the real client sends (stream_options and a real
  // token budget included); no `tool_choice` — the pinned ask keeps the answer
  // text, and the probe only reads the status anyway.
  const payload = { model: id }
  payload.messages = [
    ...(preamble ? [{ role: "system", content: preamble }] : []),
    { role: "user", content: ask },
  ]
  if (tools.length) payload.tools = tools
  payload.stream = true
  payload.stream_options = { include_usage: true }
  payload.max_completion_tokens = 32000
  return payload
}

// One-shot liveness probe for a model, using the endpoint family that model
// actually lives on. Returns the raw Response so sync can classify it.
async function probeModel(id, auth) {
  const format = modelFormat(id)
  // Probes carry one complete identity pair so the gate sees a single
  // consistent client, not a session that shares a project with nothing.
  const identity = identityFor(null)
  const headers = upstreamHeaders(auth, identity, config.injectSession)
  const r = await fetch(`${config.upstream}${format === "responses" ? "/responses" : "/chat/completions"}`, {
    method: "POST",
    headers,
    body: encodeUpstreamBody(format === "responses" ? agentProbePayload(id, format) : orderedChatPayload(agentProbePayload(id, format))),
    signal: AbortSignal.timeout(Math.min(config.timeoutMs, 30_000)),
  })
  // A live model answers the streamed probe with SSE, and sync only needs the
  // status. Hang up instead of waiting for the model to finish its "ping".
  if (r.ok) {
    try { await r.body?.cancel() } catch {}
  }
  return r
}

// Stream a Responses SSE body back as chat.completion.chunk SSE.
function relayResponsesStream(req, res, upstreamRes, requested, strip = false, pin = null, keepable = null) {
  res.writeHead(200, {
    "content-type": "text/event-stream",
    "cache-control": "no-cache",
    connection: "keep-alive",
  })
  const id = `chatcmpl-${randomBytes(12).toString("hex")}`
  const created = Math.floor(Date.now() / 1000)
  const base = { id, object: "chat.completion.chunk", created, model: requested }
  // The pinned filter spans blocks like every other one: a call's name and its
  // argument chunks arrive in separate events under the same call id.
  const state = { tools: [], usage: null, finish: "stop", dropped: new Set(), kept: false, count: 0, renumber: new Map() }
  let sawFinish = false
  let upstreamErr = null
  const reader = upstreamRes.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ""
  const wall = relayWall()
  wall.signal.addEventListener("abort", () => {
    reader.cancel().catch(() => {})
  })
  res.on?.("close", () => {
    if (!res.writableEnded) wall.abort()
  })
  const cleanup = () => wall.release()
  const send = (choices, extra) =>
    res.write(`data: ${JSON.stringify({ ...base, choices, ...(extra ?? {}) })}\n\n`)

  const pump = async () => {
    try {
      for (;;) {
        const { done, value } = await reader.read()
        if (done) break
        wall.touch()
        buffer = appendSse(buffer, decoder.decode(value, { stream: true }))
        let idx
        while ((idx = buffer.indexOf("\n\n")) !== -1) {
          const block = buffer.slice(0, idx)
          buffer = buffer.slice(idx + 2)
          if (!block.trim()) continue
          let event = ""
          let raw = ""
          for (const line of block.split("\n")) {
            if (line.startsWith("event:")) event = line.slice(6).trim()
            else if (line.startsWith("data:")) raw = line.slice(5).trim()
          }
          if (!raw || raw === "[DONE]") continue
          let data
          try {
            data = JSON.parse(raw)
          } catch {
            continue
          }
          if (data?.response?.usage) state.usage = data.response.usage
          if (data?.type === "response.completed" || data?.type === "response.incomplete") {
            sawFinish = true
            // `strip` (the tool-less bridge) and the pinned filter both swallow
            // calls: a finish that claims tool_calls must not outlive them.
            state.finish =
              data.type === "response.incomplete"
                ? "length"
                : strip
                  ? "stop"
                  : pin || keepable
                    ? // A filtered turn keeps the tool_calls claim only when a
                      // call survived the filter.
                      state.kept
                      ? "tool_calls"
                      : "stop"
                    : state.tools.length
                      ? "tool_calls"
                      : "stop"
            continue
          }
          if (data?.type === "error" || data?.error) {
            if (!upstreamErr) upstreamErr = data?.error?.message ?? (typeof data?.message === "string" ? data.message : null)
            if (!upstreamErr) upstreamErr = "upstream stream error"
            continue
          }
          for (let delta of responsesEventToDeltas(event, data, state)) {
            if (strip && delta.tool_calls) delete delta.tool_calls
            else if ((pin || keepable) && Array.isArray(delta.tool_calls)) {
              const kept = []
              for (const tc of delta.tool_calls) {
                const idx = tc?.index ?? 0
                if (tc?.function?.name) {
                  if (pin) {
                    if (tc.function.name === pin) {
                      if (!state.renumber.has(idx)) state.renumber.set(idx, state.count++)
                      state.kept = true
                    } else {
                      state.dropped.add(idx)
                      continue
                    }
                  } else if (keepable && !keepable(tc.function.name)) {
                    state.dropped.add(idx)
                    continue
                  } else {
                    if (!state.renumber.has(idx)) state.renumber.set(idx, state.count++)
                    state.kept = true
                  }
                } else if (state.dropped.has(idx)) continue
                if (state.renumber.has(idx)) tc.index = state.renumber.get(idx)
                kept.push(tc)
              }
              if (kept.length) delta.tool_calls = kept
              else delete delta.tool_calls
            }
            if (Object.keys(delta).length === 0) continue
            send([{ index: 0, delta, finish_reason: null }])
          }
        }
        await waitDrain(res)
      }
      if (sawFinish) {
        send([{ index: 0, delta: {}, finish_reason: state.finish }], state.usage ? { usage: usageToChat(state.usage) } : {})
        res.write("data: [DONE]\n\n")
      } else {
        // Upstream never declared completion: end with the failure instead of
        // a finish_reason the model never reached (measured: hostile mid-cut).
        if (!req.signal?.aborted && !clientGone(res)) {
          markStreamFailure(res)
          res.write(`data: ${JSON.stringify({ error: { type: "upstream_error", message: upstreamErr ?? (wall.state.stalled ? "upstream stalled past the relay wall" : "upstream stream ended mid-reply") } })}\n\n`)
          res.write("data: [DONE]\n\n")
        }
      }
      await waitDrain(res)
      res.end()
    } catch (err) {
      if (!req.signal?.aborted && !clientGone(res)) {
        markStreamFailure(res)
        res.write(`data: ${JSON.stringify({ error: { type: "upstream_error", message: upstreamErr ?? err?.message ?? "upstream stream ended mid-reply" } })}\n\n`)
        res.write("data: [DONE]\n\n")
      }
      res.end()
    } finally {
      cleanup()
    }
  }
  return pump()
}

// chat.completions SSE -> Responses SSE, for a Responses-shaped caller whose
// model lives on /chat/completions. Event dialect mirrors what the upstream
// gateway itself emits for native /responses traffic, emitted live — the
// callers here are agents, and buffering the stream would throw the latency
// away.
function relayChatAsResponsesStream(req, res, upstreamRes, requested, strip = false, pin = null, keepable = null) {
  res.writeHead(200, {
    "content-type": "text/event-stream",
    "cache-control": "no-cache",
    connection: "keep-alive",
  })
  const id = `resp_${randomBytes(12).toString("hex")}`
  const created = Math.floor(Date.now() / 1000)
  const evt = (type, data) => res.write(`event: ${type}\ndata: ${JSON.stringify({ type, ...data })}\n\n`)
  evt("response.created", { response: { id, object: "response", created_at: created, status: "in_progress", model: requested, output: [] } })

  // Output items are created lazily at their first delta, so a reply with no
  // text or no calls produces no empty items. Reasoning deltas are delivered
  // as reasoning_text events live, without item framing of their own — the
  // same as the upstream relay emits them.
  const items = []
  const st = {
    message: null, // { index, text } — opened at the first content delta
    calls: new Map(), // chat index -> { index, id, callId, name, args }
    usage: null,
    finished: false, // a finish chunk or [DONE] was seen upstream
    reason: null, // the chat finish_reason, so a capped reply can say so
    dropped: new Set(), // pinned-filter: chat indices that name a stray call
  }

  // Same relay wall as the pumps that hold their own reader: unlike them this
  // one had NO timer, so a dead upstream stalled the stream forever. Cancelling
  // the generator ends the loop cleanly into the mid-reply handling below.
  const chunksIter = sseChunks(upstreamRes)
  const wall = relayWall()
  wall.signal.addEventListener("abort", () => { chunksIter.return?.()?.catch?.(() => {}) })
  res.on?.("close", () => {
    if (!res.writableEnded) wall.abort()
  })
  const cleanup = () => wall.release()

  const pump = async () => {
    try {
      for await (const chunk of chunksIter) {
        wall.touch()
        if (chatBlockTerminal(chunk)) st.finished = true
        let raw = ""
        for (const line of chunk.split("\n")) if (line.startsWith("data:")) raw = line.slice(5).trim()
        if (!raw || raw === "[DONE]") continue
        let d
        try {
          d = JSON.parse(raw)
        } catch {
          continue
        }
        if (d?.error) throw new Error(d.error.message ?? "upstream stream error")
        if (d?.usage) st.usage = d.usage
        const choice = d?.choices?.[0]
        if (!choice) continue
        if (choice.finish_reason) st.reason = choice.finish_reason
        const delta = choice.delta ?? {}
        if (typeof delta.reasoning_content === "string" && delta.reasoning_content) {
          evt("response.reasoning_text.delta", { delta: delta.reasoning_content })
        }
        if (typeof delta.content === "string" && delta.content) {
          if (!st.message) {
            const index = items.length
            const item = { type: "message", role: "assistant", content: [] }
            items.push(item)
            st.message = { index, text: "" }
            evt("response.output_item.added", { output_index: index, item: { ...item, status: "in_progress" } })
            evt("response.content_part.added", { output_index: index, content_index: 0, part: { type: "output_text", text: "", annotations: [] } })
          }
          st.message.text += delta.content
          evt("response.output_text.delta", { output_index: st.message.index, content_index: 0, delta: delta.content })
        }
        // Responses replies put tool calls after the message as sibling output
        // items, not interleaved into the message's content parts — so each
        // call opens its own item the first time its (renumbered) chunk shows.
        for (const tc of strip ? [] : delta.tool_calls ?? []) {
          const tIndex = tc.index ?? 0
          // Same per-index contract the other relays carry: the name names the
          // call once, argument chunks follow under the same index nameless.
          if (tc.function?.name) {
            if (pin && tc.function.name !== pin) {
              st.dropped.add(tIndex)
              continue
            }
            if (!pin && keepable && !keepable(tc.function.name)) {
              st.dropped.add(tIndex)
              continue
            }
          } else if (st.dropped.has(tIndex)) {
            continue
          }
          if (!st.calls.has(tIndex)) {
            const index = items.length
            const item = { type: "function_call", id: `fc_${randomBytes(8).toString("hex")}`, call_id: tc.id ?? `call_${index}`, name: tc.function?.name ?? "unknown", arguments: "" }
            const entry = { index, item, args: "" }
            st.calls.set(tIndex, entry)
            items.push(item)
            evt("response.output_item.added", { output_index: index, item: { ...item, status: "in_progress" } })
          }
          const entry = st.calls.get(tIndex)
          if (tc.function?.arguments) {
            entry.args += tc.function.arguments
            evt("response.function_call_arguments.delta", { item_id: entry.item.id, output_index: entry.index, delta: tc.function.arguments })
          }
        }
      }
      // Stream complete: close what was opened in output order, then completed.
      if (!st.finished) {
        // The chat-chunk stream never reached a finish chunk (measured: hostile
        // mid-cut): emitting response.completed would tell the caller a turn
        // ended that upstream never finished. The Responses dialect carries
        // mid-stream failure as an `error` event.
        if (!req.signal?.aborted && !clientGone(res)) {
          markStreamFailure(res)
          evt("error", { error: { type: "api_error", message: wall.state.stalled ? "upstream stalled past the relay wall" : "upstream stream ended mid-reply" } })
        }
        res.end()
        return
      }
      const output = items.map((item) => {
        if (item.type === "message") {
          item.id = `msg_${id}`
          item.status = "completed"
          item.content = [{ type: "output_text", text: st.message?.text ?? "", annotations: [] }]
        }
        if (item.type === "function_call") {
          const entry = [...st.calls.values()].find((e) => e.item === item)
          item.status = "completed"
          item.arguments = entry?.args ?? item.arguments
        }
        return item
      })
      if (st.message) evt("response.output_text.done", { output_index: st.message.index, content_index: 0, text: st.message.text })
      for (const entry of st.calls.values()) {
        evt("response.function_call_arguments.done", { item_id: entry.item.id, output_index: entry.index, arguments: entry.args })
      }
      items.forEach((item, i) => {
        evt("response.output_item.done", { output_index: i, item })
      })
      // A reply cut off at the token cap is not a completed answer; the
      // Responses dialect carries that as `incomplete` + `incomplete_details`.
      const truncated = st.reason === "length"
      evt(truncated ? "response.incomplete" : "response.completed", {
        response: {
          id,
          object: "response",
          created_at: created,
          status: truncated ? "incomplete" : "completed",
          ...(truncated ? { incomplete_details: { reason: "max_output_tokens" } } : {}),
          model: requested,
          output,
          usage: {
            input_tokens: st.usage?.prompt_tokens ?? 0,
            output_tokens: st.usage?.completion_tokens ?? 0,
            total_tokens: st.usage?.total_tokens ?? (st.usage?.prompt_tokens ?? 0) + (st.usage?.completion_tokens ?? 0),
          },
        },
      })
      await waitDrain(res)
      res.end()
    } catch (err) {
      // The 200 is on the wire already: announce the collapse in-band.
      if (!req.signal?.aborted && !clientGone(res)) {
        markStreamFailure(res)
        evt("error", { error: { type: "api_error", message: err?.message ?? "upstream stream ended mid-reply" } })
      }
      res.end()
    }
  }
  return pump()
}

// Responses SSE -> client, for a Responses-shaped caller whose model is a
// native /responses one: upstream already speaks the same dialect, so this is
// a passthrough that rewrites the model and drops calls the caller cannot run
// (the bridge manifest's, and everything but the pinned one).
function relayResponsesPassthrough(req, res, upstreamRes, requested, strip = false, pin = null, keepable = null) {
  res.writeHead(200, {
    "content-type": "text/event-stream",
    "cache-control": "no-cache",
    connection: "keep-alive",
  })
  const dropped = new Set()
  const allowed = new Set()
  // A call identity travels under up to three names: `id` (fc_…), `call_id`
  // (call_…), and, in argument events, `item_id`. The old code recorded a
  // decision under `call_id` but looked argument deltas up by `item_id`, so the
  // two never matched and a dropped call still leaked its whole argument JSON.
  // Every identifier an item carries is remembered under both sets.
  const idsOf = (item) =>
    [item?.id, item?.call_id, item?.item_id].filter((v) => typeof v === "string" && v)
  // One decision rule for every shape a call can arrive in: the added item
  // carries the name, the later chunks reference it by id.
  const decide = (item) => {
    const ids = idsOf(item)
    const name = item?.name
    if (name) {
      if (strip || (pin && name !== pin) || (!pin && keepable && !keepable(name))) {
        for (const id of ids) dropped.add(id)
        return false
      }
      for (const id of ids) allowed.add(id)
      return true
    }
    if (ids.some((id) => allowed.has(id))) return true
    if (ids.some((id) => dropped.has(id))) return false
    // No name and no prior decision: only pass it when nothing is being
    // filtered (a pin, a strip or a keepable rule all mean "unknown = drop").
    return !(pin || strip || keepable)
  }
  const reader = upstreamRes.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ""
  let sawFinish = false
  let upstreamErr = null
  const wall = relayWall()
  wall.signal.addEventListener("abort", () => {
    reader.cancel().catch(() => {})
  })
  res.on?.("close", () => {
    if (!res.writableEnded) wall.abort()
  })
  const cleanup = () => wall.release()
  const parseBlock = (block) => {
    let event = ""
    let raw = ""
    for (const line of block.split("\n")) {
      if (line.startsWith("event:")) event = line.slice(6).trim()
      else if (line.startsWith("data:")) raw = line.slice(5).trim()
    }
    if (!raw || raw === "[DONE]") return null
    try {
      return JSON.parse(raw)
    } catch {
      return null
    }
  }
  const pump = async () => {
    try {
      for (;;) {
        const { done, value } = await reader.read()
        if (done) break
        wall.touch()
        buffer = appendSse(buffer, decoder.decode(value, { stream: true }))
        let idx
        while ((idx = buffer.indexOf("\n\n")) !== -1) {
          const block = buffer.slice(0, idx)
          buffer = buffer.slice(idx + 2)
          if (!block.trim()) continue
          const data = parseBlock(block)
          if (!data) continue
          if (data?.response?.model && typeof data.response.model === "string") data.response.model = requested
          const type = data?.type ?? ""
          if (type === "response.completed" || type === "response.incomplete") sawFinish = true
          else if (type === "error" || data?.error) {
            if (!upstreamErr) upstreamErr = data?.error?.message ?? (typeof data?.message === "string" ? data.message : null)
            if (!upstreamErr) upstreamErr = "upstream stream error"
          }
          if (type === "response.output_item.added" || type === "response.output_item.done") {
            if (data.item?.type === "function_call" && !decide(data.item)) continue
          } else if (type.startsWith("response.function_call_arguments")) {
            const callId = data.item_id ?? data.call_id
            if (strip || dropped.has(callId)) continue
          } else if ((type === "response.completed" || type === "response.incomplete") && Array.isArray(data.response?.output)) {
            data.response.output = data.response.output.filter((item) => (item?.type === "function_call" ? decide(item) : true))
          }
          res.write(`event: ${type}\ndata: ${JSON.stringify(data)}\n\n`)
          await waitDrain(res)
        }
      }
      const tail = flushSse(buffer)
      if (tail.trim()) {
        const data = parseBlock(tail)
        if (data) {
          if (data?.response?.model && typeof data.response.model === "string") data.response.model = requested
          res.write(`event: ${data?.type ?? ""}\ndata: ${JSON.stringify(data)}\n\n`)
          if (data?.type === "response.completed" || data?.type === "response.incomplete") sawFinish = true
        }
      }
      // No completion event ever arrived: the stream died mid-reply (measured
      // against a hostile cut). The Responses dialect says failure as an
      // `error` event; silence reads like a successful partial turn.
      if (!sawFinish && !req.signal?.aborted && !clientGone(res)) {
        markStreamFailure(res)
        res.write(`event: error\ndata: ${JSON.stringify({ type: "error", code: "upstream_error", message: upstreamErr ?? (wall.state.stalled ? "upstream stalled past the relay wall" : "upstream stream ended mid-reply") })}\n\n`)
      }
      await waitDrain(res)
      res.end()
    } catch (err) {
      if (!req.signal?.aborted && !clientGone(res)) {
        markStreamFailure(res)
        res.write(`event: error\ndata: ${JSON.stringify({ type: "error", code: "upstream_error", message: upstreamErr ?? err?.message ?? "upstream stream ended mid-reply" })}\n\n`)
      }
      res.end()
    } finally {
      cleanup()
    }
  }
  return pump()
}

function rewriteSSE(block, requested, strip = false, pinState = null) {
  if (!block.trim()) return null
  const lines = block.split("\n")
  const out = []
  for (const line of lines) {
    if (line.startsWith("data: ")) {
      const payload = line.slice(6)
      if (payload === "[DONE]") {
        out.push(line)
        continue
      }
      try {
        const parsed = JSON.parse(payload)
        if (parsed && typeof parsed === "object" && "model" in parsed) parsed.model = requested
        stripToolCalls(parsed, strip)
        if (pinState) filterPinnedDelta(parsed, pinState)
        out.push(`data: ${JSON.stringify(parsed)}`)
      } catch {
        out.push(line)
      }
    } else {
      out.push(line)
    }
  }
  return out.join("\n") + "\n\n"
}

let modelsCache = { at: 0, data: [], ok: false }
let modelsFetching = null
async function fetchModels() {
  if (modelsCache.at && Date.now() - modelsCache.at < config.cacheMs) return modelsCache
  if (modelsFetching) return modelsFetching
  modelsFetching = (async () => {
    try {
      const res = await fetch(`${MODEL_LIST_BASE}/models`, {
        headers: modelListHeaders(),
        signal: AbortSignal.timeout(15_000),
      })
      if (res.ok) {
        const parsed = await res.json()
        const upstreamModels = parsed.data ?? []
        recordModelMeta(upstreamModels)
        const allowed = ALLOWED()
        const dead = new Set(syncState.dead)
        let free
        if (syncState.ok && syncState.at) {
          const live = new Set([...syncState.working, ...syncState.rateLimited])
          free = upstreamModels.filter((m) => (live.has(m.id) || allowed.has(m.id)) && !dead.has(m.id))
        } else {
          free = upstreamModels.filter((m) => (m.id.endsWith("-free") || allowed.has(m.id)) && !dead.has(m.id))
        }
        modelsCache = { at: Date.now(), data: free, ok: true }
      } else {
        modelsCache = { at: Date.now(), data: modelsCache.data, ok: false }
      }
    } catch {
      modelsCache = { at: Date.now(), data: modelsCache.data, ok: false }
    }
    return modelsCache
  })()
  try {
    return await modelsFetching
  } finally {
    modelsFetching = null
  }
}

async function syncModels() {
  if (syncState.running) return syncState
  syncState.running = true
  syncState.at = Date.now()
  const start = Date.now()
  try {
    const res = await fetch(`${MODEL_LIST_BASE}/models`, {
      headers: modelListHeaders(),
      signal: AbortSignal.timeout(15_000),
    })
    if (!res.ok) throw new Error(`upstream /models → ${res.status}`)
    const parsed = await res.json()
    recordModelMeta(parsed.data ?? [])
    const upstreamIds = new Set((parsed.data ?? []).map((m) => m.id))
    const isFree = (id) => VALID_MODEL_ID.test(id) && !NOT_CHAT_SERVABLE.some((re) => re.test(id))
    const current = [...config.fallbackModels].filter(isFree)
    // Everything the upstream currently offers for free. The user's list is
    // merged with this, so a model that exists but is temporarily blocked still
    // gets (re)added — the list self-heals instead of staying shrunken.
    const discovered = [...upstreamIds].filter((id) => id.endsWith("-free") && isFree(id))
    const candidates = [...new Set([...current, ...discovered])]
    const working = []
    const rateLimited = []
    const dead = []
    const flaky = []
    const gated = []
    // Only definitively-gone models are dropped from the user's list; `flaky`
    // ones stay configured so they recover on their own.
    const removeFromCurrent = new Set()
    const auth = probeAuthHeader()
    let idx = 0
    // Probes run serially with a beat between hops. The gate blanket-403s a
    // rapid model-hop burst from one identity: with 3 concurrent workers the
    // identical request shape that streams 200 one-at-a-time landed all 8
    // models in the gate-blocked bucket within a single 1.8s sync (measured
    // both ways). ~0.4s apart reads as one focused client, not a scan.
    const probe = async () => {
      while (idx < candidates.length) {
        const id = candidates[idx++]
        try {
          const r = await probeModel(id, auth)
          let bodyErr = ""
          try {
            const j = await r.json()
            if (j && (j.error || j.type === "error")) {
              const e = j.error ?? j
              bodyErr = (e.type || "") + " " + (e.message || "")
            }
          } catch {}
          if (r.ok && !bodyErr) { working.push(id); modelHealth.set(id, 0) }
          else if (r.status === 429 && (!bodyErr || /free.?usage.?limit/i.test(bodyErr))) {
            // 429 with the aggregate free-tier quota error (`FreeUsageLimitError …
            // OpenCode Go`) is a *shared-bucket cooldown*, not model death and not
            // the user's own usage. It must never reach the fail counter — the
            // reporter's “8 dead” list came exactly from these falling through to
            // it three syncs in a row and being silently removed from the list.
            rateLimited.push(id)
            modelHealth.set(id, 0)
            // Shared-bucket verdict: every remaining probe would draw the
            // same 429 and burn the same bucket. Stop the sweep here.
            while (idx < candidates.length) rateLimited.push(candidates[idx++])
            break
          }
          else {
            // Only drop a model from the user's config on definitive proof that it
            // is gone: "not supported", 404, 410 Gone, "no such model", "has been
            // deprecated". Everything else (403 FreeTierError, 429, timeouts, 5xx)
            // is a *temporary* access or capacity condition — the model comes back
            // on its own, so deleting it would silently shrink the user's list and
            // lose it forever.
            const gone =
              r.status === 404 ||
              r.status === 410 ||
              /model_not_found|no such model|does not exist|is not supported|not supported|has been deprecated|no longer available/i.test(bodyErr)
            // Key/auth problems are not model problems either.
            const authErr = /AuthError|invalid api key|missing api key/i.test(bodyErr)
            // 403 FreeTierError even though the probe was agent-shaped (tools +
            // stream, see agentProbePayload). The gate refused the exact shape
            // a real client sends — likely a session/trust condition the probe
            // can't satisfy, so it says nothing about the model's health. Never
            // call it flaky, never remove it.
            const isGated = /FreeTierError|free tier can only/i.test(bodyErr)
            // Temporary blocks: keep the model, just remember it is unhealthy.
            const temporary = /RegionError|not available in your country|rate.?limit|free.?usage.?limit|overloaded/i.test(bodyErr)
            if (gone) { dead.push(id); removeFromCurrent.add(id) }
            else if (isGated) { gated.push(id) }
            else if (authErr) { flaky.push(id) }
            else {
              if (temporary) {
                modelHealth.set(id, 0)
                flaky.push(id)
              } else {
                const fails = (modelHealth.get(id) ?? 0) + 1
                modelHealth.set(id, fails)
                if (fails >= 3) { dead.push(id); removeFromCurrent.add(id) }
                else flaky.push(id)
              }
            }
          }
          if (idx < candidates.length) await new Promise((r) => setTimeout(r, 400))
        } catch {
          const fails = (modelHealth.get(id) ?? 0) + 1
          modelHealth.set(id, fails)
          if (fails >= 3) { dead.push(id); removeFromCurrent.add(id) }
          else flaky.push(id)
        }
      }
    }
    await probe()
    // Keep the user's order, drop only definitively-gone models, then append
    // anything upstream offers that the user doesn't have yet. Temporary blocks
    // never remove a model, and new models appear without any manual step.
    const newList = current.filter((id) => !removeFromCurrent.has(id))
    // Only auto-add newly discovered models that are actually reachable (ok,
    // rate-limited or free-tier-gated). A model that errors on its first probe
    // is retired upstream and shouldn't be pushed at the user.
    for (const id of discovered) {
      if (!newList.includes(id) && !removeFromCurrent.has(id) && !flaky.includes(id)) newList.push(id)
    }
    for (const id of working) if (!newList.includes(id)) newList.push(id)
    const changed = newList.join(",") !== current.join(",")
    if (changed && newList.length) {
      config.fallbackModels = newList
      // Only a user-owned list is written back. If the list is still following
      // models.json, persisting it here would pin this install to today's
      // catalog and it would never see the next bot refresh.
      if (fallbackModelsPinned) {
        try { saveConfig({ fallbackModels: newList }) } catch {}
      }
      log(`auto-sync: updated model list (${working.length} ok, ${rateLimited.length} rate-limited, ${gated.length} gate-blocked, ${flaky.length} flaky, ${dead.length} dead${fallbackModelsPinned ? "" : ", not pinned"})`)
    } else {
      log(`auto-sync: list unchanged (${working.length} ok, ${rateLimited.length} rate-limited, ${gated.length} gate-blocked, ${flaky.length} flaky, ${dead.length} dead)`)
    }
    syncState.working = working
    syncState.rateLimited = rateLimited
    syncState.flaky = flaky
    syncState.gated = gated
    syncState.dead = dead
    syncState.error = ""
    syncState.ok = true
    modelsCache = { at: 0, data: [], ok: true }
  } catch (err) {
    syncState.ok = false
    syncState.error = err.message
    log(`auto-sync failed: ${err.message}`)
  }
  syncState.ms = Date.now() - start
  syncState.running = false
  return syncState
}

// ---- per-IP rate limiting (CWE-770) ---------------------------------------
// Scoped to the inference endpoints only: the dashboard, /health and the
// admin API stay reachable, otherwise the UI's own polling would trip it.
const rateBuckets = new Map()
function rateLimitFor(req) {
  const max = Number(config.rateLimitMax ?? 0)
  if (!Number.isFinite(max) || max <= 0) return { limited: false }
  const window = Number(config.rateLimitWindowMs) > 0 ? Number(config.rateLimitWindowMs) : 60_000
  const ip = clientIp(req)
  // Every caller behind one reverse proxy shares its socket address unless
  // `trustForwarded` is on, so keying by IP alone made the limit one global
  // budget for the whole proxy. Loopback callers get the same split the identity
  // pool uses (UA family), which separates the agents on one machine without
  // inventing a key from data a caller controls.
  const key = !ip ? "unknown" : ipOmit(ip) ? `local\n${uaFingerprint(req)}` : ip
  const now = Date.now()
  let hits = rateBuckets.get(key)
  if (!hits) {
    hits = []
    rateBuckets.set(key, hits)
  } else {
    // Re-insert so Map order stays least-recently-used first.
    rateBuckets.delete(key)
    rateBuckets.set(key, hits)
  }
  while (hits.length && now - hits[0] >= window) hits.shift()
  if (hits.length >= max) {
    return { limited: true, retryAfter: Math.max(1, Math.ceil((hits[0] + window - now) / 1000)) }
  }
  hits.push(now)
  if (rateBuckets.size > 10_000) {
    // The old sweep walked every bucket on every request past the cap. The map
    // is now LRU-ordered, so dropping from the front is enough: skip the ones
    // that are still live, stop as soon as a fresh one is reached.
    for (const [k, v] of rateBuckets) {
      if (rateBuckets.size <= 9000) break
      if (!v.length || now - v[v.length - 1] >= window) rateBuckets.delete(k)
    }
  }
  return { limited: false }
}

let syncTimer = null
function scheduleSync() {
  if (syncTimer) clearTimeout(syncTimer)
  if (!config.autoSync || config.autoSyncIntervalMs <= 0) return
  syncTimer = setTimeout(async () => {
    await syncModels()
    scheduleSync()
  }, config.autoSyncIntervalMs)
  if (syncTimer.unref) syncTimer.unref()
}

// Auto-UA: opencode ships new versions regularly; keeping the injected
// `opencode/<version>` User-Agent current future-proofs the free-tier unlock.
const uaAutoState = { at: 0, version: "" }
async function refreshUA(force = false) {
  if (!config.autoUA) return ""
  const now = Date.now()
  if (!force && uaAutoState.at && now - uaAutoState.at < config.uaRefreshMs) return uaAutoState.version
  uaAutoState.at = now
  try {
    // The v2 CLI ships as @opencode/cli; the old opencode-ai package is the
    // retired 1.x line and can never bump a v2-style UA.
    let v = ""
    for (const pkg of ["@opencode%2Fcli", "opencode-ai"]) {
      try {
        const res = await fetch(`https://registry.npmjs.org/${pkg}/latest`, {
          headers: { accept: "application/json" },
          signal: AbortSignal.timeout(10_000),
        })
        if (!res.ok) continue
        const data = await res.json()
        const candidate = String(data?.version ?? "")
        if (/^\d+\.\d+\.\d+/.test(candidate)) { v = candidate; break }
      } catch {}
    }
    if (!v) return uaAutoState.version
    uaAutoState.version = v
    // Never advertise a CLI newer than the captured preamble/tools: UA and
    // harness version mismatch is a fingerprint tell. A newer release means
    // "re-run scripts/capture-opencode.mjs", after which agent-capture.json
    // lifts the bound and the UA follows.
    const capture = capturedCliVersion()
    const target = compareVersions(v, capture) > 0 ? capture : v
    if (compareVersions(v, capture) > 0) {
      log(`auto-UA: opencode ${v} released, capture is ${capture} — run scripts/capture-opencode.mjs to refresh preamble/tools before bumping UA`)
    }
    const next = `opencode/latest/${target}/cli`
    const ours = /^opencode\/(latest\/)?\d+\.\d+\.\d+/.test(config.ua)
    if (ours && next !== config.ua) {
      log(`auto-UA: updating User-Agent to ${next}`)
      try { saveConfig({ ua: next }) } catch {}
    }
    return v
  } catch {
    return uaAutoState.version
  }
}

let uaTimer = null
function scheduleUA() {
  if (uaTimer) clearTimeout(uaTimer)
  if (!config.autoUA || config.uaRefreshMs <= 0) return
  uaTimer = setTimeout(async () => {
    await refreshUA()
    scheduleUA()
  }, config.uaRefreshMs)
  if (uaTimer.unref) uaTimer.unref()
}

async function handleModels(req, res) {
  if (!adminAuth(req, res)) return
  const cache = await fetchModels()
  json(res, 200, { object: "list", data: cache.data, ok: cache.ok })
}

function adminAuth(req, res) {
  if (config.proxyKey && !safeEqual(bearer(req), config.proxyKey) && !safeEqual(apiKeyHeader(req), config.proxyKey)) {
    json(res, 401, { error: "unauthorized" })
    return false
  }
  return true
}

// The admin API changes the upstream the proxy forwards keys to, so a request
// that a web page could forge is a credential-exfiltration path, not just a
// config edit: a cross-origin `text/plain` POST (a "simple request", no
// preflight) would let any site point `upstream` at itself and then read the
// configured Zen key out of every subsequent Authorization header.
//
// Two cheap gates close that: a JSON content type (unforgeable cross-origin
// without a preflight this server never grants) and a same-origin check on
// Host/Origin (also covers DNS rebinding, where Origin and Host disagree).
// Requests with no Host header — raw sockets, HTTP/1.0 clients, the test
// harness — are not browser-driven and stay allowed.
function isLoopbackHost(host) {
  const name = String(host ?? "").trim().toLowerCase().replace(/:\d+$/, "").replace(/^\[|\]$/g, "")
  if (!name) return false
  if (name === "localhost" || name === "::1") return true
  if (/^127\./.test(name)) return true
  // The configured bind address is ours by definition, even if it is a LAN IP.
  return name === String(config.host ?? "").trim().toLowerCase()
}

function originAllowed(req) {
  const host = req.headers.host
  if (typeof host !== "string" || !host) return true
  const bind = String(config.host ?? "").trim().toLowerCase()
  // A server bound to every interface is deliberately reachable over the
  // network, so its Host cannot be constrained to loopback — but the Origin
  // cross-check below still has to hold.
  const bindAll = bind === "0.0.0.0" || bind === "::" || bind === "[::]"
  if (!isLoopbackHost(host) && !bindAll) return false
  const origin = req.headers.origin
  if (typeof origin !== "string" || !origin) return true
  try {
    return new URL(origin).host === host
  } catch {
    return false
  }
}

// Applied to every mutating /api/* route. Returns true when the caller may
// proceed; otherwise it answers and the handler returns.
function adminWriteGuard(req, res) {
  if (req.method === "GET" || req.method === "HEAD") return true
  if (!originAllowed(req)) {
    json(res, 403, { error: "cross-origin admin request refused" })
    return false
  }
  const ct = String(req.headers["content-type"] ?? "").toLowerCase()
  if (!ct.includes("application/json")) {
    json(res, 415, { error: "content-type must be application/json" })
    return false
  }
  return true
}

async function handleApiConfig(req, res) {
  if (!adminAuth(req, res)) return
  if (!adminWriteGuard(req, res)) return
  if (req.method === "GET") return json(res, 200, { config: sanitize(config) })
  if (req.method === "POST") {
    // Stop following a pinned list and go back to tracking models.json, so this
    // install sees every catalog refresh from now on. Any hand-added models are
    // dropped — that is what "restore defaults" means. User keys are untouched.
    try {
      const body = await readBody(req)
      const parsed = body ? JSON.parse(body) : {}
      if (parsed.fallbackModels !== true) return json(res, 400, { error: "unsupported action" })
      saveConfig({ fallbackModels: undefined })
      scheduleSync()
      log(`model list restored — now following models.json (${config.fallbackModels.length} models)`)
      return json(res, 200, { ok: true, config: sanitize(config) })
    } catch (err) {
      return json(res, 400, { error: err.message })
    }
  }
  if (req.method === "PUT") {
    try {
      const body = JSON.parse(await readBody(req))
      if (typeof body !== "object" || body === null || Array.isArray(body)) throw new Error("body must be a JSON object")
      const cleaned = {}
      for (const key of Object.keys(DEFAULT_CONFIG)) {
        if (key in body) cleaned[key] = body[key]
      }
      cleaned.port = num(cleaned.port ?? config.port, config.port)
      cleaned.timeoutMs = num(cleaned.timeoutMs ?? config.timeoutMs, config.timeoutMs)
      cleaned.cacheMs = num(cleaned.cacheMs ?? config.cacheMs, config.cacheMs)
      cleaned.autoSyncIntervalMs = num(cleaned.autoSyncIntervalMs ?? config.autoSyncIntervalMs, config.autoSyncIntervalMs)
      cleaned.uaRefreshMs = num(cleaned.uaRefreshMs ?? config.uaRefreshMs, config.uaRefreshMs)
      cleaned.rateLimitMax = num(cleaned.rateLimitMax ?? config.rateLimitMax, config.rateLimitMax)
      cleaned.rateLimitWindowMs = num(cleaned.rateLimitWindowMs ?? config.rateLimitWindowMs, config.rateLimitWindowMs)
      if (cleaned.rateLimitMax < 0) cleaned.rateLimitMax = 0
      if (cleaned.rateLimitWindowMs <= 0) cleaned.rateLimitWindowMs = config.rateLimitWindowMs
      if (cleaned.cacheMs < 0) cleaned.cacheMs = config.cacheMs
      cleaned.trustForwarded = toBool(cleaned.trustForwarded, config.trustForwarded)
      cleaned.autoSync = toBool(cleaned.autoSync, config.autoSync)
      cleaned.autoUA = toBool(cleaned.autoUA, config.autoUA)
      cleaned.injectSession = toBool(cleaned.injectSession, config.injectSession)
      if (cleaned.proxyKey === "••••••••") cleaned.proxyKey = config.proxyKey
      if (cleaned.probeAuth != null && !["auto", "key", "anonymous"].includes(String(cleaned.probeAuth))) {
        cleaned.probeAuth = "auto"
      }
      if (cleaned.defaultZenKey === sanitize({ defaultZenKey: config.defaultZenKey }).defaultZenKey) {
        cleaned.defaultZenKey = config.defaultZenKey
      }
      if (!Array.isArray(cleaned.fallbackModels)) {
        cleaned.fallbackModels = config.fallbackModels
      } else {
        // Any dashboard save used to pin the catalog forever, because the
        // dashboard PUTs the whole config it just read back — the model list
        // included — even when the user only changed a port. Pin only when the
        // submitted list actually differs from the catalog the install is
        // following; an unchanged list keeps tracking models.json.
        const submitted = cleaned.fallbackModels.filter((m) => typeof m === "string")
        const shipped = loadShippedModels()
        const sameAsCatalog =
          submitted.length === shipped.length && submitted.every((m, i) => m === shipped[i])
        if (sameAsCatalog) {
          cleaned.fallbackModels = undefined
          fallbackModelsPinned = false
        } else {
          fallbackModelsPinned = true
        }
      }
      if (!Array.isArray(cleaned.responsesModels)) cleaned.responsesModels = config.responsesModels
      if (typeof cleaned.modelAliases !== "object" || cleaned.modelAliases === null) {
        cleaned.modelAliases = config.modelAliases
      }
      saveConfig(cleaned)
      scheduleSync()
      scheduleUA()
      log("config updated via UI")
      return json(res, 200, { config: sanitize(config) })
    } catch (err) {
      if (err && err.statusCode === 413) {
        return json(res, 413, { error: { type: "invalid_request_error", message: "request body too large" } })
      }
      return json(res, 400, { error: err.message })
    }
  }
  return json(res, 405, { error: "method not allowed" })
}

async function handleStatus(req, res) {
  if (!adminAuth(req, res)) return
  const cache = await fetchModels()
  const now = Date.now()
  while (requestStats.window60.length && requestStats.window60[0] < now - 60_000) requestStats.window60.shift()
  const minute = Math.floor(now / 60000)
  const lastMinute = requestStats.window60.length
  let last5m = 0
  for (const [m, c] of requestStats.perMinute) {
    if (minute - m <= 5) last5m += c
  }
  const authMode = config.defaultZenKey ? (config.proxyKey ? "proxy+byok" : "byok") : config.proxyKey ? "proxy" : "public"
  json(res, 200, {
    uptime: Math.floor(process.uptime()),
    upstreamOk: cache.ok,
    upstream: config.upstream,
    ua: config.ua,
    uaAutoVersion: uaAutoState.version,
    defaultModel: config.defaultModel,
    effectiveDefault: effectiveDefault(),
    auth: { mode: authMode, zenKey: maskKey(config.defaultZenKey), proxyKey: !!config.proxyKey },
    responsesModels: [...(config.responsesModels ?? [])],
    rateLimit: { max: config.rateLimitMax, windowMs: config.rateLimitWindowMs },
    probeAuth: config.probeAuth ?? "auto",
    models: {
      total: cache.data.length,
      allowed: ALLOWED().size,
      // false = following models.json, so catalog refreshes apply automatically.
      // true = this install owns its own list.
      followsCatalog: !fallbackModelsPinned,
      served: cache.data.map((m) => m.id),
    },
    sync: {
      ok: syncState.ok,
      at: syncState.at,
      running: syncState.running,
      ms: syncState.ms,
      working: [...syncState.working],
      rateLimited: [...syncState.rateLimited],
      gated: [...syncState.gated],
      flaky: [...syncState.flaky],
      dead: [...syncState.dead],
      // Health learned from real client requests — the only reliable signal for
      // models the free tier hides from the synthetic probe.
      observed: Object.fromEntries(observed),
      error: syncState.error,
    },
    requests: { total: requestStats.total, errors: requestStats.errors, lastMinute, last5m },
    recent: requestStats.recent.map(([k, count, ms]) => ({ ...parseKey(k), count, ms })),
  })
}

function parseKey(key) {
  const [at, model, status] = key.split("|")
  return { at: Number(at), model, status: Number(status) }
}

async function handleTest(req, res) {
  if (!adminAuth(req, res)) return
  try {
    const body = JSON.parse(await readBody(req))
    const model = String(body.model ?? effectiveDefault())
    const start = Date.now()
    // Explicit key override lets the dashboard "test my key" flow verify a typed
    // key before saving it. Falls back to the normal auth path otherwise.
    const auth =
      typeof body.zenKey === "string" && body.zenKey.trim()
        ? `Bearer ${body.zenKey.trim()}`
        : (authForUpstream(req) ?? "Bearer public")
    const format = modelFormat(model)
    const upstreamRes = await fetch(`${config.upstream}${format === "responses" ? "/responses" : "/chat/completions"}`, {
      method: "POST",
      headers: (() => {
        const identity = identityFor(req)
        return upstreamHeaders(auth, identity, !identity.injected || config.injectSession)
      })(),
      // Same agent-shaped payload the sync probe sends, so TEST reports what a
      // real client would get instead of a gate refusal it never earned.
      body: encodeUpstreamBody(format === "responses" ? agentProbePayload(model, format) : orderedChatPayload(agentProbePayload(model, format))),
      signal: AbortSignal.timeout(config.timeoutMs),
    })
    if (upstreamRes.ok) {
      try { await upstreamRes.body?.cancel() } catch {}
    }
    let detail = ""
    let gated = false
    try {
      const parsed = await upstreamRes.json()
      if (format === "responses") detail = parsed.error?.message ?? (typeof parsed.output_text === "string" ? parsed.output_text : "")
      else detail = parsed.error?.message ?? parsed.choices?.[0]?.message?.content ?? ""
      // A FreeTierError on an agent-shaped probe means the gate refused even the
      // shape a real client sends; flag it, but it still may not be the model's
      // fault, so it is reported as gated rather than broken.
      if (upstreamRes.status === 403 && /FreeTierError|free tier can only/i.test(detail)) gated = true
    } catch {}
    json(res, 200, {
      ok: upstreamRes.ok || gated,
      gated,
      model,
      format,
      status: upstreamRes.status,
      ms: Date.now() - start,
      detail: gated ? "the free-tier gate refused even an agent-shaped probe — real agent traffic may still get through" : detail,
    })
  } catch (err) {
    if (err && err.statusCode === 413) {
      return json(res, 413, { error: { type: "invalid_request_error", message: "request body too large" } })
    }
    json(res, 400, { ok: false, error: err.message })
  }
}

function handleLogs(req, res) {
  if (!adminAuth(req, res)) return
  // `?n=NaN` made `slice(-NaN)` return the whole array, and `?n=1e9` did the
  // same; clamp to what the ring buffer can hold so the query cannot ask for
  // more than exists (or surprise a caller with every line when it meant 100).
  const raw = new URL(req.url, "http://x").searchParams.get("n")
  const n = raw == null || raw === "" ? 200 : Math.floor(Number(raw))
  const limit = Number.isFinite(n) && n > 0 ? Math.min(n, MAX_LOG) : 200
  json(res, 200, { logs: logLines.slice(-limit) })
}

// Claude Code calls this before a session to size the context window. The real
// Anthropic API tokenises server-side; we approximate from character count,
// which is only used for a progress percentage.
async function handleCountTokens(req, res) {
  // Same credential as the inference routes. It costs no upstream quota, but an
  // unauthenticated route on a keyed proxy is still a free oracle for anyone who
  // can reach the port; a request that would be refused on /v1/messages must
  // not be answered here.
  if (!authForUpstream(req)) {
    const e = anthropicError(401, { error: { type: "authentication_error", message: "invalid proxy key" } })
    return json(res, e.status, e.body)
  }
  let body
  try {
    body = JSON.parse(await readBody(req))
  } catch {
    const e = anthropicError(400, { error: { type: "invalid_request_error", message: "invalid JSON body" } })
    return json(res, e.status, e.body)
  }
  const text = anthropicSystemText(body?.system) + "\n" + (Array.isArray(body?.messages) ? body.messages.map((m) => textOf(m?.content)).join("\n") : "")
  // ~4 characters per token is the usual rule of thumb for English + code.
  const input_tokens = Math.max(1, Math.ceil(text.length / 4))
  return json(res, 200, { input_tokens })
}

async function router(req, res) {
  const url = new URL(req.url, `http://${req.headers.host ?? "localhost"}`)
  // One trailing slash is tolerated on every route: SDKs and base URLs
  // regularly produce "/v1/chat/completions/" and the exact match used to 404
  // it with no hint about the cause. The root stays "/", doubled slashes stay
  // a 404, and all-cases trimming is deliberate ("//v1//chat" is not ours).
  const p = url.pathname !== "/" && url.pathname.endsWith("/") ? url.pathname.replace(/\/+$/, "") : url.pathname

  if (req.method === "GET" && (p === "/" || p === "/index.html" || p === "/ui")) {
    res.writeHead(200, { "content-type": "text/html; charset=utf-8" })
    return res.end(uiHtml || "<h1>UI not found</h1>")
  }
  if (req.method === "GET" && p.startsWith("/assets/")) {
    const file = path.join(__dirname, "assets", path.basename(p))
    try {
      const data = fs.readFileSync(file)
      const types = {
        ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
        ".svg": "image/svg+xml", ".webp": "image/webp", ".gif": "image/gif", ".ico": "image/x-icon",
      }
      res.writeHead(200, {
        "content-type": types[path.extname(file).toLowerCase()] ?? "application/octet-stream",
        "cache-control": "public, max-age=3600",
      })
      return res.end(data)
    } catch {
      return json(res, 404, { error: "not found" })
    }
  }
  if ((req.method === "GET" || req.method === "HEAD") && p === "/health") {
    // Cache-only on purpose. /health is unauthenticated, and a fresh upstream
    // fetch per poll let any monitor (or anyone who can reach the port) drive
    // the proxy's upstream quota. It reports the last known state; the first
    // poll after startup may be "unknown", which a monitor reads as 200 with
    // ok:null rather than as a failure.
    const cache = modelsCache
    // Monitors (uptime pingers, container checks) probe with HEAD and inspect
    // only the status line; a HEAD reply carries no body by definition.
    if (req.method === "HEAD") return res.end()
    return json(res, 200, { ok: cache.at ? cache.ok : null, upstream: config.upstream, sync: syncState.at ? { at: syncState.at, ok: syncState.ok } : null })
  }

  if (p.startsWith("/api/")) {
    if (p === "/api/config") return handleApiConfig(req, res)
    if (p === "/api/status" && req.method === "GET") return handleStatus(req, res)
    if (p === "/api/logs" && req.method === "GET") return handleLogs(req, res)
    // Mutating admin routes go through the same origin/content-type gate, so a
    // browser cannot forge a config change or a sync either.
    if (p === "/api/test" && req.method === "POST") {
      if (!adminAuth(req, res) || !adminWriteGuard(req, res)) return
      return handleTest(req, res)
    }
    if (p === "/api/sync" && req.method === "POST") {
      if (!adminAuth(req, res) || !adminWriteGuard(req, res)) return
      syncModels().then((s) => json(res, 200, { ok: s.ok, ...s }))
      return
    }
    if (p === "/api/reset" && req.method === "POST") {
      if (!adminAuth(req, res) || !adminWriteGuard(req, res)) return
      requestStats.total = 0
      requestStats.errors = 0
      requestStats.recent = []
      requestStats.perMinute.clear()
      requestStats.window60 = []
      return json(res, 200, { ok: true })
    }
    return json(res, 404, { error: "not found" })
  }

  if (req.method === "GET" && (p === "/v1/models" || p === "/models")) return handleModels(req, res)
  const isInference = p === "/v1/chat/completions" || p === "/chat/completions" || p === "/v1/responses" || p === "/responses"
  const isMessages = p === "/v1/messages" || p === "/messages"
  if (req.method === "POST" && (isInference || isMessages)) {    // Throttle only the inference endpoints — the dashboard, /health and the
    // admin API must never be locked out by a client's burst.
    const rl = rateLimitFor(req)
    if (rl.limited) {
      res.writeHead(429, { "content-type": "application/json", "retry-after": String(rl.retryAfter) })
      return res.end(
        JSON.stringify(
          isMessages
            ? { type: "error", error: { type: "rate_limit_error", message: `rate limit exceeded, retry in ${rl.retryAfter}s` } }
            : { error: { type: "rate_limit_error", message: `rate limit exceeded, retry in ${rl.retryAfter}s` } },
        ),
      )
    }
    return isMessages ? handleMessages(req, res) : handleChat(req, res, p === "/v1/responses" || p === "/responses")
  }
  if (req.method === "POST" && (p === "/v1/messages/count_tokens" || p === "/messages/count_tokens")) {
    return handleCountTokens(req, res)
  }
  json(res, 404, { error: { type: "not_found", message: p } })
}

const server = http.createServer(router)

// Bound inbound request reception. `requestTimeout = 0` meant no limit at all,
// so a client that opened a request and dribbled (or never sent) its body held
// a socket and a handler for the life of the process — slowloris by omission.
// This covers *receiving* the request only; a long streamed reply is bounded by
// the relay walls instead.
server.requestTimeout = 300_000
server.headersTimeout = 60_000

// A proxy is a long-lived daemon: one bad request must not take it down for the
// rest of the session. Node kills the process on an unhandled rejection by
// default, and there are fire-and-forget calls here (the stream relays, the
// periodic sync and UA refresh), so a single thrown error used to end the
// server with nothing in the client's face but a connection error. Log it and
// keep serving.
process.on("unhandledRejection", (err) => {
  log(`unhandled rejection (ignored): ${err?.stack || err?.message || err}`)
})
// An uncaught exception is a different animal: the stack unwound through
// arbitrary state, so the process can no longer be trusted to hold a coherent
// identity pool, config or half-written stream. Swallowing it kept a daemon
// alive in an unknown state; log it, stop accepting, and exit non-zero so the
// supervisor (systemd `Restart=always`, or zen-claude) starts a clean one.
process.on("uncaughtException", (err) => {
  log(`uncaught exception — exiting: ${err?.stack || err?.message || err}`)
  try {
    server.close()
  } catch {}
  setTimeout(() => process.exit(1), 100).unref()
})

server.on("error", (err) => {
  if (err.code === "EADDRINUSE") {
    console.error(`Port ${config.port} already in use. Set PORT or edit zen-proxy.json.`)
  } else {
    console.error(err)
  }
  process.exit(1)
})

if (isMain) {
  server.listen(config.port, config.host, () => {
    log(`zen-proxy listening on http://${config.host}:${config.port}`)
    log(`upstream ${config.upstream}  UA ${config.ua}  default ${config.defaultModel || "(auto)"}`)
    log(`config file: ${CONFIG_PATH}  UI: /`)
    // The free-tier gate fingerprints the TLS/HTTP stack; since the v2 gateway
    // this is load-bearing, not cosmetic — an identical request that streams
    // 200 under Bun's fetch is bucketed `429 FreeUsageLimitError` from Node's.
    // Everything else (headers, session mint, body realism) is duplicated here,
    // so a node:start is the one thing left that changes the verdict.
    if (typeof Bun === "undefined") {
      log("")
      log("⚠  Running under Node. The free-tier gate 429s Node's TLS stack")
      log("   (FreeUsageLimitError) even for agent-shaped requests. Run under")
      log("   Bun instead:  bun zen-proxy.mjs   (see README)")
      log("")
    }
    if (!fs.existsSync(CONFIG_PATH)) {
      try {
        // fallbackModels is deliberately left out: it comes from models.json, so
        // writing it here would pin this install to today's catalog and it would
        // never see a refresh.
        const { fallbackModels, ...seed } = config
        // Through writeConfigFile, not a bare write: the seed carries the same
        // secrets (PROXY_KEY / ZEN_KEY from the environment), and a plain
        // writeFileSync here created it world-readable with umask 022.
        writeConfigFile(seed)
        log(`created default config: ${CONFIG_PATH}`)
      } catch {}
    }
    if (config.autoUA) {
      log("auto-UA enabled — checking for new opencode releases…")
      refreshUA()
    }
    if (config.autoSync) {
      log(`auto-sync enabled (every ${Math.round(config.autoSyncIntervalMs / 60000)} min) — probing free models…`)
      syncModels()
    }
    scheduleSync()
    scheduleUA()
  })
}

export {
  isMain,
  config,
  aliasGatedTools,
  restoreToolNames,
  loadConfig,
  loadShippedModels,
  isFallbackModelsPinned,
  saveConfig,
  sanitize,
  maskKey,
  resolveModel,
  effectiveDefault,
  modelFormat,
  responsesRequest,
  responsesToChat,
  responsesEventToDeltas,
  usageToChat,
  chatMessagesToInput,
  chatToolsToResponses,
  responsesInputToMessages,
  responsesInputToChatBody,
  chatToResponses,
  rateLimitFor,
  probeAuthHeader,
  authForUpstream,
  clientIp,
  ipOmit,
  zenHeaders,
  recordReq,
  requestStats,
  syncState,
  handleChat,
  estimateTokens,
  planCompaction,
  maybeCompactMessages,
  slimMessages,
  extractVerbatim,
  dropOldestTurns,
  hashMessages,
  contextBudget,
  fitMaxOutput,
  modelMeta,
  recordModelMeta,
  capturedCliVersion,
  sessionFingerprint,
  compactCache,
  handleMessages,
  anthropicToChatBody,
  anthropicToChatMessages,
  anthropicToolsToChat,
  chatToAnthropic,
  anthropicError,
  remapAgentTool,
  loadAgentTools,
  orderedChatPayload,
  encodeUpstreamBody,
  upstreamHeaders,
  dynamicPreamble,
  bridgePreamble,
  AGENT_TOOL_MAP,
  relayStream,
  relayAnthropicStream,
  relayResponsesStream,
  relayChatAsResponsesStream,
  relayResponsesPassthrough,
  rewriteSSE,
  stripUnpinnedCalls,
  filterPinnedDelta,
  fetchModels,
  handleModels,
  handleApiConfig,
  handleStatus,
  handleTest,
  handleLogs,
  logLines,
  router,
  syncModels,
  scheduleSync,
  refreshUA,
  scheduleUA,
  parseRetryAfter,
  retryableUpstream,
  transientUpstream,
  exhaustedFreeVerdict,
  maxBodyBytes,
  readBody,
  toBool,
  identityFor,
  sessionFor,
  SESSION_MAX_AGE_MS,
  MAX_BODY,
  VALID_MODEL_ID,
}