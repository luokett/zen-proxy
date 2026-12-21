import { test } from "node:test"
import assert from "node:assert/strict"
import fs from "node:fs"
import os from "node:os"
import path from "node:path"

process.env.ZEN_PROXY_CONFIG = path.join(fs.mkdtempSync(path.join(os.tmpdir(), "zen-proxy-compact-")), "zen-proxy.json")
const { estimateTokens, planCompaction, config } = await import("../zen-proxy.mjs")

const big = (role, chars) => ({ role, content: "x".repeat(chars) })

test("estimateTokens: CJK counts heavier than ASCII", () => {
  assert.ok(estimateTokens("你".repeat(100)) > estimateTokens("x".repeat(100)))
  assert.equal(estimateTokens(""), 0)
})

test("planCompaction: under threshold is a no-op", () => {
  const msgs = [{ role: "system", content: "s" }, big("user", 4000), big("assistant", 4000)]
  assert.equal(planCompaction(msgs, 180000, 40000), null)
  assert.equal(planCompaction(msgs, 0, 40000), null)
})

test("planCompaction: keeps head + recent tail, tail starts at user", () => {
  const msgs = [{ role: "system", content: "sys" }]
  for (let i = 0; i < 30; i++) {
    msgs.push(big("user", 40000), big("assistant", 40000))
  }
  msgs.push({ role: "user", content: "latest question" })
  const plan = planCompaction(msgs, 180000, 40000)
  assert.ok(plan)
  assert.equal(plan.head.length, 1)
  assert.equal(plan.tail[0].role, "user")
  assert.equal(plan.tail.at(-1).content, "latest question")
  assert.ok(plan.old.length > 0)
  assert.equal(plan.head.length + plan.old.length + plan.tail.length, msgs.length)
})

test("planCompaction: never splits tool_calls from tool results", () => {
  const msgs = [{ role: "system", content: "sys" }]
  for (let i = 0; i < 20; i++) {
    msgs.push(big("user", 40000))
    msgs.push({ role: "assistant", content: "", tool_calls: [{ id: `c${i}`, type: "function", function: { name: "read", arguments: "{}" } }] })
    msgs.push({ role: "tool", tool_call_id: `c${i}`, content: "y".repeat(40000) })
    msgs.push(big("assistant", 4000))
  }
  msgs.push({ role: "user", content: "continue" })
  const plan = planCompaction(msgs, 180000, 40000)
  assert.ok(plan)
  assert.notEqual(plan.tail[0].role, "tool")
  // every tool result in the tail has its call in the tail too
  const callIds = new Set(plan.tail.flatMap((m) => (m.tool_calls ?? []).map((t) => t.id)))
  for (const m of plan.tail) if (m.role === "tool") assert.ok(callIds.has(m.tool_call_id))
})

test("config defaults: 180K cap, 60K keep, 90K pre-threshold, 85K slim", () => {
  assert.equal(config.compactThresholdTokens, 180000)
  assert.equal(config.compactKeepTokens, 60000)
  assert.equal(config.compactPreThresholdTokens, 90000)
  assert.equal(config.compactSlimThresholdTokens, 85000)
})

const { maybeCompactMessages, sessionFingerprint, compactCache } = await import("../zen-proxy.mjs")

test("sessionFingerprint: stable as session grows, differs across sessions", () => {
  const a = [{ role: "system", content: "sys" }, { role: "user", content: "first" }, { role: "assistant", content: "ok" }]
  const grown = [...a, big("user", 40000), big("assistant", 40000)]
  assert.equal(sessionFingerprint(a), sessionFingerprint(grown))
  const other = [{ role: "system", content: "sys" }, { role: "user", content: "different" }, { role: "assistant", content: "ok" }]
  assert.notEqual(sessionFingerprint(a), sessionFingerprint(other))
})

test("pre-compaction warms cache in background; hard threshold hits cache without summarizing", async () => {
  config.compactThresholdTokens = 40000
  config.compactPreThresholdTokens = 20000
  config.compactKeepTokens = 6000
  compactCache.clear()
  let calls = 0
  const fakeSummarize = async (req, auth, fb, model, bridge, segment, prior) => {
    calls++
    return `SUMMARY(${segment.length} msgs${prior ? "+prior" : ""})`
  }
  const req = { headers: {} }
  const msgs = [{ role: "system", content: "sys" }]
  for (let i = 0; i < 3; i++) msgs.push(big("user", 20000), big("assistant", 20000))
  // ~30K tokens: over pre-threshold, under hard -> original sent, cache warmed
  const preResult = await maybeCompactMessages(req, "Bearer public", null, "deepseek-v4.1-flash-free", msgs, [], fakeSummarize)
  assert.equal(preResult, null)
  const key = sessionFingerprint(msgs)
  await compactCache.get(key)?.pending
  assert.ok(compactCache.get(key)?.blocks?.[0]?.text?.startsWith("SUMMARY"))
  assert.equal(calls, 1)
  // Grow past the hard threshold: cached summary swaps in, no new summary call
  const grown = [...msgs]
  for (let i = 0; i < 2; i++) grown.push(big("user", 20000), big("assistant", 20000))
  grown.push({ role: "user", content: "latest question" })
  const compacted = await maybeCompactMessages(req, "Bearer public", null, "deepseek-v4.1-flash-free", grown, [], fakeSummarize)
  assert.ok(compacted)
  // The swap-in itself summarized nothing; a background increment may
  // already be merging the remainder for the next turns.
  await compactCache.get(key)?.pending
  assert.ok(calls <= 2)
  assert.ok(compactCache.get(key).coveredCount > 5)
  assert.ok(compacted.some((m) => typeof m.content === "string" && m.content.includes("SUMMARY")))
  assert.equal(compacted.at(-1).content, "latest question")
  assert.ok(compacted.length < grown.length)
})


import http from "node:http"
import zlib from "node:zlib"
const { zenHeaders } = await import("../zen-proxy.mjs")

test("background pre-compaction actually reaches upstream (mock) with its own session identity", async () => {
  const seen = []
  const upstream = http.createServer((req, res) => {
    const chunks = []
    req.on("data", (c) => chunks.push(c))
    req.on("end", () => {
      seen.push({ session: req.headers["x-opencode-session"], body: zlib.gunzipSync(Buffer.concat(chunks)).toString() })
      res.writeHead(200, { "content-type": "text/event-stream" })
      res.end(`data: ${JSON.stringify({ id: "x", model: "deepseek-v4.1-flash-free", choices: [{ delta: { content: "MOCK SUMMARY" }, finish_reason: "stop" }] })}\n\ndata: [DONE]\n\n`)
    })
  })
  await new Promise((r) => upstream.listen(0, "127.0.0.1", r))
  const prevUpstream = config.upstream
  config.upstream = `http://127.0.0.1:${upstream.address().port}`
  config.compactThresholdTokens = 40000
  config.compactPreThresholdTokens = 20000
  config.compactKeepTokens = 6000
  compactCache.clear()
  try {
    const req = { headers: { "user-agent": "ZCode/3.16.3" }, socket: { remoteAddress: "127.0.0.1" } }
    const msgs = [{ role: "system", content: "sys" }]
    for (let i = 0; i < 3; i++) msgs.push(big("user", 20000), big("assistant", 20000))
    const result = await maybeCompactMessages(req, "Bearer public", null, "deepseek-v4.1-flash-free", msgs, [])
    assert.equal(result, null)
    const key = sessionFingerprint(msgs)
    await compactCache.get(key)?.pending
    assert.equal(seen.length, 1, "background summary request should reach upstream")
    assert.ok(compactCache.get(key)?.blocks?.[0]?.text?.includes("MOCK SUMMARY"))
    // Summary must not share the caller's session identity: a concurrent
    // summary stream on the same ses_ id can abort the caller's stream.
    assert.notEqual(seen[0].session, zenHeaders(req, "Bearer public")["x-opencode-session"])
  } finally {
    config.upstream = prevUpstream
    upstream.close()
  }
})

test("failing background summary cools down instead of retrying every request", async () => {
  config.compactThresholdTokens = 40000
  config.compactPreThresholdTokens = 20000
  config.compactKeepTokens = 6000
  compactCache.clear()
  let calls = 0
  const failing = async () => { calls++; throw new Error("summary upstream 429") }
  const req = { headers: {}, socket: { remoteAddress: "127.0.0.1" } }
  const msgs = [{ role: "system", content: "sys2" }]
  for (let i = 0; i < 3; i++) msgs.push(big("user", 20000), big("assistant", 20000))
  await maybeCompactMessages(req, "Bearer public", null, "deepseek-v4.1-flash-free", msgs, [], failing)
  const key = sessionFingerprint(msgs)
  await compactCache.get(key)?.pending
  assert.equal(calls, 1)
  await maybeCompactMessages(req, "Bearer public", null, "deepseek-v4.1-flash-free", msgs, [], failing)
  await compactCache.get(key)?.pending
  assert.equal(calls, 1, "cooldown should suppress immediate retry")
})

const { slimMessages, extractVerbatim, dropOldestTurns, hashMessages, contextBudget, fitMaxOutput, modelMeta, recordModelMeta, modelFormat } = await import("../zen-proxy.mjs")

test("slimMessages: elides old tool output, keeps recent verbatim, dedupes", () => {
  const msgs = [{ role: "system", content: "sys" }]
  const dup = "D".repeat(2000)
  msgs.push({ role: "user", content: "go" })
  msgs.push({ role: "assistant", content: "", tool_calls: [{ id: "a", type: "function", function: { name: "read", arguments: "{}" } }] })
  msgs.push({ role: "tool", tool_call_id: "a", content: "H".repeat(5000) + "\nError: boom happened\n" + "M".repeat(20000) + "T".repeat(5000) })
  msgs.push({ role: "tool", tool_call_id: "b", content: dup })
  msgs.push({ role: "assistant", content: "thinking done", reasoning_content: "R".repeat(9000) })
  for (let i = 0; i < 6; i++) msgs.push(big("user", 20000), big("assistant", 20000))
  msgs.push({ role: "tool", tool_call_id: "c", content: dup })
  msgs.push({ role: "user", content: "latest" })
  const slim = slimMessages(msgs, 30000)
  assert.ok(slim && slim.savedTokens > 5000, `saved ${slim?.savedTokens}`)
  const elided = slim.messages[3].content
  assert.ok(elided.includes("elided") && elided.includes("Error: boom happened"), "error line kept")
  assert.ok(elided.length < 8000)
  assert.ok(slim.messages[4].content.includes("duplicate tool output omitted"))
  assert.equal(slim.messages[5].reasoning_content, undefined, "stale reasoning stripped")
  assert.equal(slim.messages.at(-1).content, "latest")
  assert.equal(slim.messages.at(-2).content, dup, "latest duplicate kept verbatim")
})

test("hashMessages: stable across slimming (protect-zone transition)", () => {
  const msgs = [{ role: "system", content: "sys" }, { role: "user", content: "go" },
    { role: "tool", tool_call_id: "a", content: "H".repeat(5000) + "M".repeat(20000) + "T".repeat(5000) }]
  for (let i = 0; i < 6; i++) msgs.push(big("user", 20000), big("assistant", 20000))
  const slim = slimMessages(msgs, 30000)
  assert.ok(slim)
  assert.equal(hashMessages(msgs, 3), hashMessages(slim.messages, 3))
})

test("extractVerbatim: keeps human instructions, drops injected/log noise", () => {
  const msgs = [
    { role: "system", content: "sys" },
    { role: "user", content: "必须用端口 8788，不要改数据库" },
    { role: "user", content: "<system-reminder>auto injected stuff</system-reminder>" },
    { role: "user", content: Array.from({ length: 30 }, (_, i) => `2026-12-21 10:00:${String(i).padStart(2, "0")} log line`).join("\n") },
    { role: "assistant", content: "ok" },
  ]
  const v = extractVerbatim(msgs, 1, msgs.length)
  assert.equal(v.length, 1)
  assert.ok(v[0].includes("8788"))
})

test("dropOldestTurns: drops whole turns, keeps tail and tool pairs", () => {
  const msgs = [{ role: "system", content: "sys" }]
  for (let i = 0; i < 10; i++) {
    msgs.push(big("user", 20000))
    msgs.push({ role: "assistant", content: "", tool_calls: [{ id: `c${i}`, type: "function", function: { name: "read", arguments: "{}" } }] })
    msgs.push({ role: "tool", tool_call_id: `c${i}`, content: "y".repeat(20000) })
  }
  msgs.push({ role: "user", content: "latest" })
  const dropped = dropOldestTurns(msgs, 1, msgs.length - 1, 30000)
  assert.ok(dropped && dropped.length < msgs.length)
  assert.equal(dropped.at(-1).content, "latest")
  const callIds = new Set(dropped.flatMap((m) => (m.tool_calls ?? []).map((t) => t.id)))
  for (const m of dropped) if (m.role === "tool") assert.ok(callIds.has(m.tool_call_id), "no orphan tool result")
})

test("contextBudget: DS inferred input, big-pickle published input, overhead deducted", () => {
  recordModelMeta([
    { id: "deepseek-v4.1-flash-free", recommended_api: "chat-completions", limit: { context: 200000, output: 32000 } },
    { id: "big-pickle", recommended_api: "chat-completions", limit: { context: 200000, input: 160000, output: 32000 } },
    { id: "muse-ember-1.1-free", recommended_api: "responses", limit: { context: 1048576, output: 270000 } },
  ])
  config.compactThresholdTokens = 180000
  const ds = contextBudget("deepseek-v4.1-flash-free", 15000)
  assert.equal(ds.input, 168000)
  assert.equal(ds.hard, 168000 - 15000 - 8192)
  const bp = contextBudget("big-pickle", 15000)
  assert.equal(bp.input, 160000)
  assert.equal(bp.hard, 160000 - 15000 - 6000)
  assert.equal(modelFormat("muse-ember-1.1-free"), "responses", "recommended_api routing")
  assert.equal(modelFormat("deepseek-v4.1-flash-free"), "chat")
})

test("fitMaxOutput: trades output for input room with a floor", () => {
  assert.equal(fitMaxOutput("deepseek-v4.1-flash-free", 50000, 32000), 32000)
  assert.equal(fitMaxOutput("deepseek-v4.1-flash-free", 175000, 32000), 200000 - 175000 - 8192)
  assert.equal(fitMaxOutput("deepseek-v4.1-flash-free", 195000, 32000), 8192, "floor")
  assert.equal(fitMaxOutput("deepseek-v4.1-flash-free", 195000, 32000, "required"), 12288)
})

test("append-only blocks: increment adds a block, old block text unchanged", async () => {
  config.compactThresholdTokens = 40000
  config.compactPreThresholdTokens = 20000
  config.compactKeepTokens = 6000
  config.compactSlimThresholdTokens = 0
  compactCache.clear()
  let n = 0
  const fake = async (req, auth, fb, model, bridge, segment, prior) => `BLOCK${++n}(${segment.length})`
  const req = { headers: {}, socket: { remoteAddress: "127.0.0.1" } }
  const msgs = [{ role: "system", content: "sys3" }, { role: "user", content: "必须保留这条指令" }]
  for (let i = 0; i < 3; i++) msgs.push(big("user", 20000), big("assistant", 20000))
  await maybeCompactMessages(req, "Bearer public", null, "deepseek-v4.1-flash-free", msgs, [], fake)
  const key = sessionFingerprint(msgs)
  await compactCache.get(key)?.pending
  const first = compactCache.get(key)?.blocks?.[0]?.text
  assert.ok(first?.startsWith("BLOCK1"))
  const grown = [...msgs]
  for (let i = 0; i < 4; i++) grown.push(big("user", 20000), big("assistant", 20000))
  grown.push({ role: "user", content: "latest question" })
  const compacted = await maybeCompactMessages(req, "Bearer public", null, "deepseek-v4.1-flash-free", grown, [], fake)
  await compactCache.get(key)?.pending
  const entry = compactCache.get(key)
  assert.ok(entry.blocks.length >= 2, `blocks=${entry.blocks.length}`)
  assert.equal(entry.blocks[0].text, first, "old block not rewritten")
  assert.ok(compacted.some((m) => typeof m.content === "string" && m.content.includes("必须保留这条指令")), "verbatim rides along")
  config.compactSlimThresholdTokens = 85000
})
