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

test("config defaults: 180K threshold, 40K keep, 120K pre-threshold", () => {
  assert.equal(config.compactThresholdTokens, 180000)
  assert.equal(config.compactKeepTokens, 40000)
  assert.equal(config.compactPreThresholdTokens, 120000)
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
  assert.ok(compactCache.get(key)?.summary?.startsWith("SUMMARY"))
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

