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

test("config defaults: 180K threshold, 40K keep", () => {
  assert.equal(config.compactThresholdTokens, 180000)
  assert.equal(config.compactKeepTokens, 40000)
})
