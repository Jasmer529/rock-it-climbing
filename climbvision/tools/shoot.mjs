// Screenshot the three app screens through Edge's DevTools protocol (no extra deps; Node 22 has WebSocket).
// usage: node shoot.mjs <outdir> <sessionId>
import { spawn } from "node:child_process";
import { writeFileSync, mkdirSync } from "node:fs";
import { resolve } from "node:path";
const [outDir, sid] = process.argv.slice(2);
mkdirSync(outDir, { recursive: true });
const edge = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe";
const port = 9333;
const proc = spawn(edge, ["--headless=new", "--disable-gpu", "--no-sandbox", `--remote-debugging-port=${port}`, "--user-data-dir=" + resolve(outDir, "profile"), "--no-first-run", "about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let targets;
for (let i = 0; i < 40; i++) { try { targets = await (await fetch(`http://127.0.0.1:${port}/json`)).json(); break; } catch { await sleep(250); } }
if (!targets) throw new Error("Edge DevTools did not start on port " + port);
const page = targets.find((t) => t.type === "page");
const ws = new WebSocket(page.webSocketDebuggerUrl);
await new Promise((r) => ws.onopen = r);
let id = 0; const pending = new Map();
ws.onmessage = (e) => { const m = JSON.parse(e.data); if (pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } };
const send = (method, params = {}) => new Promise((r) => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
const run = async (expr) => { const r = await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true }); if (r.result?.exceptionDetails) console.log("ERR", JSON.stringify(r.result.exceptionDetails).slice(0, 400)); return r.result?.result?.value; };
await send("Emulation.setDeviceMetricsOverride", { width: 400, height: 860, deviceScaleFactor: 2, mobile: true });
await send("Runtime.enable");
ws.addEventListener("message", (e) => { const m = JSON.parse(e.data); if (m.method === "Runtime.exceptionThrown") console.log("PAGE EXC", JSON.stringify(m.params.exceptionDetails).slice(0, 500)); if (m.method === "Runtime.consoleAPICalled" && m.params.type === "error") console.log("CONSOLE", JSON.stringify(m.params.args).slice(0, 300)); });
const shot = async (name, full = true) => {
  const { result } = await send("Page.captureScreenshot", { format: "png", captureBeyondViewport: full });
  writeFileSync(`${outDir}/${name}.png`, Buffer.from(result.data, "base64"));
};
await send("Page.navigate", { url: "http://127.0.0.1:8770/" });
await sleep(1500); await shot("1-home");
await run(`openSession("${sid}")`); await sleep(2500);
await run(`video.currentTime = 30; new Promise(r => video.addEventListener('seeked', r, {once:true}))`); await sleep(600);
await shot("2-replay");
await run(`show("insight")`); await sleep(1500); await shot("3-insight");

ws.close(); proc.kill();
process.exit(0);
