// Keeps mame-tts loaded and answers the FastAPI server over stdin/stdout.
// In: one JSON line {text, voice, speed}. Out: one JSON line {ok, bytes | error}, then the WAV bytes.
import { Console } from "node:console";
import path from "node:path";
import { createInterface } from "node:readline";
import { pathToFileURL } from "node:url";

// Reserve stdout for the protocol, including during upstream module initialization.
globalThis.console = new Console(process.stderr, process.stderr);
const upstream = process.argv[2];
const { load, wav } = await import(pathToFileURL(path.join(upstream, "src", "index.js")).href);
const speaker = await load();

process.stdout.write(JSON.stringify({ ready: true }) + "\n");

for await (const line of createInterface({ input: process.stdin })) {
  const { text, voice, speed } = JSON.parse(line);
  let result;
  try {
    result = speaker.speak(text, { voice, speed });
  } catch (error) {
    // Upstream reports unreadable input with a plain Error. A WASM trap invalidates the worker.
    if (error instanceof WebAssembly.RuntimeError || error?.constructor !== Error) throw error;
    process.stdout.write(JSON.stringify({ ok: false, error: error.message }) + "\n");
    continue;
  }
  const bytes = wav(result.audio, result.sampleRate);
  process.stdout.write(JSON.stringify({ ok: true, bytes: bytes.length }) + "\n");
  process.stdout.write(bytes);
}
