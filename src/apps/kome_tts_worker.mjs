// Keeps kome-tts loaded and answers the FastAPI server over stdin/stdout.
// In: one JSON line {text, voice, speed}. Out: one JSON line {ok, bytes | error}, then the WAV bytes.
import { Console } from "node:console";
import path from "node:path";
import { createInterface } from "node:readline";
import { pathToFileURL } from "node:url";
import { readFileSync } from "node:fs";

// Reserve stdout for the protocol, including during upstream module initialization.
globalThis.console = new Console(process.stderr, process.stderr);
const upstream = process.argv[2];
const { load, wav } = await import(pathToFileURL(path.join(upstream, "standalone", "index.js")).href);

// The three sizes of the one voice. The standalone edition ships only the smallest, but its engine opens them all.
const VOICE_FILES = {
  mio: "ios/App/Data/voice.lzma",
  "mio-30k": "voice/micro/voice-30kb.lzma",
  "mio-min": "voice/micro/voice-16kb.lzma",
};
const voices = new Map(
  Object.entries(VOICE_FILES).map(([name, file]) => [name, readFileSync(path.join(upstream, file))])
);
let active = "mio";
const engine = await load({ voice: voices.get(active) });

function synthesize(text, voice, speed) {
  // Requests are serialized. Keep the WASM instance and dictionary across size changes.
  if (voice !== active) {
    engine.openVoice(voices.get(voice));
    active = voice;
  }
  const pcm = engine.speak(text, { speed });
  if (!pcm.length) throw new Error("The input has no text to read.");
  return wav(pcm);
}

process.stdout.write(JSON.stringify({ ready: true }) + "\n");

for await (const line of createInterface({ input: process.stdin })) {
  try {
    const { text, voice, speed } = JSON.parse(line);
    const bytes = synthesize(text, voice, speed);
    process.stdout.write(JSON.stringify({ ok: true, bytes: bytes.length }) + "\n");
    process.stdout.write(bytes);
  } catch (error) {
    if (error instanceof WebAssembly.RuntimeError) throw error;
    process.stdout.write(JSON.stringify({ ok: false, error: String(error?.message ?? error) }) + "\n");
  }
}
