import { readFileSync } from "node:fs";
import { join } from "node:path";
import { createInterface } from "node:readline";
import { Script } from "node:vm";

const root = process.argv[2];
const read = (name) => readFileSync(join(root, name));
const pitch = Number(process.env.TSUBU_TTS_PITCH);

// The pinned browser script declares a lexical const and has no module exports.
// Only the fixed upstream source and a constant lookup are evaluated here.
new Script(read("src/engine.js").toString("utf8"), { filename: "engine.js" }).runInThisContext();
const engine = new Script("Tsubu").runInThisContext();
const voice = engine.decodeVoice(read("sasayaki.tsubu"));

const env = {};
for (const name of ["sin", "cos", "exp", "log", "log10", "pow", "floor", "round"]) {
  env["js_" + name] = Math[name];
}
const { instance } = await WebAssembly.instantiate(read("src/awa/awa_g2p.wasm"), { env });
const wasm = instance.exports;
function allocate(bytes) {
  const address = wasm.wasm_alloc(bytes.length + 1);
  const view = new Uint8Array(wasm.memory.buffer, address, bytes.length + 1);
  view.set(bytes);
  view[bytes.length] = 0;
  return address;
}

const dictionary = read("src/awa/awa-g2p-5kb.ag2u");
if (!wasm.g2p_load(allocate(dictionary), dictionary.length)) {
  throw new Error("Failed to load the awa-g2p dictionary.");
}
const mark = wasm.wasm_mark();
const decoder = new TextDecoder("utf-8", { fatal: true });

function reading(text) {
  wasm.wasm_reset(mark);
  const length = wasm.g2p_convert(allocate(Buffer.from(text, "utf8")));
  return decoder.decode(new Uint8Array(wasm.memory.buffer, wasm.g2p_out_ptr(), length));
}

class InputError extends Error {}

function synthesize({ text, speed }) {
  const chunks = [];
  for (const sentence of text.split(/(?<=[。！？!?\n])/)) {
    if (!sentence.trim()) continue;
    const kana = reading(sentence.trim());
    if (!kana) continue;
    let samples;
    try {
      samples = engine.synth(voice, kana, { speed, pitch });
    } catch (error) {
      // This is the T >= 7000 guard in the pinned engine. Other failures are 502.
      if (error.message === "壊れすぎて声になりません") {
        throw new InputError("Sentence too long (7000 frames, about 75 seconds). Split it with 。 or a newline.");
      }
      throw error;
    }
    if (!samples.length) continue;
    const pcm = Buffer.allocUnsafe(samples.length * 2);
    for (let i = 0; i < samples.length; i++) {
      if (!Number.isFinite(samples[i])) throw new Error("Invalid sample.");
      pcm.writeInt16LE(Math.trunc(Math.max(-1, Math.min(1, samples[i])) * 32767), i * 2);
    }
    chunks.push(pcm);
  }
  if (!chunks.length) throw new InputError("No readable characters. Try Japanese hiragana.");
  return Buffer.concat(chunks);
}

function header(value) {
  process.stdout.write(JSON.stringify(value) + "\n");
}

// Each JSON header is followed by exactly the advertised number of PCM bytes.
header({ ready: true });
for await (const line of createInterface({ input: process.stdin, crlfDelay: Infinity })) {
  try {
    const pcm = synthesize(JSON.parse(line));
    header({ bytes: pcm.length });
    process.stdout.write(pcm);
  } catch (error) {
    if (error instanceof InputError) {
      header({ error: error.message });
    } else {
      // EOF tells the parent to discard this worker and any partially mutated state.
      process.exit(1);
    }
  }
}
