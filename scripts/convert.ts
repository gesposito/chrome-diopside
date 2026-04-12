#!/usr/bin/env bun
/**
 * Download a LoRA adapter and convert to GGUF for local inference.
 *
 * Downloads the LoRA from HuggingFace Hub (or uses a local directory),
 * merges it into the base FunctionGemma model, and exports a quantized
 * GGUF file ready for llama.cpp / Ollama / node-llama-cpp.
 *
 * Requires the Python venv with torch, transformers, peft installed.
 *
 * Usage:
 *   bun run convert                              # from HF Hub (default repo)
 *   bun run convert --hub-repo gesposito/chrome-diopside
 *   bun run convert --lora-dir ./model
 *   bun run convert --quantize Q4_K_M            # default: Q8_0
 */

import { downloadFile, listFiles } from "@huggingface/hub";
import { spawn } from "node:child_process";
import { existsSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";

const ROOT = join(import.meta.dirname, "..");
const OUTPUT_DIR = join(ROOT, "outputs", "gguf");
const DEFAULT_REPO = "gesposito/chrome-diopside";
const BASE_MODEL = "unsloth/functiongemma-270m-it";

interface CliArgs {
  hubRepo?: string;
  loraDir?: string;
  quantize: string;
  pythonBin: string;
}

function parseArgs(): CliArgs {
  const args: CliArgs = {
    quantize: "Q8_0",
    pythonBin: process.env.PYTHON ?? join(ROOT, ".venv", "bin", "python"),
  };

  const argv = process.argv.slice(2);
  for (let i = 0; i < argv.length; i++) {
    switch (argv[i]) {
      case "--hub-repo":
        args.hubRepo = argv[++i];
        break;
      case "--lora-dir":
        args.loraDir = argv[++i];
        break;
      case "--quantize":
        args.quantize = argv[++i];
        break;
      case "--python":
        args.pythonBin = argv[++i];
        break;
      case "-h":
      case "--help":
        console.log(
          "Usage: bun run convert [--hub-repo <repo>] [--lora-dir <path>] [--quantize Q8_0|Q4_K_M|F16] [--python <path>]",
        );
        process.exit(0);
    }
  }

  // Default to HF Hub if no source specified
  if (!args.hubRepo && !args.loraDir) {
    args.hubRepo = DEFAULT_REPO;
  }

  return args;
}

async function downloadLora(hubRepo: string): Promise<string> {
  const localDir = join(OUTPUT_DIR, "lora");
  mkdirSync(localDir, { recursive: true });

  const repo = { name: hubRepo, type: "model" as const };
  const credentials = process.env.HF_TOKEN
    ? { accessToken: process.env.HF_TOKEN }
    : undefined;

  console.log(`Downloading ${hubRepo} → ${localDir}`);
  for await (const file of listFiles({ repo, credentials })) {
    if (file.type !== "file") continue;
    const response = await downloadFile({ repo, path: file.path, credentials });
    if (!response) continue;
    const localPath = join(localDir, file.path);
    mkdirSync(dirname(localPath), { recursive: true });
    const bytes = await response.arrayBuffer();
    await Bun.write(localPath, bytes);
    console.log(`  ${file.path} (${(bytes.byteLength / 1024).toFixed(0)} KB)`);
  }

  return localDir;
}

async function runPython(pythonBin: string, script: string): Promise<void> {
  const proc = spawn(pythonBin, ["-c", script], {
    stdio: "inherit",
    env: { ...process.env },
  });

  const code = await new Promise<number>((resolve) => {
    proc.on("close", (code) => resolve(code ?? 1));
  });

  if (code !== 0) {
    throw new Error(`Python exited with code ${code}`);
  }
}

async function main() {
  const args = parseArgs();
  mkdirSync(OUTPUT_DIR, { recursive: true });

  // Step 1: Get LoRA adapter locally
  let loraDir: string;
  if (args.loraDir) {
    loraDir = args.loraDir;
    if (!existsSync(loraDir)) {
      throw new Error(`LoRA directory not found: ${loraDir}`);
    }
  } else {
    loraDir = await downloadLora(args.hubRepo!);
  }

  const mergedDir = join(OUTPUT_DIR, "merged");
  const ggufPath = join(OUTPUT_DIR, `chrome-diopside-${args.quantize}.gguf`);

  // Step 2: Merge LoRA into base model
  console.log(`\nMerging LoRA into ${BASE_MODEL}...`);
  await runPython(
    args.pythonBin,
    `
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

print("Loading base model...")
base = AutoModelForCausalLM.from_pretrained("${BASE_MODEL}", dtype=torch.float16)
tokenizer = AutoTokenizer.from_pretrained("${BASE_MODEL}")

print("Loading LoRA adapter...")
model = PeftModel.from_pretrained(base, "${loraDir}")

print("Merging...")
merged = model.merge_and_unload()

print("Saving merged model...")
merged.save_pretrained("${mergedDir}")
tokenizer.save_pretrained("${mergedDir}")
print("Done. Merged model at ${mergedDir}")
`,
  );

  // Step 3: Convert to GGUF
  console.log(`\nConverting to GGUF (${args.quantize})...`);

  // Check if llama.cpp convert script is available
  const convertScripts = [
    join(ROOT, "vendor", "llama.cpp", "convert_hf_to_gguf.py"),
    // Fallback: use the pip-installed version
    "convert_hf_to_gguf",
  ];

  let convertCmd: string;
  if (existsSync(convertScripts[0])) {
    convertCmd = `${args.pythonBin} ${convertScripts[0]}`;
  } else {
    // Try pip-installed llama-cpp-python or gguf package
    convertCmd = `${args.pythonBin} -m gguf.convert`;
  }

  const proc = spawn(
    args.pythonBin,
    [
      "-c",
      `
try:
    # Try using the gguf package (pip install gguf)
    import subprocess, sys
    subprocess.check_call([
        sys.executable, "-m", "gguf.scripts.convert",
        "${mergedDir}",
        "--outfile", "${ggufPath}",
        "--outtype", "${args.quantize.toLowerCase()}",
    ])
except Exception as e:
    print(f"GGUF conversion via gguf package failed: {e}")
    print()
    print("Install llama.cpp and run manually:")
    print(f"  python vendor/llama.cpp/convert_hf_to_gguf.py {mergedDir} --outfile ${ggufPath} --outtype ${args.quantize.toLowerCase()}")
    print()
    print("Or install the gguf package:")
    print("  pip install gguf")
    raise SystemExit(1)
`,
    ],
    { stdio: "inherit" },
  );

  const code = await new Promise<number>((resolve) => {
    proc.on("close", (code) => resolve(code ?? 1));
  });

  if (code === 0) {
    console.log(`\nGGUF ready: ${ggufPath}`);
    console.log(`\nRun with Ollama:`);
    console.log(`  ollama create chrome-diopside -f Modelfile`);
    console.log(`\nOr with node-llama-cpp:`);
    console.log(`  import { getLlama } from "node-llama-cpp";`);
    console.log(`  const model = await llama.loadModel({ modelPath: "${ggufPath}" });`);
  } else {
    console.log(`\nMerged model saved at: ${mergedDir}`);
    console.log("GGUF conversion failed — see error above for manual instructions.");
  }
}

main().catch((err) => {
  console.error("Fatal:", err);
  process.exit(1);
});
