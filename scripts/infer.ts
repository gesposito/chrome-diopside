#!/usr/bin/env bun
/**
 * Run CDP tool-call inference locally.
 *
 * Uses @huggingface/transformers to load the merged model (safetensors)
 * directly in Bun — no Python, no ONNX, no GGUF conversion needed.
 *
 * Usage:
 *   bun run infer "navigate to github.com"
 *   bun run infer "click the submit button" --num-tools 3
 *   echo "navigate to github.com" | bun run infer
 */

import { readFileSync, existsSync } from "node:fs";
import { join } from "node:path";

const ROOT = join(import.meta.dirname, "..");
const DEFAULT_MODEL = "gesposito/chrome-diopside-onnx";
const DEFAULT_TOOLS_PATH = join(ROOT, "dataset", "formatted", "tools.json");
const SYSTEM_MSG =
  "You are a browser automation assistant that translates user requests " +
  "into Chrome DevTools Protocol commands.";

interface CliArgs {
  message?: string;
  model: string;
  toolsPath: string;
  numTools: number;
  maxTokens: number;
}

function parseArgs(): CliArgs {
  const args: CliArgs = {
    model: process.env.CDP_MODEL ?? DEFAULT_MODEL,
    toolsPath: DEFAULT_TOOLS_PATH,
    numTools: 4,
    maxTokens: 256,
  };

  const argv = process.argv.slice(2);
  for (let i = 0; i < argv.length; i++) {
    switch (argv[i]) {
      case "--model":
        args.model = argv[++i];
        break;
      case "--tools":
        args.toolsPath = argv[++i];
        break;
      case "--num-tools":
        args.numTools = Number(argv[++i]);
        break;
      case "--max-tokens":
        args.maxTokens = Number(argv[++i]);
        break;
      case "-h":
      case "--help":
        console.log(
          "Usage: bun run infer <message> [options]\n\n" +
            "Options:\n" +
            '  --model <id>        HF model (default: gesposito/chrome-diopside-merged)\n' +
            "  --tools <path>      Tools JSON file (default: dataset/formatted/tools.json)\n" +
            "  --num-tools <n>     Max tools in prompt (default: 4, fits 8k context)\n" +
            "  --max-tokens <n>    Max tokens to generate (default: 256)\n",
        );
        process.exit(0);
      default:
        if (!argv[i].startsWith("-")) {
          args.message = argv[i];
        }
    }
  }

  return args;
}

async function main() {
  const args = parseArgs();

  // Read message from arg or stdin
  let message = args.message;
  if (!message) {
    // Read from stdin (piped input)
    const chunks: Buffer[] = [];
    for await (const chunk of Bun.stdin.stream()) {
      chunks.push(Buffer.from(chunk));
    }
    message = Buffer.concat(chunks).toString().trim();
  }
  if (!message) {
    console.error("Error: provide a message as argument or via stdin");
    process.exit(1);
  }

  // Load tools
  if (!existsSync(args.toolsPath)) {
    console.error(`Tools file not found: ${args.toolsPath}`);
    process.exit(1);
  }
  const allTools = JSON.parse(readFileSync(args.toolsPath, "utf-8"));

  // Select a subset of tools that fit in context (8k limit)
  // In production, use an embedding pre-filter to pick relevant tools.
  // For now, take the first N tools as a simple demo.
  const tools = allTools.slice(0, args.numTools);

  console.error(`Loading model: ${args.model}`);
  console.error(`Tools: ${tools.length}/${allTools.length}`);
  console.error(`Message: ${message}\n`);

  // Dynamic import — @huggingface/transformers is heavy, only load when needed
  const { AutoTokenizer, AutoModelForCausalLM, env } = await import(
    "@huggingface/transformers"
  );

  env.cacheDir = join(ROOT, "outputs", "hf-cache");

  // Load tokenizer from the base model — the ONNX export may strip the
  // chat template from the tokenizer config. The base model's tokenizer
  // has the FunctionGemma tool-calling template we need.
  console.error("Loading tokenizer...");
  const tokenizer = await AutoTokenizer.from_pretrained(
    "unsloth/functiongemma-270m-it",
  );

  console.error("Loading model...");
  const model = await AutoModelForCausalLM.from_pretrained(args.model, {
    dtype: "fp32",
    // optimum exports model.onnx at the root; @huggingface/transformers
    // looks in onnx/ by default. subfolder="" tells it to look at the root.
    subfolder: "",
  });

  // Build the prompt using the chat template
  const messages = [
    { role: "developer", content: SYSTEM_MSG },
    { role: "user", content: message },
  ];

  const inputs = tokenizer.apply_chat_template(messages, {
    tools,
    add_generation_prompt: true,
    return_dict: true,
    return_tensors: "pt",
  });

  const start = performance.now();
  const outputTokens = await model.generate({
    ...inputs,
    max_new_tokens: args.maxTokens,
    do_sample: false,
    // The ONNX model may not have KV cache outputs (exported without
    // past_key_values). Disable cache to avoid "Unable to determine
    // sequence length" errors. Slower but works.
    use_cache: false,
  });
  const latencyMs = performance.now() - start;

  // Strip prompt tokens, decode only the generated part
  const promptLength = inputs.input_ids.dims[1];
  const generated = outputTokens.slice(null, [promptLength, null]);
  const output = tokenizer.decode(generated[0], { skip_special_tokens: false });

  // Parse tool calls from FunctionGemma format
  const toolCallRegex =
    /<start_function_call>call:(\w[\w.]+)\{(.*?)(?:\}<end_function_call>|\}?$)/s;
  const argRegex = /(\w+):(?:<escape>(.*?)<escape>|([^,}]*))/g;

  const raw = typeof output === "string" ? output : JSON.stringify(output);
  const match = toolCallRegex.exec(raw);

  if (match) {
    const toolName = match[1];
    const argsBody = match[2];
    const parsedArgs: Record<string, unknown> = {};

    let argMatch;
    while ((argMatch = argRegex.exec(argsBody)) !== null) {
      const key = argMatch[1];
      const value = (argMatch[2] ?? argMatch[3]).trim();
      // Basic type casting
      if (value === "true") parsedArgs[key] = true;
      else if (value === "false") parsedArgs[key] = false;
      else if (value === "None" || value === "null") continue;
      else if (/^\d+$/.test(value)) parsedArgs[key] = parseInt(value);
      else if (/^\d+\.\d+$/.test(value)) parsedArgs[key] = parseFloat(value);
      else parsedArgs[key] = value.replace(/^['"]|['"]$/g, "");
    }

    // Output structured result to stdout (machine-readable)
    const result = {
      tool: toolName,
      arguments: parsedArgs,
      latency_ms: Math.round(latencyMs),
    };
    console.log(JSON.stringify(result, null, 2));
  } else {
    console.error("No tool call parsed from output:");
    console.error(raw.slice(0, 500));
    process.exit(1);
  }
}

main().catch((err) => {
  console.error("Fatal:", err);
  process.exit(1);
});
