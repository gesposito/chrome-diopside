#!/usr/bin/env bun

import { readFileSync, writeFileSync, mkdirSync } from "fs";
import { join } from "path";

const ROOT = join(import.meta.dirname, "..");
const OUTPUT = join(ROOT, "dataset", "formatted");

// Load our list of used CDP commands
const usedCommands: string[] = JSON.parse(readFileSync(join(OUTPUT, "cdp-commands.json"), "utf-8"));

// Load both protocol specs
const browserProtocol = JSON.parse(
  readFileSync(join(ROOT, "vendor/devtools-protocol/json/browser_protocol.json"), "utf-8"),
);
const jsProtocol = JSON.parse(
  readFileSync(join(ROOT, "vendor/devtools-protocol/json/js_protocol.json"), "utf-8"),
);

// Index all commands by "Domain.method"
interface ProtocolParam {
  name: string;
  description?: string;
  type?: string;
  optional?: boolean;
  $ref?: string;
  items?: any;
  enum?: string[];
}

interface ProtocolCommand {
  name: string;
  description?: string;
  parameters?: ProtocolParam[];
}

const commandIndex = new Map<string, ProtocolCommand & { domain: string }>();

// Index all named types by "Domain.TypeId" for $ref resolution
interface ProtocolType {
  id: string;
  description?: string;
  type?: string;
  enum?: string[];
  properties?: ProtocolParam[];
  items?: any;
}
const typeIndex = new Map<string, ProtocolType>();

for (const protocol of [browserProtocol, jsProtocol]) {
  for (const domain of protocol.domains) {
    for (const command of domain.commands ?? []) {
      commandIndex.set(`${domain.domain}.${command.name}`, {
        ...command,
        domain: domain.domain,
      });
    }
    for (const t of domain.types ?? []) {
      typeIndex.set(`${domain.domain}.${t.id}`, t);
      // Also index by short name for same-domain refs
      typeIndex.set(t.id, t);
    }
  }
}

// Resolve a $ref to its underlying type definition
function resolveRef(ref: string): ProtocolType | undefined {
  return typeIndex.get(ref);
}

// Convert a CDP parameter to a JSON Schema property
function paramToSchema(param: ProtocolParam): Record<string, any> {
  const prop: Record<string, any> = {};

  if (param.description) {
    prop.description = param.description;
  }

  if (param.type) {
    prop.type = param.type === "integer" ? "number" : param.type;

    if (param.type === "array" && param.items) {
      if (param.items.type) {
        prop.items = { type: param.items.type === "integer" ? "number" : param.items.type };
      } else if (param.items.$ref) {
        const resolved = resolveRef(param.items.$ref);
        if (resolved) {
          prop.items = typeToSchema(resolved);
        } else {
          prop.items = { type: "object" };
        }
      }
    }
  } else if (param.$ref) {
    const resolved = resolveRef(param.$ref);
    if (resolved) {
      Object.assign(prop, typeToSchema(resolved));
      // Keep the original description if it's more specific
      if (param.description) {
        prop.description = param.description;
      }
    } else {
      prop.type = "string";
    }
  }

  if (param.enum) {
    prop.enum = param.enum;
  }

  return prop;
}

// Convert a protocol type definition to JSON Schema
function typeToSchema(t: ProtocolType): Record<string, any> {
  const schema: Record<string, any> = {};

  if (t.description) {
    schema.description = t.description;
  }

  if (t.enum) {
    schema.type = "string";
    schema.enum = t.enum;
    return schema;
  }

  if (t.type === "object" && t.properties) {
    schema.type = "object";
    schema.properties = {};
    for (const prop of t.properties) {
      schema.properties[prop.name] = paramToSchema(prop);
    }
    return schema;
  }

  schema.type = t.type === "integer" ? "number" : (t.type ?? "string");

  if (t.type === "array" && t.items) {
    if (t.items.type) {
      schema.items = { type: t.items.type };
    } else if (t.items.$ref) {
      const resolved = resolveRef(t.items.$ref);
      schema.items = resolved ? typeToSchema(resolved) : { type: "object" };
    }
  }

  return schema;
}

// Runtime identifiers — Chrome-assigned per-session values the model can't predict.
// Strip from tool definitions so the model doesn't see them as expected parameters.
const RUNTIME_PARAMS = new Set([
  "frameId",
  "sessionId",
  "executionContextId",
  "nodeId",
  "backendNodeId",
  "objectId",
  "browserContextId",
  "targetId",
  "contextId",
]);

// Per-tool behavioral hints appended to the CDP spec description. The tool
// description is the only signal the compressed schema (see compress_tools in
// main.py) surfaces about parameter semantics — the full JSON Schema is
// stripped to fit 63 tools into the 8k context. So any constraint the model
// needs to respect at inference has to live here, in natural language.
const DESCRIPTION_HINTS: Record<string, string> = {
  "Input.dispatchMouseEvent":
    "For clicks, use type='mousePressed' with button='left' (or 'right'/'middle' for right/middle clicks). " +
    "NEVER use button='none' for a press/release — 'none' is valid only for type='mouseMoved' and 'mouseWheel'.",
};

// Build tools array
const tools: any[] = [];
const missing: string[] = [];

for (const fullName of usedCommands) {
  const spec = commandIndex.get(fullName);

  if (!spec) {
    missing.push(fullName);
    continue;
  }

  const properties: Record<string, any> = {};
  const required: string[] = [];

  for (const param of spec.parameters ?? []) {
    if (RUNTIME_PARAMS.has(param.name)) continue;
    properties[param.name] = paramToSchema(param);
    if (!param.optional) {
      required.push(param.name);
    }
  }

  const baseDesc = spec.description ?? "";
  const hint = DESCRIPTION_HINTS[fullName];
  const description = hint ? `${baseDesc} ${hint}`.trim() : baseDesc;

  const tool: any = {
    type: "function",
    function: {
      name: fullName,
      description,
      parameters: {
        type: "object",
        properties,
        ...(required.length > 0 ? { required } : {}),
      },
    },
  };

  tools.push(tool);
}

// Write output
mkdirSync(OUTPUT, { recursive: true });
writeFileSync(join(OUTPUT, "tools.json"), JSON.stringify(tools, null, 2));

console.log(`${tools.length} tools written to dataset/formatted/tools.json`);
if (missing.length > 0) {
  console.log(`${missing.length} commands not found in protocol spec:`);
  for (const m of missing) {
    console.log(`  - ${m}`);
  }
}
