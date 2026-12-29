/**
 * Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 OR Commercial-License
 */
import fs from "node:fs";
import path from "node:path";
import os from "node:os";
import { ModelNotFoundError } from "./exceptions.js";

export interface ModelInfo {
  name: string;
  repoId: string;
  filename: string;
  sizeMb: number;
  quantType: string;
  description: string;
}

export const CURATED_MODELS: Record<string, ModelInfo> = {
  "qwen2.5-0.5b-instruct": {
    name: "qwen2.5-0.5b-instruct",
    repoId: "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
    filename: "qwen2.5-0.5b-instruct-q4_k_m.gguf",
    sizeMb: 398.0,
    quantType: "Q4_K_M",
    description: "Ultra-lightweight Qwen 2.5 0.5B model for mobile devices."
  },
  "qwen2.5-1.5b-instruct": {
    name: "qwen2.5-1.5b-instruct",
    repoId: "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
    filename: "qwen2.5-1.5b-instruct-q4_k_m.gguf",
    sizeMb: 986.0,
    quantType: "Q4_K_M",
    description: "Balanced Qwen 2.5 1.5B model for ARM64 edge inference."
  },
  "qwen2.5-3b-instruct": {
    name: "qwen2.5-3b-instruct",
    repoId: "Qwen/Qwen2.5-3B-Instruct-GGUF",
    filename: "qwen2.5-3b-instruct-q4_k_m.gguf",
    sizeMb: 1930.0,
    quantType: "Q4_K_M",
    description: "High-capability Qwen 2.5 3B model."
  },
  "llama-3.2-1b-instruct": {
    name: "llama-3.2-1b-instruct",
    repoId: "bartowski/Llama-3.2-1B-Instruct-GGUF",
    filename: "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
    sizeMb: 881.0,
    quantType: "Q4_K_M",
    description: "Meta Llama 3.2 1B Instruct model."
  },
  "llama-3.2-3b-instruct": {
    name: "llama-3.2-3b-instruct",
    repoId: "bartowski/Llama-3.2-3B-Instruct-GGUF",
    filename: "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
    sizeMb: 2020.0,
    quantType: "Q4_K_M",
    description: "Meta Llama 3.2 3B Instruct model."
  }
};

/** The directory of `amv-llama download` (config.py of the Python package). */
function pythonModelsDir(): string {
  const cache = process.env.XDG_CACHE_HOME || path.join(os.homedir(), ".cache");
  return process.env.TERMUX_LLAMA_MODELS_DIR || process.env.TERMUX_LLAMACPP_MODELS_DIR || path.join(cache, "amv-llamacpp", "models");
}

/** Where this Node package kept models up to 2.0.2. Still read, never written. */
function oldModelsDir(): string {
  return path.join(process.env.TERMUX_LLAMA_HOME || path.join(os.homedir(), ".amv-llama"), "models");
}

export class ModelManager {
  public readonly modelsDir: string;
  private readonly searchDirs: string[];

  constructor(modelsDir?: string) {
    this.modelsDir = modelsDir || pythonModelsDir();
    this.searchDirs = modelsDir ? [this.modelsDir] : [this.modelsDir, oldModelsDir()];
    if (!fs.existsSync(this.modelsDir)) {
      fs.mkdirSync(this.modelsDir, { recursive: true });
    }
  }

  public resolveModelPath(modelIdentifier: string): string {
    // 1. Direct path check
    if (fs.existsSync(modelIdentifier) && modelIdentifier.endsWith(".gguf")) {
      return path.resolve(modelIdentifier);
    }

    // 2. Filename or alias, in the Python cache first
    const alias = modelIdentifier.trim().toLowerCase();
    const names = [modelIdentifier, `${modelIdentifier}.gguf`];
    if (CURATED_MODELS[alias]) {
      names.push(CURATED_MODELS[alias].filename);
    }
    for (const dir of this.searchDirs) {
      for (const name of names) {
        const candidate = path.join(dir, name);
        if (fs.existsSync(candidate) && fs.statSync(candidate).isFile()) {
          return candidate;
        }
      }
    }

    // 4. Model missing: interrupt with exception
    throw new ModelNotFoundError(modelIdentifier, this.modelsDir);
  }

  public get(modelIdentifier: string): string {
    return this.resolveModelPath(modelIdentifier);
  }

  public async download(options: { repoId?: string; filename?: string; alias?: string; sha256?: string }): Promise<string> {
    let repoId = options.repoId || "";
    let filename = options.filename || "";

    if (options.alias && CURATED_MODELS[options.alias.toLowerCase()]) {
      const item = CURATED_MODELS[options.alias.toLowerCase()];
      repoId = item.repoId;
      filename = item.filename;
    }

    if (!repoId || !filename) {
      throw new Error("Both repoId and filename (or a valid alias) are required.");
    }

    const destination = path.join(this.modelsDir, filename);
    const existing = this.searchDirs.map((dir) => path.join(dir, filename)).find((file) => fs.existsSync(file));
    if (existing) {
      console.log(`[amv-llamacpp] Model '${filename}' is already downloaded at ${existing}`);
      return existing;
    }

    const downloadUrl = `https://huggingface.co/${repoId}/resolve/main/${filename}`;
    console.log(`[amv-llamacpp] Downloading ${filename} from ${downloadUrl}...`);

    const response = await fetch(downloadUrl);
    if (!response.ok) {
      throw new Error(`Failed to download model from ${downloadUrl}: ${response.statusText}`);
    }

    const buffer = Buffer.from(await response.arrayBuffer());
    fs.writeFileSync(destination, buffer);
    console.log(`[amv-llamacpp] Model saved to ${destination}`);
    return destination;
  }

  public listLocalModels(): Array<{ filename: string; path: string; sizeMb: number }> {
    const found = new Map<string, { filename: string; path: string; sizeMb: number }>();
    for (const dir of this.searchDirs) {
      if (!fs.existsSync(dir)) continue;
      for (const file of fs.readdirSync(dir)) {
        if (!file.endsWith(".gguf") || found.has(file)) continue;
        const full = path.join(dir, file);
        const stat = fs.statSync(full);
        found.set(file, { filename: file, path: full, sizeMb: Number((stat.size / (1024 * 1024)).toFixed(2)) });
      }
    }
    return [...found.values()];
  }
}
