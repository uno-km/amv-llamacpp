/**
 * Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 OR Commercial-License
 */
import { createHash } from "node:crypto";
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
  /** The version in the repository that the checksum belongs to. */
  revision: string;
  sha256?: string;
  licenseId: string;
  licenseUrl: string;
}

/** The model list that the Python package uses too. */
function registryModels(): Record<string, ModelInfo> {
  const registry = JSON.parse(fs.readFileSync(path.join(__dirname, "..", "..", "registry", "models.json"), "utf-8"));
  const models: Record<string, ModelInfo> = {};
  for (const [name, item] of Object.entries<any>(registry.models)) {
    models[name] = {
      name,
      repoId: item.repo_id,
      filename: item.artifact_filename,
      sizeMb: item.size_mb,
      quantType: item.quant_type,
      description: item.description,
      revision: item.repo_revision,
      sha256: item.artifact_sha256,
      licenseId: item.license_id,
      licenseUrl: item.license_url
    };
  }
  return models;
}

export const CURATED_MODELS: Record<string, ModelInfo> = registryModels();

async function sha256Of(file: string): Promise<string> {
  const hash = createHash("sha256");
  for await (const chunk of fs.createReadStream(file, { highWaterMark: 1024 * 1024 })) hash.update(chunk);
  return hash.digest("hex");
}

/** The directory of `amv-llama download` (config.py of the Python package). */
function pythonModelsDir(): string {
  const cache = process.env.XDG_CACHE_HOME || path.join(os.homedir(), ".cache");
  return process.env.TERMUX_LLAMA_MODELS_DIR || process.env.TERMUX_LLAMACPP_MODELS_DIR || path.join(cache, "amv-llamacpp", "models");
}

/** Where this Node package kept models up to 2.0.2, and the Python package up to 1.x. Still read, never written. */
function oldModelsDirs(): string[] {
  const cache = process.env.XDG_CACHE_HOME || path.join(os.homedir(), ".cache");
  return [
    path.join(process.env.TERMUX_LLAMA_HOME || path.join(os.homedir(), ".amv-llama"), "models"),
    path.join(cache, "termux-llamacpp", "models"),
  ];
}

export class ModelManager {
  public readonly modelsDir: string;
  private readonly searchDirs: string[];

  constructor(modelsDir?: string) {
    this.modelsDir = modelsDir || pythonModelsDir();
    this.searchDirs = modelsDir ? [this.modelsDir] : [this.modelsDir, ...oldModelsDirs()];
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

  /**
   * Downloads a model of the list (`alias`) or any GGUF file of Hugging Face (`repoId`, `filename`).
   * The file is written while it arrives and gets its name when it is complete and its checksum fits.
   */
  public async download(options: { repoId?: string; filename?: string; alias?: string; revision?: string; sha256?: string }): Promise<string> {
    let repoId = options.repoId || "";
    let filename = options.filename || "";
    let revision = options.revision || "main";
    let expected = options.sha256?.toLowerCase();
    let modelId = "";
    let quantType = "unknown";
    let licenseId = "unknown";

    if (options.alias) {
      const item = CURATED_MODELS[options.alias.trim().toLowerCase()];
      if (!item) {
        throw new Error(`Unknown model '${options.alias}'. Known models: ${Object.keys(CURATED_MODELS).join(", ")}. Give repoId and filename for others.`);
      }
      ({ repoId, filename, quantType, licenseId } = item);
      modelId = item.name;
      revision = options.revision || item.revision;
      // The checksum of the list belongs to the version of the list.
      if (!expected && revision === item.revision) expected = item.sha256;
      console.log(`[amv-llamacpp] License of ${item.name}: ${item.licenseId} (${item.licenseUrl})`);
    }

    if (!repoId || !filename) {
      throw new Error("Both repoId and filename (or a valid alias) are required.");
    }
    modelId = modelId || path.basename(filename, ".gguf");

    const destination = path.join(this.modelsDir, filename);
    const existing = this.searchDirs.map((dir) => path.join(dir, filename)).find((file) => fs.existsSync(file));
    if (existing) {
      if (expected) {
        const found = await sha256Of(existing);
        if (found !== expected) {
          throw new Error(`'${existing}' is not the expected file: its checksum is ${found}, not ${expected}. Remove it to download it again.`);
        }
        // The server of the Python package loads a model only with this record.
        if (!fs.existsSync(`${existing}.manifest.json`)) this.writeManifest(existing, { modelId, repoId, revision, sha256: found, quantType, licenseId });
      }
      console.log(`[amv-llamacpp] Model '${filename}' is already downloaded at ${existing}`);
      return existing;
    }

    const downloadUrl = `https://huggingface.co/${repoId}/resolve/${revision}/${filename}`;
    console.log(`[amv-llamacpp] Downloading ${filename} from ${downloadUrl}...`);

    const response = await fetch(downloadUrl, { headers: { "Accept-Encoding": "identity" } });
    if (!response.ok || !response.body) {
      throw new Error(`Failed to download model from ${downloadUrl}: HTTP ${response.status} ${response.statusText}`);
    }

    // Not the name of the Python download, which continues its own partial files.
    const partial = `${destination}.${process.pid}.download`;
    const announced = Number(response.headers.get("content-length")) || 0;
    const hash = createHash("sha256");
    let received = 0;
    fs.mkdirSync(path.dirname(destination), { recursive: true });
    const file = await fs.promises.open(partial, "w");
    try {
      try {
        for await (const chunk of response.body as unknown as AsyncIterable<Uint8Array>) {
          hash.update(chunk);
          await file.writeFile(chunk);
          received += chunk.byteLength;
        }
        await file.sync();
      } finally {
        await file.close();
      }
      if (announced && received !== announced) {
        throw new Error(`The download of ${filename} ended early: ${received} of ${announced} bytes.`);
      }
      const sha256 = hash.digest("hex");
      if (expected && sha256 !== expected) {
        throw new Error(`The checksum of ${filename} does not fit: ${sha256} instead of ${expected}. The file was not kept.`);
      }
      fs.renameSync(partial, destination);
      this.writeManifest(destination, { modelId, repoId, revision, sha256, quantType, licenseId });
    } catch (error) {
      fs.rmSync(partial, { force: true });
      throw error;
    }
    console.log(`[amv-llamacpp] Model saved to ${destination}`);
    return destination;
  }

  /** The same record as `amv-llama download` writes. */
  private writeManifest(file: string, about: { modelId: string; repoId: string; revision: string; sha256: string; quantType: string; licenseId: string }): void {
    fs.writeFileSync(`${file}.manifest.json`, JSON.stringify({
      artifact_filename: path.basename(file),
      license_id: about.licenseId,
      model_id: about.modelId,
      quant_type: about.quantType,
      repo_id: about.repoId,
      repo_revision: about.revision,
      sha256: about.sha256,
      size_bytes: fs.statSync(file).size
    }));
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
