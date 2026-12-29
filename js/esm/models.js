/**
 * Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 OR Commercial-License
 */
"use strict";
var __importDefault = (this && this.__importDefault) || function (mod) {
    return (mod && mod.__esModule) ? mod : { "default": mod };
};
Object.defineProperty(exports, "__esModule", { value: true });
exports.ModelManager = exports.CURATED_MODELS = void 0;
const node_fs_1 = __importDefault(require("node:fs"));
const node_path_1 = __importDefault(require("node:path"));
const node_os_1 = __importDefault(require("node:os"));
const exceptions_js_1 = require("./exceptions.js");
exports.CURATED_MODELS = {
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
function pythonModelsDir() {
    const cache = process.env.XDG_CACHE_HOME || node_path_1.default.join(node_os_1.default.homedir(), ".cache");
    return process.env.TERMUX_LLAMA_MODELS_DIR || process.env.TERMUX_LLAMACPP_MODELS_DIR || node_path_1.default.join(cache, "amv-llamacpp", "models");
}
/** Where this Node package kept models up to 2.0.2. Still read, never written. */
function oldModelsDir() {
    return node_path_1.default.join(process.env.TERMUX_LLAMA_HOME || node_path_1.default.join(node_os_1.default.homedir(), ".amv-llama"), "models");
}
class ModelManager {
    modelsDir;
    searchDirs;
    constructor(modelsDir) {
        this.modelsDir = modelsDir || pythonModelsDir();
        this.searchDirs = modelsDir ? [this.modelsDir] : [this.modelsDir, oldModelsDir()];
        if (!node_fs_1.default.existsSync(this.modelsDir)) {
            node_fs_1.default.mkdirSync(this.modelsDir, { recursive: true });
        }
    }
    resolveModelPath(modelIdentifier) {
        // 1. Direct path check
        if (node_fs_1.default.existsSync(modelIdentifier) && modelIdentifier.endsWith(".gguf")) {
            return node_path_1.default.resolve(modelIdentifier);
        }
        // 2. Filename or alias, in the Python cache first
        const alias = modelIdentifier.trim().toLowerCase();
        const names = [modelIdentifier, `${modelIdentifier}.gguf`];
        if (exports.CURATED_MODELS[alias]) {
            names.push(exports.CURATED_MODELS[alias].filename);
        }
        for (const dir of this.searchDirs) {
            for (const name of names) {
                const candidate = node_path_1.default.join(dir, name);
                if (node_fs_1.default.existsSync(candidate) && node_fs_1.default.statSync(candidate).isFile()) {
                    return candidate;
                }
            }
        }
        // 4. Model missing: interrupt with exception
        throw new exceptions_js_1.ModelNotFoundError(modelIdentifier, this.modelsDir);
    }
    get(modelIdentifier) {
        return this.resolveModelPath(modelIdentifier);
    }
    async download(options) {
        let repoId = options.repoId || "";
        let filename = options.filename || "";
        if (options.alias && exports.CURATED_MODELS[options.alias.toLowerCase()]) {
            const item = exports.CURATED_MODELS[options.alias.toLowerCase()];
            repoId = item.repoId;
            filename = item.filename;
        }
        if (!repoId || !filename) {
            throw new Error("Both repoId and filename (or a valid alias) are required.");
        }
        const destination = node_path_1.default.join(this.modelsDir, filename);
        const existing = this.searchDirs.map((dir) => node_path_1.default.join(dir, filename)).find((file) => node_fs_1.default.existsSync(file));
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
        node_fs_1.default.writeFileSync(destination, buffer);
        console.log(`[amv-llamacpp] Model saved to ${destination}`);
        return destination;
    }
    listLocalModels() {
        const found = new Map();
        for (const dir of this.searchDirs) {
            if (!node_fs_1.default.existsSync(dir))
                continue;
            for (const file of node_fs_1.default.readdirSync(dir)) {
                if (!file.endsWith(".gguf") || found.has(file))
                    continue;
                const full = node_path_1.default.join(dir, file);
                const stat = node_fs_1.default.statSync(full);
                found.set(file, { filename: file, path: full, sizeMb: Number((stat.size / (1024 * 1024)).toFixed(2)) });
            }
        }
        return [...found.values()];
    }
}
exports.ModelManager = ModelManager;
//# sourceMappingURL=models.js.map