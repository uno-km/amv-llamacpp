"use strict";
var __importDefault = (this && this.__importDefault) || function (mod) {
    return (mod && mod.__esModule) ? mod : { "default": mod };
};
Object.defineProperty(exports, "__esModule", { value: true });
exports.ModelManager = exports.CURATED_MODELS = void 0;
/**
 * Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 OR Commercial-License
 */
const node_crypto_1 = require("node:crypto");
const node_fs_1 = __importDefault(require("node:fs"));
const node_path_1 = __importDefault(require("node:path"));
const node_os_1 = __importDefault(require("node:os"));
const exceptions_js_1 = require("./exceptions.js");
/** The model list that the Python package uses too. */
function registryModels() {
    const registry = JSON.parse(node_fs_1.default.readFileSync(node_path_1.default.join(__dirname, "..", "..", "registry", "models.json"), "utf-8"));
    const models = {};
    for (const [name, item] of Object.entries(registry.models)) {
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
exports.CURATED_MODELS = registryModels();
async function sha256Of(file) {
    const hash = (0, node_crypto_1.createHash)("sha256");
    for await (const chunk of node_fs_1.default.createReadStream(file, { highWaterMark: 1024 * 1024 }))
        hash.update(chunk);
    return hash.digest("hex");
}
/** The directory of `amv-llama download` (config.py of the Python package). */
function pythonModelsDir() {
    const cache = process.env.XDG_CACHE_HOME || node_path_1.default.join(node_os_1.default.homedir(), ".cache");
    return process.env.TERMUX_LLAMA_MODELS_DIR || process.env.TERMUX_LLAMACPP_MODELS_DIR || node_path_1.default.join(cache, "amv-llamacpp", "models");
}
/** Where this Node package kept models up to 2.0.2, and the Python package up to 1.x. Still read, never written. */
function oldModelsDirs() {
    const cache = process.env.XDG_CACHE_HOME || node_path_1.default.join(node_os_1.default.homedir(), ".cache");
    return [
        node_path_1.default.join(process.env.TERMUX_LLAMA_HOME || node_path_1.default.join(node_os_1.default.homedir(), ".amv-llama"), "models"),
        node_path_1.default.join(cache, "termux-llamacpp", "models"),
    ];
}
class ModelManager {
    modelsDir;
    searchDirs;
    constructor(modelsDir) {
        this.modelsDir = modelsDir || pythonModelsDir();
        this.searchDirs = modelsDir ? [this.modelsDir] : [this.modelsDir, ...oldModelsDirs()];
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
    /**
     * Downloads a model of the list (`alias`) or any GGUF file of Hugging Face (`repoId`, `filename`).
     * The file is written while it arrives and gets its name when it is complete and its checksum fits.
     */
    async download(options) {
        let repoId = options.repoId || "";
        let filename = options.filename || "";
        let revision = options.revision || "main";
        let expected = options.sha256?.toLowerCase();
        let modelId = "";
        let quantType = "unknown";
        let licenseId = "unknown";
        if (options.alias) {
            const item = exports.CURATED_MODELS[options.alias.trim().toLowerCase()];
            if (!item) {
                throw new Error(`Unknown model '${options.alias}'. Known models: ${Object.keys(exports.CURATED_MODELS).join(", ")}. Give repoId and filename for others.`);
            }
            ({ repoId, filename, quantType, licenseId } = item);
            modelId = item.name;
            revision = options.revision || item.revision;
            // The checksum of the list belongs to the version of the list.
            if (!expected && revision === item.revision)
                expected = item.sha256;
            console.log(`[amv-llamacpp] License of ${item.name}: ${item.licenseId} (${item.licenseUrl})`);
        }
        if (!repoId || !filename) {
            throw new Error("Both repoId and filename (or a valid alias) are required.");
        }
        modelId = modelId || node_path_1.default.basename(filename, ".gguf");
        const destination = node_path_1.default.join(this.modelsDir, filename);
        const existing = this.searchDirs.map((dir) => node_path_1.default.join(dir, filename)).find((file) => node_fs_1.default.existsSync(file));
        if (existing) {
            if (expected) {
                const found = await sha256Of(existing);
                if (found !== expected) {
                    throw new Error(`'${existing}' is not the expected file: its checksum is ${found}, not ${expected}. Remove it to download it again.`);
                }
                // The server of the Python package loads a model only with this record.
                if (!node_fs_1.default.existsSync(`${existing}.manifest.json`))
                    this.writeManifest(existing, { modelId, repoId, revision, sha256: found, quantType, licenseId });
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
        const hash = (0, node_crypto_1.createHash)("sha256");
        let received = 0;
        node_fs_1.default.mkdirSync(node_path_1.default.dirname(destination), { recursive: true });
        const file = await node_fs_1.default.promises.open(partial, "w");
        try {
            try {
                for await (const chunk of response.body) {
                    hash.update(chunk);
                    await file.writeFile(chunk);
                    received += chunk.byteLength;
                }
                await file.sync();
            }
            finally {
                await file.close();
            }
            if (announced && received !== announced) {
                throw new Error(`The download of ${filename} ended early: ${received} of ${announced} bytes.`);
            }
            const sha256 = hash.digest("hex");
            if (expected && sha256 !== expected) {
                throw new Error(`The checksum of ${filename} does not fit: ${sha256} instead of ${expected}. The file was not kept.`);
            }
            node_fs_1.default.renameSync(partial, destination);
            this.writeManifest(destination, { modelId, repoId, revision, sha256, quantType, licenseId });
        }
        catch (error) {
            node_fs_1.default.rmSync(partial, { force: true });
            throw error;
        }
        console.log(`[amv-llamacpp] Model saved to ${destination}`);
        return destination;
    }
    /** The same record as `amv-llama download` writes. */
    writeManifest(file, about) {
        node_fs_1.default.writeFileSync(`${file}.manifest.json`, JSON.stringify({
            artifact_filename: node_path_1.default.basename(file),
            license_id: about.licenseId,
            model_id: about.modelId,
            quant_type: about.quantType,
            repo_id: about.repoId,
            repo_revision: about.revision,
            sha256: about.sha256,
            size_bytes: node_fs_1.default.statSync(file).size
        }));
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