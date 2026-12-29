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
export declare const CURATED_MODELS: Record<string, ModelInfo>;
export declare class ModelManager {
    readonly modelsDir: string;
    private readonly searchDirs;
    constructor(modelsDir?: string);
    resolveModelPath(modelIdentifier: string): string;
    get(modelIdentifier: string): string;
    /**
     * Downloads a model of the list (`alias`) or any GGUF file of Hugging Face (`repoId`, `filename`).
     * The file is written while it arrives and gets its name when it is complete and its checksum fits.
     */
    download(options: {
        repoId?: string;
        filename?: string;
        alias?: string;
        revision?: string;
        sha256?: string;
    }): Promise<string>;
    /** The same record as `amv-llama download` writes. */
    private writeManifest;
    listLocalModels(): Array<{
        filename: string;
        path: string;
        sizeMb: number;
    }>;
}
//# sourceMappingURL=models.d.ts.map