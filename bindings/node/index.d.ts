export interface GeckoHardwareReport {
  cpuArch: string;
  cpuBrand: string;
  logicalCores: number;
  totalRamBytes: number;
  cpuAvx2: boolean;
  cpuNeon: boolean;
  metalAvailable: boolean;
  metalName: string;
  metalMemoryBytes: number;
  cudaAvailable: boolean;
  vulkanAvailable: boolean;
  recommendedBackend: 'cpu' | 'metal' | 'cuda' | 'vulkan';
}

export interface GeckoLoadOptions {
  device?: 'auto' | 'cpu' | 'metal' | 'cuda' | 'vulkan';
  contextLength?: number;
  threads?: number;
  gpuLayers?: number;
  useSimd?: boolean;
}

export interface GeckoSamplingOptions {
  temperature?: number;
  topK?: number;
  topP?: number;
  minP?: number;
  repeatPenalty?: number;
  seed?: number;
  maxTokens?: number;
}

export interface GeckoModelInfo {
  name: string;
  architecture: string;
  quantization: string;
  totalParams: number;
  fileSizeBytes: number;
  contextLength: number;
  vocabSize: number;
  hiddenSize: number;
  numLayers: number;
  numHeads: number;
  numKvHeads: number;
  loaded: boolean;
}

export interface GeckoMetrics {
  promptEvalTokPerSec: number;
  evalTokPerSec: number;
  ttftMs: number;
  totalLatencyMs: number;
  modelLoadMs: number;
  generatedTokens: number;
  promptTokens: number;
  contextUsed: number;
  contextTotal: number;
  modelMemoryBytes: number;
  kvCacheBytes: number;
  processRssBytes: number;
  gpuMemoryBytes: number;
  gpuAvailable: boolean;
  hasGpuUtilization: boolean;
  gpuUtilizationPct: number;
  deviceBackend: string;
  activeSessions: number;
  queueLength: number;
}

export declare function init(): void;
export declare function detectHardware(): GeckoHardwareReport;
export declare function loadModel(ggufPath: string, opts?: GeckoLoadOptions): void;
export declare function unloadModel(): void;
export declare function createSession(requestedId?: string): string;
export declare function generate(sessionId: string, prompt: string, opts?: GeckoSamplingOptions): string;
export declare function cancelGeneration(sessionId?: string): void;
export declare function getModelInfo(): GeckoModelInfo;
export declare function getMetrics(): GeckoMetrics;
export declare function destroySession(sessionId: string): void;
export declare function shutdown(): void;
