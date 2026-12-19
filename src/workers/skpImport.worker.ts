import { importSkpToScene } from '../core/skpImport';
import type {
  SkpImportMaterial,
  SkpImportProgress,
  SkpImportStats,
  SkpImportWorkerMessage,
  SkpImportWorkerRequest,
} from '../core/skpImportTypes';
import { bakeTintedTexture } from '../core/skpTint';

const workerScope = self as unknown as {
  onmessage: ((event: MessageEvent<SkpImportWorkerRequest>) => void) | null;
  postMessage(message: SkpImportWorkerMessage, transfer?: Transferable[]): void;
};

const PROGRESS_INTERVAL_MS = 60;
let lastSentAt = 0;
let pendingProgress: SkpImportProgress | null = null;
let progressTimer: ReturnType<typeof setTimeout> | null = null;

function postProgress(progress: SkpImportProgress): void {
  workerScope.postMessage({ type: 'progress', progress });
}

function flushPendingProgress(): void {
  progressTimer = null;
  if (!pendingProgress) return;
  lastSentAt = Date.now();
  postProgress(pendingProgress);
  pendingProgress = null;
}

function reportProgress(progress: SkpImportProgress): void {
  const now = Date.now();
  if (now - lastSentAt >= PROGRESS_INTERVAL_MS) {
    if (progressTimer !== null) {
      clearTimeout(progressTimer);
      progressTimer = null;
    }
    pendingProgress = null;
    lastSentAt = now;
    postProgress(progress);
    return;
  }
  pendingProgress = progress;
  if (progressTimer === null) {
    progressTimer = setTimeout(flushPendingProgress, PROGRESS_INTERVAL_MS - (now - lastSentAt));
  }
}

function stopProgressTimer(): void {
  if (progressTimer !== null) {
    clearTimeout(progressTimer);
    progressTimer = null;
  }
  pendingProgress = null;
}

workerScope.onmessage = async (event) => {
  const request = event.data;
  if (!request || request.type !== 'import') return;

  try {
    const result = importSkpToScene(request.buffer, { onProgress: reportProgress });
    stopProgressTimer();
    const hasTint = result.materials.some(
      (material) => material.kind === 'texture' && material.tint && material.image && material.mimeType,
    );
    postProgress({
      phase: 'building',
      fraction: 1,
      message: hasTint ? 'Baking texture tints...' : 'Finishing import...',
    });
    const stats: SkpImportStats = {
      version: result.version,
      faceCount: result.faceCount,
      edgeCount: result.edgeCount,
      groupCount: result.groupCount,
      componentCount: result.componentCount,
      materialCount: result.materialCount,
      textureCount: result.textureCount,
    };
    const bakedMaterials: SkpImportMaterial[] = [];
    for (const material of result.materials) {
      if (
        material.kind === 'texture' &&
        material.tint &&
        material.image &&
        material.mimeType
      ) {
        const baked = await bakeTintedTexture(
          material.image,
          material.mimeType,
          material.tint,
          material.colorizeType ?? 0,
          material.avgColor,
        );
        if (baked) {
          const next: SkpImportMaterial = {
            ...material,
            image: baked.bytes,
            mimeType: baked.mimeType,
          };
          delete next.tint;
          delete next.colorizeType;
          delete next.avgColor;
          bakedMaterials.push(next);
          continue;
        }
      }
      bakedMaterials.push(material);
    }
    const transfer: ArrayBuffer[] = [];
    const transferred = new Set<ArrayBuffer>();
    const materials = bakedMaterials.map((material) => {
      let image = material.image;
      if (!image) return material;
      if (image.byteOffset !== 0 || image.byteLength !== image.buffer.byteLength) {
        image = image.slice();
        material = { ...material, image };
      }
      const buffer = image.buffer as ArrayBuffer;
      if (!transferred.has(buffer)) {
        transferred.add(buffer);
        transfer.push(buffer);
      }
      return material;
    });
    workerScope.postMessage(
      {
        type: 'done',
        serializedScene: result.scene.serialize(),
        stats,
        materials,
      },
      transfer,
    );
  } catch (error) {
    stopProgressTimer();
    workerScope.postMessage({
      type: 'error',
      message: error instanceof Error ? error.message : String(error),
    });
  }
};
