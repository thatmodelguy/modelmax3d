export interface ProjectFileDialog {
  showOpenDialog(
    win: unknown,
    options: unknown,
  ): Promise<{ canceled: boolean; filePaths: string[] }>;
  showSaveDialog(
    win: unknown,
    options: unknown,
  ): Promise<{ canceled: boolean; filePath?: string }>;
}

export interface ProjectFileFs {
  readFile(path: string, encoding: 'utf8'): Promise<string>;
  writeFile(path: string, text: string, encoding: 'utf8' | 'base64'): Promise<void>;
}

export interface SaveProjectRequest {
  text: string;
  suggestedName?: string;
  existingPath?: string | null;
  saveAs?: boolean;
}

export interface ExportPayload {
  encoding: 'utf8' | 'base64';
  data: string;
}

export interface ExportExtraFile extends ExportPayload {
  filename: string;
}

export interface ExportRequest {
  format: 'obj' | 'fbx';
  suggestedName?: string;
  main: ExportPayload;
  extras?: ExportExtraFile[];
}

export interface ExportResult {
  path: string;
  directory: string;
  files: string[];
}

export function openProjectFile(
  win: unknown,
  dialog: ProjectFileDialog,
  fs: ProjectFileFs,
): Promise<{ path: string; text: string } | null>;

export function openProjectPath(
  fs: ProjectFileFs,
  filePath: string,
): Promise<{ path: string; text: string }>;

export function saveProjectFile(
  win: unknown,
  dialog: ProjectFileDialog,
  fs: ProjectFileFs,
  request: SaveProjectRequest,
): Promise<{ path: string } | null>;

export function saveExportFiles(
  win: unknown,
  dialog: ProjectFileDialog,
  fs: ProjectFileFs,
  request: ExportRequest,
): Promise<ExportResult | null>;
