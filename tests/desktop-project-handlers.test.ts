import { describe, expect, it, vi } from 'vitest';
import {
  createProjectSaveController,
  openProjectFile,
  openProjectPath,
  openSkpFile,
  openImageFile,
  saveExportFiles,
  saveProjectFile,
  type ProjectFileDialog,
  type ProjectFileFs,
  type ProjectStreamFs,
} from '../desktop/projectHandlers.cjs';

function concatBytes(parts: Uint8Array[]): Uint8Array {
  const out = new Uint8Array(parts.reduce((sum, part) => sum + part.length, 0));
  let offset = 0;
  for (const part of parts) {
    out.set(part, offset);
    offset += part.length;
  }
  return out;
}

function bytesOf(value: string): Uint8Array {
  return new TextEncoder().encode(value);
}

function createStreamFs() {
  const files = new Map<string, Uint8Array[]>();
  let partialNext = false;
  let failNext = false;
  const fs: ProjectStreamFs = {
    readFile: vi.fn(),
    writeFile: vi.fn(),
    open: vi.fn(async (filePath: string) => {
      files.set(filePath, []);
      return {
        write: vi.fn(async (buffer: Uint8Array, offset: number, length: number) => {
          if (failNext) {
            failNext = false;
            throw new Error('Disk full');
          }
          const part = buffer.slice(offset, offset + length);
          const take = partialNext ? Math.max(1, Math.floor(part.length / 2)) : part.length;
          partialNext = false;
          files.get(filePath)!.push(part.slice(0, take));
          return { bytesWritten: take };
        }),
        close: vi.fn(async () => {}),
      };
    }),
    rename: vi.fn(async (from: string, to: string) => {
      const parts = files.get(from);
      if (!parts) throw new Error(`Missing file: ${from}`);
      files.set(to, parts);
      files.delete(from);
    }),
    rm: vi.fn(async (filePath: string) => {
      files.delete(filePath);
    }),
  };
  const text = (filePath: string): string =>
    new TextDecoder().decode(concatBytes(files.get(filePath) ?? []));
  return {
    fs,
    files,
    text,
    setPartialNext: () => {
      partialNext = true;
    },
    setFailNext: () => {
      failNext = true;
    },
  };
}

function createFs() {
  const files = new Map<string, string>();
  const encodings = new Map<string, 'utf8' | 'base64'>();
  const fs: ProjectFileFs = {
    readFile: vi.fn(async (filePath: string) => {
      const text = files.get(filePath);
      if (text === undefined) throw new Error(`Missing file: ${filePath}`);
      return text;
    }),
    writeFile: vi.fn(async (filePath: string, text: string, encoding: 'utf8' | 'base64') => {
      files.set(filePath, text);
      encodings.set(filePath, encoding);
    }),
  };
  return { fs, files, encodings };
}

describe('desktop main-process project handlers', () => {
  it('reads the project chosen in the native Open dialog', async () => {
    const { fs, files } = createFs();
    files.set('C:\\Work\\Room.modelmax.json', '{"format":"modelmax3d-project"}');
    const dialog: ProjectFileDialog = {
      showOpenDialog: vi.fn(async () => ({
        canceled: false,
        filePaths: ['C:\\Work\\Room.modelmax.json'],
      })),
      showSaveDialog: vi.fn(),
    };

    await expect(openProjectFile('window', dialog, fs)).resolves.toEqual({
      path: 'C:\\Work\\Room.modelmax.json',
      text: '{"format":"modelmax3d-project"}',
    });
    expect(dialog.showOpenDialog).toHaveBeenCalledWith(
      'window',
      expect.objectContaining({
        title: 'Open Project',
        properties: ['openFile'],
        filters: [{ name: 'Model Max 3-D Project', extensions: ['json'] }],
      }),
    );
    expect(fs.readFile).toHaveBeenCalledWith('C:\\Work\\Room.modelmax.json', 'utf8');
  });

  it('reads a recent project by its saved path without a dialog', async () => {
    const { fs, files } = createFs();
    files.set('C:\\Work\\Recent.modelmax.json', '{"format":"modelmax3d-project"}');

    await expect(openProjectPath(fs, '  C:\\Work\\Recent.modelmax.json  ')).resolves.toEqual({
      path: 'C:\\Work\\Recent.modelmax.json',
      text: '{"format":"modelmax3d-project"}',
    });
    expect(fs.readFile).toHaveBeenCalledWith('C:\\Work\\Recent.modelmax.json', 'utf8');
  });

  it('rejects an empty recent project path and reports a missing recent file', async () => {
    const { fs } = createFs();

    await expect(openProjectPath(fs, '   ')).rejects.toThrow('The project path is not valid.');
    await expect(openProjectPath(fs, 'C:\\Work\\Missing.modelmax.json')).rejects.toThrow(
      'Missing file: C:\\Work\\Missing.modelmax.json',
    );
    expect(fs.readFile).not.toHaveBeenCalledWith('   ', 'utf8');
  });

  it('reads the SketchUp model chosen in the native Import dialog', async () => {
    const bytes = new Uint8Array([1, 2, 3, 4]);
    const fs = { readFile: vi.fn(async () => bytes) };
    const dialog: ProjectFileDialog = {
      showOpenDialog: vi.fn(async () => ({
        canceled: false,
        filePaths: ['C:\\Work\\House.skp'],
      })),
      showSaveDialog: vi.fn(),
    };

    await expect(openSkpFile('window', dialog, fs)).resolves.toEqual({
      name: 'House.skp',
      data: bytes,
    });
    expect(dialog.showOpenDialog).toHaveBeenCalledWith(
      'window',
      expect.objectContaining({
        title: 'Import SketchUp Model',
        properties: ['openFile'],
        filters: [{ name: 'SketchUp Model', extensions: ['skp', 'skb'] }],
      }),
    );
    expect(fs.readFile).toHaveBeenCalledWith('C:\\Work\\House.skp');
  });

  it('returns null when the native Import SketchUp dialog is cancelled', async () => {
    const fs = { readFile: vi.fn() };
    const dialog: ProjectFileDialog = {
      showOpenDialog: vi.fn(async () => ({ canceled: true, filePaths: [] })),
      showSaveDialog: vi.fn(),
    };

    await expect(openSkpFile('window', dialog, fs)).resolves.toBeNull();
    expect(fs.readFile).not.toHaveBeenCalled();
  });

  it('reads the image chosen in the native Import Image dialog', async () => {
    const bytes = new Uint8Array([5, 6, 7, 8]);
    const fs = { readFile: vi.fn(async () => bytes) };
    const dialog: ProjectFileDialog = {
      showOpenDialog: vi.fn(async () => ({
        canceled: false,
        filePaths: ['C:\\Work\\Plan.jpg'],
      })),
      showSaveDialog: vi.fn(),
    };

    await expect(openImageFile('window', dialog, fs)).resolves.toEqual({
      name: 'Plan.jpg',
      data: bytes,
    });
    expect(dialog.showOpenDialog).toHaveBeenCalledWith(
      'window',
      expect.objectContaining({
        title: 'Import Image',
        properties: ['openFile'],
        filters: [{ name: 'Image', extensions: ['png', 'jpg', 'jpeg', 'gif', 'webp'] }],
      }),
    );
    expect(fs.readFile).toHaveBeenCalledWith('C:\\Work\\Plan.jpg');
  });

  it('returns null when the native Open dialog is cancelled', async () => {
    const { fs } = createFs();
    const dialog: ProjectFileDialog = {
      showOpenDialog: vi.fn(async () => ({ canceled: true, filePaths: [] })),
      showSaveDialog: vi.fn(),
    };

    await expect(openProjectFile('window', dialog, fs)).resolves.toBeNull();
    expect(fs.readFile).not.toHaveBeenCalled();
  });

  it('saves to the existing path without opening the Save dialog again', async () => {
    const { fs, files } = createFs();
    const dialog: ProjectFileDialog = {
      showOpenDialog: vi.fn(),
      showSaveDialog: vi.fn(),
    };

    await expect(
      saveProjectFile('window', dialog, fs, {
        text: '{"format":"modelmax3d-project"}',
        suggestedName: 'Room.modelmax.json',
        existingPath: 'C:\\Work\\Room.modelmax.json',
      }),
    ).resolves.toEqual({ path: 'C:\\Work\\Room.modelmax.json' });
    expect(dialog.showSaveDialog).not.toHaveBeenCalled();
    expect(files.get('C:\\Work\\Room.modelmax.json')).toBe(
      '{"format":"modelmax3d-project"}',
    );
  });

  it('asks for a new path for Save As and keeps the original project unchanged', async () => {
    const { fs, files } = createFs();
    files.set('C:\\Work\\Room.modelmax.json', 'original project text');
    const dialog: ProjectFileDialog = {
      showOpenDialog: vi.fn(),
      showSaveDialog: vi.fn(async () => ({ canceled: false, filePath: 'C:\\Work\\Room Copy' })),
    };

    await expect(
      saveProjectFile('window', dialog, fs, {
        text: 'changed project text',
        suggestedName: 'Room.modelmax.json',
        existingPath: 'C:\\Work\\Room.modelmax.json',
        saveAs: true,
      }),
    ).resolves.toEqual({ path: 'C:\\Work\\Room Copy.modelmax.json' });
    expect(dialog.showSaveDialog).toHaveBeenCalledWith(
      'window',
      expect.objectContaining({
        title: 'Save Project As',
        defaultPath: 'C:\\Work\\Room.modelmax.json',
        filters: [{ name: 'Model Max 3-D Project', extensions: ['json'] }],
      }),
    );
    expect(files.get('C:\\Work\\Room.modelmax.json')).toBe('original project text');
    expect(files.get('C:\\Work\\Room Copy.modelmax.json')).toBe('changed project text');
  });

  it('keeps the original project path when Save As is cancelled', async () => {
    const { fs, files } = createFs();
    files.set('C:\\Work\\Room.modelmax.json', 'original project text');
    const dialog: ProjectFileDialog = {
      showOpenDialog: vi.fn(),
      showSaveDialog: vi.fn(async () => ({ canceled: true })),
    };

    await expect(
      saveProjectFile('window', dialog, fs, {
        text: 'changed project text',
        existingPath: 'C:\\Work\\Room.modelmax.json',
        saveAs: true,
      }),
    ).resolves.toBeNull();
    expect(fs.writeFile).not.toHaveBeenCalled();
    expect(files.get('C:\\Work\\Room.modelmax.json')).toBe('original project text');
  });

  it('keeps the original project unchanged when Save As cannot write the new file', async () => {
    const { fs, files } = createFs();
    files.set('C:\\Work\\Room.modelmax.json', 'original project text');
    const writeFile = vi.fn(async () => {
      throw new Error('Disk full');
    });
    const failingFs: ProjectFileFs = { readFile: fs.readFile, writeFile };
    const dialog: ProjectFileDialog = {
      showOpenDialog: vi.fn(),
      showSaveDialog: vi.fn(async () => ({
        canceled: false,
        filePath: 'C:\\Work\\Room Copy.modelmax.json',
      })),
    };

    await expect(
      saveProjectFile('window', dialog, failingFs, {
        text: 'changed project text',
        existingPath: 'C:\\Work\\Room.modelmax.json',
        saveAs: true,
      }),
    ).rejects.toThrow('Disk full');
    expect(writeFile).toHaveBeenCalledTimes(1);
    expect(writeFile).toHaveBeenCalledWith(
      'C:\\Work\\Room Copy.modelmax.json',
      'changed project text',
      'utf8',
    );
    expect(files.get('C:\\Work\\Room.modelmax.json')).toBe('original project text');
  });

  it('asks for a path on Save As when the project has no saved path yet', async () => {
    const { fs, files } = createFs();
    const dialog: ProjectFileDialog = {
      showOpenDialog: vi.fn(),
      showSaveDialog: vi.fn(async () => ({ canceled: false, filePath: 'C:\\Work\\Fresh' })),
    };

    await expect(
      saveProjectFile('window', dialog, fs, {
        text: 'fresh project text',
        suggestedName: 'model.modelmax.json',
        existingPath: null,
        saveAs: true,
      }),
    ).resolves.toEqual({ path: 'C:\\Work\\Fresh.modelmax.json' });
    expect(dialog.showSaveDialog).toHaveBeenCalledWith(
      'window',
      expect.objectContaining({
        title: 'Save Project As',
        defaultPath: 'model.modelmax.json',
      }),
    );
    expect(files.get('C:\\Work\\Fresh.modelmax.json')).toBe('fresh project text');
  });

  it('asks for a path on first save and adds the project extension when missing', async () => {
    const { fs, files } = createFs();
    const dialog: ProjectFileDialog = {
      showOpenDialog: vi.fn(),
      showSaveDialog: vi.fn(async () => ({ canceled: false, filePath: 'C:\\Work\\Room' })),
    };

    await expect(
      saveProjectFile('window', dialog, fs, {
        text: '{"format":"modelmax3d-project"}',
        suggestedName: 'Room.modelmax.json',
        existingPath: null,
      }),
    ).resolves.toEqual({ path: 'C:\\Work\\Room.modelmax.json' });
    expect(dialog.showSaveDialog).toHaveBeenCalledWith(
      'window',
      expect.objectContaining({
        title: 'Save Project',
        defaultPath: 'Room.modelmax.json',
        filters: [{ name: 'Model Max 3-D Project', extensions: ['json'] }],
      }),
    );
    expect(files.get('C:\\Work\\Room.modelmax.json')).toBe(
      '{"format":"modelmax3d-project"}',
    );
  });

  it('keeps a chosen .json file name and uses the default suggested name when missing', async () => {
    const { fs } = createFs();
    const dialog: ProjectFileDialog = {
      showOpenDialog: vi.fn(),
      showSaveDialog: vi.fn(async () => ({ canceled: false, filePath: 'C:\\Work\\Plan.json' })),
    };

    await expect(saveProjectFile('window', dialog, fs, { text: '{}' })).resolves.toEqual({
      path: 'C:\\Work\\Plan.json',
    });
    expect(dialog.showSaveDialog).toHaveBeenCalledWith(
      'window',
      expect.objectContaining({ defaultPath: 'model.modelmax.json' }),
    );
  });

  it('returns null when the native Save dialog is cancelled', async () => {
    const { fs } = createFs();
    const dialog: ProjectFileDialog = {
      showOpenDialog: vi.fn(),
      showSaveDialog: vi.fn(async () => ({ canceled: true })),
    };

    await expect(
      saveProjectFile('window', dialog, fs, { text: '{}', existingPath: null }),
    ).resolves.toBeNull();
    expect(fs.writeFile).not.toHaveBeenCalled();
  });

  it('streams project chunks to a temp file and renames it on finish', async () => {
    const { fs, files, text, setPartialNext } = createStreamFs();
    const dialog: ProjectFileDialog = {
      showOpenDialog: vi.fn(),
      showSaveDialog: vi.fn(async () => ({ canceled: false, filePath: 'C:\\Work\\Room' })),
    };
    const saves = createProjectSaveController();

    const started = await saves.begin('window', dialog, fs, {
      suggestedName: 'Room.modelmax.json',
      existingPath: null,
    });
    expect(started).not.toBeNull();
    expect(started!.path).toBe('C:\\Work\\Room.modelmax.json');
    const temp = [...files.keys()][0];
    expect(temp).not.toBe('C:\\Work\\Room.modelmax.json');
    expect(temp.startsWith('C:\\Work\\Room.modelmax.json.part-')).toBe(true);

    setPartialNext();
    await saves.write(fs, started!.id, '{"format":"modelmax3d-project",');
    await saves.write(fs, started!.id, '"name":"Room"}');
    expect(text(temp)).toBe('{"format":"modelmax3d-project","name":"Room"}');
    expect(files.has('C:\\Work\\Room.modelmax.json')).toBe(false);

    await expect(saves.finish(fs, started!.id)).resolves.toEqual({
      path: 'C:\\Work\\Room.modelmax.json',
    });
    expect(files.has(temp)).toBe(false);
    expect(text('C:\\Work\\Room.modelmax.json')).toBe(
      '{"format":"modelmax3d-project","name":"Room"}',
    );
    expect(dialog.showSaveDialog).toHaveBeenCalledWith(
      'window',
      expect.objectContaining({ title: 'Save Project', defaultPath: 'Room.modelmax.json' }),
    );
  });

  it('keeps the existing project intact when a streamed save is cancelled', async () => {
    const { fs, files, text } = createStreamFs();
    files.set('C:\\Work\\Room.modelmax.json', [bytesOf('original project text')]);
    const dialog: ProjectFileDialog = { showOpenDialog: vi.fn(), showSaveDialog: vi.fn() };
    const saves = createProjectSaveController();

    const started = await saves.begin('window', dialog, fs, {
      existingPath: 'C:\\Work\\Room.modelmax.json',
    });
    expect(started).not.toBeNull();
    const temp = [...files.keys()].find((key) => key !== 'C:\\Work\\Room.modelmax.json')!;
    await saves.write(fs, started!.id, 'half written');
    await saves.cancel(fs, started!.id);

    expect(files.has(temp)).toBe(false);
    expect(fs.rename).not.toHaveBeenCalled();
    expect(text('C:\\Work\\Room.modelmax.json')).toBe('original project text');
    await expect(saves.finish(fs, started!.id)).rejects.toThrow('The save session is not valid.');
  });

  it('removes the temp file and keeps the old project when a streamed write fails', async () => {
    const { fs, files, text, setFailNext } = createStreamFs();
    files.set('C:\\Work\\Room.modelmax.json', [bytesOf('original project text')]);
    const dialog: ProjectFileDialog = { showOpenDialog: vi.fn(), showSaveDialog: vi.fn() };
    const saves = createProjectSaveController();
    const started = await saves.begin('window', dialog, fs, {
      existingPath: 'C:\\Work\\Room.modelmax.json',
    });
    const temp = [...files.keys()].find((key) => key !== 'C:\\Work\\Room.modelmax.json')!;

    setFailNext();
    await expect(saves.write(fs, started!.id, 'chunk')).rejects.toThrow('Disk full');
    expect(files.has(temp)).toBe(false);
    expect(fs.rename).not.toHaveBeenCalled();
    expect(text('C:\\Work\\Room.modelmax.json')).toBe('original project text');
    await expect(saves.finish(fs, started!.id)).rejects.toThrow('The save session is not valid.');
    await expect(saves.write(fs, started!.id, 'more')).rejects.toThrow(
      'The save session is not valid.',
    );
  });

  it('returns null for a cancelled streamed save dialog and rejects bad requests', async () => {
    const { fs } = createStreamFs();
    const dialog: ProjectFileDialog = {
      showOpenDialog: vi.fn(),
      showSaveDialog: vi.fn(async () => ({ canceled: true })),
    };
    const saves = createProjectSaveController();

    await expect(
      saves.begin('window', dialog, fs, { existingPath: null, saveAs: true }),
    ).resolves.toBeNull();
    expect(fs.open).not.toHaveBeenCalled();
    await expect(saves.begin('window', dialog, fs, null as never)).rejects.toThrow(
      'The save request is not valid.',
    );
    await expect(saves.write(fs, 99, 'text')).rejects.toThrow('The save session is not valid.');
  });

  it('cancels every open streamed save and removes its temp file', async () => {
    const { fs, files } = createStreamFs();
    const dialog: ProjectFileDialog = { showOpenDialog: vi.fn(), showSaveDialog: vi.fn() };
    const saves = createProjectSaveController();
    const first = await saves.begin('window', dialog, fs, { existingPath: 'C:\\Work\\A.modelmax.json' });
    const second = await saves.begin('window', dialog, fs, { existingPath: 'C:\\Work\\B.modelmax.json' });
    await saves.write(fs, first!.id, 'a');
    await saves.write(fs, second!.id, 'b');
    expect(files.size).toBe(2);

    await saves.cancelAll(fs);
    expect(files.size).toBe(0);
    await expect(saves.finish(fs, first!.id)).rejects.toThrow('The save session is not valid.');
  });

  it('reports a file read error from the Open handler', async () => {
    const fs: ProjectFileFs = {
      readFile: vi.fn(async () => {
        throw new Error('Permission denied');
      }),
      writeFile: vi.fn(),
    };
    const dialog: ProjectFileDialog = {
      showOpenDialog: vi.fn(async () => ({
        canceled: false,
        filePaths: ['C:\\Work\\Locked.modelmax.json'],
      })),
      showSaveDialog: vi.fn(),
    };

    await expect(openProjectFile('window', dialog, fs)).rejects.toThrow('Permission denied');
  });

  it('reports a file write error from the Save handler', async () => {
    const fs: ProjectFileFs = {
      readFile: vi.fn(),
      writeFile: vi.fn(async () => {
        throw new Error('Disk full');
      }),
    };
    const dialog: ProjectFileDialog = {
      showOpenDialog: vi.fn(),
      showSaveDialog: vi.fn(async () => ({ canceled: false, filePath: 'C:\\Work\\Room.json' })),
    };

    await expect(
      saveProjectFile('window', dialog, fs, {
        text: '{}',
        suggestedName: 'Room.modelmax.json',
        existingPath: null,
      }),
    ).rejects.toThrow('Disk full');
  });

  it('reports a write error from the desktop export handler', async () => {
    const fs: ProjectFileFs = {
      readFile: vi.fn(),
      writeFile: vi.fn(async () => {
        throw new Error('Disk full');
      }),
    };
    const dialog: ProjectFileDialog = {
      showOpenDialog: vi.fn(),
      showSaveDialog: vi.fn(async () => ({ canceled: false, filePath: 'C:\\Exports\\Room.obj' })),
    };

    await expect(
      saveExportFiles('window', dialog, fs, {
        format: 'obj',
        suggestedName: 'Room.obj',
        main: { encoding: 'utf8', data: 'o Box' },
      }),
    ).rejects.toThrow('Disk full');
  });

  it('rejects a save request without text before opening a dialog or writing', async () => {
    const { fs } = createFs();
    const dialog: ProjectFileDialog = {
      showOpenDialog: vi.fn(),
      showSaveDialog: vi.fn(),
    };

    await expect(
      saveProjectFile('window', dialog, fs, {} as { text: string }),
    ).rejects.toThrow('The save request is not valid.');
    expect(dialog.showSaveDialog).not.toHaveBeenCalled();
    expect(fs.writeFile).not.toHaveBeenCalled();
  });

  it('writes an OBJ export, MTL, and textures through the native Save dialog', async () => {
    const { fs, files, encodings } = createFs();
    const dialog: ProjectFileDialog = {
      showOpenDialog: vi.fn(),
      showSaveDialog: vi.fn(async () => ({ canceled: false, filePath: 'C:\\Exports\\House' })),
    };

    await expect(
      saveExportFiles('window', dialog, fs, {
        format: 'obj',
        suggestedName: 'Room.obj',
        main: { encoding: 'utf8', data: 'mtllib Room.mtl\no Box\n' },
        extras: [
          { filename: 'Room.mtl', encoding: 'utf8', data: 'newmtl Brick\nmap_Kd Brick.png\n' },
          { filename: 'Brick.png', encoding: 'base64', data: 'iVBORw0KGgo=' },
        ],
      }),
    ).resolves.toEqual({
      path: 'C:\\Exports\\House.obj',
      directory: 'C:\\Exports',
      files: ['C:\\Exports\\House.obj', 'C:\\Exports\\Room.mtl', 'C:\\Exports\\Brick.png'],
    });
    expect(dialog.showSaveDialog).toHaveBeenCalledWith(
      'window',
      expect.objectContaining({
        title: 'Export Model',
        defaultPath: 'Room.obj',
        filters: [{ name: 'OBJ Model', extensions: ['obj'] }],
      }),
    );
    expect(files.get('C:\\Exports\\House.obj')).toBe('mtllib Room.mtl\no Box\n');
    expect(files.get('C:\\Exports\\Room.mtl')).toContain('map_Kd Brick.png');
    expect(files.get('C:\\Exports\\Brick.png')).toBe('iVBORw0KGgo=');
    expect(encodings.get('C:\\Exports\\House.obj')).toBe('utf8');
    expect(encodings.get('C:\\Exports\\Brick.png')).toBe('base64');
  });

  it('writes every map file inside a newly selected export folder', async () => {
    const { fs, files } = createFs();
    const dialog: ProjectFileDialog = {
      showOpenDialog: vi.fn(),
      showSaveDialog: vi.fn(async () => ({
        canceled: false,
        filePath: 'C:\\Exports\\New Folder\\Models\\House.obj',
      })),
    };

    await expect(
      saveExportFiles('window', dialog, fs, {
        format: 'obj',
        suggestedName: 'House.obj',
        main: { encoding: 'utf8', data: 'mtllib House.mtl\no Box\n' },
        extras: [
          { filename: 'House.mtl', encoding: 'utf8', data: 'newmtl Brick\n' },
          { filename: 'Brick_Base.png', encoding: 'base64', data: 'AAAA' },
          { filename: 'Brick_Normal.png', encoding: 'base64', data: 'BBBB' },
          { filename: 'Brick_Roughness.png', encoding: 'base64', data: 'CCCC' },
          { filename: 'Brick_Metalness.png', encoding: 'base64', data: 'DDDD' },
          { filename: 'Brick_AO.png', encoding: 'base64', data: 'EEEE' },
          { filename: 'Brick_Height.png', encoding: 'base64', data: 'FFFF' },
        ],
      }),
    ).resolves.toEqual({
      path: 'C:\\Exports\\New Folder\\Models\\House.obj',
      directory: 'C:\\Exports\\New Folder\\Models',
      files: [
        'C:\\Exports\\New Folder\\Models\\House.obj',
        'C:\\Exports\\New Folder\\Models\\House.mtl',
        'C:\\Exports\\New Folder\\Models\\Brick_Base.png',
        'C:\\Exports\\New Folder\\Models\\Brick_Normal.png',
        'C:\\Exports\\New Folder\\Models\\Brick_Roughness.png',
        'C:\\Exports\\New Folder\\Models\\Brick_Metalness.png',
        'C:\\Exports\\New Folder\\Models\\Brick_AO.png',
        'C:\\Exports\\New Folder\\Models\\Brick_Height.png',
      ],
    });
    expect(files.get('C:\\Exports\\New Folder\\Models\\Brick_Normal.png')).toBe('BBBB');
    expect(files.get('C:\\Exports\\New Folder\\Models\\Brick_Height.png')).toBe('FFFF');
    expect([...files.keys()].every((key) => key.startsWith('C:\\Exports\\New Folder\\Models\\'))).toBe(
      true,
    );
  });

  it('writes an FBX export and texture to the chosen .fbx filename', async () => {
    const { fs, files, encodings } = createFs();
    const dialog: ProjectFileDialog = {
      showOpenDialog: vi.fn(),
      showSaveDialog: vi.fn(async () => ({ canceled: false, filePath: 'C:\\Exports\\House.fbx' })),
    };

    await expect(
      saveExportFiles('window', dialog, fs, {
        format: 'fbx',
        suggestedName: 'Room.fbx',
        main: { encoding: 'base64', data: 'S2F5ZGFyYQ==' },
        extras: [{ filename: 'Brick.png', encoding: 'base64', data: 'iVBORw0KGgo=' }],
      }),
    ).resolves.toEqual({
      path: 'C:\\Exports\\House.fbx',
      directory: 'C:\\Exports',
      files: ['C:\\Exports\\House.fbx', 'C:\\Exports\\Brick.png'],
    });
    expect(dialog.showSaveDialog).toHaveBeenCalledWith(
      'window',
      expect.objectContaining({
        title: 'Export Model',
        defaultPath: 'Room.fbx',
        filters: [{ name: 'FBX Model', extensions: ['fbx'] }],
      }),
    );
    expect(files.get('C:\\Exports\\House.fbx')).toBe('S2F5ZGFyYQ==');
    expect(encodings.get('C:\\Exports\\House.fbx')).toBe('base64');
    expect(encodings.get('C:\\Exports\\Brick.png')).toBe('base64');
  });

  it('returns null without writing files when the export Save dialog is cancelled', async () => {
    const { fs } = createFs();
    const dialog: ProjectFileDialog = {
      showOpenDialog: vi.fn(),
      showSaveDialog: vi.fn(async () => ({ canceled: true })),
    };

    await expect(
      saveExportFiles('window', dialog, fs, {
        format: 'obj',
        suggestedName: 'Room.obj',
        main: { encoding: 'utf8', data: 'o Box' },
        extras: [{ filename: 'Room.mtl', encoding: 'utf8', data: 'newmtl Red' }],
      }),
    ).resolves.toBeNull();
    expect(fs.writeFile).not.toHaveBeenCalled();
  });

  it('rejects an export with an unsafe extra file name before opening a dialog', async () => {
    const { fs } = createFs();
    const dialog: ProjectFileDialog = {
      showOpenDialog: vi.fn(),
      showSaveDialog: vi.fn(),
    };

    await expect(
      saveExportFiles('window', dialog, fs, {
        format: 'obj',
        suggestedName: 'Room.obj',
        main: { encoding: 'utf8', data: 'o Box' },
        extras: [{ filename: '..\\evil.png', encoding: 'base64', data: 'AAAA' }],
      }),
    ).rejects.toThrow('The export request is not valid.');
    expect(dialog.showSaveDialog).not.toHaveBeenCalled();
    expect(fs.writeFile).not.toHaveBeenCalled();
  });

  it('rejects an export with an unknown format or missing main data', async () => {
    const { fs } = createFs();
    const dialog: ProjectFileDialog = {
      showOpenDialog: vi.fn(),
      showSaveDialog: vi.fn(),
    };

    await expect(
      saveExportFiles('window', dialog, fs, {
        format: 'stl' as 'obj',
        main: { encoding: 'utf8', data: 'solid' },
      }),
    ).rejects.toThrow('The export request is not valid.');
    await expect(
      saveExportFiles('window', dialog, fs, {
        format: 'obj',
        main: { encoding: 'binary' as 'utf8', data: 'o Box' },
      }),
    ).rejects.toThrow('The export request is not valid.');
    expect(dialog.showSaveDialog).not.toHaveBeenCalled();
    expect(fs.writeFile).not.toHaveBeenCalled();
  });
});
