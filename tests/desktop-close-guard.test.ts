import { describe, expect, it, vi } from 'vitest';
import { confirmCloseWithUnsavedChanges } from '../desktop/closeGuard.cjs';

describe('desktop unsaved-changes close guard', () => {
  it('saves before closing when Save is chosen', async () => {
    const dialog = { showMessageBox: vi.fn(async () => ({ response: 0 })) };
    const requestSave = vi.fn(async () => true);
    await expect(confirmCloseWithUnsavedChanges({}, dialog, requestSave)).resolves.toBe(true);
    expect(requestSave).toHaveBeenCalledTimes(1);
    expect(dialog.showMessageBox).toHaveBeenCalledWith(
      {},
      expect.objectContaining({
        title: 'Unsaved Changes',
        buttons: ['Save', "Don't Save", 'Cancel'],
      }),
    );
  });

  it('stays open when saving before close is cancelled or fails', async () => {
    const dialog = { showMessageBox: vi.fn(async () => ({ response: 0 })) };
    const requestSave = vi.fn(async () => false);
    await expect(confirmCloseWithUnsavedChanges({}, dialog, requestSave)).resolves.toBe(false);
  });

  it('stays open when saving before close throws an error', async () => {
    const dialog = { showMessageBox: vi.fn(async () => ({ response: 0 })) };
    const requestSave = vi.fn(async () => {
      throw new Error('Disk full');
    });
    await expect(confirmCloseWithUnsavedChanges({}, dialog, requestSave)).resolves.toBe(false);
  });

  it('closes without saving when Don\'t Save is chosen', async () => {
    const dialog = { showMessageBox: vi.fn(async () => ({ response: 1 })) };
    const requestSave = vi.fn(async () => true);
    await expect(confirmCloseWithUnsavedChanges({}, dialog, requestSave)).resolves.toBe(true);
    expect(requestSave).not.toHaveBeenCalled();
  });

  it('stays open when Cancel is chosen', async () => {
    const dialog = { showMessageBox: vi.fn(async () => ({ response: 2 })) };
    const requestSave = vi.fn(async () => true);
    await expect(confirmCloseWithUnsavedChanges({}, dialog, requestSave)).resolves.toBe(false);
    expect(requestSave).not.toHaveBeenCalled();
  });
});
