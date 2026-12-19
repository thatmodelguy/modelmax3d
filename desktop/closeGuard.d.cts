export function confirmCloseWithUnsavedChanges(
  win: unknown,
  dialog: { showMessageBox(win: unknown, options: unknown): Promise<{ response: number }> },
  requestSave: (win: unknown) => Promise<boolean>,
): Promise<boolean>;
