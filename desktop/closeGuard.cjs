/** Ask what to do with unsaved changes when the desktop window closes. */
async function confirmCloseWithUnsavedChanges(win, dialog, requestSave) {
  const result = await dialog.showMessageBox(win, {
    type: 'warning',
    buttons: ['Save', "Don't Save", 'Cancel'],
    defaultId: 0,
    cancelId: 2,
    noLink: true,
    title: 'Unsaved Changes',
    message: 'Save changes before closing?',
    detail: 'Your changes will be lost if you do not save them.',
  });
  if (result.response === 0) {
    try {
      return (await requestSave(win)) === true;
    } catch {
      return false;
    }
  }
  if (result.response === 1) return true;
  return false;
}

module.exports = { confirmCloseWithUnsavedChanges };
