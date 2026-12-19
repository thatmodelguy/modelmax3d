import type { GroupNode, Scene } from '../core/scene';

/** Data and actions the Groups panel needs from the app. */
export interface GroupsPanelHost {
  scene: Scene;
  groupContextLabel: HTMLElement;
  exitGroupBtn: HTMLButtonElement;
  componentLibraryEl: HTMLElement;
  groupListEl: HTMLElement;
  selectedGroupId: number | null;
  selectedGroupIds: readonly number[];
  placeComponent(defId: string): void;
  setGroupVisible(id: number, visible: boolean): void;
  selectGroupNode(id: number, additive?: boolean): void;
  enterGroupFromPanel(id: number): void;
  toggleGroupLock(id: number): void;
  currentSelectedGroupIds(): number[];
  makeUniqueSelected(ids?: number[]): void;
  openReplaceDialog(ids?: number[]): void;
  convertSelectedGroupToComponent(ids?: number[]): void;
  applyArray(ids?: number[]): void;
  ungroupGroup(id: number): void;
  renameGroup(id: number, rawName: string): void;
  updateGroupsUI(): void;
}

function startGroupRename(
  host: GroupsPanelHost,
  group: { id: number; name: string },
  row: HTMLElement,
  nameBtn: HTMLButtonElement,
): void {
  const input = document.createElement('input');
  input.type = 'text';
  input.className = 'group-name-input';
  input.value = group.name;
  input.setAttribute('aria-label', 'Group name');
  let done = false;
  const finish = (save: boolean): void => {
    if (done) return;
    done = true;
    if (save) host.renameGroup(group.id, input.value);
    host.updateGroupsUI();
  };
  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      finish(true);
    } else if (e.key === 'Escape') {
      e.preventDefault();
      finish(false);
    }
  });
  input.addEventListener('blur', () => finish(true));
  row.replaceChild(input, nameBtn);
  input.focus();
  input.select();
}

/** Rebuild the recursive group tree and component library in the Groups panel. */
export function renderGroupsPanel(host: GroupsPanelHost): void {
  const active = host.scene.activeGroup;
  host.groupContextLabel.textContent = active === host.scene.root ? 'World' : active.name;
  host.exitGroupBtn.disabled = host.scene.activeContextPath.length <= 1;

  host.componentLibraryEl.replaceChildren();
  const components = [...host.scene.definitions.values()].filter((def) => def.isComponent);
  if (components.length === 0) {
    const empty = document.createElement('p');
    empty.className = 'component-library-empty';
    empty.textContent = 'No component definitions yet.';
    host.componentLibraryEl.appendChild(empty);
  } else {
    for (const def of components) {
      const row = document.createElement('div');
      row.className = 'component-library-row';
      const name = document.createElement('span');
      name.className = 'component-library-name';
      name.textContent = def.name;
      name.title = `${def.name} (${def.defId})`;
      const count = document.createElement('span');
      count.className = 'component-library-count';
      count.textContent = `${host.scene.definitionUsageCount(def.defId)} placed`;
      const place = document.createElement('button');
      place.type = 'button';
      place.className = 'group-action';
      place.textContent = 'Place';
      place.title = `Place an instance of ${def.name} in the active context`;
      place.addEventListener('click', () => host.placeComponent(def.defId));
      row.append(name, count, place);
      host.componentLibraryEl.appendChild(row);
    }
  }

  host.groupListEl.replaceChildren();
  const renderGroup = (group: GroupNode, depth: number): void => {
    const row = document.createElement('div');
    row.className = 'group-row';
    row.style.marginLeft = `${depth * 14}px`;
    row.classList.toggle(
      'active',
      host.selectedGroupId === group.id || host.selectedGroupIds.includes(group.id),
    );
    row.classList.toggle('context-active', host.scene.activeContextPath.includes(group.id));
    row.classList.toggle('locked', group.isLocked);

    const visibility = document.createElement('button');
    visibility.type = 'button';
    visibility.className = 'group-visibility';
    visibility.textContent = group.visible ? 'Hide' : 'Show';
    visibility.title = group.visible ? 'Hide group' : 'Show group';
    visibility.setAttribute('aria-label', `${group.visible ? 'Hide' : 'Show'} ${group.name}`);
    visibility.addEventListener('click', () => host.setGroupVisible(group.id, !group.visible));

    const nameBtn = document.createElement('button');
    nameBtn.type = 'button';
    nameBtn.className = 'group-name-btn';
    nameBtn.textContent = group.definition.isComponent ? `${group.name} (Component)` : group.name;
    nameBtn.title = 'Click to select. Shift-click selects multiple. Double-click to edit inside.';
    nameBtn.addEventListener('click', (e) => host.selectGroupNode(group.id, e.shiftKey));
    nameBtn.addEventListener('dblclick', (e) => {
      e.preventDefault();
      host.enterGroupFromPanel(group.id);
    });

    const count = document.createElement('span');
    count.className = 'group-count';
    const faceCount = group.mesh.faces.size;
    const childCount = group.children.length;
    count.textContent = `${faceCount} ${faceCount === 1 ? 'face' : 'faces'}${childCount > 0 ? `, ${childCount} child` : ''}`;

    const actions = document.createElement('div');
    actions.className = 'group-row-actions';
    const rename = document.createElement('button');
    rename.type = 'button';
    rename.className = 'group-action';
    rename.textContent = 'Rename';
    rename.addEventListener('click', () => startGroupRename(host, group, row, nameBtn));
    const lock = document.createElement('button');
    lock.type = 'button';
    lock.className = 'group-action';
    lock.textContent = group.isLocked ? 'Unlock' : 'Lock';
    lock.title = group.isLocked ? 'Allow editing this group' : 'Prevent editing this group';
    lock.addEventListener('click', () => host.toggleGroupLock(group.id));
    actions.append(rename, lock);
    const multiIds = () =>
      host.selectedGroupIds.includes(group.id) && host.selectedGroupIds.length > 1
        ? host.currentSelectedGroupIds()
        : [group.id];
    if (group.definition.isComponent) {
      const unique = document.createElement('button');
      unique.type = 'button';
      unique.className = 'group-action';
      unique.textContent = 'Make Unique';
      unique.title = 'Give the selected instances a new linked definition';
      unique.addEventListener('click', () => host.makeUniqueSelected(multiIds()));
      const replace = document.createElement('button');
      replace.type = 'button';
      replace.className = 'group-action';
      replace.textContent = 'Replace';
      replace.title = 'Point selected instances at another component definition';
      replace.addEventListener('click', () => host.openReplaceDialog(multiIds()));
      actions.append(unique, replace);
    } else {
      const convert = document.createElement('button');
      convert.type = 'button';
      convert.className = 'group-action';
      convert.textContent = 'To Component';
      convert.title = 'Make this group a reusable component definition';
      convert.addEventListener('click', () => host.convertSelectedGroupToComponent([group.id]));
      actions.append(convert);
    }
    if (group.array_modifier?.enabled) {
      const apply = document.createElement('button');
      apply.type = 'button';
      apply.className = 'group-action';
      apply.textContent = 'Apply Array';
      apply.title = 'Turn array copies into separate objects';
      apply.addEventListener('click', () => host.applyArray([group.id]));
      actions.append(apply);
    }
    const explode = document.createElement('button');
    explode.type = 'button';
    explode.className = 'group-action danger';
    explode.textContent = 'Explode';
    explode.title = 'Move geometry back into the parent and merge it';
    explode.addEventListener('click', () => host.ungroupGroup(group.id));
    actions.append(explode);

    row.append(visibility, nameBtn, count, actions);
    host.groupListEl.appendChild(row);
    for (const child of group.children) renderGroup(child, depth + 1);
  };
  if (host.scene.root.children.length === 0) {
    const empty = document.createElement('p');
    empty.className = 'group-empty';
    empty.textContent = 'No groups yet. Select faces and click New Group or New Component.';
    host.groupListEl.appendChild(empty);
    return;
  }
  for (const group of host.scene.root.children) renderGroup(group, 0);
}
