import {
  EXPORT_UNITS,
  fbxTransformValues,
  materialTextureEntries,
  sanitizeExportName,
  type ExportMaterial,
  type ExportNode,
  type ExportSceneData,
  type ExportTextureMapKey,
  type ExportUnit,
} from './exportModel';

const FBX_MAP_CONNECTIONS: Record<ExportTextureMapKey, string> = {
  baseColor: 'DiffuseColor',
  normal: 'NormalMap',
  roughness: 'ShininessExponent',
  metalness: 'ReflectionFactor',
  ao: 'Maya|TEX_ao_map',
  height: 'DisplacementColor',
};

type PropKind = 'I' | 'L' | 'D' | 'S' | 'R' | 'C' | 'i' | 'd';

interface FbxProp {
  kind: PropKind;
  value: number | string | number[] | Uint8Array;
}

interface FbxNode {
  name: string;
  props: FbxProp[];
  children: FbxNode[];
}

const FBX_VERSION = 7400;
const FBX_MAGIC = 'Kaydara FBX Binary  \u0000\u001a\u0000';
const FOOT_ID = new Uint8Array([
  0xfa, 0xbc, 0xab, 0x09, 0xd0, 0xc8, 0xd4, 0x66, 0xb1, 0x76, 0xfb, 0x83, 0x1c, 0xf7, 0x26, 0x7e,
]);
const FOOT_MAGIC = new Uint8Array([
  0xf8, 0x5a, 0x8c, 0x6a, 0xde, 0xf5, 0xd9, 0x7e, 0xec, 0xe9, 0x0c, 0xe3, 0x75, 0x8f, 0x29, 0x0b,
]);
const FILE_ID = new Uint8Array([
  0x28, 0xb3, 0x2a, 0xeb, 0xb6, 0x24, 0xcc, 0xc2, 0xbf, 0xc8, 0xb0, 0x2a, 0xa9, 0x2b, 0xfc, 0xf1,
]);
const NULL_RECORD_SIZE = 13;
const textEncoder = new TextEncoder();

function node(name: string, props: FbxProp[] = [], children: FbxNode[] = []): FbxNode {
  return { name, props, children };
}

const int = (value: number): FbxProp => ({ kind: 'I', value: Math.trunc(value) });
const long = (value: number): FbxProp => ({ kind: 'L', value: Math.trunc(value) });
const double = (value: number): FbxProp => ({ kind: 'D', value });
const str = (value: string): FbxProp => ({ kind: 'S', value });
const raw = (value: Uint8Array): FbxProp => ({ kind: 'R', value });
const intArray = (value: number[]): FbxProp => ({ kind: 'i', value });
const doubleArray = (value: number[]): FbxProp => ({ kind: 'd', value });

function p70(name: string, type1: string, type2: string, flag: string, values: FbxProp[]): FbxNode {
  return node('P', [str(name), str(type1), str(type2), str(flag), ...values]);
}

function encodeProperty(prop: FbxProp): Uint8Array {
  switch (prop.kind) {
    case 'I': {
      const out = new Uint8Array(5);
      out[0] = 0x49; // 'I'
      new DataView(out.buffer).setInt32(1, Number(prop.value), true);
      return out;
    }
    case 'L': {
      const out = new Uint8Array(9);
      out[0] = 0x4c; // 'L'
      const value = Number(prop.value);
      const view = new DataView(out.buffer);
      view.setUint32(1, value >>> 0, true);
      view.setUint32(5, Math.floor(value / 0x100000000), true);
      return out;
    }
    case 'D': {
      const out = new Uint8Array(9);
      out[0] = 0x44; // 'D'
      new DataView(out.buffer).setFloat64(1, Number(prop.value), true);
      return out;
    }
    case 'C': {
      return new Uint8Array([0x43, Number(prop.value) ? 1 : 0]);
    }
    case 'S':
    case 'R': {
      const bytes = typeof prop.value === 'string' ? textEncoder.encode(prop.value) : (prop.value as Uint8Array);
      const out = new Uint8Array(5 + bytes.length);
      out[0] = prop.kind === 'S' ? 0x53 : 0x52;
      new DataView(out.buffer).setUint32(1, bytes.length, true);
      out.set(bytes, 5);
      return out;
    }
    case 'i': {
      const values = prop.value as number[];
      const byteLength = values.length * 4;
      const out = new Uint8Array(13 + byteLength);
      out[0] = 0x69; // 'i'
      const view = new DataView(out.buffer);
      view.setUint32(1, values.length, true);
      view.setUint32(5, 0, true);
      view.setUint32(9, byteLength, true);
      for (let i = 0; i < values.length; i++) view.setInt32(13 + i * 4, values[i], true);
      return out;
    }
    case 'd': {
      const values = prop.value as number[];
      const byteLength = values.length * 8;
      const out = new Uint8Array(13 + byteLength);
      out[0] = 0x64; // 'd'
      const view = new DataView(out.buffer);
      view.setUint32(1, values.length, true);
      view.setUint32(5, 0, true);
      view.setUint32(9, byteLength, true);
      for (let i = 0; i < values.length; i++) view.setFloat64(13 + i * 8, values[i], true);
      return out;
    }
  }
}

function encodeProperties(props: FbxProp[]): Uint8Array {
  const parts = props.map(encodeProperty);
  let total = 0;
  for (const part of parts) total += part.length;
  const out = new Uint8Array(total);
  let offset = 0;
  for (const part of parts) {
    out.set(part, offset);
    offset += part.length;
  }
  return out;
}

class ByteWriter {
  private buffer = new Uint8Array(1 << 16);
  private view = new DataView(this.buffer.buffer);
  length = 0;

  private ensure(extra: number): void {
    const needed = this.length + extra;
    if (needed <= this.buffer.length) return;
    let size = this.buffer.length;
    while (size < needed) size *= 2;
    const next = new Uint8Array(size);
    next.set(this.buffer.subarray(0, this.length));
    this.buffer = next;
    this.view = new DataView(next.buffer);
  }

  u8(value: number): void {
    this.ensure(1);
    this.buffer[this.length++] = value & 0xff;
  }

  u32(value: number): void {
    this.ensure(4);
    this.view.setUint32(this.length, value >>> 0, true);
    this.length += 4;
  }

  i32(value: number): void {
    this.ensure(4);
    this.view.setInt32(this.length, value | 0, true);
    this.length += 4;
  }

  bytes(data: Uint8Array): void {
    this.ensure(data.length);
    this.buffer.set(data, this.length);
    this.length += data.length;
  }

  zeros(count: number): void {
    this.ensure(count);
    this.buffer.fill(0, this.length, this.length + count);
    this.length += count;
  }

  patchU32(offset: number, value: number): void {
    this.view.setUint32(offset, value >>> 0, true);
  }

  result(): Uint8Array {
    return this.buffer.slice(0, this.length);
  }
}

function writeNode(writer: ByteWriter, fbxNode: FbxNode): void {
  const start = writer.length;
  writer.u32(0); // end offset, patched after the children
  const props = encodeProperties(fbxNode.props);
  writer.u32(fbxNode.props.length);
  writer.u32(props.length);
  const nameBytes = textEncoder.encode(fbxNode.name);
  if (nameBytes.length > 255) throw new Error('FBX node name is too long.');
  writer.u8(nameBytes.length);
  writer.bytes(nameBytes);
  writer.bytes(props);
  for (const child of fbxNode.children) writeNode(writer, child);
  if (fbxNode.children.length > 0) writer.zeros(NULL_RECORD_SIZE);
  writer.patchU32(start, writer.length);
}

function makeMaterial(id: number, material: ExportMaterial): FbxNode {
  const [r, g, b] = material.color;
  return node('Material', [long(id), str(material.name), str('')], [
    node('Version', [int(102)]),
    node('ShadingModel', [str('phong')]),
    node('MultiLayer', [int(0)]),
    node('Properties70', [], [
      p70('DiffuseColor', 'Color', '', 'A', [double(r), double(g), double(b)]),
      p70('Diffuse', 'Color', '', 'A', [double(r), double(g), double(b)]),
      p70('DiffuseFactor', 'Number', '', 'A', [double(1)]),
      p70('SpecularColor', 'Color', '', 'A', [double(0), double(0), double(0)]),
      p70('SpecularFactor', 'Number', '', 'A', [double(0)]),
      p70('Shininess', 'Number', '', 'A', [double(0)]),
      p70('Opacity', 'Number', '', 'A', [double(material.opacity)]),
    ]),
  ]);
}

function makeVideo(id: number, filename: string, bytes: Uint8Array): FbxNode {
  return node('Video', [long(id), str(filename), str('Clip')], [
    node('Type', [str('Clip')]),
    node('Version', [int(101)]),
    node('UseMipMap', [int(0)]),
    node('Filename', [str(filename)]),
    node('RelativeFilename', [str(filename)]),
    node('Content', [raw(bytes)]),
  ]);
}

function makeTexture(id: number, name: string, filename: string): FbxNode {
  const textureName = sanitizeExportName(name, 'Texture');
  return node('Texture', [long(id), str(textureName), str('')], [
    node('Type', [str('TextureVideoClip')]),
    node('Version', [int(202)]),
    node('TextureName', [str(textureName)]),
    node('Media', [str('Video')]),
    node('FileName', [str(filename)]),
    node('RelativeFilename', [str(filename)]),
    node('ModelUVTranslation', [doubleArray([0, 0])]),
    node('ModelUVScaling', [doubleArray([1, 1])]),
    node('Texture_Alpha_Source', [str('None')]),
    node('Cropping', [doubleArray([0, 0, 0, 0])]),
  ]);
}

function makeGeometry(
  id: number,
  fbxName: string,
  fbxNode: ExportNode,
  unit: ExportUnit,
  slotIndices: number[],
): FbxNode {
  const mesh = fbxNode.mesh!;
  const factor = EXPORT_UNITS[unit].factor;
  const vertices: number[] = [];
  for (let i = 0; i < mesh.positions.length; i += 3) {
    const x = mesh.positions[i];
    const y = mesh.positions[i + 1];
    const z = mesh.positions[i + 2];
    vertices.push(x * factor, z * factor, -y * factor);
  }
  const polygonVertexIndex: number[] = [];
  for (let i = 0; i < mesh.polygonVertexIndices.length; i += 3) {
    polygonVertexIndex.push(
      mesh.polygonVertexIndices[i],
      mesh.polygonVertexIndices[i + 1],
      -(mesh.polygonVertexIndices[i + 2] + 1),
    );
  }
  const normals: number[] = [];
  for (let i = 0; i < mesh.normals.length; i += 3) {
    const x = mesh.normals[i];
    const y = mesh.normals[i + 1];
    const z = mesh.normals[i + 2];
    const nx = x;
    const ny = z;
    const nz = -y;
    const length = Math.hypot(nx, ny, nz);
    if (length > 1e-12) normals.push(nx / length, ny / length, nz / length);
    else normals.push(0, 1, 0);
  }
  const normalLayer = node('LayerElementNormal', [int(0)], [
    node('Version', [int(101)]),
    node('Name', [str('')]),
    node('MappingInformationType', [str('ByPolygonVertex')]),
    node('ReferenceInformationType', [str('Direct')]),
    node('Normals', [doubleArray(normals)]),
  ]);
  const uvLayer = node('LayerElementUV', [int(0)], [
    node('Version', [int(101)]),
    node('Name', [str('UVMap')]),
    node('MappingInformationType', [str('ByPolygonVertex')]),
    node('ReferenceInformationType', [str('Direct')]),
    node('UV', [doubleArray(mesh.uvs)]),
  ]);
  const materialLayer = node('LayerElementMaterial', [int(0)], [
    node('Version', [int(101)]),
    node('Name', [str('')]),
    node('MappingInformationType', [str('ByPolygon')]),
    node('ReferenceInformationType', [str('IndexToDirect')]),
    node('Materials', [intArray(slotIndices)]),
  ]);
  const layer = node('Layer', [int(0)], [
    node('Version', [int(100)]),
    node('LayerElement', [], [node('Type', [str('LayerElementNormal')]), node('TypedIndex', [int(0)])]),
    node('LayerElement', [], [node('Type', [str('LayerElementUV')]), node('TypedIndex', [int(0)])]),
    node('LayerElement', [], [node('Type', [str('LayerElementMaterial')]), node('TypedIndex', [int(0)])]),
  ]);
  return node('Geometry', [long(id), str(fbxName), str('Mesh')], [
    node('GeometryVersion', [int(124)]),
    node('Vertices', [doubleArray(vertices)]),
    node('PolygonVertexIndex', [intArray(polygonVertexIndex)]),
    normalLayer,
    uvLayer,
    materialLayer,
    layer,
  ]);
}

function makeModel(
  id: number,
  name: string,
  attrType: 'Mesh' | 'Null',
  transform: ReturnType<typeof fbxTransformValues>,
): FbxNode {
  return node('Model', [long(id), str(name), str(attrType)], [
    node('Version', [int(232)]),
    node('Properties70', [], [
      p70('Lcl Translation', 'Lcl Translation', '', 'A', transform.translation.map(double)),
      p70('Lcl Rotation', 'Lcl Rotation', '', 'A', transform.rotation.map(double)),
      p70('Lcl Scaling', 'Lcl Scaling', '', 'A', transform.scale.map(double)),
      p70('RotationOrder', 'enum', '', '', [int(0)]),
      p70('InheritType', 'enum', '', '', [int(1)]),
    ]),
  ]);
}

/** Export the scene as a binary FBX 7.4 file (Y up). Groups become Model nodes. */
export function exportFbx(data: ExportSceneData, units: ExportUnit = 'in'): Uint8Array {
  const unitInfo = EXPORT_UNITS[units];
  let nextId = 1;
  const geometryNodes: FbxNode[] = [];
  const modelNodes: FbxNode[] = [];
  const materialNodes: FbxNode[] = [];
  const textureNodes: FbxNode[] = [];
  const videoNodes: FbxNode[] = [];
  const connectionNodes: FbxNode[] = [];

  const connection = (fromId: number, toId: number): void => {
    connectionNodes.push(node('C', [str('OO'), long(fromId), long(toId)]));
  };

  const materialIds = new Map<number, number>();
  data.materials.forEach((material, index) => {
    const id = nextId++;
    materialIds.set(index, id);
    materialNodes.push(makeMaterial(id, material));
    for (const { mapKey, texture } of materialTextureEntries(material)) {
      const videoId = nextId++;
      const textureId = nextId++;
      videoNodes.push(makeVideo(videoId, texture.filename, texture.bytes));
      const textureName =
        mapKey === 'baseColor' ? `${material.name}_Texture` : `${material.name}_${mapKey}_Texture`;
      textureNodes.push(makeTexture(textureId, textureName, texture.filename));
      connection(videoId, textureId);
      connectionNodes.push(
        node('C', [str('OP'), long(textureId), long(id), str(FBX_MAP_CONNECTIONS[mapKey])]),
      );
    }
  });

  const addModel = (exported: ExportNode, parentId: number | null): number => {
    const modelId = nextId++;
    const hasMesh = !!exported.mesh && exported.mesh.materialIndices.length > 0;
    let geometryId: number | null = null;
    const materialOrder: number[] = [];
    if (hasMesh && exported.mesh) {
      const slotForMaterial = new Map<number, number>();
      const slotIndices: number[] = [];
      for (const materialIndex of exported.mesh.materialIndices) {
        let slot = slotForMaterial.get(materialIndex);
        if (slot === undefined) {
          slot = materialOrder.length;
          slotForMaterial.set(materialIndex, slot);
          materialOrder.push(materialIndex);
        }
        slotIndices.push(slot);
      }
      geometryId = nextId++;
      geometryNodes.push(
        makeGeometry(
          geometryId,
          `${sanitizeExportName(exported.name, 'Mesh')}_Geometry`,
          exported,
          units,
          slotIndices,
        ),
      );
    }
    const model = makeModel(
      modelId,
      sanitizeExportName(exported.name, 'Group'),
      hasMesh ? 'Mesh' : 'Null',
      fbxTransformValues(exported.localTransform, units),
    );
    modelNodes.push(model);
    connection(modelId, parentId ?? 0);
    if (geometryId !== null) {
      connection(geometryId, modelId);
      for (const materialIndex of materialOrder) {
        const materialId = materialIds.get(materialIndex);
        if (materialId !== undefined) connection(materialId, modelId);
      }
    }
    for (const child of exported.children) addModel(child, modelId);
    return modelId;
  };

  for (const root of data.roots) addModel(root, null);

  const globalSettings = node('GlobalSettings', [], [
    node('Version', [int(1000)]),
    node('Properties70', [], [
      p70('UpAxis', 'int', 'Integer', '', [int(1)]),
      p70('UpAxisSign', 'int', 'Integer', '', [int(1)]),
      p70('FrontAxis', 'int', 'Integer', '', [int(2)]),
      p70('FrontAxisSign', 'int', 'Integer', '', [int(1)]),
      p70('CoordAxis', 'int', 'Integer', '', [int(0)]),
      p70('CoordAxisSign', 'int', 'Integer', '', [int(1)]),
      p70('OriginalUpAxis', 'int', 'Integer', '', [int(1)]),
      p70('OriginalUpAxisSign', 'int', 'Integer', '', [int(1)]),
      p70('UnitScaleFactor', 'double', 'Number', '', [double(unitInfo.fbxUnitScaleFactor)]),
      p70('OriginalUnitScaleFactor', 'double', 'Number', '', [double(unitInfo.fbxUnitScaleFactor)]),
      p70('AmbientColor', 'ColorRGB', 'Color', '', [double(0), double(0), double(0)]),
    ]),
  ]);

  const definitions = node('Definitions', [], [
    node('Version', [int(100)]),
    node('Count', [int(6)]),
    node('ObjectType', [str('GlobalSettings')], [node('Count', [int(1)])]),
    node('ObjectType', [str('Model')], [node('Count', [int(modelNodes.length)])]),
    node('ObjectType', [str('Geometry')], [node('Count', [int(geometryNodes.length)])]),
    node('ObjectType', [str('Material')], [node('Count', [int(materialNodes.length)])]),
    node('ObjectType', [str('Texture')], [node('Count', [int(textureNodes.length)])]),
    node('ObjectType', [str('Video')], [node('Count', [int(videoNodes.length)])]),
  ]);

  const header = node('FBXHeaderExtension', [], [
    node('FBXHeaderVersion', [int(1003)]),
    node('FBXVersion', [int(FBX_VERSION)]),
    node('Creator', [str('Model Max 3-D')]),
  ]);

  const top: FbxNode[] = [
    header,
    node('FileId', [raw(FILE_ID)]),
    node('CreationTime', [str('1970-01-01 10:00:00:000')]),
    node('Creator', [str('Model Max 3-D')]),
    globalSettings,
    definitions,
    node('Objects', [], [
      ...geometryNodes,
      ...modelNodes,
      ...materialNodes,
      ...textureNodes,
      ...videoNodes,
    ]),
    node('Connections', [], connectionNodes),
  ];

  const writer = new ByteWriter();
  writer.bytes(textEncoder.encode(FBX_MAGIC));
  writer.u32(FBX_VERSION);
  for (const fbxNode of top) writeNode(writer, fbxNode);
  writer.zeros(NULL_RECORD_SIZE);
  writer.bytes(FOOT_ID);
  while (writer.length % 16 !== 0) writer.u8(0);
  writer.u32(0);
  writer.u32(FBX_VERSION);
  writer.zeros(120);
  writer.bytes(FOOT_MAGIC);
  return writer.result();
}

