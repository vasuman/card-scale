export interface PhotoExif {
  focalLengthIn35mmFilm?: number;
  focalLengthMm?: number;
  lensModel?: string;
  make?: string;
  model?: string;
  isUltrawide: boolean;
}

const FULL_FRAME_DIAGONAL_MM = 43.266615305567875; // sqrt(36^2 + 24^2)
const DEFAULT_FOCAL_35MM = 26;
const ULTRAWIDE_MAX_35MM = 18;
const ULTRAWIDE_LENS_PATTERN = /ultra[\s-]*wide|\b0\.[56]\s*[x×]\b/i;

export function detectUltrawide(
  exif: Pick<PhotoExif, 'focalLengthIn35mmFilm' | 'lensModel'>,
): boolean {
  if (
    exif.focalLengthIn35mmFilm !== undefined &&
    Number.isFinite(exif.focalLengthIn35mmFilm) &&
    exif.focalLengthIn35mmFilm > 0 &&
    exif.focalLengthIn35mmFilm < ULTRAWIDE_MAX_35MM
  ) {
    return true;
  }
  if (exif.lensModel && ULTRAWIDE_LENS_PATTERN.test(exif.lensModel)) {
    return true;
  }
  return false;
}

export function estimateFocalLengthPx(
  width: number,
  height: number,
  exif?: PhotoExif | null,
): number {
  const diagPx = Math.hypot(width, height);
  const f35 =
    exif?.focalLengthIn35mmFilm !== undefined &&
    Number.isFinite(exif.focalLengthIn35mmFilm) &&
    exif.focalLengthIn35mmFilm >= 8 &&
    exif.focalLengthIn35mmFilm <= 400
      ? exif.focalLengthIn35mmFilm
      : DEFAULT_FOCAL_35MM;
  return diagPx * (f35 / FULL_FRAME_DIAGONAL_MM);
}

function readAscii(view: DataView, start: number, length: number, limit: number): string {
  const end = Math.min(start + length, limit, view.byteLength);
  if (start < 0 || start >= end) return '';
  let out = '';
  for (let i = start; i < end; i++) {
    const ch = view.getUint8(i);
    if (ch === 0) break;
    if (ch >= 32 && ch <= 126) {
      out += String.fromCharCode(ch);
    }
  }
  return out.trim();
}

function readFourCC(view: DataView, offset: number): string {
  if (offset < 0 || offset + 4 > view.byteLength) return '';
  return String.fromCharCode(
    view.getUint8(offset),
    view.getUint8(offset + 1),
    view.getUint8(offset + 2),
    view.getUint8(offset + 3),
  );
}

function readUIntN(view: DataView, offset: number, size: number): number {
  if (size === 0) return 0;
  if (offset < 0 || offset + size > view.byteLength) return -1;
  if (size === 4) return view.getUint32(offset, false);
  if (size === 8) {
    const hi = view.getUint32(offset, false);
    const lo = view.getUint32(offset + 4, false);
    return hi * 0x100000000 + lo;
  }
  if (size === 2) return view.getUint16(offset, false);
  if (size === 1) return view.getUint8(offset);
  return -1;
}

function readIfdString(
  view: DataView,
  tiffStart: number,
  entryOffset: number,
  count: number,
  littleEndian: boolean,
  maxEnd: number,
): string | undefined {
  if (count === 0 || count > 4096) return undefined;
  const dataOffset =
    count <= 4 ? entryOffset + 8 : tiffStart + view.getUint32(entryOffset + 8, littleEndian);
  if (dataOffset < tiffStart || dataOffset >= maxEnd) return undefined;
  const str = readAscii(view, dataOffset, count, maxEnd);
  return str.length > 0 ? str : undefined;
}

function readIfdRational(
  view: DataView,
  tiffStart: number,
  entryOffset: number,
  littleEndian: boolean,
  maxEnd: number,
): number | undefined {
  const valOffset = tiffStart + view.getUint32(entryOffset + 8, littleEndian);
  if (valOffset < tiffStart || valOffset + 8 > maxEnd) return undefined;
  const num = view.getUint32(valOffset, littleEndian);
  const den = view.getUint32(valOffset + 4, littleEndian);
  if (den === 0) return undefined;
  const ratio = num / den;
  return Number.isFinite(ratio) && ratio > 0 ? ratio : undefined;
}

function readIfdShort(
  view: DataView,
  entryOffset: number,
  type: number,
  littleEndian: boolean,
): number | undefined {
  if (type === 3) {
    return view.getUint16(entryOffset + 8, littleEndian);
  }
  if (type === 4) {
    return view.getUint32(entryOffset + 8, littleEndian);
  }
  return undefined;
}

function parseTiffExif(view: DataView, tiffStart: number, maxEnd: number): PhotoExif | null {
  const limit = Math.min(maxEnd, view.byteLength);
  if (tiffStart < 0 || tiffStart + 8 > limit) return null;

  const bom = view.getUint16(tiffStart, false);
  let littleEndian: boolean;
  if (bom === 0x4949) {
    littleEndian = true;
  } else if (bom === 0x4d4d) {
    littleEndian = false;
  } else {
    return null;
  }

  if (view.getUint16(tiffStart + 2, littleEndian) !== 42) {
    return null;
  }

  const ifd0Rel = view.getUint32(tiffStart + 4, littleEndian);
  const ifd0Start = tiffStart + ifd0Rel;
  if (ifd0Start < tiffStart || ifd0Start + 2 > limit) return null;

  const result: PhotoExif = { isUltrawide: false };
  let exifIfdOffset = -1;

  const ifd0Count = view.getUint16(ifd0Start, littleEndian);
  for (let i = 0; i < ifd0Count; i++) {
    const entry = ifd0Start + 2 + i * 12;
    if (entry + 12 > limit) break;
    const tag = view.getUint16(entry, littleEndian);
    const type = view.getUint16(entry + 2, littleEndian);
    const count = view.getUint32(entry + 4, littleEndian);

    if (tag === 0x010f && type === 2) {
      result.make = readIfdString(view, tiffStart, entry, count, littleEndian, limit);
    } else if (tag === 0x0110 && type === 2) {
      result.model = readIfdString(view, tiffStart, entry, count, littleEndian, limit);
    } else if (tag === 0x8769 && (type === 4 || type === 3)) {
      const rel =
        type === 4
          ? view.getUint32(entry + 8, littleEndian)
          : view.getUint16(entry + 8, littleEndian);
      exifIfdOffset = tiffStart + rel;
    }
  }

  if (exifIfdOffset >= tiffStart && exifIfdOffset + 2 <= limit) {
    const exifCount = view.getUint16(exifIfdOffset, littleEndian);
    for (let i = 0; i < exifCount; i++) {
      const entry = exifIfdOffset + 2 + i * 12;
      if (entry + 12 > limit) break;
      const tag = view.getUint16(entry, littleEndian);
      const type = view.getUint16(entry + 2, littleEndian);
      const count = view.getUint32(entry + 4, littleEndian);

      if (tag === 0x920a && type === 5) {
        result.focalLengthMm = readIfdRational(view, tiffStart, entry, littleEndian, limit);
      } else if (tag === 0xa405) {
        const val = readIfdShort(view, entry, type, littleEndian);
        if (val !== undefined && val > 0) {
          result.focalLengthIn35mmFilm = val;
        }
      } else if (tag === 0xa434 && type === 2) {
        result.lensModel = readIfdString(view, tiffStart, entry, count, littleEndian, limit);
      }
    }
  }

  result.isUltrawide = detectUltrawide(result);

  if (
    result.focalLengthIn35mmFilm === undefined &&
    result.focalLengthMm === undefined &&
    result.lensModel === undefined &&
    result.make === undefined &&
    result.model === undefined
  ) {
    return null;
  }

  return result;
}

function parseJpegExif(view: DataView): PhotoExif | null {
  const len = view.byteLength;
  if (len < 4 || view.getUint16(0, false) !== 0xffd8) return null;

  let pos = 2;
  while (pos + 2 <= len) {
    if (view.getUint8(pos) !== 0xff) break;
    while (pos < len && view.getUint8(pos) === 0xff) pos++;
    if (pos >= len) break;

    const marker = view.getUint8(pos++);
    if (marker === 0xd9 || marker === 0xda) break; // EOI or SOS
    if (marker === 0x01 || (marker >= 0xd0 && marker <= 0xd7)) continue;

    if (pos + 2 > len) break;
    const segLen = view.getUint16(pos, false);
    if (segLen < 2 || pos + segLen > len) break;

    const dataStart = pos + 2;
    const segEnd = pos + segLen;

    if (marker === 0xe1 && dataStart + 6 <= segEnd) {
      // APP1 Exif header: "Exif\0\0"
      if (
        view.getUint32(dataStart, false) === 0x45786966 &&
        view.getUint16(dataStart + 4, false) === 0x0000
      ) {
        const parsed = parseTiffExif(view, dataStart + 6, segEnd);
        if (parsed) return parsed;
      }
    }

    pos = segEnd;
  }

  return null;
}

interface IsoBox {
  type: string;
  start: number;
  dataStart: number;
  end: number;
}

function readIsoBox(view: DataView, pos: number, parentEnd: number): IsoBox | null {
  if (pos + 8 > parentEnd) return null;
  let size = view.getUint32(pos, false);
  const type = readFourCC(view, pos + 4);
  let headerSize = 8;

  if (size === 1) {
    if (pos + 16 > parentEnd) return null;
    size = readUIntN(view, pos + 8, 8);
    headerSize = 16;
  } else if (size === 0) {
    size = parentEnd - pos;
  }

  if (size < headerSize || pos + size > parentEnd) return null;
  return {
    type,
    start: pos,
    dataStart: pos + headerSize,
    end: pos + size,
  };
}

function findExifItemIdInIinf(view: DataView, dataStart: number, end: number): number {
  if (dataStart + 6 > end) return -1;
  const version = view.getUint8(dataStart);
  let pos = dataStart + 4;
  let entryCount: number;
  if (version === 0) {
    if (pos + 2 > end) return -1;
    entryCount = view.getUint16(pos, false);
    pos += 2;
  } else {
    if (pos + 4 > end) return -1;
    entryCount = view.getUint32(pos, false);
    pos += 4;
  }

  for (let i = 0; i < entryCount && pos + 8 <= end; i++) {
    const infe = readIsoBox(view, pos, end);
    if (!infe) break;
    pos = infe.end;

    if (infe.type !== 'infe' || infe.dataStart + 4 > infe.end) continue;
    const infeVer = view.getUint8(infe.dataStart);
    const p = infe.dataStart + 4;

    if (infeVer === 2 && p + 8 <= infe.end) {
      const itemId = view.getUint16(p, false);
      const itemType = readFourCC(view, p + 4);
      if (itemType === 'Exif') return itemId;
    } else if (infeVer === 3 && p + 10 <= infe.end) {
      const itemId = view.getUint32(p, false);
      const itemType = readFourCC(view, p + 6);
      if (itemType === 'Exif') return itemId;
    }
  }

  return -1;
}

interface ItemLocation {
  offset: number;
  length: number;
  constructionMethod: number;
}

function findItemLocationInIloc(
  view: DataView,
  dataStart: number,
  end: number,
  targetItemId: number,
): ItemLocation | null {
  if (dataStart + 8 > end) return null;
  const version = view.getUint8(dataStart);
  let pos = dataStart + 4;

  const sizeByte0 = view.getUint8(pos++);
  const sizeByte1 = view.getUint8(pos++);
  const offsetSize = (sizeByte0 >> 4) & 0x0f;
  const lengthSize = sizeByte0 & 0x0f;
  const baseOffsetSize = (sizeByte1 >> 4) & 0x0f;
  const indexSize = version === 1 || version === 2 ? sizeByte1 & 0x0f : 0;

  let itemCount: number;
  if (version < 2) {
    if (pos + 2 > end) return null;
    itemCount = view.getUint16(pos, false);
    pos += 2;
  } else {
    if (pos + 4 > end) return null;
    itemCount = view.getUint32(pos, false);
    pos += 4;
  }

  for (let i = 0; i < itemCount && pos < end; i++) {
    let itemId: number;
    if (version < 2) {
      if (pos + 2 > end) return null;
      itemId = view.getUint16(pos, false);
      pos += 2;
    } else {
      if (pos + 4 > end) return null;
      itemId = view.getUint32(pos, false);
      pos += 4;
    }

    let constructionMethod = 0;
    if (version === 1 || version === 2) {
      if (pos + 2 > end) return null;
      constructionMethod = view.getUint16(pos, false) & 0x0f;
      pos += 2;
    }

    if (pos + 2 + baseOffsetSize + 2 > end) return null;
    pos += 2; // dataReferenceIndex
    const baseOffset = readUIntN(view, pos, baseOffsetSize);
    if (baseOffset < 0) return null;
    pos += baseOffsetSize;

    const extentCount = view.getUint16(pos, false);
    pos += 2;

    for (let e = 0; e < extentCount; e++) {
      if (pos + indexSize + offsetSize + lengthSize > end) return null;
      pos += indexSize;
      const extentOffset = readUIntN(view, pos, offsetSize);
      pos += offsetSize;
      const extentLength = readUIntN(view, pos, lengthSize);
      pos += lengthSize;

      if (itemId === targetItemId && e === 0 && extentOffset >= 0 && extentLength > 0) {
        return {
          offset: baseOffset + extentOffset,
          length: extentLength,
          constructionMethod,
        };
      }
    }
  }

  return null;
}

function parseHeicExif(view: DataView): PhotoExif | null {
  const len = view.byteLength;
  if (len < 12 || readFourCC(view, 4) !== 'ftyp') return null;

  let pos = 0;
  while (pos + 8 <= len) {
    const box = readIsoBox(view, pos, len);
    if (!box) break;
    pos = box.end;

    if (box.type !== 'meta') continue;
    // 'meta' is a FullBox (4 bytes version + flags before child boxes).
    let childPos = box.dataStart + 4;
    let exifItemId = -1;
    let ilocBox: IsoBox | null = null;
    let idatStart = -1;

    while (childPos + 8 <= box.end) {
      const child = readIsoBox(view, childPos, box.end);
      if (!child) break;
      childPos = child.end;

      if (child.type === 'iinf') {
        exifItemId = findExifItemIdInIinf(view, child.dataStart, child.end);
      } else if (child.type === 'iloc') {
        ilocBox = child;
      } else if (child.type === 'idat') {
        idatStart = child.dataStart;
      }
    }

    if (exifItemId < 0 || !ilocBox) return null;

    const loc = findItemLocationInIloc(view, ilocBox.dataStart, ilocBox.end, exifItemId);
    if (!loc) return null;

    let itemStart: number;
    if (loc.constructionMethod === 0) {
      itemStart = loc.offset;
    } else if (loc.constructionMethod === 1 && idatStart >= 0) {
      itemStart = idatStart + loc.offset;
    } else {
      return null;
    }

    const itemEnd = Math.min(itemStart + loc.length, len);
    if (itemStart < 0 || itemStart + 4 > itemEnd) return null;

    // ISO/IEC 23008-12 Exif item begins with 4-byte offset to TIFF header.
    const tiffRelOffset = view.getUint32(itemStart, false);
    const tiffStart = itemStart + 4 + tiffRelOffset;
    if (tiffStart >= itemStart + 4 && tiffStart + 8 <= itemEnd) {
      const parsed = parseTiffExif(view, tiffStart, itemEnd);
      if (parsed) return parsed;
    }

    // Fallback: some encoders place "Exif\0\0" immediately at itemStart without the 4-byte prefix.
    if (
      itemStart + 6 <= itemEnd &&
      view.getUint32(itemStart, false) === 0x45786966 &&
      view.getUint16(itemStart + 4, false) === 0x0000
    ) {
      return parseTiffExif(view, itemStart + 6, itemEnd);
    }

    return null;
  }

  return null;
}

/**
 * Parses EXIF lens metadata (`FocalLengthIn35mmFilm`, `FocalLength`, `LensModel`,
 * `Make`, `Model`) directly from a raw JPEG or HEIC/HEIF ArrayBuffer prior to
 * image decoding. Returns null if no EXIF metadata is present.
 */
export function parseExifFromArrayBuffer(buffer: ArrayBuffer): PhotoExif | null {
  if (buffer.byteLength < 12) return null;
  const view = new DataView(buffer);

  try {
    if (view.getUint16(0, false) === 0xffd8) {
      return parseJpegExif(view);
    }
    if (readFourCC(view, 4) === 'ftyp') {
      return parseHeicExif(view);
    }
  } catch {
    return null;
  }

  return null;
}
