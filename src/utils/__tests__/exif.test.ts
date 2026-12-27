import { describe, expect, it } from 'vitest';
import {
  detectUltrawide,
  estimateFocalLengthPx,
  mapAppleAccelerationToCameraGravity,
  parseExifFromArrayBuffer,
} from '../exif';

interface SyntheticExifInput {
  littleEndian: boolean;
  make?: string;
  model?: string;
  orientation?: number;
  focalLengthMm?: [number, number];
  focalLengthIn35mmFilm?: number;
  lensModel?: string;
  appleAccelerationVector?: [number, number, number];
  makerNoteLittleEndian?: boolean;
}

function buildAppleMakerNote(
  accel: [number, number, number],
  littleEndian: boolean,
): Uint8Array {
  // Header: "Apple iOS\0" (10) + 2 version bytes + 2 BOM + 2 count + 12 entry + 24 SRATIONAL[3] = 52 bytes
  const buf = new ArrayBuffer(56);
  const view = new DataView(buf);
  const u8 = new Uint8Array(buf);

  const magic = 'Apple iOS';
  for (let i = 0; i < magic.length; i++) u8[i] = magic.charCodeAt(i);
  u8[9] = 0;
  u8[10] = 0;
  u8[11] = 1; // version
  view.setUint16(12, littleEndian ? 0x4949 : 0x4d4d, false);
  view.setUint16(14, 1, littleEndian); // 1 IFD entry

  const entry = 16;
  const dataOffset = 32; // relative to MakerNote start
  view.setUint16(entry, 0x0008, littleEndian); // AccelerationVector
  view.setUint16(entry + 2, 10, littleEndian); // SRATIONAL
  view.setUint32(entry + 4, 3, littleEndian); // count = 3
  view.setUint32(entry + 8, dataOffset, littleEndian);

  const den = 100000;
  for (let i = 0; i < 3; i++) {
    view.setInt32(dataOffset + i * 8, Math.round(accel[i] * den), littleEndian);
    view.setInt32(dataOffset + i * 8 + 4, den, littleEndian);
  }

  return u8;
}

function encodeAscii(str: string): Uint8Array {
  const bytes = new Uint8Array(str.length + 1);
  for (let i = 0; i < str.length; i++) bytes[i] = str.charCodeAt(i);
  bytes[str.length] = 0;
  return bytes;
}

function buildTiffPayload(spec: SyntheticExifInput): Uint8Array {
  const le = spec.littleEndian;
  const buf = new ArrayBuffer(2048);
  const view = new DataView(buf);
  const u8 = new Uint8Array(buf);

  // TIFF Header
  view.setUint16(0, le ? 0x4949 : 0x4d4d, false);
  view.setUint16(2, 42, le);
  view.setUint32(4, 8, le); // IFD0 at offset 8

  const ifd0Entries: Array<{ tag: number; type: number; count: number; data: Uint8Array | number }> =
    [];
  if (spec.make) {
    const b = encodeAscii(spec.make);
    ifd0Entries.push({ tag: 0x010f, type: 2, count: b.length, data: b });
  }
  if (spec.model) {
    const b = encodeAscii(spec.model);
    ifd0Entries.push({ tag: 0x0110, type: 2, count: b.length, data: b });
  }
  if (spec.orientation !== undefined) {
    ifd0Entries.push({ tag: 0x0112, type: 3, count: 1, data: spec.orientation });
  }

  const exifEntries: Array<{ tag: number; type: number; count: number; data: Uint8Array | number }> =
    [];
  if (spec.focalLengthMm) {
    const rBuf = new ArrayBuffer(8);
    const rv = new DataView(rBuf);
    rv.setUint32(0, spec.focalLengthMm[0], le);
    rv.setUint32(4, spec.focalLengthMm[1], le);
    exifEntries.push({ tag: 0x920a, type: 5, count: 1, data: new Uint8Array(rBuf) });
  }
  if (spec.focalLengthIn35mmFilm !== undefined) {
    exifEntries.push({ tag: 0xa405, type: 3, count: 1, data: spec.focalLengthIn35mmFilm });
  }
  if (spec.lensModel) {
    const b = encodeAscii(spec.lensModel);
    exifEntries.push({ tag: 0xa434, type: 2, count: b.length, data: b });
  }
  if (spec.appleAccelerationVector) {
    const mn = buildAppleMakerNote(
      spec.appleAccelerationVector,
      spec.makerNoteLittleEndian ?? le,
    );
    exifEntries.push({ tag: 0x927c, type: 7, count: mn.length, data: mn });
  }

  const hasExifIfd = exifEntries.length > 0;
  const ifd0Count = ifd0Entries.length + (hasExifIfd ? 1 : 0);
  let dataOffset = 8 + 2 + ifd0Count * 12 + 4;

  // Write IFD0
  view.setUint16(8, ifd0Count, le);
  let entryPos = 10;
  for (const e of ifd0Entries) {
    view.setUint16(entryPos, e.tag, le);
    view.setUint16(entryPos + 2, e.type, le);
    view.setUint32(entryPos + 4, e.count, le);
    if (typeof e.data === 'number') {
      view.setUint16(entryPos + 8, e.data, le);
    } else if (e.data instanceof Uint8Array) {
      if (e.data.length <= 4) {
        u8.set(e.data, entryPos + 8);
      } else {
        view.setUint32(entryPos + 8, dataOffset, le);
        u8.set(e.data, dataOffset);
        dataOffset += e.data.length + (e.data.length % 2);
      }
    }
    entryPos += 12;
  }

  if (hasExifIfd) {
    const exifIfdStart = dataOffset;
    view.setUint16(entryPos, 0x8769, le);
    view.setUint16(entryPos + 2, 4, le);
    view.setUint32(entryPos + 4, 1, le);
    view.setUint32(entryPos + 8, exifIfdStart, le);
    entryPos += 12;

    view.setUint32(entryPos, 0, le); // next IFD = 0

    // Write ExifIFD
    let exifDataOffset = exifIfdStart + 2 + exifEntries.length * 12 + 4;
    view.setUint16(exifIfdStart, exifEntries.length, le);
    let ep = exifIfdStart + 2;
    for (const e of exifEntries) {
      view.setUint16(ep, e.tag, le);
      view.setUint16(ep + 2, e.type, le);
      view.setUint32(ep + 4, e.count, le);
      if (typeof e.data === 'number') {
        view.setUint16(ep + 8, e.data, le);
      } else if (e.data.length <= 4) {
        u8.set(e.data, ep + 8);
      } else {
        view.setUint32(ep + 8, exifDataOffset, le);
        u8.set(e.data, exifDataOffset);
        exifDataOffset += e.data.length + (e.data.length % 2);
      }
      ep += 12;
    }
    view.setUint32(ep, 0, le);
    dataOffset = exifDataOffset;
  } else {
    view.setUint32(entryPos, 0, le);
  }

  return u8.slice(0, dataOffset);
}

function wrapInJpeg(tiff: Uint8Array): ArrayBuffer {
  const app1PayloadLen = 6 + tiff.length;
  const totalLen = 2 + 2 + 2 + app1PayloadLen + 2;
  const out = new Uint8Array(totalLen);
  const view = new DataView(out.buffer);
  let p = 0;

  view.setUint16(p, 0xffd8, false);
  p += 2;
  view.setUint16(p, 0xffe1, false);
  p += 2;
  view.setUint16(p, 2 + app1PayloadLen, false);
  p += 2;
  // "Exif\0\0"
  out.set([0x45, 0x78, 0x69, 0x66, 0x00, 0x00], p);
  p += 6;
  out.set(tiff, p);
  p += tiff.length;
  view.setUint16(p, 0xffd9, false);

  return out.buffer;
}

function makeBox(type: string, body: Uint8Array): Uint8Array {
  const out = new Uint8Array(8 + body.length);
  const view = new DataView(out.buffer);
  view.setUint32(0, out.length, false);
  for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i);
  out.set(body, 8);
  return out;
}

function concatBytes(parts: readonly Uint8Array[]): Uint8Array {
  const total = parts.reduce((sum, p) => sum + p.length, 0);
  const out = new Uint8Array(total);
  let offset = 0;
  for (const p of parts) {
    out.set(p, offset);
    offset += p.length;
  }
  return out;
}

function wrapInHeic(tiff: Uint8Array): ArrayBuffer {
  // ftyp box: major brand 'heic'
  const ftypBody = new Uint8Array([
    0x68, 0x65, 0x69, 0x63, 0, 0, 0, 0, 0x6d, 0x69, 0x66, 0x31, 0x68, 0x65, 0x69, 0x63,
  ]);
  const ftyp = makeBox('ftyp', ftypBody);

  // Exif item payload inside mdat: 4-byte offset (=6) + "Exif\0\0" + TIFF
  const exifItemPayload = new Uint8Array(4 + 6 + tiff.length);
  new DataView(exifItemPayload.buffer).setUint32(0, 6, false);
  exifItemPayload.set([0x45, 0x78, 0x69, 0x66, 0x00, 0x00], 4);
  exifItemPayload.set(tiff, 10);

  // infe v2 for itemId=2, type='Exif'
  const infeBody = new Uint8Array(13);
  const infeView = new DataView(infeBody.buffer);
  infeView.setUint8(0, 2); // version 2
  infeView.setUint16(4, 2, false); // item_ID = 2
  infeView.setUint16(6, 0, false); // protection = 0
  infeBody.set([0x45, 0x78, 0x69, 0x66, 0x00], 8); // 'Exif\0'
  const infe = makeBox('infe', infeBody);

  // iinf v0 with 1 entry
  const iinfHeader = new Uint8Array(6);
  new DataView(iinfHeader.buffer).setUint16(4, 1, false);
  const iinf = makeBox('iinf', concatBytes([iinfHeader, infe]));

  // Construct iloc v1 with 4-byte offset & 4-byte length (placeholder offset patched once meta size is known)
  const buildIloc = (fileOffset: number) => {
    const body = new Uint8Array(4 + 2 + 2 + 2 + 2 + 2 + 2 + 4 + 4);
    const v = new DataView(body.buffer);
    v.setUint8(0, 1); // version 1
    v.setUint8(4, 0x44); // offset_size=4, length_size=4
    v.setUint8(5, 0x00); // base_offset_size=0, index_size=0
    v.setUint16(6, 1, false); // item_count = 1
    v.setUint16(8, 2, false); // item_ID = 2
    v.setUint16(10, 0, false); // construction_method = 0 (file offset)
    v.setUint16(12, 0, false); // data_reference_index = 0
    v.setUint16(14, 1, false); // extent_count = 1
    v.setUint32(16, fileOffset, false);
    v.setUint32(20, exifItemPayload.length, false);
    return makeBox('iloc', body);
  };

  const metaFlags = new Uint8Array(4);
  const dummyMeta = makeBox('meta', concatBytes([metaFlags, iinf, buildIloc(0)]));
  const mdatPayloadOffset = ftyp.length + dummyMeta.length + 8;
  const realMeta = makeBox('meta', concatBytes([metaFlags, iinf, buildIloc(mdatPayloadOffset)]));
  const mdat = makeBox('mdat', exifItemPayload);

  return concatBytes([ftyp, realMeta, mdat]).buffer as ArrayBuffer;
}

describe('JPEG and HEIC EXIF parsing', () => {
  it('parses little-endian JPEG EXIF tags and flags 0.5x ultrawide lenses', () => {
    const tiff = buildTiffPayload({
      littleEndian: true,
      make: 'Apple',
      model: 'iPhone 17 Pro',
      focalLengthMm: [222, 100],
      focalLengthIn35mmFilm: 13,
      lensModel: 'iPhone 17 Pro back triple camera 2.22mm f/2.2',
    });
    const jpeg = wrapInJpeg(tiff);

    const parsed = parseExifFromArrayBuffer(jpeg);
    expect(parsed).not.toBeNull();
    expect(parsed!.focalLengthIn35mmFilm).toBe(13);
    expect(parsed!.focalLengthMm).toBeCloseTo(2.22, 3);
    expect(parsed!.lensModel).toBe('iPhone 17 Pro back triple camera 2.22mm f/2.2');
    expect(parsed!.make).toBe('Apple');
    expect(parsed!.model).toBe('iPhone 17 Pro');
    expect(parsed!.isUltrawide).toBe(true);
  });

  it('parses big-endian JPEG EXIF tags for a standard 1x main lens without ultrawide warning', () => {
    const tiff = buildTiffPayload({
      littleEndian: false,
      make: 'Google',
      model: 'Pixel 10 Pro',
      focalLengthMm: [690, 100],
      focalLengthIn35mmFilm: 24,
      lensModel: 'Pixel 10 Pro back camera 6.9mm f/1.68',
    });
    const jpeg = wrapInJpeg(tiff);

    const parsed = parseExifFromArrayBuffer(jpeg);
    expect(parsed).not.toBeNull();
    expect(parsed!.focalLengthIn35mmFilm).toBe(24);
    expect(parsed!.focalLengthMm).toBeCloseTo(6.9, 3);
    expect(parsed!.lensModel).toContain('6.9mm');
    expect(parsed!.isUltrawide).toBe(false);
  });

  it('parses HEIC ISO-BMFF Exif item via iinf + iloc + mdat', () => {
    const tiff = buildTiffPayload({
      littleEndian: true,
      make: 'Apple',
      model: 'iPhone 17',
      focalLengthMm: [222, 100],
      focalLengthIn35mmFilm: 14,
      lensModel: 'iPhone 17 back dual camera 2.22mm f/2.2',
    });
    const heic = wrapInHeic(tiff);

    const parsed = parseExifFromArrayBuffer(heic);
    expect(parsed).not.toBeNull();
    expect(parsed!.focalLengthIn35mmFilm).toBe(14);
    expect(parsed!.focalLengthMm).toBeCloseTo(2.22, 3);
    expect(parsed!.lensModel).toBe('iPhone 17 back dual camera 2.22mm f/2.2');
    expect(parsed!.isUltrawide).toBe(true);
  });

  it('detects ultrawide via LensModel when FocalLengthIn35mmFilm is absent', () => {
    expect(detectUltrawide({ lensModel: 'Galaxy Back Ultra Wide Camera' })).toBe(true);
    expect(detectUltrawide({ lensModel: 'Back 0.5x Camera' })).toBe(true);
    expect(detectUltrawide({ lensModel: 'Back Wide Main Camera', focalLengthIn35mmFilm: 26 })).toBe(
      false,
    );
    expect(detectUltrawide({ focalLengthIn35mmFilm: 13 })).toBe(true);
    expect(detectUltrawide({ focalLengthIn35mmFilm: 77 })).toBe(false);
  });

  it('returns null cleanly on stripped, empty, or malformed buffers', () => {
    expect(parseExifFromArrayBuffer(new ArrayBuffer(0))).toBeNull();
    expect(parseExifFromArrayBuffer(new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0, 0, 0, 0, 0, 0, 0, 0]).buffer)).toBeNull();
    // Truncated JPEG APP1
    expect(
      parseExifFromArrayBuffer(
        new Uint8Array([0xff, 0xd8, 0xff, 0xe1, 0x00, 0x40, 0x45, 0x78, 0x69, 0x66, 0x00, 0x00]).buffer,
      ),
    ).toBeNull();
  });

  it('estimates pixel focal length from EXIF 35mm equivalent or sensible default', () => {
    const f24 = estimateFocalLengthPx(4000, 3000, {
      focalLengthIn35mmFilm: 24,
      isUltrawide: false,
    });
    const f13 = estimateFocalLengthPx(4000, 3000, {
      focalLengthIn35mmFilm: 13,
      isUltrawide: true,
    });
    const fDefault = estimateFocalLengthPx(4000, 3000, null);

    expect(f24).toBeCloseTo((5000 * 24) / 43.266615, 2);
    expect(f13).toBeCloseTo((5000 * 13) / 43.266615, 2);
    expect(fDefault).toBeGreaterThan(f24);
    expect(f24).toBeGreaterThan(f13);
  });

  it('parses Apple MakerNote AccelerationVector (0x0008) in JPEG and HEIC with EXIF Orientation mapping', () => {
    // Portrait iPhone tilted 30 deg downward looking at a table (Orientation = 6)
    const cos30 = Math.cos(Math.PI / 6);
    const sin30 = Math.sin(Math.PI / 6);
    const jpegTiff = buildTiffPayload({
      littleEndian: false,
      make: 'Apple',
      model: 'iPhone 17 Pro',
      orientation: 6,
      focalLengthIn35mmFilm: 24,
      appleAccelerationVector: [0, -cos30, -sin30],
      makerNoteLittleEndian: false,
    });
    const parsedJpeg = parseExifFromArrayBuffer(wrapInJpeg(jpegTiff));
    expect(parsedJpeg).not.toBeNull();
    expect(parsedJpeg!.orientation).toBe(6);
    expect(parsedJpeg!.gravity).toBeDefined();
    expect(parsedJpeg!.gravity!.source).toBe('exif-makernote');
    expect(parsedJpeg!.gravity!.gx).toBeCloseTo(0, 4);
    expect(parsedJpeg!.gravity!.gy).toBeCloseTo(cos30, 4);
    expect(parsedJpeg!.gravity!.gz).toBeCloseTo(sin30, 4);

    // Landscape-left iPhone (Orientation = 1) in HEIC with little-endian MakerNote
    const heicTiff = buildTiffPayload({
      littleEndian: true,
      make: 'Apple',
      model: 'iPhone 17',
      orientation: 1,
      focalLengthIn35mmFilm: 26,
      appleAccelerationVector: [-cos30, 0, -sin30],
      makerNoteLittleEndian: true,
    });
    const parsedHeic = parseExifFromArrayBuffer(wrapInHeic(heicTiff));
    expect(parsedHeic).not.toBeNull();
    expect(parsedHeic!.gravity).toBeDefined();
    expect(parsedHeic!.gravity!.source).toBe('exif-makernote');
    expect(parsedHeic!.gravity!.gx).toBeCloseTo(0, 4);
    expect(parsedHeic!.gravity!.gy).toBeCloseTo(cos30, 4);
    expect(parsedHeic!.gravity!.gz).toBeCloseTo(sin30, 4);
  });

  it('maps Apple AccelerationVector across all four standard orientations and rejects invalid magnitudes', () => {
    // Orientation 1: landscape right-side up (-1, 0, 0) -> down = (0, +1, 0)
    const g1 = mapAppleAccelerationToCameraGravity(-1, 0, 0, 1)!;
    expect(g1.gx).toBeCloseTo(0, 5);
    expect(g1.gy).toBeCloseTo(1, 5);
    expect(g1.gz).toBeCloseTo(0, 5);

    // Orientation 3: landscape left-side up (+1, 0, 0) -> down = (0, +1, 0)
    const g3 = mapAppleAccelerationToCameraGravity(1, 0, 0, 3)!;
    expect(g3.gx).toBeCloseTo(0, 5);
    expect(g3.gy).toBeCloseTo(1, 5);
    expect(g3.gz).toBeCloseTo(0, 5);

    // Orientation 6: portrait upright (0, -1, 0) -> down = (0, +1, 0)
    const g6 = mapAppleAccelerationToCameraGravity(0, -1, 0, 6)!;
    expect(g6.gx).toBeCloseTo(0, 5);
    expect(g6.gy).toBeCloseTo(1, 5);
    expect(g6.gz).toBeCloseTo(0, 5);

    // Orientation 8: upside-down portrait (0, +1, 0) -> down = (0, +1, 0)
    const g8 = mapAppleAccelerationToCameraGravity(0, 1, 0, 8)!;
    expect(g8.gx).toBeCloseTo(0, 5);
    expect(g8.gy).toBeCloseTo(1, 5);
    expect(g8.gz).toBeCloseTo(0, 5);

    // Shaken / invalid acceleration vectors rejected cleanly
    expect(mapAppleAccelerationToCameraGravity(0, 0, 0, 6)).toBeUndefined();
    expect(mapAppleAccelerationToCameraGravity(0, -2.5, 0, 6)).toBeUndefined();
  });
});
