#!/usr/bin/env python3
"""Append exactly three AAC-LC frames: SL/SR, OBX two-LFE, BL/BR.

Standalone merge of oba_sl_sr.py, obx.py and oba_bl_br.py; standard library only.
The first video and audio tracks are retained; encoded samples are not changed.
Track layout follows rtx.py: video 1, clean audio 4, target audio 2 and alias 3.
The target and alias share all AAC bytes; only target 2 uses the algorithm configs.
Clean audio 4 has a separate contiguous copy and keeps the source edit list.
Target 2 and alias 3 retain the source edit offsets, extending only the end.
All audio tracks use tkhd flags 3, alternate group 1 and volume 1.0.
Video descriptions stay intact.
Output is committed through a temporary sibling file; existing outputs and
identical input/output paths are supported. Header duration drift is tolerated.
Each algorithm has one reserved frame; preparation errors use native silent AAC
in that frame and do not stop the other algorithms. Unsupported/corrupt containers
remain fatal. Input: self-contained, unfragmented AAC MP4.
Source descriptions, profiles and channel layouts are retained; the three added
frames have their own AAC-LC stereo descriptions, independent of the source.

Usage: python obx-multi.py -i input.mp4 -o output.mp4
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union


TAIL_FRAMES = 3
VIDEO_TRACK_ID = 1
CLEAN_AUDIO_TRACK_ID = 4
TARGET_AUDIO_TRACK_ID = 2
COPY_AUDIO_TRACK_ID = 3
MAX_MOOV_BYTES = 256 * 1024 * 1024
MAX_AUDIO_SAMPLES = 5_000_000
SILENT_STEREO_AAC = bytes.fromhex("211004608c1c")
SILENT_MONO_AAC = bytes.fromhex("00000007")
SAMPLE_RATES = (96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350)
CONTAINERS = {b"moov", b"trak", b"edts", b"mdia", b"minf", b"stbl", b"dinf"}

# ---------------------------------------------------------------------------
# Configuration, errors and MP4 box model
# ---------------------------------------------------------------------------


class FormatError(Exception):
    """Unsupported or inconsistent MP4/AAC metadata."""


class Box:
    def __init__(
        self,
        kind: bytes,
        payload: bytes = b"",
        children: Optional[List["Box"]] = None,
        extended: bool = False,
    ) -> None:
        self.kind = kind
        self.payload = payload
        self.children = children
        self.extended = extended

    def encode(self) -> bytes:
        body = b"".join((x.encode() for x in self.children)) if self.children is not None else self.payload
        size = len(body) + (16 if self.extended else 8)
        if self.extended or size > 0xFFFFFFFF:
            return struct.pack(">I4sQ", 1, self.kind, len(body) + 16) + body
        return struct.pack(">I4s", size, self.kind) + body

# ---------------------------------------------------------------------------
# MP4 box parsing and MPEG-4 descriptors
# ---------------------------------------------------------------------------


def parse_boxes(data: bytes, start: int = 0, end: Optional[int] = None) -> List[Box]:
    if end is None:
        end = len(data)
    out = []
    while start < end:
        if start + 8 > end:
            raise FormatError(f'Truncated box header at {start}')
        size, kind = struct.unpack_from(">I4s", data, start)
        header = 8
        extended = size == 1
        if extended:
            if start + 16 > end:
                raise FormatError("Truncated extended box header")
            size = struct.unpack_from(">Q", data, start + 8)[0]
            header = 16
        elif size == 0:
            size = end - start
        if size < header or start + size > end:
            raise FormatError(f'Invalid {kind!r} box at {start}')
        a, b = (start + header, start + size)
        children = parse_boxes(data, a, b) if kind in CONTAINERS else None
        out.append(Box(kind, data[a:b] if children is None else b"", children, extended))
        start = b
    return out


def walk(boxes: Iterable[Box]) -> Iterator[Box]:
    for box in boxes:
        yield box
        if box.children is not None:
            yield from walk(box.children)


def child(parent: Box, kind: bytes, required: bool = True) -> Optional[Box]:
    found = [x for x in parent.children or [] if x.kind == kind]
    if len(found) > 1 or (required and len(found) != 1):
        raise FormatError(f"Expected {('one' if required else 'at most one')} {kind!r} inside {parent.kind!r}")
    return found[0] if found else None


def read_top(path: Path) -> Tuple[List[Dict[str, Any]], int]:
    size = path.stat().st_size
    items = []
    with path.open("rb") as f:
        pos = 0
        while pos < size:
            if pos + 8 > size:
                raise FormatError(f'Truncated top-level header at {pos}')
            f.seek(pos)
            head = f.read(8)
            n, kind = struct.unpack(">I4s", head)
            header = 8
            zero = n == 0
            if n == 1:
                ext = f.read(8)
                if len(ext) != 8:
                    raise FormatError("Truncated extended top-level header")
                n = struct.unpack(">Q", ext)[0]
                header = 16
            elif zero:
                n = size - pos
            if n < header or pos + n > size:
                raise FormatError(f'Invalid top-level {kind!r} at {pos}')
            if zero and n > 0xFFFFFFFF:
                raise FormatError("A size-zero top-level box larger than 4 GiB cannot be preserved safely")
            items.append(dict(kind=kind, pos=pos, size=n, header=header, zero=zero))
            pos += n
    return (items, size)


def descriptor(data: bytes, pos: int, limit: int) -> Tuple[int, int, int]:
    if pos >= limit:
        raise FormatError("Missing MPEG-4 descriptor")
    tag = data[pos]
    pos += 1
    size = 0
    for _ in range(4):
        if pos >= limit:
            raise FormatError("Truncated descriptor length")
        b = data[pos]
        pos += 1
        size = size << 7 | b & 127
        if not b & 128:
            break
    else:
        raise FormatError("Invalid descriptor length")
    if pos + size > limit:
        raise FormatError("Descriptor exceeds parent")
    return (tag, pos, pos + size)


def make_descriptor(tag: int, payload: bytes) -> bytes:
    n = len(payload)
    if n >= 1 << 28:
        raise FormatError("Descriptor too large")
    return bytes([tag, 128 | n >> 21 & 127, 128 | n >> 14 & 127, 128 | n >> 7 & 127, n & 127]) + payload

# ---------------------------------------------------------------------------
# Timing fields, sample tables and edit lists
# ---------------------------------------------------------------------------


def fullbox_version(payload: bytes, label: str) -> int:
    if len(payload) < 4 or payload[0] not in (0, 1):
        raise FormatError(f'Unsupported or truncated {label} version')
    return payload[0]


def time_fields(box: Box, header: str) -> Tuple[Optional[int], int, int, int]:
    p = box.payload
    ver = fullbox_version(p, header)
    if header in ("mvhd", "mdhd"):
        tpos, dpos, width = (20, 24, 8) if ver else (12, 16, 4)
    else:
        tpos, dpos, width = (None, 28 if ver else 20, 8 if ver else 4)
    if len(p) < dpos + width:
        raise FormatError(f'Truncated {header}')
    timescale = struct.unpack_from(">I", p, tpos)[0] if tpos is not None else None
    duration = int.from_bytes(p[dpos:dpos + width], "big")
    return (timescale, duration, dpos, width)


def set_uint(box: Box, pos: int, width: int, value: int, name: str) -> None:
    if value < 0 or value >= (1 << width * 8) - 1:
        raise FormatError(f'{name} cannot be represented without changing box version')
    data = bytearray(box.payload)
    data[pos:pos + width] = value.to_bytes(width, "big")
    box.payload = bytes(data)


def track_id(track: Box) -> int:
    p = child(track, b"tkhd").payload
    v = fullbox_version(p, "tkhd")
    off = 20 if v else 12
    if len(p) < off + 4:
        raise FormatError("Truncated track ID")
    return struct.unpack_from(">I", p, off)[0]


def configure_track(track: Box, new_id: int, is_audio: bool) -> None:
    """Match track flags without rebuilding video sample descriptions."""
    tkhd = child(track, b"tkhd")
    version = fullbox_version(tkhd.payload, "tkhd")
    id_offset, layer_offset = (20, 44) if version else (12, 32)
    if len(tkhd.payload) < layer_offset + 52:
        raise FormatError("Truncated track header")
    data = bytearray(tkhd.payload)
    data[1:4] = (3).to_bytes(3, "big")
    struct.pack_into(">I", data, id_offset, new_id)
    struct.pack_into(">hhhh", data, layer_offset, 0, int(is_audio), 0x100 if is_audio else 0, 0)
    if is_audio:
        data[layer_offset + 8:layer_offset + 52] = (
            struct.pack(">9I", 0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000) + bytes(8)
        )
    tkhd.payload = bytes(data)
    # Source track references no longer apply to the fixed four-track layout.
    track.children = [box for box in track.children or [] if box.kind != b"tref"]


def set_chunk_offsets(table: Box, values: Sequence[int]) -> None:
    offsets = child(table, b"stco", False) or child(table, b"co64")
    wide = offsets.kind == b"co64" or max(values) > 0xFFFFFFFF
    offsets.kind = b"co64" if wide else b"stco"
    fmt = "Q" if wide else "I"
    offsets.payload = bytes(4) + struct.pack(">I", len(values)) + struct.pack(f">{len(values)}{fmt}", *values)


def make_mdat_header(payload_size: int) -> bytes:
    if payload_size + 8 <= 0xFFFFFFFF:
        return struct.pack(">I4s", payload_size + 8, b"mdat")
    return struct.pack(">I4sQ", 1, b"mdat", payload_size + 16)


def parse_sample_sizes(stbl: Box) -> Tuple[Box, List[int]]:
    a, b = (child(stbl, b"stsz", False), child(stbl, b"stz2", False))
    if (a is None) == (b is None):
        raise FormatError("Expected exactly one audio stsz or stz2")
    box = a or b
    p = box.payload
    if len(p) < 12 or p[0] != 0:
        raise FormatError("Invalid audio sample-size table")
    if a:
        fixed, n = struct.unpack_from(">II", p, 4)
        if n > MAX_AUDIO_SAMPLES:
            raise FormatError("Audio sample count exceeds the configured safety limit")
        if n == 0 or len(p) != (12 if fixed else 12 + 4 * n):
            raise FormatError("Invalid stsz size/count")
        sizes = [fixed] * n if fixed else list(struct.unpack_from(f'>{n}I', p, 12))
    else:
        field, n = (p[7], struct.unpack_from(">I", p, 8)[0])
        if n > MAX_AUDIO_SAMPLES:
            raise FormatError("Audio sample count exceeds the configured safety limit")
        if n == 0 or field not in (4, 8, 16) or len(p) != 12 + (n * field + 7) // 8:
            raise FormatError("Invalid stz2 size/count")
        if field == 4:
            sizes = [p[12 + i // 2] >> (4 if i % 2 == 0 else 0) & 15 for i in range(n)]
        elif field == 8:
            sizes = list(p[12:])
        else:
            sizes = list(struct.unpack_from(f'>{n}H', p, 12))
    if any((v == 0 for v in sizes)):
        raise FormatError("Zero-sized original AAC samples are unsupported")
    return (box, sizes)


def table_entries(box: Box, width: int, label: str) -> int:
    p = box.payload
    if len(p) < 8 or p[0] not in (0, 1):
        raise FormatError(f'Invalid {label}')
    n = struct.unpack_from(">I", p, 4)[0]
    if len(p) != 8 + n * width:
        raise FormatError(f'Invalid {label} count/size')
    return n


def validate_and_get_chunks(
    stbl: Box,
    sizes: Sequence[int],
    media_ranges: Sequence[Tuple[int, int]],
) -> Tuple[Box, List[int], Box, List[Tuple[int, int, int]]]:
    co, co64 = (child(stbl, b"stco", False), child(stbl, b"co64", False))
    if (co is None) == (co64 is None):
        raise FormatError("Expected exactly one audio stco or co64")
    offsets = co or co64
    width = 4 if co else 8
    fmt = "I" if co else "Q"
    n = table_entries(offsets, width, "chunk offsets")
    values = list(struct.unpack_from(f'>{n}{fmt}', offsets.payload, 8))
    sc = child(stbl, b"stsc")
    k = table_entries(sc, 12, "stsc")
    entries = [struct.unpack_from(">III", sc.payload, 8 + i * 12) for i in range(k)]
    descriptions = len(read_sample_descriptions(stbl))
    if not entries or entries[0][0] != 1 or any(
        count == 0 or not 1 <= index <= descriptions for _, count, index in entries
    ):
        raise FormatError("Audio chunk references missing samples or a missing description")
    if any((a[0] >= b[0] for a, b in zip(entries, entries[1:]))) or entries[-1][0] > n:
        raise FormatError("Invalid stsc run ordering")
    current = idx = 0
    for number, off in enumerate(values, 1):
        while current + 1 < len(entries) and entries[current + 1][0] <= number:
            current += 1
        count = entries[current][1]
        if idx + count > len(sizes):
            raise FormatError("Audio chunks exceed sample count")
        end = off + sum(sizes[idx:idx + count])
        if not any((a <= off and end <= b for a, b in media_ranges)):
            raise FormatError("Audio chunk extends outside original mdat")
        idx += count
    if idx != len(sizes):
        raise FormatError("Audio chunks omit samples")
    return (offsets, values, sc, entries)


def extend_sample_tables(stbl: Box, old_count: int, add_count: int) -> None:
    allowed = {
        b"stsd", b"stsz", b"stz2", b"stsc", b"stts", b"stco", b"co64",
        b"ctts", b"stss", b"stps", b"sdtp", b"stdp", b"sbgp", b"sgpd",
        b"subs", b"free", b"skip",
    }
    for box in stbl.children or []:
        if box.kind not in allowed:
            raise FormatError(f'Unsupported audio sample table {box.kind!r}')
        p = box.payload
        if box.kind == b"ctts":
            n = table_entries(box, 8, "ctts")
            rows = [struct.unpack_from(">II", p, 8 + i * 8) for i in range(n)]
            if sum((x for x, _ in rows)) != old_count:
                raise FormatError("ctts/sample-count mismatch")
            if any((offset for _, offset in rows)):
                raise FormatError("Nonzero audio composition offsets are unsupported")
            rows.append((add_count, 0))
            box.payload = p[:4] + struct.pack(">I", len(rows)) + b"".join((struct.pack(">II", *x) for x in rows))
        elif box.kind in (b"stss", b"stps"):
            n = table_entries(box, 4, box.kind.decode())
            vals = list(struct.unpack_from(f'>{n}I', p, 8))
            if vals != sorted(set(vals)) or any((x < 1 or x > old_count for x in vals)):
                raise FormatError("Invalid sync sample table")
            vals.extend(range(old_count + 1, old_count + add_count + 1))
            box.payload = p[:4] + struct.pack(">I", len(vals)) + struct.pack(f'>{len(vals)}I', *vals)
        elif box.kind == b"sdtp":
            if len(p) != 4 + old_count:
                raise FormatError("sdtp/sample-count mismatch")
            box.payload = p + bytes(add_count)
        elif box.kind == b"stdp":
            if len(p) != 4 + 2 * old_count:
                raise FormatError("stdp/sample-count mismatch")
            box.payload = p + bytes(2 * add_count)
        elif box.kind == b"sbgp":
            if len(p) < 12 or p[0] not in (0, 1):
                raise FormatError("Unsupported sbgp version")
            off = 12 if p[0] == 1 else 8
            if len(p) < off + 4:
                raise FormatError("Truncated sbgp")
            n = struct.unpack_from(">I", p, off)[0]
            if len(p) != off + 4 + n * 8:
                raise FormatError("Invalid sbgp size")
            rows = [struct.unpack_from(">II", p, off + 4 + i * 8) for i in range(n)]
            covered = sum((x for x, _ in rows))
            if covered > old_count:
                raise FormatError("sbgp exceeds sample count")
            missing = old_count - covered + add_count
            if rows and rows[-1][1] == 0:
                rows[-1] = (rows[-1][0] + missing, 0)
            else:
                rows.append((missing, 0))
            if any((x > 0xFFFFFFFF for x, _ in rows)):
                raise FormatError("sbgp count overflow")
            box.payload = p[:off] + struct.pack(">I", len(rows)) + b"".join((struct.pack(">II", *x) for x in rows))


def extend_edit_list(
    track: Box,
    old_decode_ticks: int,
    added_decode_ticks: int,
    audio_ts: int,
    movie_ts: int,
    rate: int,
) -> int:
    """Use sample timing, not possibly stale tkhd/mdhd duration fields."""
    new_decode_ticks = old_decode_ticks + added_decode_ticks
    edts = child(track, b"edts", False)
    if edts is None:
        return (new_decode_ticks * movie_ts + audio_ts - 1) // audio_ts
    elst = child(edts, b"elst")
    p = elst.payload
    if len(p) < 8 or p[0] not in (0, 1):
        raise FormatError("Unsupported elst")
    ver = p[0]
    width = 20 if ver else 12
    n = struct.unpack_from(">I", p, 4)[0]
    if len(p) != 8 + n * width:
        raise FormatError("Invalid edit list")
    rows = []
    fmt = ">Qqhh" if ver else ">Iihh"
    for i in range(n):
        rows.append(struct.unpack_from(fmt, p, 8 + i * width))
    if not rows:
        duration = (new_decode_ticks * movie_ts + audio_ts - 1) // audio_ts
        rows.append((duration, 0, 1, 0))
    else:
        segment, media_time, rate_integer, rate_fraction = rows[-1]
        gap = (old_decode_ticks - media_time) * movie_ts - segment * audio_ts
        # A small gap is ordinary AAC padding/rounding, not a format error.
        padding = (2048 * audio_ts + rate - 1) // rate * movie_ts
        if media_time >= 0 and (rate_integer, rate_fraction) == (1, 0) and abs(gap) <= padding:
            duration = max(0, (new_decode_ticks - media_time) * movie_ts + audio_ts - 1) // audio_ts
            rows[-1] = (duration, media_time, rate_integer, rate_fraction)
        else:
            # Preserve trims, gaps and non-unit edits; present the tail separately.
            duration = (added_decode_ticks * movie_ts + audio_ts - 1) // audio_ts
            rows.append((duration, old_decode_ticks, 1, 0))
    if any(duration >= 0xFFFFFFFF or not -0x80000000 <= start <= 0x7FFFFFFF
           for duration, start, _, _ in rows):
        ver, fmt = 1, ">Qqhh"
    elst.payload = bytes([ver]) + p[1:4] + struct.pack(">I", len(rows)) + b"".join(
        struct.pack(fmt, *row) for row in rows
    )
    return sum(row[0] for row in rows)

# ---------------------------------------------------------------------------
# AAC AudioSpecificConfig and PCE builders
# ---------------------------------------------------------------------------


def validate_asc(config: bytes) -> int:
    if len(config) < 2 or config[0] >> 3 != 2 or config[1] >> 3 & 15 != 2 or config[1] & 7:
        raise FormatError("Requires ordinary AAC-LC stereo with 1024-sample frames")
    rate = (config[0] & 7) << 1 | config[1] >> 7
    if rate >= len(SAMPLE_RATES):
        raise FormatError("Explicit or reserved AAC sample rate is unsupported")
    extra = "".join((format(x, "08b") for x in config[2:]))
    if "1" in extra:
        if len(extra) < 17 or int(extra[:11], 2) != 695 or int(extra[11:16], 2) != 5:
            raise FormatError("Unknown extended AAC config; refusing to discard it")
        if extra[16] != "0" or "1" in extra[17:]:
            raise FormatError("SBR/PS or additional AAC extensions are unsupported")
    return rate


def read_sample_descriptions(stbl: Box) -> List[bytes]:
    sd = child(stbl, b"stsd")
    data = sd.payload
    if len(data) < 8:
        raise FormatError("Truncated stsd")
    entries = parse_boxes(data, 8, len(data))
    if len(entries) != struct.unpack_from(">I", data, 4)[0] or not entries:
        raise FormatError("Invalid stsd entry count")
    return [entry.encode() for entry in entries]


def aac_entry_parts(entry: bytes) -> Tuple[bytes, List[Box]]:
    parsed = parse_boxes(entry)
    if len(parsed) != 1 or parsed[0].kind != b"mp4a" or len(parsed[0].payload) < 28:
        raise FormatError("Expected an unencrypted AAC mp4a sample entry")
    payload = parsed[0].payload
    version = struct.unpack_from(">H", payload, 8)[0]
    offset = {0: 28, 1: 44, 2: 64}.get(version)
    if offset is None or len(payload) < offset:
        raise FormatError("Unknown or truncated audio sample-entry layout")
    boxes = parse_boxes(payload, offset, len(payload))
    if any(box.kind == b"sinf" for box in boxes):
        raise FormatError("Encrypted AAC is unsupported")
    return payload, boxes


def entry_aac_config(entry: bytes) -> bytes:
    _, boxes = aac_entry_parts(entry)
    # QuickTime stores esds inside wave; ordinary MP4 stores it directly.
    esds = [box for box in boxes if box.kind == b"esds"]
    for box in boxes:
        if box.kind == b"wave":
            esds.extend(item for item in parse_boxes(box.payload) if item.kind == b"esds")
    if not esds:
        raise FormatError("AAC decoder configuration is missing")
    payload = esds[0].payload
    tag, start, end = descriptor(payload, 4, len(payload))
    if tag != 3 or end - start < 3:
        raise FormatError("Truncated ES_Descriptor")
    flags = payload[start + 2]
    pos = start + 3 + (2 if flags & 0x80 else 0)
    if flags & 0x40:
        if pos >= end:
            raise FormatError("Truncated ES_Descriptor URL")
        pos += 1 + payload[pos]
    pos += 2 if flags & 0x20 else 0
    if pos > end:
        raise FormatError("Truncated ES_Descriptor fields")
    while pos < end:
        tag, a, b = descriptor(payload, pos, end)
        if tag == 4:
            if b - a < 13 or payload[a] not in (0x40, 0x66, 0x67, 0x68):
                raise FormatError("Audio codec is not AAC")
            inner = a + 13
            while inner < b:
                typ, x, y = descriptor(payload, inner, b)
                if typ == 5:
                    return payload[x:y]
                inner = y
            return b""
        pos = b
    raise FormatError("AAC DecoderConfigDescriptor is missing")


def read_aac_config(stbl: Box, description_index: int = 1) -> bytes:
    return entry_aac_config(read_sample_descriptions(stbl)[description_index - 1])


def tail_rate_index(entry: bytes, config: bytes) -> int:
    """Only the new LC frames need an indexed rate; source configs stay untouched."""
    payload, _ = aac_entry_parts(entry)
    rate = int.from_bytes(payload[24:28], "big") >> 16
    if struct.unpack_from(">H", payload, 8)[0] == 2:
        rate = struct.unpack_from(">d", payload, 32)[0]
    bits = "".join(format(value, "08b") for value in config)
    offset = 11 if bits[:5] == "11111" else 5
    if len(bits) >= offset + 4:
        index = int(bits[offset:offset + 4], 2)
        if index < len(SAMPLE_RATES):
            return index
        if index == 15 and len(bits) >= offset + 28:
            rate = int(bits[offset + 4:offset + 28], 2)
    # Explicit/unusual source rates do not prevent a valid LC silence tail.
    return min(range(len(SAMPLE_RATES)), key=lambda index: abs(SAMPLE_RATES[index] - (rate or 48000)))


def make_native_tail_entry(rate_index: int, bitrate: int) -> bytes:
    """A fresh LC stereo description is used only by the added frames."""
    config = ((2 << 11) | (rate_index << 7) | (2 << 3)).to_bytes(2, "big")
    bitrate = min(bitrate, 0xFFFFFFFF)
    decoder = b"\x40\x15" + bytes(3) + struct.pack(">II", bitrate, bitrate)
    decoder += make_descriptor(5, config)
    esds = Box(b"esds", bytes(4) + make_descriptor(
        3, bytes(3) + make_descriptor(4, decoder) + make_descriptor(6, b"\x02"),
    ))
    rate = SAMPLE_RATES[rate_index]
    fixed = bytes(6) + struct.pack(">H", 1) + bytes(8)
    fixed += struct.pack(">HHHHI", 2, 16, 0, 0, rate << 16 if rate <= 0xFFFF else 0)
    return Box(b"mp4a", fixed + esds.encode()).encode()


def confirm_self_contained(track: Box) -> None:
    dinf = child(child(child(track, b"mdia"), b"minf"), b"dinf")
    dref = child(dinf, b"dref")
    p = dref.payload
    if len(p) < 8 or p[:4] != b"\x00" * 4:
        raise FormatError("Unsupported dref version")
    refs = parse_boxes(p, 8, len(p))
    if (
        len(refs) != struct.unpack_from(">I", p, 4)[0] or not refs
        or any(
            r.kind != b"url " or len(r.payload) < 4
            or (int.from_bytes(r.payload[:4], "big") & 0xFFFFFF) != 1
            for r in refs
        )
    ):
        raise FormatError("External media references not supported")


def build_sl_sr_config(rate_index: int) -> bytes:
    bits = ""
    for value, width in [
        (2, 5), (rate_index, 4), (0, 4), (0, 1), (0, 1), (0, 1),
        (0, 4), (1, 2), (rate_index, 4), (0, 4), (1, 4), (0, 4),
        (0, 2), (0, 3), (0, 4), (0, 1), (0, 1), (0, 1), (1, 1), (0, 4),
    ]:
        bits += format(value, "0" + str(width) + "b")
    bits += "0" * (-len(bits) % 8) + "00000000"
    return int(bits, 2).to_bytes(len(bits) // 8, "big")


def build_bl_br_config(rate_index: int, tag_select: int = 0) -> bytes:
    bits = ""
    for value, width in [
        (2, 5), (rate_index, 4), (0, 4), (0, 1), (0, 1), (0, 1),
        (0, 4), (1, 2), (rate_index, 4), (0, 4), (0, 4), (1, 4),
        (0, 2), (0, 3), (0, 4), (0, 1), (0, 1), (0, 1), (1, 1), (tag_select, 4),
    ]:
        bits += format(value, "0" + str(width) + "b")
    bits += "0" * (-len(bits) % 8)
    bits += "00000000"
    return int(bits, 2).to_bytes(len(bits) // 8, "big")


def build_inband_lfe2_frame(freq_idx: int, tag1: int = 2, tag2: int = 5) -> bytes:
    bits = []

    def put(value, width):
        bits.extend((value >> i & 1 for i in range(width - 1, -1, -1)))
    for value, width in [
        (5, 3), (0, 4), (1, 2), (freq_idx, 4), (0, 4), (0, 4), (0, 4),
        (2, 2), (0, 3), (0, 4), (0, 1), (0, 1), (0, 1), (tag1, 4), (tag2, 4),
    ]:
        put(value, width)
    while len(bits) % 8:
        bits.append(0)
    put(0, 8)
    for tag in (tag1, tag2):
        for value, width in [(3, 3), (tag, 4), (0, 8), (0, 11), (0, 3)]:
            put(value, width)
    put(7, 3)
    while len(bits) % 8:
        bits.append(0)
    return bytes((sum((bits[i + j] << 7 - j for j in range(8))) for i in range(0, len(bits), 8)))


def alternate_esds(payload: bytes, config_builder: Callable[[int], bytes]) -> Tuple[bytes, int]:
    if len(payload) < 4 or payload[:4] != bytes(4):
        raise FormatError("Expected version-0 ESDS")
    tag, start, end = descriptor(payload, 4, len(payload))
    if tag != 3 or end - start < 3 or payload[start + 2] != 0:
        raise FormatError("Unsupported ES descriptor flags")
    pos = start + 3
    parts = []
    configs = 0
    rate = None
    while pos < end:
        tag, a, b = descriptor(payload, pos, end)
        if tag != 4:
            parts.append(payload[pos:b])
        else:
            if b - a < 13 or payload[a] != 64:
                raise FormatError("Expected MPEG-4 Audio decoder config")
            q = a + 13
            children = []
            while q < b:
                typ, x, y = descriptor(payload, q, b)
                if typ == 5:
                    rate = validate_asc(payload[x:y])
                    configs += 1
                    children.append(make_descriptor(5, config_builder(rate)))
                else:
                    children.append(payload[q:y])
                q = y
            parts.append(make_descriptor(4, payload[a:a + 13] + b"".join(children)))
        pos = b
    if configs != 1:
        raise FormatError("Expected exactly one AudioSpecificConfig")
    return (payload[:4] + make_descriptor(3, payload[start:start + 3] + b"".join(parts)) + payload[end:], rate)

# ---------------------------------------------------------------------------
# Independent algorithm preparation and native fallback
# ---------------------------------------------------------------------------


def native_silence(rate_index: int, channels: int) -> bytes:
    """An explicit front PCE resets any channel map left by the previous slot."""
    fields = [
        (5, 3), (0, 4), (1, 2), (rate_index, 4), (1, 4), (0, 4), (0, 4),
        (0, 2), (0, 3), (0, 4), (0, 1), (0, 1), (0, 1),
        (int(channels == 2), 1), (0, 4),
    ]
    bits = "".join((format(value, f'0{width}b') for value, width in fields))
    bits += "0" * (-len(bits) % 8) + "00000000"
    pce = int(bits, 2).to_bytes(len(bits) // 8, "big")
    return pce + (SILENT_STEREO_AAC if channels == 2 else SILENT_MONO_AAC)


def alternate_description(entry: bytes, config_builder: Callable[[int], bytes]) -> bytes:
    if struct.unpack_from(">H", entry, 24)[0] != 2:
        raise FormatError("This algorithm needs stereo AAC")
    children = parse_boxes(entry, 36, len(entry))
    esds = [box for box in children if box.kind == b"esds"]
    if len(esds) != 1:
        raise FormatError("Expected one direct ESDS")
    esds[0].payload, _ = alternate_esds(esds[0].payload, config_builder)
    result = bytearray(entry[:36] + b"".join((box.encode() for box in children)))
    struct.pack_into(">I", result, 0, len(result))
    return bytes(result)


def prepare_sl_sr(entry: bytes, rate_index: int, channels: int) -> Tuple[bytes, bytes]:
    return (SILENT_STEREO_AAC, alternate_description(entry, build_sl_sr_config))


def prepare_obx(entry: bytes, rate_index: int, channels: int) -> Tuple[bytes, bytes]:
    return (build_inband_lfe2_frame(rate_index), entry)


def prepare_bl_br(entry: bytes, rate_index: int, channels: int) -> Tuple[bytes, bytes]:
    return (SILENT_STEREO_AAC, alternate_description(entry, build_bl_br_config))


def prepare_frames(
    entry: bytes,
    rate_index: int,
    channels: int,
) -> Tuple[List[bytes], List[bytes], List[Dict[str, Any]]]:
    frames, descriptions, statuses = ([], [], [])
    algorithms = [("oba_sl_sr", "SL/SR", prepare_sl_sr), ("obx", "LFE/LFE2", prepare_obx), ("oba_bl_br", "BL/BR", prepare_bl_br)]
    for index, (name, layout, builder) in enumerate(algorithms, 1):
        try:
            frame, description = builder(entry, rate_index, channels)
            if not isinstance(frame, bytes) or not frame:
                raise FormatError("Algorithm returned an empty AAC frame")
            if (
                not isinstance(description, bytes) or len(description) < 36
                or struct.unpack_from(">I", description)[0] != len(description)
                or description[4:8] != b"mp4a"
            ):
                raise FormatError("Algorithm returned an invalid sample description")
            status = dict(algorithm=name, frame=index, layout=layout, status="applied")
        except Exception as exc:
            frame, description = (native_silence(rate_index, channels), entry)
            status = dict(
                algorithm=name, frame=index, status="skipped",
                reason=f"{type(exc).__name__}: {exc}", fallback="native_silence",
            )
        status["sample_description"] = index + 1
        frames.append(frame)
        descriptions.append(description)
        statuses.append(status)
    return (frames, descriptions, statuses)

# ---------------------------------------------------------------------------
# Streaming output with preserved original media offsets
# ---------------------------------------------------------------------------


def write_combined(
    source: Path,
    target: Path,
    original_stat: os.stat_result,
    top: Sequence[Dict[str, Any]],
    moov_info: Dict[str, Any],
    moov: Box,
    media: bytes,
    clean_chunks: Sequence[Tuple[int, int]],
) -> None:
    encoded_moov = moov.encode()
    media_header = make_mdat_header(len(media) + sum(size for _, size in clean_chunks))
    # Retire the old moov in place; original media offsets then remain valid.
    substitutions = {moov_info["pos"] + 4: b"free"}
    for item in top:
        if item["zero"]:
            substitutions[item["pos"]] = struct.pack(">I", item["size"])
    # Commit a complete sibling file; this also permits input == output on Windows.
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with source.open("rb") as inp, tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".{target.name}.", suffix=".tmp", dir=target.parent, delete=False,
        ) as out:
            temporary = Path(out.name)
            position = 0

            def copy_bytes(count: int) -> None:
                while count:
                    block = inp.read(min(1024 * 1024, count))
                    if not block:
                        raise FormatError("Input was truncated during copying")
                    out.write(block)
                    count -= len(block)
            for offset, replacement in sorted(substitutions.items()):
                if offset < position:
                    raise FormatError("Overlapping container substitutions")
                copy_bytes(offset - position)
                if len(inp.read(len(replacement))) != len(replacement):
                    raise FormatError("Input was truncated during patching")
                out.write(replacement)
                position = offset + len(replacement)
            copy_bytes(original_stat.st_size - position)
            out.write(media_header)
            out.write(media)
            # One physical clean copy, in a single chunk, after the shared tail.
            for offset, size in clean_chunks:
                inp.seek(offset)
                copy_bytes(size)
            current = os.fstat(inp.fileno())
            if (current.st_size, current.st_mtime_ns) != (original_stat.st_size, original_stat.st_mtime_ns):
                raise FormatError("Input changed during copying")
            out.write(encoded_moov)
            out.flush()
            os.fsync(out.fileno())
        # The input handle must be closed before replacing the same path on Windows.
        os.replace(temporary, target)
    except BaseException:
        if temporary is not None:
            try:
                temporary.unlink()
            except OSError:
                pass
        raise

# ---------------------------------------------------------------------------
# Three-frame AAC append engine
# ---------------------------------------------------------------------------


def process_file(input_file: Union[str, Path], output_file: Union[str, Path]) -> Dict[str, Any]:
    source, target = (Path(input_file), Path(output_file))
    if not source.is_file():
        raise FormatError(f'Input not found: {source}')
    original_stat = source.stat()
    top, source_size = read_top(source)
    if original_stat.st_size != source_size:
        raise FormatError("Input changed while reading its layout")
    if any((item["kind"] in (b"moof", b"mfra", b"sidx", b"ssix") for item in top)):
        raise FormatError("Fragmented/indexed MP4 is unsupported")
    moovs = [item for item in top if item["kind"] == b"moov"]
    mdats = [item for item in top if item["kind"] == b"mdat"]
    if len(moovs) != 1 or not mdats:
        raise FormatError("Expected one moov and at least one mdat")
    moov_info = moovs[0]
    if moov_info["size"] > MAX_MOOV_BYTES:
        raise FormatError("moov exceeds the configured limit")
    with source.open("rb") as handle:
        handle.seek(moov_info["pos"])
        raw_moov = handle.read(moov_info["size"])
    if len(raw_moov) != moov_info["size"]:
        raise FormatError("Truncated moov")
    moov = parse_boxes(raw_moov)[0]
    forbidden = {b"mvex", b"pssh", b"senc", b"saio", b"saiz", b"iloc", b"encv", b"enca", b"tenc", b"sinf"}
    if {box.kind for box in walk([moov])} & forbidden:
        raise FormatError("Fragmented, encrypted or absolute-offset metadata is unsupported")
    tracks = [track for track in moov.children or [] if track.kind == b"trak"]
    ids = [track_id(track) for track in tracks]
    if not ids or 0 in ids or len(ids) != len(set(ids)):
        raise FormatError("Invalid track IDs")
    audio = [track for track in tracks if child(child(track, b"mdia"), b"hdlr").payload[8:12] == b"soun"]
    video = [track for track in tracks if child(child(track, b"mdia"), b"hdlr").payload[8:12] == b"vide"]
    if not audio:
        raise FormatError("Expected at least one audio track")
    # As in rtx.py, use the first audio and video, not all source tracks.
    track = audio[0]
    video_track = video[0] if video else None
    for selected in [track] + ([video_track] if video_track is not None else []):
        confirm_self_contained(selected)
    clean_track = copy.deepcopy(track)
    clean_table = child(child(child(clean_track, b"mdia"), b"minf"), b"stbl")
    mdia = child(track, b"mdia")
    table = child(child(mdia, b"minf"), b"stbl")
    sd = child(table, b"stsd")
    source_descriptions = read_sample_descriptions(table)
    description_count = len(source_descriptions)
    sizebox, sizes = parse_sample_sizes(table)
    old_count = len(sizes)
    if old_count + TAIL_FRAMES > MAX_AUDIO_SAMPLES:
        raise FormatError("Result exceeds the configured audio sample limit")
    ranges = [(item["pos"] + item["header"], item["pos"] + item["size"]) for item in mdats]
    _, old_offsets, sc, old_runs = validate_and_get_chunks(table, sizes, ranges)
    clean_chunks = []
    clean_blocks = []
    run_index = sample_index = 0
    for number, offset in enumerate(old_offsets, 1):
        while run_index + 1 < len(old_runs) and old_runs[run_index + 1][0] <= number:
            run_index += 1
        chunk_samples = old_runs[run_index][1]
        description = old_runs[run_index][2]
        chunk_size = sum(sizes[sample_index:sample_index + chunk_samples])
        clean_chunks.append((offset, chunk_size))
        # The physical copy is contiguous; description switches remain chunk boundaries.
        if clean_blocks and clean_blocks[-1][2] == description:
            clean_blocks[-1][0] += chunk_size
            clean_blocks[-1][1] += chunk_samples
        else:
            clean_blocks.append([chunk_size, chunk_samples, description])
        sample_index += chunk_samples
    stts = child(table, b"stts")
    count = table_entries(stts, 8, "stts")
    rows = [struct.unpack_from(">II", stts.payload, 8 + i * 8) for i in range(count)]
    if not rows or any((not n or not delta for n, delta in rows)) or sum((n for n, _ in rows)) != old_count:
        raise FormatError("Audio timing and sample counts disagree")
    old_ticks = sum((n * delta for n, delta in rows))
    movie = child(moov, b"mvhd")
    movie_ts, _, movie_off, movie_width = time_fields(movie, "mvhd")
    mdhd = child(mdia, b"mdhd")
    audio_ts, _, audio_off, audio_width = time_fields(mdhd, "mdhd")
    if not movie_ts or not audio_ts:
        raise FormatError("Zero timescale")
    source_entry = source_descriptions[old_runs[-1][2] - 1]
    rate_index = tail_rate_index(source_entry, entry_aac_config(source_entry))
    rate = SAMPLE_RATES[rate_index]
    # Source profiles/layouts are copied, not validated against the generated LC tail.
    entry = make_native_tail_entry(rate_index, sum(sizes) * 8 * audio_ts // old_ticks)
    frames, descriptions, statuses = prepare_frames(entry, rate_index, 2)
    for status in statuses:
        status["sample_description"] += description_count - 1
    numerator = 1024 * audio_ts
    deltas = [(i + 1) * numerator // rate - i * numerator // rate for i in range(TAIL_FRAMES)]
    if any((not 0 < delta <= 0xFFFFFFFF for delta in deltas)):
        raise FormatError("Timescale cannot represent AAC frame durations")
    added_ticks = sum(deltas)
    extend_sample_tables(table, old_count, TAIL_FRAMES)
    sizebox.kind = b"stsz"
    all_sizes = sizes + [len(frame) for frame in frames]
    sizebox.payload = bytes(4) + struct.pack(">II", 0, len(all_sizes)) + struct.pack(f'>{len(all_sizes)}I', *all_sizes)
    for delta in deltas:
        if rows[-1][1] == delta and rows[-1][0] < 0xFFFFFFFF:
            rows[-1] = (rows[-1][0] + 1, delta)
        else:
            rows.append((1, delta))
    stts.payload = stts.payload[:4] + struct.pack(">I", len(rows)) + b"".join((struct.pack(">II", *row) for row in rows))
    set_uint(mdhd, audio_off, audio_width, old_ticks + added_ticks, "audio duration")
    tkhd = child(track, b"tkhd")
    _, _, track_off, track_width = time_fields(tkhd, "tkhd")
    track_duration = extend_edit_list(track, old_ticks, added_ticks, audio_ts, movie_ts, rate)
    set_uint(tkhd, track_off, track_width, track_duration, "audio track duration")
    # One dedicated sample description per new frame isolates layout changes.
    source_stsd = sd.payload
    sd.payload = source_stsd[:4] + struct.pack(">I", description_count + TAIL_FRAMES)
    sd.payload += source_stsd[8:] + b"".join(descriptions)
    media = b"".join(frames)
    position = source_size + len(make_mdat_header(len(media) + sum(sizes)))
    new_offsets = list(old_offsets)
    new_runs = list(old_runs)
    for index, frame in enumerate(frames):
        new_runs.append((len(new_offsets) + 1, 1, description_count + index + 1))
        new_offsets.append(position)
        position += len(frame)
    set_chunk_offsets(table, new_offsets)
    sc.payload = sc.payload[:4] + struct.pack(">I", len(new_runs)) + b"".join((struct.pack(">III", *row) for row in new_runs))

    # ID 4 has only source samples, with all source description switches preserved.
    clean_offsets, clean_runs = [], []
    for number, (size, count, description) in enumerate(clean_blocks, 1):
        clean_offsets.append(position)
        clean_runs.append((number, count, description))
        position += size
    set_chunk_offsets(clean_table, clean_offsets)
    child(clean_table, b"stsc").payload = bytes(4) + struct.pack(">I", len(clean_runs)) + b"".join(
        struct.pack(">III", *row) for row in clean_runs
    )
    configure_track(clean_track, CLEAN_AUDIO_TRACK_ID, True)
    configure_track(track, TARGET_AUDIO_TRACK_ID, True)

    # ID 3 shares all bytes, retains source configs, and uses plain LC for its tail.
    copy_track = copy.deepcopy(track)
    copy_table = child(child(child(copy_track, b"mdia"), b"minf"), b"stbl")
    native_description = None
    for index, source_entry in enumerate(source_descriptions, 1):
        try:
            if validate_asc(entry_aac_config(source_entry)) == rate_index:
                native_description = index
                break
        except FormatError:
            pass
    if native_description is None:
        native_description = description_count + 1
        child(copy_table, b"stsd").payload = source_stsd[:4] + struct.pack(">I", native_description)
        child(copy_table, b"stsd").payload += source_stsd[8:] + entry
    else:
        child(copy_table, b"stsd").payload = source_stsd
    native_runs = []
    for first, count, description in new_runs:
        if description > description_count:
            description = native_description
        if not native_runs or native_runs[-1][1:] != (count, description):
            native_runs.append((first, count, description))
    child(copy_table, b"stsc").payload = bytes(4) + struct.pack(">I", len(native_runs)) + b"".join(
        struct.pack(">III", *row) for row in native_runs
    )
    configure_track(copy_track, COPY_AUDIO_TRACK_ID, True)
    output_tracks = []
    if video_track is not None:
        configure_track(video_track, VIDEO_TRACK_ID, False)
        output_tracks.append(video_track)
    output_tracks += [clean_track, track, copy_track]
    # Old iods/track references can name discarded tracks; keep other movie metadata.
    metadata = [box for box in moov.children or [] if box.kind not in (b"mvhd", b"trak", b"iods")]
    moov.children = [movie] + output_tracks + metadata
    durations = []
    for output_track in output_tracks:
        _, duration, _, width = time_fields(child(output_track, b"tkhd"), "tkhd")
        if duration not in (0, (1 << width * 8) - 1):
            durations.append(duration)
    set_uint(movie, movie_off, movie_width, max(durations), "movie duration")
    movie.payload = movie.payload[:-4] + struct.pack(">I", 5)
    write_combined(source, target, original_stat, top, moov_info, moov, media, clean_chunks)
    return dict(
        success=True,
        output=str(target),
        added_aac_frames=TAIL_FRAMES,
        audio_tracks=3,
        track_ids=[track_id(output_track) for output_track in output_tracks],
        target_track_id=TARGET_AUDIO_TRACK_ID,
        clean_track_id=CLEAN_AUDIO_TRACK_ID,
        copy_track_id=COPY_AUDIO_TRACK_ID,
        sample_rate=rate,
        original_samples=old_count,
        output_samples=old_count + TAIL_FRAMES,
        applied_algorithms=sum(item["status"] == "applied" for item in statuses),
        algorithms=statuses,
    )


def build_poison_reproduction(input_file: Union[str, Path], output_file: Union[str, Path]) -> bool:
    """Compatibility entry point: algorithm skips still return True."""
    try:
        process_file(input_file, output_file)
        return True
    except Exception as exc:
        print(f'Error: {type(exc).__name__}: {exc}', file=sys.stderr)
        return False

# ---------------------------------------------------------------------------
# JSON response and CLI entry point
# ---------------------------------------------------------------------------


def emit_json(success: bool, status_code: int, status_msg: str) -> int:
    print(json.dumps({
        "success": success,
        "status_code": status_code,
        "status_msg": status_msg,
    }))
    return 0 if success else 1


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="obx-multi.py",
        description="Build audio tracks 4/2/3; append SL/SR, OBX and BL/BR frames to target track 2.",
        epilog="Skipped algorithms use native silence. Existing output is replaced atomically; input may equal output.",
    )
    parser.add_argument("pos_input", nargs="?", help="Input MP4 file path")
    parser.add_argument("pos_output", nargs="?", help="Output MP4 file path")
    parser.add_argument("-i", "--input", dest="opt_input", help="Input MP4 file path")
    parser.add_argument("-o", "--output", dest="opt_output", help="Output MP4 file path")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 2
        if code == 0:
            return 0
        return emit_json(False, 400, "Invalid command-line arguments")
    in_path = args.opt_input or args.pos_input
    out_path = args.opt_output or args.pos_output
    if not in_path:
        return emit_json(False, 400, "Missing input file path")
    if not out_path:
        root, _ = os.path.splitext(in_path)
        out_path = f'{root}.multi.mp4'
    if not os.path.isfile(in_path):
        return emit_json(False, 404, f'Input file not found: {in_path}')
    try:
        report = process_file(in_path, out_path)
    except (FormatError, ValueError, struct.error) as exc:
        return emit_json(False, 422, str(exc))
    except OSError as exc:
        return emit_json(False, 500, f'I/O error: {exc}')
    except Exception as exc:
        return emit_json(False, 500, f'Processing failed: {exc}')
    algorithms = []
    for item in report["algorithms"]:
        detail = f"{item['algorithm']}:{item['status']}"
        if item["status"] == "skipped":
            detail += f" ({item['reason']}; native silence)"
        algorithms.append(detail)
    message = (
        f"Appended {report['added_aac_frames']} AAC-LC frame(s) [{', '.join(algorithms)}] "
        f"to target track 2 ({report['applied_algorithms']}/3 algorithms applied; "
        f"clean track 4, shared-data copy track 3) -> {out_path}"
    )
    return emit_json(True, 200, message)


if __name__ == "__main__":
    sys.exit(main())
