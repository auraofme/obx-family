#!/usr/bin/env python3
"""H.264/H.265 frame appender with SPS/SAR rewriting, NAL optimization,
constrained preset expressions and automatic 720p initialization above 720.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import zlib
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Bitstream utilities (EBSP <-> RBSP, Exp-Golomb, BitReader / BitWriter)
# ---------------------------------------------------------------------------

def ebsp_to_rbsp(data: bytes) -> bytes:
    out = bytearray()
    zeros = 0
    for b in data:
        if zeros == 2 and b == 3:
            zeros = 0
            continue
        out.append(b)
        zeros = zeros + 1 if b == 0 else 0
    return bytes(out)


def rbsp_to_ebsp(data: bytes) -> bytes:
    out = bytearray()
    zeros = 0
    for b in data:
        if zeros == 2 and b <= 3:
            out.append(3)
            zeros = 0
        out.append(b)
        zeros = zeros + 1 if b == 0 else 0
    return bytes(out)


class BitReader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.total_bits = len(data) * 8
        self.pos = 0

    def bits_left(self) -> int:
        return self.total_bits - self.pos

    def read_bit(self) -> int:
        if self.pos >= self.total_bits:
            raise ValueError("Unexpected end of bitstream")
        b = (self.data[self.pos >> 3] >> (7 - (self.pos & 7))) & 1
        self.pos += 1
        return b

    def read_bits(self, n: int) -> int:
        if n == 0:
            return 0
        if self.pos + n > self.total_bits:
            raise ValueError("Unexpected end of bitstream")
        val = 0
        for _ in range(n):
            val = (val << 1) | ((self.data[self.pos >> 3] >> (7 - (self.pos & 7))) & 1)
            self.pos += 1
        return val

    def read_ue(self) -> int:
        zeros = 0
        while self.read_bit() == 0:
            zeros += 1
            if zeros > 31:
                raise ValueError("Invalid Exp-Golomb code")
        if zeros == 0:
            return 0
        return (1 << zeros) - 1 + self.read_bits(zeros)

    def read_se(self) -> int:
        code = self.read_ue()
        return (code + 1) >> 1 if (code & 1) else -(code >> 1)

    def read_remaining_bits_list(self) -> List[int]:
        out: List[int] = []
        while self.pos < self.total_bits:
            out.append(self.read_bit())
        return out


class BitWriter:
    def __init__(self) -> None:
        self.bits: List[int] = []

    def write_bit(self, b: int) -> None:
        self.bits.append(1 if b else 0)

    def write_bits(self, val: int, n: int) -> None:
        for i in range(n - 1, -1, -1):
            self.bits.append((val >> i) & 1)

    def write_bit_list(self, bits: Sequence[int]) -> None:
        self.bits.extend(bits)

    def write_ue(self, val: int) -> None:
        if val < 0:
            raise ValueError("ue(v) requires non-negative integer")
        v = val + 1
        bl = v.bit_length()
        self.write_bits(0, bl - 1)
        self.write_bits(v, bl)

    def write_se(self, val: int) -> None:
        self.write_ue(2 * val - 1 if val > 0 else -2 * val)

    def write_rbsp_trailing_bits(self) -> None:
        self.write_bit(1)
        while len(self.bits) & 7:
            self.write_bit(0)

    def write_byte_alignment(self) -> None:
        self.write_bit(1)
        while len(self.bits) & 7:
            self.write_bit(0)

    def to_bytes(self) -> bytes:
        pad = (8 - (len(self.bits) & 7)) & 7
        bits = self.bits + [0] * pad
        out = bytearray(len(bits) >> 3)
        for i in range(0, len(bits), 8):
            b = 0
            for j in range(8):
                b = (b << 1) | bits[i + j]
            out[i >> 3] = b
        return bytes(out)


def strip_rbsp_trailing_bits(bits: List[int]) -> List[int]:
    """Remove trailing 1 followed by 0s at end of an RBSP bit list."""
    end = len(bits)
    while end > 0 and bits[end - 1] == 0:
        end -= 1
    if end > 0 and bits[end - 1] == 1:
        end -= 1
    return bits[:end]


# ---------------------------------------------------------------------------
# Aspect ratio tables & scaling geometry solver
# ---------------------------------------------------------------------------

SAR_TABLE: Dict[int, Tuple[int, int]] = {
    1: (1, 1), 2: (12, 11), 3: (10, 11), 4: (16, 11),
    5: (40, 33), 6: (24, 11), 7: (20, 11), 8: (32, 11),
    9: (80, 33), 10: (18, 11), 11: (15, 11), 12: (64, 33),
    13: (160, 99), 14: (4, 3), 15: (3, 2), 16: (2, 1),
}

CANONICAL_ORDER = [576, 720, 480, 1080, 540]
AUTO_SAFETY_LIMIT = 720
# Coefficient rounding can reject bicubic ratios just below 64 (e.g. 63.78).
# Keep a guard band when promising that an added tail preserves a '+' size.
PROTECTED_DOWNSCALE_LIMIT = 63
PRESET_ALIASES: Dict[str, List[int]] = {
    "hq": [576, 720, 1080],
    "enhanced": [480, 576],
}


def parse_presets(spec: str) -> List[int]:
    s = spec.strip().lower()
    if s in PRESET_ALIASES:
        raw = list(PRESET_ALIASES[s])
    else:
        tokens = [t.strip() for t in s.replace(",", "+").split("+") if t.strip()]
        if not tokens:
            raise ValueError("Empty preset specification")
        raw = []
        for tok in tokens:
            if tok in PRESET_ALIASES:
                raw.extend(PRESET_ALIASES[tok])
            else:
                try:
                    val = int(tok)
                except ValueError as exc:
                    raise ValueError(f"Invalid preset token: {tok}") from exc
                if val < 16 or val > 4320:
                    raise ValueError(f"Preset dimension out of range: {val}")
                raw.append(val)

    unique = list(dict.fromkeys(raw))
    order_map = {v: i for i, v in enumerate(CANONICAL_ORDER)}
    return sorted(unique, key=lambda v: (order_map.get(v, len(CANONICAL_ORDER)), v))


@dataclass(frozen=True)
class PresetExpression(Sequence[int]):
    targets: Tuple[int, ...]
    protected: Tuple[int, ...] = ()
    compact: bool = False

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index):
        return self.targets[index]


def parse_preset_expression(spec: str) -> PresetExpression:
    """Keep legacy selections separate; signed expressions request constrained merging."""
    text = spec.strip().lower()
    if not text.startswith(("-", "+")) and ";" not in text:
        return PresetExpression(tuple(parse_presets(text)))

    targets: List[int] = []
    protected: List[int] = []
    for entry in text.split(";"):
        token = entry.strip()
        if len(token) < 2 or token[0] not in "-+":
            raise ValueError("Each expression term needs '-' or '+', separated by ';'")
        value = token[1:].strip()
        if not value or any(c in value for c in "+-,;"):
            raise ValueError(f"Invalid expression term: {token}")
        (targets if token[0] == "-" else protected).extend(parse_presets(value))
    targets = list(dict.fromkeys(targets))
    protected = sorted(set(protected))
    if not targets:
        raise ValueError("Preset expression needs at least one '-' target")
    conflicts = sorted(set(targets).intersection(protected))
    if conflicts:
        raise ValueError("Preset cannot be both target and protected: " + ", ".join(map(str, conflicts)))
    return PresetExpression(tuple(targets), tuple(protected), compact=True)


def ceil_align(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align


def floor_align(val: int, align: int) -> int:
    return (val // align) * align


def compute_sar(orig_w: int, orig_h: int, orig_sar_n: int, orig_sar_d: int,
                target_w: int, target_h: int) -> Tuple[int, int]:
    num = orig_w * orig_sar_n * target_h
    den = orig_h * orig_sar_d * target_w
    g = math.gcd(num, den)
    num //= g
    den //= g
    # Fit into 16-bit Extended_SAR fields while preserving ratio closely
    while num > 65535 or den > 65535:
        scale = max(num, den) / 65535.0
        num = max(1, int(round(num / scale)))
        den = max(1, int(round(den / scale)))
        g = math.gcd(num, den)
        num //= g
        den //= g
    return num, den


@dataclass
class FrameTarget:
    preset: int
    width: int
    height: int
    sar_n: int
    sar_d: int
    covered_presets: Tuple[int, ...] = ()


def solve_frame_dimensions(
    presets: Sequence[int],
    src_w: int,
    src_h: int,
    src_sar_n: int,
    src_sar_d: int,
    align_w: int,
    align_h: int,
    axis: str = "auto",
) -> List[FrameTarget]:
    """
    Compute (W, H) for each preset S so libswscale bicubic hits the 256-coeff
    limit (A/S >= 64) and rejects 2-pass scaling (A*B <= 4*S*T) at target S,
    while allowing larger presets (A/S_hi < 64) and smaller presets via 2-pass
    (A*B > 4*S_lo*T_lo).
    """
    if axis == "auto":
        fixed_is_width = src_w <= src_h
    elif axis == "width":
        fixed_is_width = True
    else:
        fixed_is_width = False

    fixed_src = src_w if fixed_is_width else src_h
    other_src = src_h if fixed_is_width else src_w
    align_a = align_w if fixed_is_width else align_h
    align_b = align_h if fixed_is_width else align_w

    targets: List[FrameTarget] = []
    for S in presets:
        # Match FFmpeg scale=S:-2 rounding
        T = max(2, int(round((S * other_src / fixed_src) / 2.0)) * 2)
        max_area = 4 * S * T

        # 66x exceeds the 64x bicubic filter limit with alignment margin while staying
        # below 64x for the next standard preset step (e.g. 66*576/720 = 52.8, 66*480/576 = 55.0).
        A = ceil_align(66 * S, align_a)
        B = floor_align(max_area // A, align_b)

        if B < align_b:
            # Extremely narrow aspect ratio: tighten A down to 65x to keep A*B <= 4*S*T
            A = ceil_align(65 * S, align_a)
            B = max(align_b, floor_align(max_area // A, align_b))

        w, h = (A, B) if fixed_is_width else (B, A)
        sar_n, sar_d = compute_sar(src_w, src_h, src_sar_n, src_sar_d, w, h)
        targets.append(FrameTarget(preset=S, width=w, height=h, sar_n=sar_n, sar_d=sar_d))
    return targets


def plan_frame_dimensions(
    presets: Sequence[int],
    src_w: int,
    src_h: int,
    src_sar_n: int,
    src_sar_d: int,
    align_w: int,
    align_h: int,
    axis: str = "auto",
    disable_auto_safety: bool = False,
) -> List[FrameTarget]:
    """Minimize signed-expression tails under the existing scaler geometry model.

    Protected dimensions constrain all generated tails, including singletons.
    They describe fixed-axis output sizes, not individual preset labels after
    the automatic 720 cap. Original samples are outside this planning contract.
    """
    requested = list(presets)
    effective = ([min(p, AUTO_SAFETY_LIMIT) for p in requested]
                 if auto_safety_required(presets, disable_auto_safety, src_w, src_h, axis) else requested)
    expression = presets if isinstance(presets, PresetExpression) else None
    if expression is None or not expression.compact:
        # Equal dimensions also mean equal SAR here. Retain the first occurrence
        # so ordinary selections keep their established ordering and geometry.
        unique: Dict[Tuple[int, int, int, int], FrameTarget] = {}
        solved = solve_frame_dimensions(effective, src_w, src_h, src_sar_n, src_sar_d,
                                        align_w, align_h, axis)
        for target, label in zip(solved, requested):
            key = (target.width, target.height, target.sar_n, target.sar_d)
            if key in unique:
                if label not in unique[key].covered_presets:
                    unique[key].covered_presets += (label,)
            else:
                target.preset = label
                target.covered_presets = (label,)
                unique[key] = target
        return list(unique.values())

    labels: Dict[int, List[int]] = {}
    for value, label in zip(effective, requested):
        labels.setdefault(value, []).append(label)
    values = sorted(labels)
    protected = expression.protected
    conflicts = sorted(set(values).intersection(protected))
    if conflicts:
        raise ValueError("Protected size conflicts with an effective target after the 720 cap: "
                         + ", ".join(map(str, conflicts)))
    fixed_is_width = (src_w <= src_h) if axis == "auto" else axis == "width"
    fixed_src, other_src = (src_w, src_h) if fixed_is_width else (src_h, src_w)
    align_a, align_b = (align_w, align_h) if fixed_is_width else (align_h, align_w)

    def output_area(side: int) -> int:
        other = max(2, int(round((side * other_src / fixed_src) / 2.0)) * 2)
        return side * other

    protected_areas = [4 * output_area(p) for p in protected]
    # A signed plan never needs a longer side than the largest selected legacy
    # geometry (720 after capping). Smaller groups may use that existing budget
    # to preserve '+' sizes that rounding would otherwise accidentally cover.
    longest_a = ceil_align(66 * values[-1], align_a)

    def candidate(low: int, high: int) -> Optional[FrameTarget]:
        max_area = 4 * output_area(low)
        below = bisect_left(protected, low)
        min_area = protected_areas[below - 1] if below else 0
        above = bisect_right(protected, high)
        max_a = min(longest_a, floor_align(max_area // align_b, align_a))
        if above < len(protected):
            max_a = min(max_a, floor_align(PROTECTED_DOWNSCALE_LIMIT * protected[above] - 1,
                                          align_a))
        min_a = ceil_align(65 * high, align_a)

        def at(a: int) -> Optional[FrameTarget]:
            if not min_a <= a <= max_a:
                return None
            b = floor_align(max_area // a, align_b)
            if b < align_b or a * b <= min_area:
                return None
            w, h = (a, b) if fixed_is_width else (b, a)
            sn, sd = compute_sar(src_w, src_h, src_sar_n, src_sar_d, w, h)
            return FrameTarget(high, w, h, sn, sd)

        preferred = ceil_align(66 * high, align_a)
        for a in (preferred, min_a):
            result = at(a)
            if result is not None:
                return result
        if min_area:
            for a in range(min_a + align_a, max_a + 1, align_a):
                result = at(a)
                if result is not None:
                    return result
        return None

    # A tail covers an interval of fixed-axis sizes. Dynamic programming finds
    # the fewest contiguous groups among feasible aligned geometries in budget;
    # alignment can make greedy grouping miss a feasible larger interval.
    count = len(values)
    costs = [count + 1] * count + [0]
    choices: Dict[int, Tuple[int, FrameTarget]] = {}
    for start in range(count - 1, -1, -1):
        barrier = bisect_right(protected, values[start])
        stop = bisect_left(values, protected[barrier]) if barrier < len(protected) else count
        for end in range(stop - 1, start - 1, -1):
            if 1 + costs[end + 1] >= costs[start]:
                continue
            target = candidate(values[start], values[end])
            if target is not None:
                costs[start] = 1 + costs[end + 1]
                choices[start] = (end + 1, target)
    if count and 0 not in choices:
        raise ValueError("Cannot satisfy preset expression with the available aligned geometries; "
                         "adjust '-' targets or '+' protected sizes")
    targets = []
    start = 0
    while start < count:
        stop, target = choices[start]
        covered = tuple(label for value in values[start:stop] for label in labels[value])
        target.preset = covered[0]
        target.covered_presets = covered
        targets.append(target)
        start = stop
    return targets


# ---------------------------------------------------------------------------
# HEVC (H.265) SPS / PPS / IDR Slice parser & rewriter
# ---------------------------------------------------------------------------

@dataclass
class HevcSpsInfo:
    raw_nal: bytes
    nal_header: bytes
    vps_id: int
    width: int
    height: int
    display_width: int
    display_height: int
    sar_n: int
    sar_d: int
    chroma_format_idc: int
    separate_colour_plane_flag: int
    min_cb_size: int
    bit_depth_luma: int
    bit_depth_chroma: int
    sao_enabled: int


def _skip_hevc_ptl(br: BitReader, profile_present: bool, max_sub_layers_minus1: int) -> None:
    if profile_present:
        br.read_bits(2)   # general_profile_space
        br.read_bit()     # general_tier_flag
        br.read_bits(5)   # general_profile_idc
        br.read_bits(32)  # general_profile_compatibility_flag
        br.read_bits(48)  # general_constraint_indicator_flags
    br.read_bits(8)       # general_level_idc
    sub_prof = [br.read_bit() for _ in range(max_sub_layers_minus1)]
    sub_lvl = [br.read_bit() for _ in range(max_sub_layers_minus1)]
    if max_sub_layers_minus1 > 0:
        for _ in range(max_sub_layers_minus1, 8):
            br.read_bits(2)
    for i in range(max_sub_layers_minus1):
        if sub_prof[i]:
            br.read_bits(88)
        if sub_lvl[i]:
            br.read_bits(8)


def _skip_hevc_scaling_list(br: BitReader) -> None:
    for size_id in range(4):
        step = 3 if size_id == 3 else 1
        for matrix_id in range(0, 6, step):
            pred_mode = br.read_bit()
            if not pred_mode:
                br.read_ue()
            else:
                coef_num = min(64, 1 << (4 + (size_id << 1)))
                if size_id > 1:
                    br.read_se()
                for _ in range(coef_num):
                    br.read_se()


def _skip_hevc_st_rps(br: BitReader, st_idx: int, num_st_rps: int, rps_sizes: List[int]) -> None:
    inter_ref = br.read_bit() if st_idx != 0 else 0
    if inter_ref:
        delta_idx_minus1 = br.read_ue() if st_idx == num_st_rps else 0
        br.read_bit()  # delta_rps_sign
        br.read_ue()   # abs_delta_rps_minus1
        ref_idx = st_idx - (delta_idx_minus1 + 1)
        num_delta_pocs = rps_sizes[ref_idx]
        count = 0
        for _ in range(num_delta_pocs + 1):
            used = br.read_bit()
            if used:
                count += 1
            else:
                if br.read_bit():
                    count += 1
        rps_sizes.append(count)
    else:
        num_neg = br.read_ue()
        num_pos = br.read_ue()
        for _ in range(num_neg):
            br.read_ue()
            br.read_bit()
        for _ in range(num_pos):
            br.read_ue()
            br.read_bit()
        rps_sizes.append(num_neg + num_pos)


def _copy_bits_range(br: BitReader, start_pos: int, end_pos: int) -> List[int]:
    saved = br.pos
    br.pos = start_pos
    out = [br.read_bit() for _ in range(end_pos - start_pos)]
    br.pos = saved
    return out


def parse_and_rewrite_hevc_sps(
    sps_nal: bytes,
    new_sps_id: Optional[int] = None,
    new_width: Optional[int] = None,
    new_height: Optional[int] = None,
    enable_sar: bool = False,
    sar_n: int = 1,
    sar_d: int = 1,
    new_display_width: Optional[int] = None,
    new_display_height: Optional[int] = None,
) -> Tuple[HevcSpsInfo, Optional[bytes]]:
    if len(sps_nal) < 3:
        raise ValueError("Truncated HEVC SPS NAL")
    nal_hdr = sps_nal[:2]
    rbsp = ebsp_to_rbsp(sps_nal[2:])
    br = BitReader(rbsp)

    p0 = br.pos
    vps_id = br.read_bits(4)
    max_sub_layers_minus1 = br.read_bits(3)
    br.read_bit()  # sps_temporal_id_nesting_flag
    _skip_hevc_ptl(br, True, max_sub_layers_minus1)
    p_before_sps_id = br.pos
    _orig_sps_id = br.read_ue()
    p_after_sps_id = br.pos

    chroma_format_idc = br.read_ue()
    separate_colour_plane_flag = br.read_bit() if chroma_format_idc == 3 else 0
    p_before_dims = br.pos
    width = br.read_ue()
    height = br.read_ue()
    conf_win = br.read_bit()
    crop_l = crop_r = crop_t = crop_b = 0
    if conf_win:
        crop_l = br.read_ue()
        crop_r = br.read_ue()
        crop_t = br.read_ue()
        crop_b = br.read_ue()
    p_after_dims = br.pos

    chroma_array_type = 0 if separate_colour_plane_flag else chroma_format_idc
    sub_w = 2 if chroma_array_type in (1, 2) else 1
    sub_h = 2 if chroma_array_type == 1 else 1
    disp_w = width - sub_w * (crop_l + crop_r)
    disp_h = height - sub_h * (crop_t + crop_b)

    bit_depth_luma = br.read_ue() + 8
    bit_depth_chroma = br.read_ue() + 8
    log2_max_poc_lsb_minus4 = br.read_ue()
    ordering_flag = br.read_bit()
    start_layer = 0 if ordering_flag else max_sub_layers_minus1
    for _ in range(start_layer, max_sub_layers_minus1 + 1):
        br.read_ue()
        br.read_ue()
        br.read_ue()

    log2_min_cb_minus3 = br.read_ue()
    min_cb_size = 1 << (log2_min_cb_minus3 + 3)
    br.read_ue()  # log2_diff_max_min_luma_coding_block_size
    br.read_ue()  # log2_min_luma_transform_block_size_minus2
    br.read_ue()  # log2_diff_max_min_luma_transform_block_size
    br.read_ue()  # max_transform_hierarchy_depth_inter
    br.read_ue()  # max_transform_hierarchy_depth_intra

    if br.read_bit():  # scaling_list_enabled_flag
        if br.read_bit():  # sps_scaling_list_data_present_flag
            _skip_hevc_scaling_list(br)

    br.read_bit()  # amp_enabled_flag
    sao_enabled = br.read_bit()
    if br.read_bit():  # pcm_enabled_flag
        br.read_bits(4)
        br.read_bits(4)
        br.read_ue()
        br.read_ue()
        br.read_bit()

    num_st_rps = br.read_ue()
    rps_sizes: List[int] = []
    for i in range(num_st_rps):
        _skip_hevc_st_rps(br, i, num_st_rps, rps_sizes)

    if br.read_bit():  # long_term_ref_pics_present_flag
        num_lt = br.read_ue()
        for _ in range(num_lt):
            br.read_bits(log2_max_poc_lsb_minus4 + 4)
            br.read_bit()

    br.read_bit()  # sps_temporal_mvp_enabled_flag
    br.read_bit()  # strong_intra_smoothing_enabled_flag

    p_before_vui = br.pos
    vui_present = br.read_bit()
    orig_sar_n, orig_sar_d = 1, 1
    p_after_sar_in_vui = br.pos
    if vui_present:
        ar_present = br.read_bit()
        if ar_present:
            ar_idc = br.read_bits(8)
            if ar_idc == 255:
                orig_sar_n = br.read_bits(16) or 1
                orig_sar_d = br.read_bits(16) or 1
            elif ar_idc in SAR_TABLE:
                orig_sar_n, orig_sar_d = SAR_TABLE[ar_idc]
        p_after_sar_in_vui = br.pos

    info = HevcSpsInfo(
        raw_nal=sps_nal,
        nal_header=nal_hdr,
        vps_id=vps_id,
        width=width,
        height=height,
        display_width=disp_w,
        display_height=disp_h,
        sar_n=orig_sar_n,
        sar_d=orig_sar_d,
        chroma_format_idc=chroma_format_idc,
        separate_colour_plane_flag=separate_colour_plane_flag,
        min_cb_size=min_cb_size,
        bit_depth_luma=bit_depth_luma,
        bit_depth_chroma=bit_depth_chroma,
        sao_enabled=sao_enabled,
    )

    if new_sps_id is None and new_display_width is None:
        return info, None

    bw = BitWriter()
    bw.write_bit_list(_copy_bits_range(br, p0, p_before_sps_id))
    bw.write_ue(_orig_sps_id if new_sps_id is None else new_sps_id)
    bw.write_bit_list(_copy_bits_range(br, p_after_sps_id, p_before_dims))
    bw.write_ue(new_width if new_width is not None else width)
    bw.write_ue(new_height if new_height is not None else height)
    if new_display_width is not None:
        if new_display_height is None or not (0 < new_display_width <= width and 0 < new_display_height <= height):
            raise ValueError("Invalid HEVC initialization display size")
        crop_x, rem_x = divmod(width - new_display_width, sub_w)
        crop_y, rem_y = divmod(height - new_display_height, sub_h)
        if rem_x or rem_y:
            raise ValueError("HEVC display size does not match chroma alignment")
        bw.write_bit(1)
        for value in (0, crop_x, 0, crop_y):
            bw.write_ue(value)
    else:
        bw.write_bit(0)  # conformance_window_flag = 0
    bw.write_bit_list(_copy_bits_range(br, p_after_dims, p_before_vui))

    if vui_present:
        bw.write_bit(1)
        if enable_sar:
            bw.write_bit(1)      # aspect_ratio_info_present_flag
            bw.write_bits(255, 8)
            bw.write_bits(sar_n, 16)
            bw.write_bits(sar_d, 16)
        else:
            bw.write_bit(0)      # aspect_ratio_info_present_flag = 0
        tail = strip_rbsp_trailing_bits(_copy_bits_range(br, p_after_sar_in_vui, br.total_bits))
        bw.write_bit_list(tail)
    else:
        if enable_sar:
            bw.write_bit(1)      # vui_parameters_present_flag
            bw.write_bit(1)      # aspect_ratio_info_present_flag
            bw.write_bits(255, 8)
            bw.write_bits(sar_n, 16)
            bw.write_bits(sar_d, 16)
            # Remaining VUI presence flags all 0 (overscan, video_signal, chroma_loc,
            # neutral_chroma, field_seq, frame_field_info, default_disp_win, timing, bitstream_restriction)
            bw.write_bits(0, 9)
        else:
            bw.write_bit(0)
        # Copy sps_extension_present_flag and any extension bits
        tail = strip_rbsp_trailing_bits(_copy_bits_range(br, p_before_vui + 1, br.total_bits))
        bw.write_bit_list(tail)

    bw.write_rbsp_trailing_bits()
    return info, nal_hdr + rbsp_to_ebsp(bw.to_bytes())


def build_hevc_pps(pps_id: int, sps_id: int) -> bytes:
    """Build a minimal HEVC PPS referencing sps_id with tiling/SAO/loop-filter overrides disabled."""
    bw = BitWriter()
    bw.write_ue(pps_id)
    bw.write_ue(sps_id)
    bw.write_bit(0)       # dependent_slice_segments_enabled_flag
    bw.write_bit(0)       # output_flag_present_flag
    bw.write_bits(0, 3)   # num_extra_slice_header_bits
    bw.write_bit(0)       # sign_data_hiding_enabled_flag
    bw.write_bit(0)       # cabac_init_present_flag
    bw.write_ue(0)        # num_ref_idx_l0_default_active_minus1
    bw.write_ue(0)        # num_ref_idx_l1_default_active_minus1
    bw.write_se(0)        # init_qp_minus26
    bw.write_bit(0)       # constrained_intra_pred_flag
    bw.write_bit(0)       # transform_skip_enabled_flag
    bw.write_bit(0)       # cu_qp_delta_enabled_flag
    bw.write_se(0)        # pps_cb_qp_offset
    bw.write_se(0)        # pps_cr_qp_offset
    bw.write_bit(0)       # pps_slice_chroma_qp_offsets_present_flag
    bw.write_bit(0)       # weighted_pred_flag
    bw.write_bit(0)       # weighted_bipred_flag
    bw.write_bit(0)       # transquant_bypass_enabled_flag
    bw.write_bit(0)       # tiles_enabled_flag
    bw.write_bit(0)       # entropy_coding_sync_enabled_flag
    bw.write_bit(0)       # pps_loop_filter_across_slices_enabled_flag
    bw.write_bit(0)       # deblocking_filter_control_present_flag
    bw.write_bit(0)       # pps_scaling_list_data_present_flag
    bw.write_bit(0)       # lists_modification_present_flag
    bw.write_ue(0)        # log2_parallel_merge_level_minus2
    bw.write_bit(0)       # slice_segment_header_extension_present_flag
    bw.write_bit(0)       # pps_extension_present_flag
    bw.write_rbsp_trailing_bits()
    # NAL type 34 (PPS_NUT), nuh_layer_id=0, nuh_temporal_id_plus1=1 -> 0x44 0x01
    return b"\x44\x01" + rbsp_to_ebsp(bw.to_bytes())


def build_hevc_idr_slice(sps_info: HevcSpsInfo, pps_id: int) -> bytes:
    """Build a minimal HEVC IDR_N_LP slice referencing pps_id."""
    bw = BitWriter()
    bw.write_bit(1)       # first_slice_segment_in_pic_flag
    bw.write_bit(0)       # no_output_of_prior_pics_flag
    bw.write_ue(pps_id)   # slice_pic_parameter_set_id
    bw.write_ue(2)        # slice_type = I
    if sps_info.separate_colour_plane_flag:
        bw.write_bits(0, 2)
    if sps_info.sao_enabled:
        bw.write_bit(0)   # slice_sao_luma_flag
        if sps_info.chroma_format_idc != 0:
            bw.write_bit(0)  # slice_sao_chroma_flag
    bw.write_se(0)        # slice_qp_delta
    bw.write_byte_alignment()
    # Minimal CABAC payload terminating immediately; decoder outputs full SPS raster
    rbsp = bw.to_bytes() + b"\x00\x00\x00\x80"
    # NAL type 20 (IDR_N_LP), nuh_layer_id=0, nuh_temporal_id_plus1=1 -> 0x28 0x01
    return b"\x28\x01" + rbsp_to_ebsp(rbsp)


# ---------------------------------------------------------------------------
# H.264 (AVC) SPS / PPS / IDR Slice parser & rewriter
# ---------------------------------------------------------------------------

@dataclass
class H264SpsInfo:
    raw_nal: bytes
    nal_header: int
    profile_idc: int
    width: int
    height: int
    display_width: int
    display_height: int
    sar_n: int
    sar_d: int
    chroma_format_idc: int
    separate_colour_plane_flag: int
    log2_max_frame_num_minus4: int
    pic_order_cnt_type: int
    log2_max_pic_order_cnt_lsb_minus4: int
    frame_mbs_only_flag: int


HIGH_PROFILES = {100, 110, 122, 244, 44, 83, 86, 118, 128, 138, 139, 134, 135}


def _skip_h264_scaling_list(br: BitReader, size: int) -> None:
    last_scale = 8
    next_scale = 8
    for _ in range(size):
        if next_scale != 0:
            delta = br.read_se()
            next_scale = (last_scale + delta + 256) % 256
        last_scale = last_scale if next_scale == 0 else next_scale


def _h264_vui_reorder_tail(br: BitReader, start: int, minimum: int, max_refs: int) -> List[int]:
    """Preserve the VUI after SAR, raising only its DPB/reordering bounds."""
    br.pos = start
    if br.read_bit():  # overscan_info_present_flag
        br.read_bit()
    if br.read_bit():  # video_signal_type_present_flag
        br.read_bits(4)
        if br.read_bit():
            br.read_bits(24)
    if br.read_bit():  # chroma_loc_info_present_flag
        br.read_ue()
        br.read_ue()
    if br.read_bit():  # timing_info_present_flag
        br.read_bits(65)
    hrd_present = False
    for _ in range(2):  # nal_hrd_parameters, vcl_hrd_parameters
        if br.read_bit():
            hrd_present = True
            cpb_count = br.read_ue() + 1
            if cpb_count > 32:
                raise ValueError("Invalid AVC HRD CPB count")
            br.read_bits(8)
            for _ in range(cpb_count):
                br.read_ue()
                br.read_ue()
                br.read_bit()
            br.read_bits(20)
    if hrd_present:
        br.read_bit()  # low_delay_hrd_flag
    br.read_bit()  # pic_struct_present_flag
    restriction_start = br.pos
    restricted = br.read_bit()
    if restricted:
        motion = br.read_bit()
        limits = [br.read_ue() for _ in range(4)]
        reorder, buffering = br.read_ue(), br.read_ue()
    else:
        motion, limits, reorder, buffering = 1, [2, 1, 16, 16], 0, max_refs
    remaining = strip_rbsp_trailing_bits(br.read_remaining_bits_list())
    bw = BitWriter()
    bw.write_bit_list(_copy_bits_range(br, start, restriction_start))
    bw.write_bit(1)
    bw.write_bit(motion)
    for value in limits:
        bw.write_ue(value)
    bw.write_ue(max(reorder, minimum))
    bw.write_ue(max(buffering, reorder, minimum, max_refs))
    bw.write_bit_list(remaining)
    return bw.bits


def parse_and_rewrite_h264_sps(
    sps_nal: bytes,
    new_sps_id: Optional[int] = None,
    new_width: Optional[int] = None,
    new_height: Optional[int] = None,
    enable_sar: bool = False,
    sar_n: int = 1,
    sar_d: int = 1,
    new_display_width: Optional[int] = None,
    new_display_height: Optional[int] = None,
    min_num_reorder_frames: Optional[int] = None,
) -> Tuple[H264SpsInfo, Optional[bytes]]:
    if len(sps_nal) < 4:
        raise ValueError("Truncated H.264 SPS NAL")
    nal_hdr = sps_nal[0]
    rbsp = ebsp_to_rbsp(sps_nal[1:])
    br = BitReader(rbsp)

    p0 = br.pos
    profile_idc = br.read_bits(8)
    br.read_bits(8)   # constraint flags
    br.read_bits(8)   # level_idc
    p_before_sps_id = br.pos
    _orig_sps_id = br.read_ue()
    p_after_sps_id = br.pos

    chroma_format_idc = 1
    separate_colour_plane_flag = 0
    if profile_idc in HIGH_PROFILES:
        chroma_format_idc = br.read_ue()
        if chroma_format_idc == 3:
            separate_colour_plane_flag = br.read_bit()
        br.read_ue()  # bit_depth_luma_minus8
        br.read_ue()  # bit_depth_chroma_minus8
        br.read_bit() # qpprime_y_zero_transform_bypass_flag
        if br.read_bit():  # seq_scaling_matrix_present_flag
            cnt = 8 if chroma_format_idc != 3 else 12
            for i in range(cnt):
                if br.read_bit():
                    _skip_h264_scaling_list(br, 16 if i < 6 else 64)

    log2_max_frame_num_minus4 = br.read_ue()
    pic_order_cnt_type = br.read_ue()
    log2_max_poc_lsb_minus4 = 0
    if pic_order_cnt_type == 0:
        log2_max_poc_lsb_minus4 = br.read_ue()
    elif pic_order_cnt_type == 1:
        br.read_bit()
        br.read_se()
        br.read_se()
        n_ref = br.read_ue()
        for _ in range(n_ref):
            br.read_se()

    max_num_ref_frames = br.read_ue()
    br.read_bit() # gaps_in_frame_num_value_allowed_flag

    p_before_dims = br.pos
    pic_w_mbs_m1 = br.read_ue()
    pic_h_map_m1 = br.read_ue()
    p_after_dims = br.pos

    frame_mbs_only = br.read_bit()
    if not frame_mbs_only:
        br.read_bit()  # mb_adaptive_frame_field_flag
    br.read_bit()      # direct_8x8_inference_flag

    p_before_crop = br.pos
    crop_flag = br.read_bit()
    crop_l = crop_r = crop_t = crop_b = 0
    if crop_flag:
        crop_l = br.read_ue()
        crop_r = br.read_ue()
        crop_t = br.read_ue()
        crop_b = br.read_ue()
    p_after_crop = br.pos

    width = (pic_w_mbs_m1 + 1) * 16
    height = (2 - frame_mbs_only) * (pic_h_map_m1 + 1) * 16
    if separate_colour_plane_flag or chroma_format_idc == 0:
        crop_unit_x = 1
        crop_unit_y = 2 - frame_mbs_only
    else:
        sub_w = 2 if chroma_format_idc in (1, 2) else 1
        sub_h = 2 if chroma_format_idc == 1 else 1
        crop_unit_x = sub_w
        crop_unit_y = sub_h * (2 - frame_mbs_only)
    disp_w = width - crop_unit_x * (crop_l + crop_r)
    disp_h = height - crop_unit_y * (crop_t + crop_b)

    p_before_vui = br.pos
    vui_present = br.read_bit()
    orig_sar_n, orig_sar_d = 1, 1
    p_after_sar_in_vui = br.pos
    if vui_present:
        ar_present = br.read_bit()
        if ar_present:
            ar_idc = br.read_bits(8)
            if ar_idc == 255:
                orig_sar_n = br.read_bits(16) or 1
                orig_sar_d = br.read_bits(16) or 1
            elif ar_idc in SAR_TABLE:
                orig_sar_n, orig_sar_d = SAR_TABLE[ar_idc]
        p_after_sar_in_vui = br.pos

    info = H264SpsInfo(
        raw_nal=sps_nal,
        nal_header=nal_hdr,
        profile_idc=profile_idc,
        width=width,
        height=height,
        display_width=disp_w,
        display_height=disp_h,
        sar_n=orig_sar_n,
        sar_d=orig_sar_d,
        chroma_format_idc=chroma_format_idc,
        separate_colour_plane_flag=separate_colour_plane_flag,
        log2_max_frame_num_minus4=log2_max_frame_num_minus4,
        pic_order_cnt_type=pic_order_cnt_type,
        log2_max_pic_order_cnt_lsb_minus4=log2_max_poc_lsb_minus4,
        frame_mbs_only_flag=frame_mbs_only,
    )

    if new_sps_id is None and new_display_width is None and min_num_reorder_frames is None:
        return info, None

    bw = BitWriter()
    bw.write_bit_list(_copy_bits_range(br, p0, p_before_sps_id))
    bw.write_ue(_orig_sps_id if new_sps_id is None else new_sps_id)
    bw.write_bit_list(_copy_bits_range(br, p_after_sps_id, p_before_dims))
    tw = new_width if new_width is not None else width
    th = new_height if new_height is not None else height
    unit_h = 16 * (2 - frame_mbs_only)
    bw.write_ue((tw // 16) - 1)
    bw.write_ue((th // unit_h) - 1)
    bw.write_bit_list(_copy_bits_range(br, p_after_dims, p_before_crop))
    if new_display_width is not None:
        if new_display_height is None or not (0 < new_display_width <= width and 0 < new_display_height <= height):
            raise ValueError("Invalid AVC initialization display size")
        crop_x, rem_x = divmod(width - new_display_width, crop_unit_x)
        crop_y, rem_y = divmod(height - new_display_height, crop_unit_y)
        if rem_x or rem_y:
            raise ValueError("AVC display size does not match chroma alignment")
        bw.write_bit(1)
        for value in (0, crop_x, 0, crop_y):
            bw.write_ue(value)
    else:
        bw.write_bit(0)  # frame_cropping_flag = 0
    bw.write_bit_list(_copy_bits_range(br, p_after_crop, p_before_vui))

    if vui_present:
        bw.write_bit(1)
        if enable_sar:
            bw.write_bit(1)
            bw.write_bits(255, 8)
            bw.write_bits(sar_n, 16)
            bw.write_bits(sar_d, 16)
        else:
            bw.write_bit(0)
        tail = (_h264_vui_reorder_tail(br, p_after_sar_in_vui, min_num_reorder_frames, max_num_ref_frames)
                if min_num_reorder_frames is not None else
                strip_rbsp_trailing_bits(_copy_bits_range(br, p_after_sar_in_vui, br.total_bits)))
        bw.write_bit_list(tail)
    else:
        if enable_sar or min_num_reorder_frames is not None:
            bw.write_bit(1)      # vui_parameters_present_flag
            bw.write_bit(enable_sar)  # aspect_ratio_info_present_flag
            if enable_sar:
                bw.write_bits(255, 8)
                bw.write_bits(sar_n, 16)
                bw.write_bits(sar_d, 16)
            # overscan, video_signal, chroma_loc, timing, nal_hrd, vcl_hrd, pic_struct, bitstream_restriction
            bw.write_bits(0, 7)
            bw.write_bit(min_num_reorder_frames is not None)
            if min_num_reorder_frames is not None:
                bw.write_bit(1)
                for value in (2, 1, 16, 16, min_num_reorder_frames,
                              max(max_num_ref_frames, min_num_reorder_frames)):
                    bw.write_ue(value)
        else:
            bw.write_bit(0)

    bw.write_rbsp_trailing_bits()
    return info, bytes([nal_hdr]) + rbsp_to_ebsp(bw.to_bytes())


def build_h264_pps(pps_id: int, sps_id: int) -> bytes:
    """Build a minimal CAVLC H.264 PPS referencing sps_id."""
    bw = BitWriter()
    bw.write_ue(pps_id)
    bw.write_ue(sps_id)
    bw.write_bit(0)   # entropy_coding_mode_flag = 0 (CAVLC)
    bw.write_bit(0)   # bottom_field_pic_order_in_frame_present_flag
    bw.write_ue(0)    # num_slice_groups_minus1
    bw.write_ue(0)    # num_ref_idx_l0_default_active_minus1
    bw.write_ue(0)    # num_ref_idx_l1_default_active_minus1
    bw.write_bit(0)   # weighted_pred_flag
    bw.write_bits(0, 2)  # weighted_bipred_idc
    bw.write_se(0)    # pic_init_qp_minus26
    bw.write_se(0)    # pic_init_qs_minus26
    bw.write_se(0)    # chroma_qp_index_offset
    bw.write_bit(0)   # deblocking_filter_control_present_flag
    bw.write_bit(0)   # constrained_intra_pred_flag
    bw.write_bit(0)   # redundant_pic_cnt_present_flag
    bw.write_rbsp_trailing_bits()
    return b"\x68" + rbsp_to_ebsp(bw.to_bytes())


def build_h264_idr_slice(sps_info: H264SpsInfo, pps_id: int, idr_pic_id: int) -> bytes:
    """Build a minimal CAVLC H.264 IDR slice referencing pps_id."""
    bw = BitWriter()
    bw.write_ue(0)        # first_mb_in_slice
    bw.write_ue(7)        # slice_type = I (all slices I)
    bw.write_ue(pps_id)
    if sps_info.separate_colour_plane_flag:
        bw.write_bits(0, 2)
    bw.write_bits(0, sps_info.log2_max_frame_num_minus4 + 4)
    if not sps_info.frame_mbs_only_flag:
        bw.write_bit(0)   # field_pic_flag = 0 (frame)
    bw.write_ue(idr_pic_id & 0xFFFF)
    if sps_info.pic_order_cnt_type == 0:
        bw.write_bits(0, sps_info.log2_max_pic_order_cnt_lsb_minus4 + 4)
    # dec_ref_pic_marking for IDR
    bw.write_bit(0)       # no_output_of_prior_pics_flag
    bw.write_bit(0)       # long_term_reference_flag
    bw.write_se(0)        # slice_qp_delta
    # One minimal I_16x16_2_0_0 macroblock (DC prediction, CBP=0)
    bw.write_ue(3)
    if sps_info.chroma_format_idc in (1, 2):
        bw.write_ue(0)    # intra_chroma_pred_mode
    bw.write_se(0)        # mb_qp_delta
    bw.write_bit(1)       # Intra16x16DCLevel CAVLC (nC=0, TotalCoeff=0)
    bw.write_rbsp_trailing_bits()
    return b"\x65" + rbsp_to_ebsp(bw.to_bytes())


# ---------------------------------------------------------------------------
# Annex-B / Length-Prefixed NAL helpers & Decoder Configuration Records
# ---------------------------------------------------------------------------

def split_annexb_nals(data: bytes) -> List[bytes]:
    nals: List[bytes] = []
    n = len(data)
    i = 0
    starts: List[Tuple[int, int]] = []
    while i < n - 2:
        if data[i] == 0 and data[i + 1] == 0:
            if data[i + 2] == 1:
                starts.append((i, i + 3))
                i += 3
                continue
            if i + 3 < n and data[i + 2] == 0 and data[i + 3] == 1:
                starts.append((i, i + 4))
                i += 4
                continue
        i += 1
    for idx, (_, payload_start) in enumerate(starts):
        end = starts[idx + 1][0] if idx + 1 < len(starts) else n
        while end > payload_start and data[end - 1] == 0:
            end -= 1
        if end > payload_start:
            nals.append(data[payload_start:end])
    return nals


def pack_annexb(nals: Sequence[bytes]) -> bytes:
    return b"".join(b"\x00\x00\x00\x01" + nal for nal in nals)


def pack_length_prefixed(nals: Sequence[bytes], nal_len_size: int) -> bytes:
    fmt = {1: ">B", 2: ">H", 4: ">I"}.get(nal_len_size)
    if fmt is None:
        if nal_len_size == 3:
            return b"".join(len(nal).to_bytes(3, "big") + nal for nal in nals)
        raise ValueError(f"Unsupported NAL length size: {nal_len_size}")
    max_val = (1 << (nal_len_size * 8)) - 1
    parts = []
    for nal in nals:
        if len(nal) > max_val:
            raise ValueError(f"NAL unit size {len(nal)} exceeds {nal_len_size}-byte length prefix limit ({max_val})")
        parts.append(struct.pack(fmt, len(nal)) + nal)
    return b"".join(parts)


def parse_avcc(data: bytes) -> Tuple[int, List[bytes], List[bytes]]:
    if len(data) < 7 or data[0] != 1:
        raise ValueError("Invalid avcC configuration record")
    nal_len_size = (data[4] & 0x03) + 1
    num_sps = data[5] & 0x1F
    off = 6
    sps_list: List[bytes] = []
    for _ in range(num_sps):
        if off + 2 > len(data):
            raise ValueError("Truncated avcC SPS entry")
        sz = struct.unpack_from(">H", data, off)[0]
        off += 2
        sps_list.append(data[off:off + sz])
        off += sz
    if off >= len(data):
        return nal_len_size, sps_list, []
    num_pps = data[off]
    off += 1
    pps_list: List[bytes] = []
    for _ in range(num_pps):
        if off + 2 > len(data):
            raise ValueError("Truncated avcC PPS entry")
        sz = struct.unpack_from(">H", data, off)[0]
        off += 2
        pps_list.append(data[off:off + sz])
        off += sz
    return nal_len_size, sps_list, pps_list


def parse_hvcc(data: bytes) -> Tuple[int, List[bytes], List[bytes], List[bytes]]:
    if len(data) < 23:
        raise ValueError("Invalid hvcC configuration record")
    nal_len_size = (data[21] & 0x03) + 1
    num_arrays = data[22]
    off = 23
    vps_list: List[bytes] = []
    sps_list: List[bytes] = []
    pps_list: List[bytes] = []
    for _ in range(num_arrays):
        if off + 3 > len(data):
            break
        nal_type = data[off] & 0x3F
        num_nals = struct.unpack_from(">H", data, off + 1)[0]
        off += 3
        for _ in range(num_nals):
            if off + 2 > len(data):
                break
            sz = struct.unpack_from(">H", data, off)[0]
            off += 2
            nal = data[off:off + sz]
            off += sz
            if nal_type == 32:
                vps_list.append(nal)
            elif nal_type == 33:
                sps_list.append(nal)
            elif nal_type == 34:
                pps_list.append(nal)
    return nal_len_size, vps_list, sps_list, pps_list


def patch_avcc_length_size(data: bytes, length_size_minus_one: int) -> bytes:
    buf = bytearray(data)
    buf[4] = (buf[4] & 0xFC) | (length_size_minus_one & 0x03)
    return bytes(buf)


def patch_hvcc_length_size(data: bytes, length_size_minus_one: int) -> bytes:
    buf = bytearray(data)
    buf[21] = (buf[21] & 0xFC) | (length_size_minus_one & 0x03)
    return bytes(buf)


# ---------------------------------------------------------------------------
# Appended Frame Builder (Codec-agnostic dispatcher)
# ---------------------------------------------------------------------------

def auto_safety_required(presets: Sequence[int] = (), disabled: bool = False,
                         src_w: int = 0, src_h: int = 0, axis: str = "auto") -> bool:
    fixed_width = axis == "width" or (axis == "auto" and src_w <= src_h)
    source_side = src_w if fixed_width else src_h
    return not disabled and (source_side > AUTO_SAFETY_LIMIT
                             or any(p > AUTO_SAFETY_LIMIT for p in presets))


def _sps_identifier(codec: str, sps: bytes) -> int:
    br = BitReader(ebsp_to_rbsp(sps[2:] if codec == "hevc" else sps[1:]))
    if codec == "hevc":
        br.read_bits(4)
        sub_layers = br.read_bits(3)
        br.read_bit()
        _skip_hevc_ptl(br, True, sub_layers)
    else:
        br.read_bits(24)
    return br.read_ue()


@dataclass
class InitializationState:
    codec: str
    native_sps: bytes
    initial_sps: bytes
    native_sps_id: int = 0
    initial_sps_id: int = 14
    native_pps: Dict[int, bytes] = field(default_factory=dict)
    reserved_sps_ids: set = field(default_factory=set)
    pictures: int = 0

    def reserve_sps(self, sps_list: Sequence[bytes]) -> None:
        if self.codec != "h264":
            return
        self.reserved_sps_ids.update(_sps_identifier(self.codec, nal) for nal in sps_list)
        if self.initial_sps_id not in self.reserved_sps_ids:
            return
        available = [value for value in range(31, -1, -1) if value not in self.reserved_sps_ids and value != 15]
        if not available:
            raise ValueError("No free AVC SPS ID for automatic initialization")
        self.initial_sps_id = available[0]
        info, _ = parse_and_rewrite_h264_sps(self.initial_sps)
        _, rewritten = parse_and_rewrite_h264_sps(
            self.initial_sps, new_sps_id=self.initial_sps_id,
            new_display_width=info.display_width, new_display_height=info.display_height,
            enable_sar=True, sar_n=info.sar_n, sar_d=info.sar_d,
        )
        assert rewritten is not None
        self.initial_sps = rewritten

    def initialize_parameter(self, nal: bytes) -> bytes:
        nal_type = (nal[0] >> 1) & 63 if self.codec == "hevc" else nal[0] & 31
        if self.pictures != 0:
            return nal
        if nal_type == (33 if self.codec == "hevc" else 7):
            return self.initial_sps if self.codec == "hevc" and nal == self.native_sps else nal
        if nal_type != (34 if self.codec == "hevc" else 8):
            return nal
        header = 2 if self.codec == "hevc" else 1
        br = BitReader(ebsp_to_rbsp(nal[header:]))
        pps_id = br.read_ue()
        sps_id = br.read_ue()
        if sps_id != self.native_sps_id:
            return nal
        self.native_pps[pps_id] = nal
        bw = BitWriter()
        bw.write_ue(pps_id)
        bw.write_ue(self.initial_sps_id)
        bw.write_bit_list(strip_rbsp_trailing_bits(br.read_remaining_bits_list()))
        bw.write_rbsp_trailing_bits()
        return nal[:header] + rbsp_to_ebsp(bw.to_bytes())

    def before_nal(self, nal: bytes) -> Optional[List[bytes]]:
        if self.pictures >= 2 or not nal:
            return None
        if self.codec == "hevc":
            starts_picture = len(nal) >= 3 and ((nal[0] >> 1) & 63) <= 31 and bool(nal[2] & 0x80)
            if starts_picture and self.pictures == 0 and not 16 <= ((nal[0] >> 1) & 63) <= 23:
                raise ValueError("Automatic initialization requires an initial HEVC random-access picture")
        else:
            starts_picture = (nal[0] & 31) in (1, 2, 5) and BitReader(ebsp_to_rbsp(nal[1:])).read_ue() == 0
            if starts_picture and self.pictures == 0 and (nal[0] & 31) != 5:
                raise ValueError("Automatic initialization requires an initial AVC IDR picture")
        if not starts_picture:
            return None
        if self.pictures == 0:
            parameters = [self.initial_sps] + [self.initialize_parameter(pps) for pps in list(self.native_pps.values())]
        else:
            parameters = [self.native_sps] + list(self.native_pps.values())
        self.pictures += 1
        return parameters


def make_initialization_state(codec: str, sps: bytes, axis: str, reserved_sps: Sequence[bytes] = ()) -> Optional[InitializationState]:
    parser = parse_and_rewrite_hevc_sps if codec == "hevc" else parse_and_rewrite_h264_sps
    info, _ = parser(sps)
    native_id = _sps_identifier(codec, sps)
    initial_id = native_id if codec == "hevc" else (31 if native_id != 31 else 30)
    fixed_width = axis == "width" or (axis == "auto" and info.display_width <= info.display_height)
    fixed = info.display_width if fixed_width else info.display_height
    if not auto_safety_required(src_w=info.display_width, src_h=info.display_height, axis=axis):
        return None
    if codec == "h264" and not info.frame_mbs_only_flag:
        raise ValueError("Automatic safety requires progressive AVC; use --disable-auto-safety for interlaced input")
    chroma = 0 if info.separate_colour_plane_flag else info.chroma_format_idc
    unit_w = 2 if chroma in (1, 2) else 1
    unit_h = 2 if chroma == 1 else 1
    if codec == "h264":
        unit_h *= 2 - info.frame_mbs_only_flag
    scale = AUTO_SAFETY_LIMIT / fixed
    width = max(unit_w, floor_align(int(round(info.display_width * scale)), unit_w))
    height = max(unit_h, floor_align(int(round(info.display_height * scale)), unit_h))
    sar_n, sar_d = compute_sar(info.display_width, info.display_height, info.sar_n, info.sar_d, width, height)
    # A zero-reorder AVC stream can make probing decode the restored native
    # picture while it is still inspecting audio. A one-picture DPB allowance
    # lets probing retain the initializer's dimensions; native SPS stays intact.
    initialization_options = {"min_num_reorder_frames": 1} if codec == "h264" else {}
    _, initial = parser(sps, new_sps_id=initial_id, enable_sar=True, sar_n=sar_n, sar_d=sar_d,
                        new_display_width=width, new_display_height=height, **initialization_options)
    assert initial is not None
    state = InitializationState(codec, sps, initial, native_id, initial_id)
    state.reserve_sps([sps] + list(reserved_sps))
    return state


def _initialize_length_prefixed(sample: bytes, length_size: int, state: InitializationState) -> bytes:
    out = bytearray()
    off = 0
    while off < len(sample):
        if off + length_size > len(sample):
            raise ValueError("Truncated NAL length during automatic initialization")
        size = int.from_bytes(sample[off:off + length_size], "big")
        end = off + length_size + size
        if not size or end > len(sample):
            raise ValueError("Invalid NAL size during automatic initialization")
        nal = sample[off + length_size:end]
        nal_type = (nal[0] >> 1) & 63 if state.codec == "hevc" else nal[0] & 31
        # The 720p SPS must precede an existing AVC SPS too. Keep the native
        # SPS available because buffering-period SEI can still reference it.
        if state.pictures == 0 and nal_type in ((34,) if state.codec == "hevc" else (7, 8)):
            out += pack_length_prefixed([state.initial_sps], length_size)
        rewritten = state.initialize_parameter(nal)
        extra = state.before_nal(rewritten)
        if extra is not None:
            out += pack_length_prefixed(extra, length_size)
        out += sample[off:end] if rewritten == nal else pack_length_prefixed([rewritten], length_size)
        off = end
    return bytes(out)


def _initialize_annexb(data: bytes, state: InitializationState) -> bytes:
    # Rewrite parameter NALs while preserving the encoded picture data.
    starts: List[Tuple[int, int]] = []
    off = 0
    while off + 3 <= len(data):
        if data[off:off + 4] == b"\x00\x00\x00\x01":
            starts.append((off, off + 4))
            off += 4
        elif data[off:off + 3] == b"\x00\x00\x01":
            starts.append((off, off + 3))
            off += 3
        else:
            off += 1
    edits = []
    for index, (start, payload) in enumerate(starts):
        end = starts[index + 1][0] if index + 1 < len(starts) else len(data)
        nal = data[payload:end]
        nal_type = (nal[0] >> 1) & 63 if state.codec == "hevc" else nal[0] & 31
        if state.pictures == 0 and nal_type in ((34,) if state.codec == "hevc" else (7, 8)):
            edits.append((start, start, pack_annexb([state.initial_sps])))
        rewritten = state.initialize_parameter(nal)
        if rewritten != nal:
            edits.append((payload, end, rewritten))
        extra = state.before_nal(rewritten)
        if extra is not None:
            edits.append((start, start, pack_annexb(extra)))
        if state.pictures >= 2:
            break
    out = bytearray()
    previous = 0
    for position, end, extra in sorted(edits):
        out += data[previous:position] + extra
        previous = end
    out += data[previous:]
    return bytes(out)


def _first_access_unit(data: bytes, codec: str) -> bytes:
    starts = []
    off = 0
    while off + 3 <= len(data):
        length = 4 if data[off:off + 4] == b"\x00\x00\x00\x01" else (3 if data[off:off + 3] == b"\x00\x00\x01" else 0)
        if length:
            starts.append((off, off + length))
            off += length
        else:
            off += 1
    seen = False
    boundary = None
    for index, (start, payload) in enumerate(starts):
        end = starts[index + 1][0] if index + 1 < len(starts) else len(data)
        if payload >= end:
            continue
        nal_type = (data[payload] >> 1) & 63 if codec == "hevc" else data[payload] & 31
        if codec == "hevc":
            starts_picture = nal_type <= 31 and payload + 2 < end and bool(data[payload + 2] & 0x80)
            leading_types = (32, 33, 34, 35, 39)
        else:
            starts_picture = nal_type in (1, 2, 5) and BitReader(ebsp_to_rbsp(data[payload + 1:end])).read_ue() == 0
            leading_types = (6, 7, 8, 9, 14, 15, 18)
        if starts_picture:
            if seen:
                return data[:start if boundary is None else boundary]
            seen = True
        elif seen and nal_type in leading_types and boundary is None:
            boundary = start
    return data


def _remember_decoder_parameters(config: bytes, state: InitializationState) -> None:
    if state.codec == "h264":
        _, sps_list, pps_list = parse_avcc(config)
    else:
        _, _, sps_list, pps_list = parse_hvcc(config)
    state.reserve_sps(sps_list)
    for pps in pps_list:
        state.initialize_parameter(pps)


def build_appended_frames(
    codec: str,
    presets: Sequence[int],
    enable_sar: bool,
    axis: str,
    vps_nal: Optional[bytes],
    sps_nal: bytes,
    disable_auto_safety: bool = False,
) -> Tuple[List[List[bytes]], List[FrameTarget]]:
    """Build one NAL list [VPS?, SPS(15), PPS(15), IDR] per planned tail."""
    if not presets:
        return [], []
    if codec == "hevc":
        sps_info, _ = parse_and_rewrite_hevc_sps(sps_nal)
        align = max(16, sps_info.min_cb_size)
        targets = plan_frame_dimensions(
            presets,
            sps_info.display_width,
            sps_info.display_height,
            sps_info.sar_n,
            sps_info.sar_d,
            align,
            align,
            axis=axis,
            disable_auto_safety=disable_auto_safety,
        )
        pps_15 = build_hevc_pps(15, 15)
        idr_slice = build_hevc_idr_slice(sps_info, 15)
        frames: List[List[bytes]] = []
        for t in targets:
            _, sps_15 = parse_and_rewrite_hevc_sps(
                sps_nal,
                new_sps_id=15,
                new_width=t.width,
                new_height=t.height,
                enable_sar=enable_sar,
                sar_n=t.sar_n,
                sar_d=t.sar_d,
            )
            assert sps_15 is not None
            nals: List[bytes] = []
            if vps_nal is not None:
                nals.append(vps_nal)
            nals.extend([sps_15, pps_15, idr_slice])
            frames.append(nals)
        return frames, targets

    if codec == "h264":
        sps_info, _ = parse_and_rewrite_h264_sps(sps_nal)
        align_h = 16 * (2 - sps_info.frame_mbs_only_flag)
        targets = plan_frame_dimensions(
            presets,
            sps_info.display_width,
            sps_info.display_height,
            sps_info.sar_n,
            sps_info.sar_d,
            16,
            align_h,
            axis=axis,
            disable_auto_safety=disable_auto_safety,
        )
        pps_15 = build_h264_pps(15, 15)
        frames = []
        for idx, t in enumerate(targets):
            _, sps_15 = parse_and_rewrite_h264_sps(
                sps_nal,
                new_sps_id=15,
                new_width=t.width,
                new_height=t.height,
                enable_sar=enable_sar,
                sar_n=t.sar_n,
                sar_d=t.sar_d,
            )
            assert sps_15 is not None
            idr_slice = build_h264_idr_slice(sps_info, 15, idx)
            frames.append([sps_15, pps_15, idr_slice])
        return frames, targets

    raise ValueError(f"Unsupported codec: {codec}")


# ---------------------------------------------------------------------------
# MP4 / MOV / M4V / 3GP (ISOBMFF) Container Engine
# ---------------------------------------------------------------------------

MP4_CONTAINERS = {
    b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts", b"dinf", b"udta",
}
VIDEO_CODEC_BOXES = {
    b"avc1": "h264", b"avc3": "h264",
    b"hev1": "hevc", b"hvc1": "hevc", b"dvh1": "hevc", b"dvhe": "hevc",
}


@dataclass
class Mp4Box:
    box_type: bytes
    payload: bytes = b""
    children: Optional[List["Mp4Box"]] = None
    orig_offset: int = 0
    orig_size: int = 0
    use_64bit: bool = False

    def find(self, box_type: bytes) -> Optional["Mp4Box"]:
        if not self.children:
            return None
        for c in self.children:
            if c.box_type == box_type:
                return c
        return None

    def find_all(self, box_type: bytes) -> List["Mp4Box"]:
        if not self.children:
            return []
        return [c for c in self.children if c.box_type == box_type]

    def serialize(self) -> bytes:
        body = b"".join(c.serialize() for c in self.children) if self.children is not None else self.payload
        total = 8 + len(body)
        if total > 0xFFFFFFFF or self.use_64bit:
            return struct.pack(">I4sQ", 1, self.box_type, 16 + len(body)) + body
        return struct.pack(">I4s", total, self.box_type) + body


def parse_mp4_boxes(data: bytes, start: int = 0, end: Optional[int] = None, parse_children: bool = True) -> List[Mp4Box]:
    if end is None:
        end = len(data)
    boxes: List[Mp4Box] = []
    off = start
    while off + 8 <= end:
        size, btype = struct.unpack_from(">I4s", data, off)
        hdr = 8
        use_64 = False
        if size == 1:
            if off + 16 > end:
                break
            size = struct.unpack_from(">Q", data, off + 8)[0]
            hdr = 16
            use_64 = True
        elif size == 0:
            size = end - off
        if size < hdr or off + size > end:
            break
        if parse_children and btype in MP4_CONTAINERS:
            kids = parse_mp4_boxes(data, off + hdr, off + size, True)
            boxes.append(Mp4Box(btype, children=kids, orig_offset=off, orig_size=size, use_64bit=use_64))
        else:
            boxes.append(Mp4Box(btype, payload=data[off + hdr:off + size], orig_offset=off, orig_size=size, use_64bit=use_64))
        off += size
    return boxes


def _parse_stsd_entries(stsd_payload: bytes) -> Tuple[bytes, List[bytes]]:
    header = stsd_payload[:4]  # version + flags
    count = struct.unpack_from(">I", stsd_payload, 4)[0]
    off = 8
    entries: List[bytes] = []
    for _ in range(count):
        if off + 8 > len(stsd_payload):
            break
        sz = struct.unpack_from(">I", stsd_payload, off)[0]
        entries.append(stsd_payload[off:off + sz])
        off += sz
    return header, entries


def _extract_codec_from_stsd_entry(entry: bytes) -> Tuple[Optional[str], int, Optional[bytes], Optional[bytes]]:
    if len(entry) < 86:
        return None, 4, None, None
    btype = entry[4:8]
    codec = VIDEO_CODEC_BOXES.get(btype)
    if codec is None:
        return None, 4, None, None
    sub_boxes = parse_mp4_boxes(entry, 86, len(entry), False)
    if codec == "h264":
        for sb in sub_boxes:
            if sb.box_type == b"avcC":
                nal_len, sps_list, _ = parse_avcc(sb.payload)
                return "h264", nal_len, None, (sps_list[0] if sps_list else None)
    elif codec == "hevc":
        for sb in sub_boxes:
            if sb.box_type == b"hvcC":
                nal_len, vps_list, sps_list, _ = parse_hvcc(sb.payload)
                return "hevc", nal_len, (vps_list[0] if vps_list else None), (sps_list[0] if sps_list else None)
    return codec, 4, None, None


def _clone_stsd_entry_with_nal_len(entry: bytes, codec: str, length_size_minus_one: int) -> bytes:
    """Clone a visual sample entry and patch lengthSizeMinusOne in its avcC/hvcC child."""
    prefix = entry[:86]
    sub_boxes = parse_mp4_boxes(entry, 86, len(entry), False)
    new_subs = bytearray()
    target_box = b"avcC" if codec == "h264" else b"hvcC"
    for sb in sub_boxes:
        if sb.box_type == target_box:
            patched = (
                patch_avcc_length_size(sb.payload, length_size_minus_one)
                if codec == "h264"
                else patch_hvcc_length_size(sb.payload, length_size_minus_one)
            )
            sb = Mp4Box(sb.box_type, payload=patched)
        new_subs += sb.serialize()
    total = len(prefix) + len(new_subs)
    return struct.pack(">I", total) + prefix[4:] + bytes(new_subs)


def _read_stsz_count(stsz_payload: bytes) -> Tuple[int, int, List[int]]:
    ver_flags = stsz_payload[:4]
    sample_size, sample_count = struct.unpack_from(">II", stsz_payload, 4)
    if sample_size != 0:
        sizes = [sample_size] * sample_count
    else:
        sizes = list(struct.unpack_from(f">{sample_count}I", stsz_payload, 12))
    return sample_size, sample_count, sizes


def _read_chunk_offsets(stbl: Mp4Box) -> Tuple[str, List[int]]:
    stco = stbl.find(b"stco")
    if stco is not None:
        cnt = struct.unpack_from(">I", stco.payload, 4)[0]
        return "stco", list(struct.unpack_from(f">{cnt}I", stco.payload, 8))
    co64 = stbl.find(b"co64")
    if co64 is not None:
        cnt = struct.unpack_from(">I", co64.payload, 4)[0]
        return "co64", list(struct.unpack_from(f">{cnt}Q", co64.payload, 8))
    raise ValueError("Missing stco/co64 box in video track")


def _write_chunk_offsets(stbl: Mp4Box, offsets: List[int]) -> None:
    need_64 = any(o > 0xFFFFFFFF for o in offsets)
    assert stbl.children is not None
    idx = next(i for i, c in enumerate(stbl.children) if c.box_type in (b"stco", b"co64"))
    if need_64:
        payload = b"\x00\x00\x00\x00" + struct.pack(">I", len(offsets)) + struct.pack(f">{len(offsets)}Q", *offsets)
        stbl.children[idx] = Mp4Box(b"co64", payload=payload)
    else:
        payload = b"\x00\x00\x00\x00" + struct.pack(">I", len(offsets)) + struct.pack(f">{len(offsets)}I", *offsets)
        stbl.children[idx] = Mp4Box(b"stco", payload=payload)


def _shift_all_track_chunk_offsets(moov: Mp4Box, delta: int) -> None:
    if delta == 0:
        return
    for trak in moov.find_all(b"trak"):
        mdia = trak.find(b"mdia")
        minf = mdia.find(b"minf") if mdia else None
        stbl = minf.find(b"stbl") if minf else None
        if stbl is None:
            continue
        _, offsets = _read_chunk_offsets(stbl)
        _write_chunk_offsets(stbl, [o + delta for o in offsets])


def _compute_orig_max_pts_and_dts(stts: Mp4Box, ctts: Optional[Mp4Box]) -> Tuple[int, int, int]:
    """Return (total_dts, max_pts, last_delta) across all original samples."""
    cnt = struct.unpack_from(">I", stts.payload, 4)[0]
    stts_entries = [struct.unpack_from(">II", stts.payload, 8 + i * 8) for i in range(cnt)]
    last_delta = stts_entries[-1][1] if stts_entries else 1

    ctts_offsets: List[int] = []
    if ctts is not None:
        ver = ctts.payload[0]
        fmt = ">Ii" if ver == 1 else ">II"
        c_cnt = struct.unpack_from(">I", ctts.payload, 4)[0]
        for i in range(c_cnt):
            sc, off = struct.unpack_from(fmt, ctts.payload, 8 + i * 8)
            ctts_offsets.extend([off] * sc)

    dts = 0
    max_pts = 0
    s_idx = 0
    for sc, sd in stts_entries:
        for _ in range(sc):
            off = ctts_offsets[s_idx] if s_idx < len(ctts_offsets) else 0
            pts = dts + off
            if pts > max_pts:
                max_pts = pts
            dts += sd
            s_idx += 1
    return dts, max_pts, last_delta


def _update_stts(stts: Mp4Box, num_added: int, last_delta: int) -> None:
    ver_flags = stts.payload[:4]
    cnt = struct.unpack_from(">I", stts.payload, 4)[0]
    entries = [list(struct.unpack_from(">II", stts.payload, 8 + i * 8)) for i in range(cnt)]
    if entries and entries[-1][1] == last_delta:
        entries[-1][0] += num_added
    else:
        entries.append([num_added, last_delta])
    out = bytearray(ver_flags) + struct.pack(">I", len(entries))
    for sc, sd in entries:
        out += struct.pack(">II", sc, sd)
    stts.payload = bytes(out)


def _update_ctts(stbl: Mp4Box, num_added: int, ctts_offset: int) -> None:
    ctts = stbl.find(b"ctts")
    if ctts is None:
        return
    ver_flags = ctts.payload[:4]
    cnt = struct.unpack_from(">I", ctts.payload, 4)[0]
    ver = ver_flags[0]
    fmt = ">Ii" if ver == 1 else ">II"
    entries = [list(struct.unpack_from(fmt, ctts.payload, 8 + i * 8)) for i in range(cnt)]
    if entries and entries[-1][1] == ctts_offset:
        entries[-1][0] += num_added
    else:
        entries.append([num_added, ctts_offset])
    out = bytearray(ver_flags) + struct.pack(">I", len(entries))
    for sc, off in entries:
        out += struct.pack(fmt, sc, off)
    ctts.payload = bytes(out)


def _update_stss(stbl: Mp4Box, orig_sample_count: int, num_added: int) -> None:
    stss = stbl.find(b"stss")
    if stss is None:
        return
    ver_flags = stss.payload[:4]
    cnt = struct.unpack_from(">I", stss.payload, 4)[0]
    samples = list(struct.unpack_from(f">{cnt}I", stss.payload, 8))
    for i in range(1, num_added + 1):
        samples.append(orig_sample_count + i)
    stss.payload = ver_flags + struct.pack(">I", len(samples)) + struct.pack(f">{len(samples)}I", *samples)


def _update_elst(video_trak: Mp4Box, add_mv_ticks: int) -> None:
    """Extend the last non-empty edit list segment so demuxers do not clip appended samples."""
    edts = video_trak.find(b"edts")
    elst = edts.find(b"elst") if edts else None
    if elst is None or len(elst.payload) < 8 or add_mv_ticks <= 0:
        return
    ver = elst.payload[0]
    cnt = struct.unpack_from(">I", elst.payload, 4)[0]
    if cnt == 0:
        return
    buf = bytearray(elst.payload)
    entry_sz = 20 if ver == 1 else 12
    for i in range(cnt - 1, -1, -1):
        off = 8 + i * entry_sz
        if off + entry_sz > len(buf):
            continue
        if ver == 1:
            seg_dur, media_time = struct.unpack_from(">Qq", buf, off)
            if media_time >= 0 and seg_dur > 0:
                struct.pack_into(">Q", buf, off, seg_dur + add_mv_ticks)
                break
        else:
            seg_dur, media_time = struct.unpack_from(">Ii", buf, off)
            if media_time >= 0 and seg_dur > 0:
                struct.pack_into(">I", buf, off, seg_dur + add_mv_ticks)
                break
    elst.payload = bytes(buf)


def _update_mdhd_tkhd_mvhd_durations(
    moov: Mp4Box, video_trak: Mp4Box, add_mdhd_ticks: int, keep_mdhd_duration: bool = False
) -> None:
    mdia = video_trak.find(b"mdia")
    mdhd = mdia.find(b"mdhd") if mdia else None
    mvhd = moov.find(b"mvhd")
    tkhd = video_trak.find(b"tkhd")
    if mdhd is None or mvhd is None or tkhd is None:
        return

    m_ver = mdhd.payload[0]
    mdhd_buf = bytearray(mdhd.payload)
    if m_ver == 1:
        timescale, duration = struct.unpack_from(">IQ", mdhd_buf, 20)
        if not keep_mdhd_duration:
            struct.pack_into(">Q", mdhd_buf, 24, duration + add_mdhd_ticks)
    else:
        timescale, duration = struct.unpack_from(">II", mdhd_buf, 12)
        if not keep_mdhd_duration:
            struct.pack_into(">I", mdhd_buf, 16, duration + add_mdhd_ticks)
    mdhd.payload = bytes(mdhd_buf)

    mv_ver = mvhd.payload[0]
    mvhd_buf = bytearray(mvhd.payload)
    if mv_ver == 1:
        mv_ts, mv_dur = struct.unpack_from(">IQ", mvhd_buf, 20)
    else:
        mv_ts, mv_dur = struct.unpack_from(">II", mvhd_buf, 12)
    add_mv_ticks = int(math.ceil(add_mdhd_ticks * mv_ts / timescale)) if timescale else 0

    _update_elst(video_trak, add_mv_ticks)

    tk_ver = tkhd.payload[0]
    tkhd_buf = bytearray(tkhd.payload)
    if tk_ver == 1:
        tk_dur = struct.unpack_from(">Q", tkhd_buf, 28)[0]
        new_tk_dur = tk_dur + add_mv_ticks
        struct.pack_into(">Q", tkhd_buf, 28, new_tk_dur)
    else:
        tk_dur = struct.unpack_from(">I", tkhd_buf, 20)[0]
        new_tk_dur = tk_dur + add_mv_ticks
        struct.pack_into(">I", tkhd_buf, 20, new_tk_dur)
    tkhd.payload = bytes(tkhd_buf)

    if new_tk_dur > mv_dur:
        if mv_ver == 1:
            struct.pack_into(">Q", mvhd_buf, 24, new_tk_dur)
        else:
            struct.pack_into(">I", mvhd_buf, 16, new_tk_dur)
        mvhd.payload = bytes(mvhd_buf)


def _extend_mp4_sample_metadata(stbl: Mp4Box, added: int, prepend: bool, ticks: int) -> None:
    """Keep optional per-sample tables aligned when automatic safety adds pictures."""
    _, original_count, _ = _read_stsz_count(stbl.find(b"stsz").payload)
    for box_type, width, value in ((b"sdtp", 1, b"\x28"), (b"stdp", 2, b"\x00\x00")):
        box = stbl.find(box_type)
        if box is not None:
            if len(box.payload) != 4 + original_count * width:
                raise ValueError("Invalid MP4 per-sample metadata count")
            rows = box.payload[4:]
            extra = value * added
            box.payload = box.payload[:4] + (extra + rows if prepend else rows + extra)
    padb = stbl.find(b"padb")
    if padb is not None:
        count = struct.unpack_from(">I", padb.payload, 4)[0]
        if count != original_count:
            raise ValueError("Invalid MP4 padding sample count")
        values = [(padb.payload[8 + i // 2] >> (4 if i % 2 == 0 else 0)) & 7 for i in range(count)]
        extra = [values[0] if prepend and values else 0] * added
        values = extra + values if prepend else values + extra
        packed = bytes((values[i] << 4) | (values[i + 1] if i + 1 < len(values) else 0)
                       for i in range(0, len(values), 2))
        padb.payload = padb.payload[:4] + struct.pack(">I", len(values)) + packed
    for grouping in stbl.find_all(b"sbgp"):
        count_offset = 12 if grouping.payload[0] == 1 else 8
        count = struct.unpack_from(">I", grouping.payload, count_offset)[0]
        rows = [struct.unpack_from(">II", grouping.payload, count_offset + 4 + i * 8) for i in range(count)]
        mapped = sum(row[0] for row in rows)
        if mapped > original_count:
            raise ValueError("Invalid MP4 sample-group count")
        if mapped < original_count:
            rows.append((original_count - mapped, 0))
        rows = [(added, 0)] + rows if prepend else rows + [(added, 0)]
        merged = []
        for samples, index in rows:
            if merged and merged[-1][1] == index:
                merged[-1] = (merged[-1][0] + samples, index)
            else:
                merged.append((samples, index))
        grouping.payload = grouping.payload[:count_offset] + struct.pack(">I", len(merged)) + b"".join(
            struct.pack(">II", *row) for row in merged)
    if prepend:
        stps = stbl.find(b"stps")
        if stps is not None:
            count = struct.unpack_from(">I", stps.payload, 4)[0]
            values = struct.unpack_from(f">{count}I", stps.payload, 8)
            stps.payload = stps.payload[:8] + struct.pack(f">{count}I", *(value + added for value in values))
        subs = stbl.find(b"subs")
        if subs is not None and struct.unpack_from(">I", subs.payload, 4)[0]:
            payload = bytearray(subs.payload)
            struct.pack_into(">I", payload, 8, struct.unpack_from(">I", payload, 8)[0] + added)
            subs.payload = bytes(payload)
    cslg = stbl.find(b"cslg")
    if cslg is not None:
        payload = bytearray(cslg.payload)
        fmt, off = (">q", 36) if payload[0] else (">i", 20)
        struct.pack_into(fmt, payload, off, struct.unpack_from(fmt, payload, off)[0] + ticks)
        cslg.payload = bytes(payload)


def _prepend_mp4_timing(moov: Mp4Box, video: Mp4Box, stbl: Mp4Box, keep_mdhd: bool) -> None:
    stts = stbl.find(b"stts")
    count, delta = struct.unpack_from(">II", stts.payload, 8)
    if not count or not delta:
        raise ValueError("Automatic initialization requires a positive first-frame duration")
    _extend_mp4_sample_metadata(stbl, 1, True, delta)
    payload = bytearray(stts.payload)
    struct.pack_into(">I", payload, 8, count + 1)
    stts.payload = bytes(payload)
    ctts = stbl.find(b"ctts")
    if ctts is not None:
        payload = bytearray(ctts.payload)
        struct.pack_into(">I", payload, 8, struct.unpack_from(">I", payload, 8)[0] + 1)
        ctts.payload = bytes(payload)
    stss = stbl.find(b"stss")
    if stss is not None:
        count = struct.unpack_from(">I", stss.payload, 4)[0]
        original = struct.unpack_from(f">{count}I", stss.payload, 8)
        samples = [1] + [value + 1 for value in original]
        stss.payload = stss.payload[:4] + struct.pack(">I", len(samples)) + struct.pack(f">{len(samples)}I", *samples)

    mdhd = video.find(b"mdia").find(b"mdhd").payload
    media_scale = struct.unpack_from(">I", mdhd, 20 if mdhd[0] else 12)[0]
    mvhd = moov.find(b"mvhd")
    movie_scale = struct.unpack_from(">I", mvhd.payload, 20 if mvhd.payload[0] else 12)[0]
    delay = (delta * movie_scale + media_scale - 1) // media_scale
    _update_mdhd_tkhd_mvhd_durations(moov, video, delta, keep_mdhd_duration=keep_mdhd)
    for track in moov.find_all(b"trak"):
        if track is video:
            continue
        tkhd = track.find(b"tkhd")
        if tkhd is None:
            continue
        payload = bytearray(tkhd.payload)
        duration_off = 28 if payload[0] else 20
        duration_fmt = ">Q" if payload[0] else ">I"
        duration = struct.unpack_from(duration_fmt, payload, duration_off)[0]
        struct.pack_into(duration_fmt, payload, duration_off, duration + delay)
        tkhd.payload = bytes(payload)
        edts = track.find(b"edts")
        if edts is None:
            edts = Mp4Box(b"edts", children=[])
            track.children.append(edts)
        elst = edts.find(b"elst")
        entries = []
        if elst is not None:
            version = elst.payload[0]
            count = struct.unpack_from(">I", elst.payload, 4)[0]
            fmt = ">Qqhh" if version else ">Iihh"
            entry_size = struct.calcsize(fmt)
            entries = [list(struct.unpack_from(fmt, elst.payload, 8 + i * entry_size)) for i in range(count)]
        else:
            elst = Mp4Box(b"elst")
            edts.children.append(elst)
            entries = [[duration, 0, 1, 0]]
        if entries and entries[0][1] == -1:
            entries[0][0] += delay
        else:
            entries.insert(0, [delay, -1, 1, 0])
        elst.payload = b"\x01\x00\x00\x00" + struct.pack(">I", len(entries)) + b"".join(
            struct.pack(">Qqhh", *entry) for entry in entries)
    durations = []
    for track in moov.find_all(b"trak"):
        tkhd = track.find(b"tkhd")
        if tkhd is not None:
            p = tkhd.payload
            durations.append(struct.unpack_from(">Q" if p[0] else ">I", p, 28 if p[0] else 20)[0])
    payload = bytearray(mvhd.payload)
    fmt, off = (">Q", 24) if payload[0] else (">I", 16)
    current = struct.unpack_from(fmt, payload, off)[0]
    struct.pack_into(fmt, payload, off, max([current] + durations))
    mvhd.payload = bytes(payload)


def _initialize_mp4(
    data: bytes, boxes: List[Mp4Box], moov: Mp4Box, video: Mp4Box, state: InitializationState,
    keep_mdhd_duration: bool = False,
) -> bytes:
    stbl = video.find(b"mdia").find(b"minf").find(b"stbl")
    _, entries = _parse_stsd_entries(stbl.find(b"stsd").payload)
    rewritten_entries = []
    for entry in entries:
        children = parse_mp4_boxes(entry, 86, len(entry), False)
        for child in children:
            if child.box_type == (b"hvcC" if state.codec == "hevc" else b"avcC"):
                _remember_decoder_parameters(child.payload, state)
        body = entry[4:86] + b"".join(child.serialize() for child in children)
        rewritten_entries.append(struct.pack(">I", len(body) + 4) + body)
    stsd = stbl.find(b"stsd")
    stsd.payload = stsd.payload[:4] + struct.pack(">I", len(entries)) + b"".join(rewritten_entries)
    stsz = stbl.find(b"stsz")
    _, _, sizes = _read_stsz_count(stsz.payload)
    _, offsets = _read_chunk_offsets(stbl)
    payload = stbl.find(b"stsc").payload
    count = struct.unpack_from(">I", payload, 4)[0]
    rows = [struct.unpack_from(">III", payload, 8 + i * 12) for i in range(count)]
    edits: List[Tuple[int, int, bytes]] = []
    row_index = sample_index = 0
    for chunk, offset in enumerate(offsets, 1):
        while row_index + 1 < len(rows) and chunk >= rows[row_index + 1][0]:
            row_index += 1
        _, chunk_samples, description = rows[row_index]
        length_size = _extract_codec_from_stsd_entry(entries[description - 1])[1]
        for _ in range(chunk_samples):
            size = sizes[sample_index]
            sample = data[offset:offset + size]
            replacement = _initialize_length_prefixed(sample, length_size, state)
            if state.pictures == 1:
                native = _initialize_length_prefixed(sample, length_size, state)
                edits.append((offset, size, replacement + native))
                sizes[sample_index] = len(native)
                sizes.insert(sample_index, len(replacement))
                _prepend_mp4_timing(moov, video, stbl, keep_mdhd_duration)
                chunk_rows = []
                previous_mapping = None
                row = 0
                for number in range(1, len(offsets) + 1):
                    while row + 1 < len(rows) and number >= rows[row + 1][0]:
                        row += 1
                    mapping = (rows[row][1] + (1 if number == chunk else 0), rows[row][2])
                    if mapping != previous_mapping:
                        chunk_rows.append((number, *mapping))
                        previous_mapping = mapping
                stsc = stbl.find(b"stsc")
                stsc.payload = stsc.payload[:4] + struct.pack(">I", len(chunk_rows)) + b"".join(
                    struct.pack(">III", *row) for row in chunk_rows)
                break
            if replacement != sample:
                edits.append((offset, size, replacement))
                sizes[sample_index] = len(replacement)
            sample_index += 1
            offset += size
            if state.pictures >= 2:
                break
        if state.pictures >= 2:
            break
    if not state.pictures:
        raise ValueError("No coded picture found for automatic initialization")
    stsz.payload = stsz.payload[:4] + struct.pack(">II", 0, len(sizes)) + struct.pack(f">{len(sizes)}I", *sizes)
    edits.sort(key=lambda edit: edit[0])
    mdats = [b for b in boxes if b.box_type == b"mdat"]
    for box in mdats:
        start = box.orig_offset + (16 if box.use_64bit else 8)
        matching = [e for e in edits if start <= e[0] and e[0] + e[1] <= box.orig_offset + box.orig_size]
        if not matching:
            continue
        out = bytearray()
        previous = 0
        for offset, size, replacement in matching:
            relative = offset - start
            out += box.payload[previous:relative] + replacement
            previous = relative + size
        out += box.payload[previous:]
        box.payload = bytes(out)
        if len(box.payload) + 8 > 0xFFFFFFFF:
            box.use_64bit = True

    track_offsets = []
    for track in moov.find_all(b"trak"):
        mdia = track.find(b"mdia")
        minf = mdia.find(b"minf") if mdia else None
        table = minf.find(b"stbl") if minf else None
        if table is not None and (table.find(b"stco") or table.find(b"co64")):
            track_offsets.append((table, _read_chunk_offsets(table)[1]))
    # Table growth and stco/co64 promotion can change a fast-start moov's size.
    for _ in range(8):
        before = [len(box.serialize()) for box in boxes]
        positions = {}
        position = 0
        for box, size in zip(boxes, before):
            positions[id(box)] = position
            position += size
        for table, original_offsets in track_offsets:
            rewritten = []
            for offset in original_offsets:
                box = next((b for b in mdats if b.orig_offset < offset < b.orig_offset + b.orig_size), None)
                if box is None:
                    raise ValueError("Automatic initialization requires local MP4 media chunks")
                old_header = 16 if data[box.orig_offset:box.orig_offset + 4] == b"\x00\x00\x00\x01" else 8
                relative = offset - box.orig_offset - old_header
                shift = sum(len(replacement) - size for start, size, replacement in edits
                            if box.orig_offset < start < box.orig_offset + box.orig_size and start + size <= offset)
                new_header = 16 if box.use_64bit else 8
                rewritten.append(positions[id(box)] + new_header + relative + shift)
            _write_chunk_offsets(table, rewritten)
        if before == [len(box.serialize()) for box in boxes]:
            return b"".join(box.serialize() for box in boxes)
    raise ValueError("Could not stabilize MP4 layout for automatic initialization")


def process_mp4(
    data: bytes,
    presets: Sequence[int],
    enable_nal_opt: bool,
    enable_sar: bool,
    axis: str,
    disable_auto_safety: bool = False,
    _initialization_done: bool = False,
) -> Tuple[bytes, str, List[FrameTarget]]:
    top_boxes = parse_mp4_boxes(data, 0, len(data), True)
    moov_idx = next((i for i, b in enumerate(top_boxes) if b.box_type == b"moov"), None)
    mdat_indices = [i for i, b in enumerate(top_boxes) if b.box_type == b"mdat"]
    if moov_idx is None or not mdat_indices:
        raise ValueError("Invalid MP4/MOV: missing moov or mdat box")

    moov = top_boxes[moov_idx]
    video_trak: Optional[Mp4Box] = None
    codec: Optional[str] = None
    orig_nal_len = 4
    vps_nal: Optional[bytes] = None
    sps_nal: Optional[bytes] = None

    for trak in moov.find_all(b"trak"):
        mdia = trak.find(b"mdia")
        hdlr = mdia.find(b"hdlr") if mdia else None
        if hdlr is None or len(hdlr.payload) < 12 or hdlr.payload[8:12] != b"vide":
            continue
        minf = mdia.find(b"minf")
        stbl = minf.find(b"stbl") if minf else None
        stsd = stbl.find(b"stsd") if stbl else None
        if stsd is None:
            continue
        _, entries = _parse_stsd_entries(stsd.payload)
        if not entries:
            continue
        c, nl, vps, sps = _extract_codec_from_stsd_entry(entries[0])
        if c in ("h264", "hevc"):
            video_trak = trak
            codec = c
            orig_nal_len = nl
            vps_nal = vps
            sps_nal = sps
            break

    if video_trak is None or codec is None or sps_nal is None:
        raise ValueError("No supported H.264/H.265 video track with SPS found in MP4/MOV")

    if not disable_auto_safety and not _initialization_done:
        state = make_initialization_state(codec, sps_nal, axis)
        if state is not None:
            initialized = _initialize_mp4(data, top_boxes, moov, video_trak, state, enable_nal_opt and bool(presets))
            return process_mp4(initialized, presets, enable_nal_opt, enable_sar, axis,
                               disable_auto_safety, True)

    frames_nals, targets = build_appended_frames(codec, presets, enable_sar, axis, vps_nal, sps_nal, disable_auto_safety)
    if not frames_nals:
        return data, codec, targets
    num_added = len(frames_nals)

    # Use a separate stsd entry with 2-byte NAL lengths for appended frames
    new_nal_len = 2 if enable_nal_opt else orig_nal_len
    new_samples = [pack_length_prefixed(nals, new_nal_len) for nals in frames_nals]
    new_chunk_bytes = b"".join(new_samples)

    stbl = video_trak.find(b"mdia").find(b"minf").find(b"stbl")  # type: ignore[union-attr]
    stsd = stbl.find(b"stsd")
    stsc = stbl.find(b"stsc")
    stsz = stbl.find(b"stsz")
    stts = stbl.find(b"stts")
    assert stsd and stsc and stsz and stts

    sample_desc_idx = 1
    description_index_shift = 0
    if enable_nal_opt:
        stsd_hdr, entries = _parse_stsd_entries(stsd.payload)
        optimized_entry = _clone_stsd_entry_with_nal_len(entries[0], codec, 1)
        # MediaInfo selects the last HEVC configuration and the first AVC one.
        if codec == "hevc":
            entries.insert(0, optimized_entry)
            description_index_shift = 1
        else:
            entries.append(optimized_entry)
            sample_desc_idx = len(entries)
        stsd.payload = stsd_hdr + struct.pack(">I", len(entries)) + b"".join(entries)

    # Append new chunk entry in stco/co64 (offset patched after layout calculation)
    _, chunk_offsets = _read_chunk_offsets(stbl)
    new_chunk_1based = len(chunk_offsets) + 1
    chunk_offsets.append(0)
    _write_chunk_offsets(stbl, chunk_offsets)

    # Append stsc entry mapping new_chunk_1based -> (num_added samples, sample_desc_idx)
    stsc_hdr = stsc.payload[:4]
    stsc_cnt = struct.unpack_from(">I", stsc.payload, 4)[0]
    stsc_entries = [struct.unpack_from(">III", stsc.payload, 8 + i * 12) for i in range(stsc_cnt)]
    if description_index_shift:
        # Prepending stsd shifts every existing description index by one.
        stsc_entries = [
            (first, count, desc + description_index_shift)
            for first, count, desc in stsc_entries
        ]
    stsc_entries.append((new_chunk_1based, num_added, sample_desc_idx))
    stsc.payload = stsc_hdr + struct.pack(">I", len(stsc_entries)) + b"".join(
        struct.pack(">III", a, b, c) for a, b, c in stsc_entries
    )

    orig_total_dts, orig_max_pts, last_delta = _compute_orig_max_pts_and_dts(stts, stbl.find(b"ctts"))
    if _initialization_done:
        _extend_mp4_sample_metadata(stbl, num_added, False, last_delta * num_added)

    # Update stsz
    _, orig_sample_count, sizes = _read_stsz_count(stsz.payload)
    sizes.extend(len(s) for s in new_samples)
    stsz.payload = stsz.payload[:4] + struct.pack(">II", 0, len(sizes)) + struct.pack(f">{len(sizes)}I", *sizes)

    # Update stts, ctts, stss with strictly monotonic PTS
    ctts_off = max(0, orig_max_pts + last_delta - orig_total_dts)
    _update_stts(stts, num_added, last_delta)
    _update_ctts(stbl, num_added, ctts_off)
    _update_stss(stbl, orig_sample_count, num_added)

    # Extend elst so demuxers read appended frames; keep mdhd duration unchanged when --enable-nal-opt is set
    _update_mdhd_tkhd_mvhd_durations(
        moov, video_trak, last_delta * num_added, keep_mdhd_duration=enable_nal_opt
    )

    # Append new sample bytes to the last mdat box
    last_mdat_idx = mdat_indices[-1]
    last_mdat = top_boxes[last_mdat_idx]
    orig_last_mdat_payload_len = len(last_mdat.payload)
    orig_last_mdat_hdr_len = 16 if last_mdat.use_64bit else 8
    new_mdat_total = orig_last_mdat_hdr_len + orig_last_mdat_payload_len + len(new_chunk_bytes)
    mdat_hdr_grew = 0
    if not last_mdat.use_64bit and new_mdat_total > 0xFFFFFFFF:
        last_mdat.use_64bit = True
        mdat_hdr_grew = 8
    last_mdat.payload = last_mdat.payload + new_chunk_bytes

    # Resolve final chunk offsets iteratively (handles stco -> co64 promotion cleanly)
    orig_moov_size = moov.orig_size
    moov_before_mdat = moov_idx < mdat_indices[0]
    for _ in range(3):
        new_moov_bytes = moov.serialize()
        moov_delta = (len(new_moov_bytes) - orig_moov_size) if moov_before_mdat else 0

        # Compute exact file offset of last_mdat payload start
        cur_off = 0
        last_mdat_off = 0
        for idx, box in enumerate(top_boxes):
            if idx == last_mdat_idx:
                last_mdat_off = cur_off
                break
            cur_off += len(new_moov_bytes) if idx == moov_idx else len(box.serialize())

        new_mdat_hdr_len = 16 if last_mdat.use_64bit else 8
        new_chunk_file_offset = last_mdat_off + new_mdat_hdr_len + orig_last_mdat_payload_len

        # Apply exact delta to all original chunks across all tracks, and set new chunk offset
        break

    # Apply shift to all tracks' existing chunks (excluding our newly appended placeholder chunk)
    if moov_before_mdat or mdat_hdr_grew:
        for trak in moov.find_all(b"trak"):
            mdia = trak.find(b"mdia")
            minf = mdia.find(b"minf") if mdia else None
            t_stbl = minf.find(b"stbl") if minf else None
            if t_stbl is None:
                continue
            _, offs = _read_chunk_offsets(t_stbl)
            limit = len(offs) - 1 if trak is video_trak else len(offs)
            for i in range(limit):
                offs[i] += moov_delta
                if mdat_hdr_grew and offs[i] >= last_mdat.orig_offset + moov_delta:
                    offs[i] += mdat_hdr_grew
            if trak is video_trak:
                offs[-1] = new_chunk_file_offset
            _write_chunk_offsets(t_stbl, offs)
    else:
        _, offs = _read_chunk_offsets(stbl)
        offs[-1] = new_chunk_file_offset
        _write_chunk_offsets(stbl, offs)

    # Re-verify moov size didn't change due to stco->co64 promotion
    final_moov_bytes = moov.serialize()
    if moov_before_mdat and len(final_moov_bytes) != len(new_moov_bytes):
        extra = len(final_moov_bytes) - len(new_moov_bytes)
        _shift_all_track_chunk_offsets(moov, extra)
        final_moov_bytes = moov.serialize()

    out = bytearray()
    for idx, box in enumerate(top_boxes):
        out += final_moov_bytes if idx == moov_idx else box.serialize()
    return bytes(out), codec, targets


# ---------------------------------------------------------------------------
# MPEG-TS (.ts / .m2ts) Container Engine
# ---------------------------------------------------------------------------

def _decode_ts_pts(b: bytes) -> int:
    return (
        ((b[0] & 0x0E) << 29)
        | (b[1] << 22)
        | ((b[2] & 0xFE) << 14)
        | (b[3] << 7)
        | (b[4] >> 1)
    )


def _encode_ts_pts(pts: int, prefix_bits: int = 0x20) -> bytes:
    pts &= (1 << 33) - 1
    return bytes([
        prefix_bits | (((pts >> 30) & 0x07) << 1) | 0x01,
        (pts >> 22) & 0xFF,
        (((pts >> 15) & 0x7F) << 1) | 0x01,
        (pts >> 7) & 0xFF,
        ((pts & 0x7F) << 1) | 0x01,
    ])


def _packetize_pes_to_ts(pid: int, pes: bytes, cc: int, m2ts: bool) -> Tuple[bytes, int]:
    out = bytearray()
    off = 0
    first = True
    while off < len(pes):
        rem = len(pes) - off
        pkt = bytearray(188)
        pkt[0] = 0x47
        pkt[1] = (0x40 if first else 0x00) | ((pid >> 8) & 0x1F)
        pkt[2] = pid & 0xFF
        first = False
        if rem >= 184:
            pkt[3] = 0x10 | (cc & 0x0F)
            pkt[4:188] = pes[off:off + 184]
            off += 184
        else:
            stuff = 184 - rem
            pkt[3] = 0x30 | (cc & 0x0F)
            if stuff == 1:
                pkt[4] = 0
                pkt[5:188] = pes[off:off + rem]
            else:
                pkt[4] = stuff - 1
                pkt[5] = 0x00
                for j in range(6, 4 + stuff):
                    pkt[j] = 0xFF
                pkt[4 + stuff:188] = pes[off:off + rem]
            off += rem
        cc = (cc + 1) & 0x0F
        if m2ts:
            out += b"\x00\x00\x00\x00"
        out += pkt
    return bytes(out), cc


def _initialize_mpegts(data: bytes, video_pid: int, m2ts: bool, state: InitializationState, frame_ticks: int) -> bytes:
    size, sync = (192, 4) if m2ts else (188, 0)
    packets = [data[off:off + size] for off in range(0, len(data) - size + 1, size)]
    replacements: Dict[int, bytes] = {}
    additions: Dict[int, bytes] = {}
    prefixes: Dict[int, bytes] = {}
    group: List[Tuple[int, int]] = []

    def finish_group() -> None:
        if not group or state.pictures >= 2:
            return
        pes = b"".join(packets[index][sync + payload:] for index, payload in group)
        if len(pes) < 9 or pes[:3] != b"\x00\x00\x01":
            return
        header_size = 9 + pes[8]
        if header_size > len(pes):
            raise ValueError("Truncated video PES initialization header")
        if state.pictures == 0:
            first = _first_access_unit(pes[header_size:], state.codec)
            initial = _initialize_annexb(first, state)
            if state.pictures != 1:
                raise ValueError("Cannot isolate the initial access unit")
            initial_pes = bytearray(pes[:header_size] + initial)
            packet_length = len(initial_pes) - 6
            initial_pes[4:6] = (packet_length if packet_length <= 65535 else 0).to_bytes(2, "big")
            prefix, _ = _packetize_pes_to_ts(video_pid, bytes(initial_pes), 0, m2ts)
            if m2ts:
                prefix = bytearray(prefix)
                timestamp = int.from_bytes(packets[group[0][0]][:4], "big")
                for off in range(0, len(prefix), size):
                    value = (timestamp & 0xC0000000) | ((timestamp + off // size) & 0x3FFFFFFF)
                    prefix[off:off + 4] = value.to_bytes(4, "big")
                prefix = bytes(prefix)
            prefixes[group[0][0]] = prefix
        elementary = _initialize_annexb(pes[header_size:], state)
        if elementary == pes[header_size:]:
            return
        rewritten = bytearray(pes[:header_size] + elementary)
        if pes[4:6] != b"\x00\x00":
            packet_length = len(rewritten) - 6
            rewritten[4:6] = (packet_length if packet_length <= 65535 else 0).to_bytes(2, "big")
        position = 0
        for index, payload in group:
            packet = bytearray(packets[index])
            capacity = size - sync - payload
            chunk = rewritten[position:position + capacity]
            if len(chunk) != capacity:
                raise ValueError("Unexpected PES shrink during automatic initialization")
            packet[sync + payload:] = chunk
            replacements[index] = bytes(packet)
            position += capacity
        if position < len(rewritten):
            extra, _ = _packetize_pes_to_ts(video_pid, bytes(rewritten[position:]), 0, m2ts)
            extra = bytearray(extra)
            for off in range(0, len(extra), size):
                extra[off + sync + 1] &= ~0x40  # Continuation of this PES, not a new PES.
                if m2ts:
                    previous = int.from_bytes(packets[group[-1][0]][:4], "big")
                    timestamp = (previous & 0xC0000000) | ((previous + off // size + 1) & 0x3FFFFFFF)
                    extra[off:off + 4] = timestamp.to_bytes(4, "big")
            additions[group[-1][0]] = bytes(extra)

    for index, packet in enumerate(packets):
        ts = packet[sync:]
        if ts[0] != 0x47:
            raise ValueError("Invalid transport packet during automatic initialization")
        pid = ((ts[1] & 31) << 8) | ts[2]
        if pid != video_pid or not (ts[3] & 0x10):
            continue
        if ts[1] & 0x40:
            finish_group()
            group = []
        payload = 4 + (1 + ts[4] if ts[3] & 0x20 else 0)
        if payload < 188:
            group.append((index, payload))
    finish_group()
    if not state.pictures:
        raise ValueError("No coded picture found for transport-stream initialization")
    out = bytearray()
    continuity = None
    for index, original in enumerate(packets):
        source = replacements.get(index, original) + additions.get(index, b"")
        chunks = [(prefixes.get(index, b""), False), (source, bool(prefixes))]
        for block, shift_clock in chunks:
            for off in range(0, len(block), size):
                packet = bytearray(block[off:off + size])
                pid = ((packet[sync + 1] & 31) << 8) | packet[sync + 2]
                if shift_clock:
                    if m2ts:
                        timestamp = int.from_bytes(packet[:4], "big")
                        packet[:4] = ((timestamp & 0xC0000000) | ((timestamp + frame_ticks * 300) & 0x3FFFFFFF)).to_bytes(4, "big")
                    flags = packet[sync + 3]
                    if flags & 0x20 and packet[sync + 4] >= 1:
                        adaptation = packet[sync + 5]
                        pcr = sync + 6
                        for mask in (0x10, 0x08):
                            if adaptation & mask:
                                if pcr + 6 > len(packet):
                                    raise ValueError("Truncated transport clock reference")
                                base = (packet[pcr] << 25) | (packet[pcr + 1] << 17) | (packet[pcr + 2] << 9) | (packet[pcr + 3] << 1) | (packet[pcr + 4] >> 7)
                                base = (base + frame_ticks) & ((1 << 33) - 1)
                                packet[pcr:pcr + 5] = bytes([base >> 25, (base >> 17) & 255, (base >> 9) & 255, (base >> 1) & 255, ((base & 1) << 7) | (packet[pcr + 4] & 127)])
                                pcr += 6
                    payload = sync + 4 + (1 + packet[sync + 4] if flags & 0x20 else 0)
                    if flags & 0x10 and packet[sync + 1] & 0x40 and payload + 14 <= len(packet) and packet[payload:payload + 3] == b"\x00\x00\x01":
                        timestamp_flags = packet[payload + 7]
                        if timestamp_flags & 0x80:
                            position = payload + 9
                            pts = _decode_ts_pts(packet[position:position + 5]) + frame_ticks
                            packet[position:position + 5] = _encode_ts_pts(pts, 0x30 if timestamp_flags & 0x40 else 0x20)
                        if timestamp_flags & 0x40:
                            position = payload + 14
                            dts = _decode_ts_pts(packet[position:position + 5]) + frame_ticks
                            packet[position:position + 5] = _encode_ts_pts(dts, 0x10)
                if pid == video_pid:
                    header = sync + 3
                    if packet[header] & 0x10:
                        continuity = (packet[header] & 15) if continuity is None else (continuity + 1) & 15
                    if continuity is not None:
                        packet[header] = (packet[header] & 0xF0) | continuity
                out += packet
    return bytes(out) + data[len(packets) * size:]


def process_mpegts(
    data: bytes,
    presets: Sequence[int],
    enable_sar: bool,
    axis: str,
    disable_auto_safety: bool = False,
    _initialization_done: bool = False,
) -> Tuple[bytes, str, List[FrameTarget]]:
    # Detect 188-byte TS vs 192-byte M2TS
    m2ts = False
    pkt_size = 188
    sync_off = 0
    if len(data) >= 384 and data[4] == 0x47 and data[196] == 0x47:
        m2ts = True
        pkt_size = 192
        sync_off = 4
    elif len(data) < 188 or data[0] != 0x47:
        raise ValueError("Invalid MPEG-TS stream")

    pmt_pid: Optional[int] = None
    video_pid: Optional[int] = None
    codec: Optional[str] = None
    video_cc = 0
    video_pes_buf = bytearray()
    pts_list: List[int] = []

    for pos in range(0, len(data) - pkt_size + 1, pkt_size):
        pkt = data[pos + sync_off:pos + sync_off + 188]
        if pkt[0] != 0x47:
            continue
        pusi = (pkt[1] & 0x40) != 0
        pid = ((pkt[1] & 0x1F) << 8) | pkt[2]
        afc = (pkt[3] >> 4) & 0x03
        cc = pkt[3] & 0x0F
        if not (afc & 1):
            continue
        pay_off = 4
        if afc & 2:
            pay_off += 1 + pkt[4]
        if pay_off >= 188:
            continue
        payload = pkt[pay_off:]

        if pid == 0x0000 and pmt_pid is None and pusi:
            ptr = payload[0]
            sec = payload[1 + ptr:]
            if len(sec) >= 12 and sec[0] == 0x00:
                sec_len = ((sec[1] & 0x0F) << 8) | sec[2]
                i = 8
                while i + 4 <= 3 + sec_len - 4:
                    prog_num = (sec[i] << 8) | sec[i + 1]
                    p = ((sec[i + 2] & 0x1F) << 8) | sec[i + 3]
                    if prog_num != 0:
                        pmt_pid = p
                        break
                    i += 4
        elif pmt_pid is not None and pid == pmt_pid and video_pid is None and pusi:
            ptr = payload[0]
            sec = payload[1 + ptr:]
            if len(sec) >= 16 and sec[0] == 0x02:
                sec_len = ((sec[1] & 0x0F) << 8) | sec[2]
                prog_info_len = ((sec[10] & 0x0F) << 8) | sec[11]
                i = 12 + prog_info_len
                end = 3 + sec_len - 4
                while i + 5 <= end:
                    stype = sec[i]
                    epid = ((sec[i + 1] & 0x1F) << 8) | sec[i + 2]
                    es_info_len = ((sec[i + 3] & 0x0F) << 8) | sec[i + 4]
                    if stype == 0x1B:
                        video_pid = epid
                        codec = "h264"
                        break
                    if stype == 0x24:
                        video_pid = epid
                        codec = "hevc"
                        break
                    i += 5 + es_info_len
        elif video_pid is not None and pid == video_pid:
            video_cc = cc
            if pusi and len(payload) >= 9 and payload[:3] == b"\x00\x00\x01":
                flags = payload[7]
                hdr_len = payload[8]
                if (flags & 0x80) and len(payload) >= 14:
                    pts_list.append(_decode_ts_pts(payload[9:14]))
                video_pes_buf += payload[9 + hdr_len:]
            else:
                video_pes_buf += payload

    if video_pid is None or codec is None:
        raise ValueError("No H.264/H.265 elementary stream found in MPEG-TS")

    nals = split_annexb_nals(bytes(video_pes_buf))
    vps_nal, sps_nal = _extract_params_from_annexb(nals, codec)
    if sps_nal is None:
        raise ValueError("No SPS found in MPEG-TS video stream")

    if not disable_auto_safety and not _initialization_done:
        state = make_initialization_state(codec, sps_nal, axis)
        if state is not None:
            ordered = sorted(set(pts_list))
            frame_ticks = min((b - a for a, b in zip(ordered, ordered[1:]) if b > a), default=3000)
            return process_mpegts(_initialize_mpegts(data, video_pid, m2ts, state, frame_ticks), presets,
                                  enable_sar, axis, disable_auto_safety, True)
    frames_nals, targets = build_appended_frames(codec, presets, enable_sar, axis, vps_nal, sps_nal, disable_auto_safety)
    if not frames_nals:
        return data, codec, targets

    if len(pts_list) >= 2:
        sorted_pts = sorted(set(pts_list))
        deltas = [sorted_pts[i + 1] - sorted_pts[i] for i in range(len(sorted_pts) - 1) if sorted_pts[i + 1] > sorted_pts[i]]
        frame_dur = min(deltas) if deltas else 3000
        last_pts = sorted_pts[-1]
    elif len(pts_list) == 1:
        frame_dur = 3000
        last_pts = pts_list[0]
    else:
        frame_dur = 3000
        last_pts = 90000

    out = bytearray(data)
    cc = (video_cc + 1) & 0x0F
    for idx, fnals in enumerate(frames_nals):
        aud = b"\x46\x01\x10" if codec == "hevc" else b"\x09\x10"
        es_payload = pack_annexb([aud] + fnals)
        pts = last_pts + (idx + 1) * frame_dur
        pes_hdr = b"\x00\x00\x01\xE0\x00\x00\x80\x80\x05" + _encode_ts_pts(pts, 0x20)
        ts_bytes, cc = _packetize_pes_to_ts(video_pid, pes_hdr + es_payload, cc, m2ts)
        out += ts_bytes

    return bytes(out), codec, targets


# ---------------------------------------------------------------------------
# Matroska / WebM (.mkv) Container Engine (EBML)
# ---------------------------------------------------------------------------

def _read_ebml_id(data: bytes, off: int) -> Tuple[int, int]:
    first = data[off]
    mask = 0x80
    length = 1
    while length <= 4 and not (first & mask):
        mask >>= 1
        length += 1
    val = 0
    for i in range(length):
        val = (val << 8) | data[off + i]
    return val, off + length


def _read_ebml_vint(data: bytes, off: int) -> Tuple[int, int, int]:
    first = data[off]
    mask = 0x80
    length = 1
    while length <= 8 and not (first & mask):
        mask >>= 1
        length += 1
    val = first & (mask - 1)
    for i in range(1, length):
        val = (val << 8) | data[off + i]
    all_ones = (1 << (7 * length)) - 1
    return (-1 if val == all_ones else val), off + length, length


def _encode_ebml_vint(val: int, fixed_len: Optional[int] = None) -> bytes:
    if fixed_len is not None:
        buf = bytearray(val.to_bytes(fixed_len, "big"))
        buf[0] |= 1 << (8 - fixed_len)
        return bytes(buf)
    for length in range(1, 9):
        if val < (1 << (7 * length)) - 1:
            buf = bytearray(val.to_bytes(length, "big"))
            buf[0] |= 1 << (8 - length)
            return bytes(buf)
    raise ValueError("EBML VINT overflow")


def _encode_ebml_uint(val: int) -> bytes:
    if val == 0:
        return b"\x00"
    n = (val.bit_length() + 7) // 8
    return val.to_bytes(n, "big")


def _ebml_element(elem_id: bytes, payload: bytes) -> bytes:
    return elem_id + _encode_ebml_vint(len(payload)) + payload


@dataclass
class _InitializationEbml:
    element_id: int
    id_bytes: bytes
    payload: bytes
    size_bytes: bytes
    original_start: int
    original_body: int
    unknown_size: bool = False
    children: Optional[List["_InitializationEbml"]] = None
    encoded: bytes = b""
    start: int = 0
    body: int = 0

    def encode(self) -> bytes:
        payload = self.payload
        if self.children is not None:
            encoded_children = [child.encode() for child in self.children]
            checksum_data = b"".join(encoded for child, encoded in zip(self.children, encoded_children)
                                     if child.element_id != 0xBF)
            for index, child in enumerate(self.children):
                if child.element_id == 0xBF:
                    child.payload = struct.pack("<I", zlib.crc32(checksum_data))
                    encoded_children[index] = child.encode()
            payload = b"".join(encoded_children)
        if not self.unknown_size:
            length = len(self.size_bytes)
            self.size_bytes = (_encode_ebml_vint(len(payload), length)
                               if len(payload) < (1 << (7 * length)) - 1 else _encode_ebml_vint(len(payload)))
        self.encoded = self.id_bytes + self.size_bytes + payload
        return self.encoded

    def position(self, start: int) -> None:
        self.start = start
        self.body = start + len(self.id_bytes) + len(self.size_bytes)
        off = self.body
        for child in self.children or []:
            child.position(off)
            off += len(child.encoded)


def _initialize_mkv(data: bytes, track_number: int, length_size: int, state: InitializationState, frame_ticks: int) -> bytes:
    containers = {0x18538067, 0x1F43B675, 0xA0, 0x114D9B74, 0x4DBB,
                  0x1C53BB6B, 0xBB, 0xB7, 0x1654AE6B, 0xAE, 0x1549A966}
    nodes: List[_InitializationEbml] = []

    def parse(start: int, end: int) -> List[_InitializationEbml]:
        children = []
        while start < end:
            element_id, size_off = _read_ebml_id(data, start)
            size, body, _ = _read_ebml_vint(data, size_off)
            stop = end if size < 0 else body + size
            if stop > end or stop <= start:
                raise ValueError("Invalid Matroska element during automatic initialization")
            node = _InitializationEbml(element_id, data[start:size_off], data[body:stop],
                                       data[size_off:body], start, body, size < 0)
            nodes.append(node)
            if element_id in containers:
                node.children = parse(body, stop)
            children.append(node)
            start = stop
        return children

    roots = parse(0, len(data))
    segment = next(node for node in nodes if node.element_id == 0x18538067)
    for entry in (node for node in nodes if node.element_id == 0xAE):
        fields = {child.element_id: child for child in entry.children or []}
        if 0xD7 in fields and int.from_bytes(fields[0xD7].payload, "big") == track_number:
            _remember_decoder_parameters(fields[0x63A2].payload, state)

    initial_frame = None
    for block in (node for node in nodes if node.element_id in (0xA3, 0xA1)):
        track, header, _ = _read_ebml_vint(block.payload, 0)
        if track != track_number:
            continue
        flags = block.payload[header + 2]
        start = header + 3
        lacing = (flags >> 1) & 3
        frame_count = block.payload[start] + 1 if lacing else 1
        if lacing:
            start += 1
        sizes = []
        if lacing == 1:
            for _ in range(frame_count - 1):
                size = 0
                while True:
                    value = block.payload[start]
                    start += 1
                    size += value
                    if value != 255:
                        break
                sizes.append(size)
        elif lacing == 2:
            size, remainder = divmod(len(block.payload) - start, frame_count)
            if remainder:
                raise ValueError("Invalid fixed-size Matroska lacing")
            sizes = [size] * (frame_count - 1)
        elif lacing == 3:
            first, start, _ = _read_ebml_vint(block.payload, start)
            sizes.append(first)
            for _ in range(frame_count - 2):
                delta, start, length = _read_ebml_vint(block.payload, start)
                sizes.append(sizes[-1] + delta - ((1 << (7 * length - 1)) - 1))
        sizes.append(len(block.payload) - start - sum(sizes))
        frames = []
        for size in sizes:
            if size <= 0 or start + size > len(block.payload):
                raise ValueError("Invalid Matroska initialization frame size")
            frame = block.payload[start:start + size]
            rewritten = _initialize_length_prefixed(frame, length_size, state)
            if state.pictures == 1:
                initial_frame = rewritten
                rewritten = _initialize_length_prefixed(frame, length_size, state)
            frames.append(rewritten)
            start += size
        if frame_count == 1:
            block.payload = block.payload[:header + 3] + frames[0]
        else:
            prefix = block.payload[:header + 2] + bytes([(flags & ~6) | 2, frame_count - 1])
            for frame in frames[:-1]:
                quotient, remainder = divmod(len(frame), 255)
                prefix += b"\xff" * quotient + bytes([remainder])
            block.payload = prefix + b"".join(frames)
        if state.pictures >= 2:
            break
    if initial_frame is None or state.pictures != 2:
        raise ValueError("No coded picture found for Matroska automatic initialization")

    clusters = [node for node in nodes if node.element_id == 0x1F43B675]
    first_cluster = next(node for node in segment.children if node.element_id == 0x1F43B675)
    first_timecode = next(child for child in first_cluster.children if child.element_id == 0xE7)
    initial_time = int.from_bytes(first_timecode.payload, "big")
    for cluster in clusters:
        timecode = next(child for child in cluster.children if child.element_id == 0xE7)
        timecode.payload = _encode_ebml_uint(int.from_bytes(timecode.payload, "big") + frame_ticks)
    for node in nodes:
        if node.element_id == 0xB3:  # CueTime is absolute on the segment timeline.
            node.payload = _encode_ebml_uint(int.from_bytes(node.payload, "big") + frame_ticks)
        elif node.element_id == 0x4489:  # Info/Duration, in segment ticks.
            if len(node.payload) not in (4, 8):
                raise ValueError("Invalid Matroska duration field")
            fmt = ">d" if len(node.payload) == 8 else ">f"
            node.payload = struct.pack(fmt, struct.unpack(fmt, node.payload)[0] + frame_ticks)

    def added(element_id: int, payload: bytes = b"", children=None) -> _InitializationEbml:
        return _InitializationEbml(element_id, element_id.to_bytes((element_id.bit_length() + 7) // 8, "big"),
                                   payload, b"\x80", -1, -1, children=children)

    initialization = added(0x1F43B675, children=[
        added(0xE7, _encode_ebml_uint(initial_time)),
        added(0xA3, _encode_ebml_vint(track_number) + b"\x00\x00\x80" + initial_frame),
    ])
    segment.children.insert(segment.children.index(first_cluster), initialization)

    by_original_start = {node.original_start: node for node in nodes}
    bindings: List[Tuple[_InitializationEbml, _InitializationEbml, _InitializationEbml]] = []
    for node in nodes:
        if node.element_id == 0x53AC:  # SeekPosition, relative to Segment data.
            target = by_original_start.get(segment.original_body + int.from_bytes(node.payload, "big"))
            if target is None:
                raise ValueError("Invalid Matroska SeekPosition")
            bindings.append((node, target, segment))
        elif node.element_id == 0xB7:  # CueTrackPositions.
            fields = {child.element_id: child for child in node.children or []}
            if 0xF1 not in fields:
                continue
            position = fields[0xF1]
            cluster = by_original_start.get(segment.original_body + int.from_bytes(position.payload, "big"))
            if cluster is None:
                raise ValueError("Invalid Matroska CueClusterPosition")
            bindings.append((position, cluster, segment))
            if 0xF0 in fields:
                relative = fields[0xF0]
                target = by_original_start.get(cluster.original_body + int.from_bytes(relative.payload, "big"))
                if target is None:
                    raise ValueError("Invalid Matroska CueRelativePosition")
                bindings.append((relative, target, cluster))
    for _ in range(12):
        encoded = b"".join(node.encode() for node in roots)
        off = 0
        for node in roots:
            node.position(off)
            off += len(node.encoded)
        changed = False
        for field_node, target, base in bindings:
            value = target.start - base.body
            replacement = value.to_bytes(max(len(field_node.payload), (value.bit_length() + 7) // 8), "big")
            if replacement != field_node.payload:
                field_node.payload = replacement
                changed = True
        if not changed:
            return encoded
    raise ValueError("Could not stabilize Matroska initialization indexes")


def process_mkv(
    data: bytes,
    presets: Sequence[int],
    enable_sar: bool,
    axis: str,
    disable_auto_safety: bool = False,
    _initialization_done: bool = False,
) -> Tuple[bytes, str, List[FrameTarget]]:
    off = 0
    ebml_id, off = _read_ebml_id(data, off)
    if ebml_id != 0x1A45DFA3:
        raise ValueError("Invalid Matroska/EBML header")
    hdr_sz, off, _ = _read_ebml_vint(data, off)
    off += hdr_sz

    seg_id, seg_sz_off = _read_ebml_id(data, off)
    if seg_id != 0x18538067:
        raise ValueError("Missing Matroska Segment element")
    seg_sz, seg_body_start, seg_sz_len = _read_ebml_vint(data, seg_sz_off)
    seg_end = len(data) if seg_sz < 0 else min(len(data), seg_body_start + seg_sz)

    video_track_num: Optional[int] = None
    codec: Optional[str] = None
    codec_private: Optional[bytes] = None
    default_dur_ns: Optional[int] = None
    timecode_scale = 1000000
    last_cluster_tc = 0
    max_block_tc = 0

    cur = seg_body_start
    while cur < seg_end:
        eid, p = _read_ebml_id(data, cur)
        esz, p, _ = _read_ebml_vint(data, p)
        eend = seg_end if esz < 0 else min(seg_end, p + esz)

        if eid == 0x1549A966:  # Info
            c = p
            while c < eend:
                cid, cp = _read_ebml_id(data, c)
                csz, cp, _ = _read_ebml_vint(data, cp)
                if cid == 0x2AD7B1:
                    timecode_scale = int.from_bytes(data[cp:cp + csz], "big")
                c = cp + csz
        elif eid == 0x1654AE6B:  # Tracks
            c = p
            while c < eend:
                cid, cp = _read_ebml_id(data, c)
                csz, cp, _ = _read_ebml_vint(data, cp)
                cend = cp + csz
                if cid == 0xAE:  # TrackEntry
                    tnum = None
                    tcode = None
                    tpriv = None
                    tdur = None
                    tc = cp
                    while tc < cend:
                        tid, tp = _read_ebml_id(data, tc)
                        tsz, tp, _ = _read_ebml_vint(data, tp)
                        val = data[tp:tp + tsz]
                        if tid == 0xD7:
                            tnum = int.from_bytes(val, "big")
                        elif tid == 0x86:
                            cid_str = val.decode("ascii", errors="ignore")
                            if cid_str == "V_MPEG4/ISO/AVC":
                                tcode = "h264"
                            elif cid_str == "V_MPEGH/ISO/HEVC":
                                tcode = "hevc"
                        elif tid == 0x63A2:
                            tpriv = val
                        elif tid == 0x23E383:
                            tdur = int.from_bytes(val, "big")
                        tc = tp + tsz
                    if tcode and tnum is not None and tpriv is not None and video_track_num is None:
                        video_track_num = tnum
                        codec = tcode
                        codec_private = tpriv
                        default_dur_ns = tdur
                c = cend
        elif eid == 0x1F43B675:  # Cluster
            c = p
            cluster_tc = 0
            while c < eend:
                cid, cp = _read_ebml_id(data, c)
                csz, cp, _ = _read_ebml_vint(data, cp)
                if csz < 0:
                    break
                if cid == 0xE7:  # Timecode
                    cluster_tc = int.from_bytes(data[cp:cp + csz], "big")
                    last_cluster_tc = max(last_cluster_tc, cluster_tc)
                elif cid == 0xA3 and video_track_num is not None:  # SimpleBlock
                    tr, tp, _ = _read_ebml_vint(data, cp)
                    if tr == video_track_num and tp + 2 <= cp + csz:
                        rel_tc = struct.unpack_from(">h", data, tp)[0]
                        max_block_tc = max(max_block_tc, cluster_tc + rel_tc)
                c = cp + csz
        cur = eend

    if video_track_num is None or codec is None or codec_private is None:
        raise ValueError("No H.264/H.265 video track with CodecPrivate found in Matroska")

    if codec == "h264":
        nal_len, sps_list, _ = parse_avcc(codec_private)
        vps_nal = None
        sps_nal = sps_list[0] if sps_list else None
    else:
        nal_len, vps_list, sps_list, _ = parse_hvcc(codec_private)
        vps_nal = vps_list[0] if vps_list else None
        sps_nal = sps_list[0] if sps_list else None

    if sps_nal is None:
        raise ValueError("No SPS found in Matroska CodecPrivate")

    if not disable_auto_safety and not _initialization_done:
        state = make_initialization_state(codec, sps_nal, axis)
        if state is not None:
            frame_ticks = max(1, int(round((default_dur_ns or 33333333) / timecode_scale)))
            return process_mkv(_initialize_mkv(data, video_track_num, nal_len, state, frame_ticks), presets,
                               enable_sar, axis, disable_auto_safety, True)
    frames_nals, targets = build_appended_frames(codec, presets, enable_sar, axis, vps_nal, sps_nal, disable_auto_safety)
    if not frames_nals:
        return data, codec, targets
    step_tc = max(1, int(round((default_dur_ns or 33333333) / timecode_scale)))
    new_cluster_tc = max(last_cluster_tc, max_block_tc) + step_tc

    cluster_body = bytearray()
    cluster_body += _ebml_element(b"\xE7", _encode_ebml_uint(new_cluster_tc))
    track_vint = _encode_ebml_vint(video_track_num)
    for idx, fnals in enumerate(frames_nals):
        rel_tc = idx * step_tc
        sample = pack_length_prefixed(fnals, nal_len)
        sb = track_vint + struct.pack(">hB", rel_tc, 0x80) + sample
        cluster_body += _ebml_element(b"\xA3", sb)
    new_cluster = _ebml_element(b"\x1F\x43\xB6\x75", bytes(cluster_body))

    out = bytearray(data[:seg_end])
    out += new_cluster
    if seg_sz >= 0:
        new_seg_sz = seg_sz + len(new_cluster)
        if new_seg_sz < (1 << (7 * seg_sz_len)) - 1:
            out[seg_sz_off:seg_sz_off + seg_sz_len] = _encode_ebml_vint(new_seg_sz, fixed_len=seg_sz_len)
    if seg_end < len(data):
        out += data[seg_end:]
    return bytes(out), codec, targets


# ---------------------------------------------------------------------------
# FLV (.flv) Container Engine (H.264 & Enhanced FLV H.265)
# ---------------------------------------------------------------------------

def _initialize_flv(data: bytes, length_size: int, state: InitializationState, frame_ms: int) -> bytes:
    off = struct.unpack_from(">I", data, 5)[0] + 4
    out = bytearray(data[:off])
    def tag(header: bytes, body: bytes, delay: int) -> bytes:
        timestamp = int.from_bytes(header[4:7], "big") | (header[7] << 24)
        timestamp = (timestamp + delay) & 0xFFFFFFFF
        rewritten = header[:1] + len(body).to_bytes(3, "big") + (timestamp & 0xFFFFFF).to_bytes(3, "big") + bytes([timestamp >> 24]) + header[8:11]
        return rewritten + body + struct.pack(">I", len(body) + 11)
    while off + 11 <= len(data):
        size = int.from_bytes(data[off + 1:off + 4], "big")
        end = off + 11 + size
        if end + 4 > len(data):
            raise ValueError("Truncated FLV tag during automatic initialization")
        body = data[off + 11:end]
        initial_sequence = False
        if data[off] == 9 and len(body) >= 5:
            enhanced = bool(body[0] & 0x80)
            packet_type = body[0] & 15 if enhanced else body[1]
            if packet_type == 0 and state.pictures == 0:
                _remember_decoder_parameters(body[5:], state)
                initial_sequence = True
            elif state.pictures < 2 and (packet_type == 1 or (enhanced and packet_type == 3)):
                prefix = 8 if enhanced and packet_type == 1 else 5
                sample = body[prefix:]
                initialized = _initialize_length_prefixed(sample, length_size, state)
                if state.pictures == 1:
                    out += tag(data[off:off + 11], body[:prefix] + initialized, 0)
                    initialized = _initialize_length_prefixed(sample, length_size, state)
                body = body[:prefix] + initialized
        if len(body) > 0xFFFFFF:
            raise ValueError("FLV initialization tag exceeds its size field")
        delay = frame_ms if data[off] in (8, 9) and not initial_sequence else 0
        out += tag(data[off:off + 11], body, delay)
        off = end + 4
    if not state.pictures:
        raise ValueError("No coded picture found for FLV automatic initialization")
    return bytes(out) + data[off:]


def process_flv(
    data: bytes,
    presets: Sequence[int],
    enable_sar: bool,
    axis: str,
    disable_auto_safety: bool = False,
    _initialization_done: bool = False,
) -> Tuple[bytes, str, List[FrameTarget]]:
    if len(data) < 13 or data[:3] != b"FLV":
        raise ValueError("Invalid FLV header")
    hdr_len = struct.unpack_from(">I", data, 5)[0]
    off = hdr_len + 4  # skip initial PreviousTagSize0

    codec: Optional[str] = None
    nal_len = 4
    vps_nal: Optional[bytes] = None
    sps_nal: Optional[bytes] = None
    enhanced_hevc = False
    video_ts: List[int] = []

    while off + 11 <= len(data):
        tag_type = data[off]
        data_size = (data[off + 1] << 16) | (data[off + 2] << 8) | data[off + 3]
        ts = ((data[off + 7] << 24) | (data[off + 4] << 16) | (data[off + 5] << 8) | data[off + 6])
        body_start = off + 11
        body_end = body_start + data_size
        if body_end + 4 > len(data):
            break
        if tag_type == 9 and data_size >= 5:
            video_ts.append(ts)
            b0 = data[body_start]
            if b0 & 0x80:
                # Enhanced FLV video tag
                pkt_type = b0 & 0x0F
                fourcc = data[body_start + 1:body_start + 5]
                if fourcc == b"hvc1" and pkt_type == 0 and sps_nal is None:
                    codec = "hevc"
                    enhanced_hevc = True
                    nal_len, vps_list, sps_list, _ = parse_hvcc(data[body_start + 5:body_end])
                    vps_nal = vps_list[0] if vps_list else None
                    sps_nal = sps_list[0] if sps_list else None
            else:
                codec_id = b0 & 0x0F
                pkt_type = data[body_start + 1]
                if codec_id == 7 and pkt_type == 0 and sps_nal is None:
                    codec = "h264"
                    nal_len, sps_list, _ = parse_avcc(data[body_start + 5:body_end])
                    sps_nal = sps_list[0] if sps_list else None
        off = body_end + 4

    if codec is None or sps_nal is None:
        raise ValueError("No H.264/H.265 video sequence header found in FLV")

    if not disable_auto_safety and not _initialization_done:
        state = make_initialization_state(codec, sps_nal, axis)
        if state is not None:
            ordered = sorted(set(video_ts))
            frame_ms = min((b - a for a, b in zip(ordered, ordered[1:]) if b > a), default=33)
            return process_flv(_initialize_flv(data, nal_len, state, frame_ms), presets, enable_sar, axis,
                               disable_auto_safety, True)
    frames_nals, targets = build_appended_frames(codec, presets, enable_sar, axis, vps_nal, sps_nal, disable_auto_safety)
    if not frames_nals:
        return data, codec, targets
    unique_ts = sorted(set(video_ts))
    if len(unique_ts) >= 2:
        deltas = [unique_ts[i + 1] - unique_ts[i] for i in range(len(unique_ts) - 1) if unique_ts[i + 1] > unique_ts[i]]
        step_ms = min(deltas) if deltas else 33
        last_ts = unique_ts[-1]
    else:
        step_ms = 33
        last_ts = unique_ts[-1] if unique_ts else 0

    out = bytearray(data[:off])
    for idx, fnals in enumerate(frames_nals):
        ts = last_ts + (idx + 1) * step_ms
        payload = pack_length_prefixed(fnals, nal_len)
        if enhanced_hevc:
            # ExHeader(1) | FrameType=1(keyframe) | PacketType=3(CodedFramesX) + FourCC 'hvc1'
            tag_body = bytes([0x80 | (1 << 4) | 3]) + b"hvc1" + payload
        else:
            # FrameType=1(keyframe) | CodecID=7(AVC), AVCPacketType=1(NALU), CompositionTime=0
            tag_body = b"\x17\x01\x00\x00\x00" + payload
        sz = len(tag_body)
        hdr = bytes([
            9,
            (sz >> 16) & 0xFF, (sz >> 8) & 0xFF, sz & 0xFF,
            (ts >> 16) & 0xFF, (ts >> 8) & 0xFF, ts & 0xFF, (ts >> 24) & 0xFF,
            0, 0, 0,
        ])
        out += hdr + tag_body + struct.pack(">I", 11 + sz)

    return bytes(out), codec, targets


# ---------------------------------------------------------------------------
# Raw Annex-B Elementary Stream Engine (.h264 / .h265)
# ---------------------------------------------------------------------------

def _detect_annexb_codec(nals: List[bytes]) -> Optional[str]:
    """Identify H.264 vs H.265 Annex-B by validating SPS/VPS NAL syntax."""
    for nal in nals[:64]:
        if len(nal) >= 4 and (nal[0] & 0x80) == 0:
            hevc_t = (nal[0] >> 1) & 0x3F
            if hevc_t == 33 and ((nal[0] & 0x01) == 0) and (nal[1] & 0x07) >= 1:
                try:
                    info, _ = parse_and_rewrite_hevc_sps(nal)
                    if 16 <= info.width <= 131072 and 16 <= info.height <= 131072:
                        return "hevc"
                except Exception:
                    pass
            h264_t = nal[0] & 0x1F
            if h264_t == 7:
                try:
                    info, _ = parse_and_rewrite_h264_sps(nal)
                    if 16 <= info.width <= 131072 and 16 <= info.height <= 131072:
                        return "h264"
                except Exception:
                    pass
    return None


def _extract_params_from_annexb(nals: List[bytes], codec: str) -> Tuple[Optional[bytes], Optional[bytes]]:
    vps_nal: Optional[bytes] = None
    sps_nal: Optional[bytes] = None
    for nal in nals:
        if codec == "hevc" and len(nal) >= 2:
            nt = (nal[0] >> 1) & 0x3F
            if nt == 32 and vps_nal is None:
                vps_nal = nal
            elif nt == 33 and sps_nal is None:
                sps_nal = nal
        elif codec == "h264" and len(nal) >= 1:
            nt = nal[0] & 0x1F
            if nt == 7 and sps_nal is None:
                sps_nal = nal
        if sps_nal is not None and (codec == "h264" or vps_nal is not None):
            break
    return vps_nal, sps_nal


def process_annexb(
    data: bytes,
    presets: Sequence[int],
    enable_sar: bool,
    axis: str,
    disable_auto_safety: bool = False,
) -> Tuple[bytes, str, List[FrameTarget]]:
    nals = split_annexb_nals(data)
    codec = _detect_annexb_codec(nals)
    if codec is None:
        raise ValueError("Unable to detect H.264/H.265 Annex-B bitstream")
    vps_nal, sps_nal = _extract_params_from_annexb(nals, codec)
    if sps_nal is None:
        raise ValueError("No SPS NAL unit found in Annex-B bitstream")
    frames_nals, targets = build_appended_frames(codec, presets, enable_sar, axis, vps_nal, sps_nal, disable_auto_safety)
    if not disable_auto_safety:
        state = make_initialization_state(codec, sps_nal, axis)
        if state is not None:
            initial = _initialize_annexb(_first_access_unit(data, codec), state)
            if state.pictures != 1:
                raise ValueError("Cannot isolate the initial access unit")
            data = initial + _initialize_annexb(data, state)
            if not state.pictures:
                raise ValueError("No coded picture found for automatic initialization")
    out = bytearray(data)
    for fnals in frames_nals:
        out += pack_annexb(fnals)
    return bytes(out), codec, targets


# ---------------------------------------------------------------------------
# Format detection & CLI entry point
# ---------------------------------------------------------------------------

def detect_container(data: bytes) -> str:
    if len(data) >= 12 and data[4:8] in (b"ftyp", b"moov", b"mdat", b"free", b"wide"):
        return "mp4"
    if len(data) >= 4 and data[:4] == b"\x1A\x45\xDF\xA3":
        return "mkv"
    if len(data) >= 4 and data[:3] == b"FLV":
        return "flv"
    if (len(data) >= 376 and data[0] == 0x47 and data[188] == 0x47) or (
        len(data) >= 384 and data[4] == 0x47 and data[196] == 0x47
    ):
        return "mpegts"
    if data.startswith(b"\x00\x00\x01") or data.startswith(b"\x00\x00\x00\x01") or b"\x00\x00\x00\x01" in data[:1024]:
        return "annexb"
    raise ValueError("Unrecognized container or bitstream format")


def emit_json(success: bool, status_code: int, status_msg: str) -> int:
    print(json.dumps({
        "success": success,
        "status_code": status_code,
        "status_msg": status_msg,
    }))
    return 0 if success else 1


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="obx-delta.py",
        description="Append SPS-rewritten H.264/H.265 preset frames to video containers and raw streams.",
        epilog=("Examples: --preset=enhanced+1080 (separate targets, identical tails deduplicated); "
                "--preset=\"-480;-720;-1080\" (minimum tails, intermediate sizes may be covered); "
                "--preset=\"-480;+576;-720;-1080\" (merge only when 576 stays outside tail coverage). "
                "Signed aliases such as -hq and +enhanced are also accepted. "
                "Protected sizes constrain added tail geometry, not the source samples or encoder options."),
    )
    p.add_argument("pos_input", nargs="?", help="Input video file path")
    p.add_argument("pos_output", nargs="?", help="Output video file path")
    p.add_argument("-i", "--input", dest="opt_input", help="Input video file path")
    p.add_argument("-o", "--output", dest="opt_output", help="Output video file path")
    p.add_argument(
        "--preset",
        default=None,
        help=("Legacy name or '+'-separated targets: hq (576+720+1080), enhanced (480+576), enhanced+1080. "
              "Or a ';'-separated signed expression: -N targets a size; +N protects it from tail coverage. "
              "Signed expressions minimize tails under those constraints. "
              "A source axis above 720 or preset above 720 enables automatic 720p safety. "
              "Omit --preset for source initialization only, without appended tail frames. "
              "Use --preset=\"-480;+576;-720;-1080\" with '=' for a leading minus."),
    )
    p.add_argument(
        "--disable-auto-safety",
        action="store_true",
        help="Disable automatic 720p source initialization and tail capping (testing)",
    )
    p.add_argument(
        "--enable-nal-opt",
        action="store_true",
        help="Use 2-byte NAL lengths via a separate stsd entry for appended frames in MP4/MOV",
    )
    p.add_argument(
        "--enable-sar",
        action="store_true",
        help="Write DAR-preserving SAR into SPS VUI of appended frames",
    )
    p.add_argument(
        "--axis",
        choices=("auto", "width", "height"),
        default="auto",
        help="Fixed scaling axis (default: auto = width for portrait/square, height for landscape)",
    )
    return p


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
        root, ext = os.path.splitext(in_path)
        out_path = f"{root}.delta{ext}"
    if not os.path.isfile(in_path):
        return emit_json(False, 404, f"Input file not found: {in_path}")

    try:
        presets = parse_preset_expression(args.preset) if args.preset is not None else PresetExpression(())
    except ValueError as exc:
        return emit_json(False, 400, str(exc))

    try:
        with open(in_path, "rb") as f:
            raw = f.read()
        container = detect_container(raw)
        if container == "mp4":
            out_bytes, codec, targets = process_mp4(raw, presets, args.enable_nal_opt, args.enable_sar, args.axis, args.disable_auto_safety)
        elif container == "mpegts":
            out_bytes, codec, targets = process_mpegts(raw, presets, args.enable_sar, args.axis, args.disable_auto_safety)
        elif container == "mkv":
            out_bytes, codec, targets = process_mkv(raw, presets, args.enable_sar, args.axis, args.disable_auto_safety)
        elif container == "flv":
            out_bytes, codec, targets = process_flv(raw, presets, args.enable_sar, args.axis, args.disable_auto_safety)
        else:
            out_bytes, codec, targets = process_annexb(raw, presets, args.enable_sar, args.axis, args.disable_auto_safety)

        out_dir = os.path.dirname(os.path.abspath(out_path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(out_path, "wb") as f:
            f.write(out_bytes)
    except ValueError as exc:
        return emit_json(False, 422, str(exc))
    except OSError as exc:
        return emit_json(False, 500, f"I/O error: {exc}")
    except Exception as exc:
        return emit_json(False, 500, f"Processing failed: {exc}")

    frame_desc = ", ".join(
        "+".join(map(str, t.covered_presets or (t.preset,))) + f":{t.width}x{t.height}"
        + (f"(SAR {t.sar_n}:{t.sar_d})" if args.enable_sar else "")
        for t in targets
    )
    nal_note = " with 2-byte NAL opt" if (targets and args.enable_nal_opt and container == "mp4") else ""
    safety_note = " with automatic 720p safety" if not args.disable_auto_safety else ""
    frame_kind = "tail frame(s)" if safety_note else "frame(s)"
    protected_note = ("; protected sizes: " + ",".join(map(str, presets.protected))
                      if presets.protected else "")
    delta_bytes = len(out_bytes) - len(raw)
    msg = (
        f"Appended {len(targets)} {codec.upper()} {frame_kind} [{frame_desc}] to {container.upper()}{nal_note}{safety_note}{protected_note} "
        f"(+{delta_bytes} bytes) -> {out_path}"
    )
    if not presets:
        action = "Applied automatic 720p initialization to" if out_bytes != raw else "Copied unchanged"
        msg = f"{action} {codec.upper()} {container.upper()} (+{delta_bytes} bytes) -> {out_path}"
    return emit_json(True, 200, msg)


if __name__ == "__main__":
    sys.exit(main())
