import os
import re
import sys
import json
import subprocess
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class Segment:
    start: float
    end: float

    @property
    def dur(self) -> float:
        return max(0.0, self.end - self.start)


def run(cmd: List[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="ignore",
    )


def ffmpeg_exists() -> bool:
    p = run(["ffmpeg", "-version"])
    return p.returncode == 0


def get_duration_sec(input_path: str) -> float:
    # Use ffprobe to get exact duration
    p = run([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        input_path
    ])
    if p.returncode != 0:
        raise RuntimeError("ffprobe 讀取時長失敗，請確認 ffmpeg/ffprobe 已安裝且在 PATH。")
    try:
        return float(p.stdout.strip())
    except ValueError:
        raise RuntimeError(f"無法解析音檔時長：{p.stdout!r}")


def detect_silences(
    input_path: str,
    noise_db: int = -30,
    min_silence_sec: float = 0.35,
) -> List[tuple]:
    """
    Return list of (silence_start, silence_end) in seconds.
    """
    # silencedetect prints to STDERR
    p = run([
        "ffmpeg", "-hide_banner", "-i", input_path,
        "-af", f"silencedetect=noise={noise_db}dB:d={min_silence_sec}",
        "-f", "null", "-"
    ])
    if p.returncode != 0 and not p.stderr:
        raise RuntimeError("ffmpeg silencedetect 執行失敗。")

    log = p.stderr

    # Example lines:
    # [silencedetect @ ...] silence_start: 12.345
    # [silencedetect @ ...] silence_end: 13.210 | silence_duration: 0.865
    starts = [float(x) for x in re.findall(r"silence_start:\s*([0-9.]+)", log)]
    ends = [float(x) for x in re.findall(r"silence_end:\s*([0-9.]+)", log)]

    # Pairing: usually they match in order; if mismatch, best-effort pair.
    pairs = []
    n = min(len(starts), len(ends))
    for i in range(n):
        s, e = starts[i], ends[i]
        if e > s:
            pairs.append((s, e))
    return pairs


def build_segments_from_silences(
    duration: float,
    silences: List[tuple],
    keep_silence_sec: float = 0.12,
    min_segment_sec: float = 0.25,
    merge_gap_sec: float = 0.12,
) -> List[Segment]:
    """
    Convert silence intervals into speech segments.
    Strategy:
    - Speech starts at 0
    - Speech ends at silence_start
    - Next speech starts at silence_end
    - Add keep_silence padding around speech (clamped)
    - Drop segments too short
    - Merge segments with tiny gap
    """
    if duration <= 0:
        return []

    # create raw segments from silence boundaries
    cut_points = [0.0]
    for s, e in silences:
        cut_points.append(s)
        cut_points.append(e)
    cut_points.append(duration)

    # Ensure sorted and unique-ish
    cut_points = sorted(set(round(x, 3) for x in cut_points))
    cut_points = [x for x in cut_points if 0.0 <= x <= duration]

    # Build speech segments: [0->first silence_start], [silence_end->next silence_start]...
    segments: List[Segment] = []
    # We'll scan silences in order for clarity
    cur = 0.0
    for s, e in silences:
        if s > cur:
            seg = Segment(
                start=max(0.0, cur - keep_silence_sec),
                end=min(duration, s + keep_silence_sec)
            )
            if seg.dur >= min_segment_sec:
                segments.append(seg)
        cur = e

    # tail speech
    if cur < duration:
        seg = Segment(
            start=max(0.0, cur - keep_silence_sec),
            end=duration
        )
        if seg.dur >= min_segment_sec:
            segments.append(seg)

    # Merge tiny gaps
    merged: List[Segment] = []
    for seg in segments:
        if not merged:
            merged.append(seg)
            continue
        prev = merged[-1]
        gap = seg.start - prev.end
        if 0 <= gap <= merge_gap_sec:
            merged[-1] = Segment(prev.start, max(prev.end, seg.end))
        else:
            merged.append(seg)

    # Clamp & re-check min duration
    final: List[Segment] = []
    for seg in merged:
        s = max(0.0, min(duration, seg.start))
        e = max(0.0, min(duration, seg.end))
        if e - s >= min_segment_sec:
            final.append(Segment(s, e))
    return final


def export_segments(
    input_path: str,
    segments: List[Segment],
    out_dir: str = "segments",
    bitrate: str = "192k",
    mode: str = "reencode",  # "copy" or "reencode"
):
    os.makedirs(out_dir, exist_ok=True)

    manifest = []
    idx = 0

    for seg in segments:
        idx += 1
        out_file = f"{idx:03}.mp3"
        out_path = os.path.join(out_dir, out_file)

        # Safer default: reencode (avoids mp3 cut/copy glitches)
        if mode == "copy":
            cmd = [
                "ffmpeg", "-hide_banner", "-y",
                "-ss", f"{seg.start:.3f}",
                "-to", f"{seg.end:.3f}",
                "-i", input_path,
                "-c", "copy",
                out_path
            ]
            p = run(cmd)
            if p.returncode != 0:
                # fallback to reencode
                mode_local = "reencode"
            else:
                mode_local = "copy"
        else:
            mode_local = "reencode"

        if mode_local == "reencode":
            cmd = [
                "ffmpeg", "-hide_banner", "-y",
                "-ss", f"{seg.start:.3f}",
                "-to", f"{seg.end:.3f}",
                "-i", input_path,
                "-vn",
                "-ar", "44100",
                "-ac", "2",
                "-b:a", bitrate,
                out_path
            ]
            p = run(cmd)
            if p.returncode != 0:
                raise RuntimeError(f"切割失敗：{out_file}\n{p.stderr}")

        manifest.append({
            "index": idx,
            "file": out_file,
            "start_sec": round(seg.start, 3),
            "end_sec": round(seg.end, 3),
            "duration_sec": round(seg.dur, 3),
        })

    with open(os.path.join(out_dir, "segments.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"✅ 完成：輸出 {len(segments)} 句到資料夾：{out_dir}")
    print(f"   - 清單：{os.path.join(out_dir, 'segments.json')}")


def main():
    if len(sys.argv) < 2:
        print("用法：python split_by_pause.py input.mp3")
        sys.exit(1)

    input_path = sys.argv[1]
    if not os.path.exists(input_path):
        print(f"找不到檔案：{input_path}")
        sys.exit(1)

    if not ffmpeg_exists():
        print("找不到 ffmpeg。請先安裝並加入 PATH，然後再跑。")
        sys.exit(1)

    # === 你最常調的兩個參數 ===
    noise_db = -30          # 靜音判定門檻：-25(嚴格) ~ -40(寬鬆)
    min_silence_sec = 0.35  # 停頓多久切一句：0.25 ~ 0.65

    duration = get_duration_sec(input_path)
    silences = detect_silences(input_path, noise_db=noise_db, min_silence_sec=min_silence_sec)

    segments = build_segments_from_silences(
        duration=duration,
        silences=silences,
        keep_silence_sec=0.12,  # 每句前後保留一點空氣感
        min_segment_sec=0.25,   # 太短就丟
        merge_gap_sec=0.12      # 句子太近就合併
    )

    export_segments(
        input_path=input_path,
        segments=segments,
        out_dir="segments",
        bitrate="192k",
        mode="reencode"  # 先用 reencode，最不容易出問題
    )

    print("\n參數調整建議：")
    print("- 切太碎：把 min_silence_sec 調大 (例如 0.50)，或把 noise_db 調小 (例如 -35)")
    print("- 切太粗：把 min_silence_sec 調小 (例如 0.25)，或把 noise_db 調大 (例如 -25)")


if __name__ == "__main__":
    main()
