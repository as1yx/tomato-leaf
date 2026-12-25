"""Mux a supplied soundtrack into the 30-second cut without re-encoding video."""
import argparse
import math
import subprocess
from pathlib import Path
import cv2

root = Path(__file__).resolve().parents[1]


def mix(audio, beat=30.0, directory=None):
    audio = Path(audio).resolve(strict=True)
    if not math.isfinite(beat) or beat < 0:
        raise ValueError("The beat time must be a nonnegative number of seconds.")
    src = root / "artifacts" / "Tomato-Inference-30s.mp4"
    cap = cv2.VideoCapture(str(src))
    duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    assert abs(duration - 108) < .05
    dst = directory or src.parent
    name = dst / "Tomato-Inference-BGM.mp4"
    for i in range(2,10000):
        if not name.exists():
            break
        name = dst / ("Tomato-Inference-BGM-%d.mp4" % i)
    exe = next((root / "tmp/video_encoder").rglob("ffmpeg*.exe"))
    delay = round(max(0, 30-beat)*1000)
    fx = (f"atrim=start={max(0,beat-30):.5f},asetpts=PTS-STARTPTS,"
          f"adelay={delay}:all=1,apad,atrim=duration={duration},"
          f"afade=t=out:st={duration-2}:d=2")
    subprocess.run([str(exe), "-hide_banner", "-loglevel", "error", "-n",
                    "-i", str(src), "-stream_loop", "-1", "-i", str(audio),
                    "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
                    "-af", fx, "-c:a", "aac", "-b:a", "224k",
                    "-t", str(duration), "-movflags", "+faststart", str(name)], check=True)
    print(name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument("--beat", type=float, default=30, help="Time of the music cue in seconds")
    args = parser.parse_args()
    mix(args.audio, args.beat)
