"""Check the archived responses locally. --originals also fetches the H200 attachments."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent


def require(ok, what):
    if not ok:
        raise ValueError(f"Mismatch for {what}")


def decoded(data, record, path):
    import av
    import numpy as np

    rgb = sha256()
    frames = 0
    with av.open(BytesIO(data)) as clip:
        require(len(clip.streams.video) == len(clip.streams.audio) == 1, path)
        video = clip.streams.video[0]
        require((video.width, video.height) == (record["width"], record["height"]), path)
        require(float(video.average_rate) == record["fps"] == 12.5, path)
        for frame in clip.decode(video=0):
            require(abs(frame.time - frames / 12.5) < 0.001, path)
            rgb.update(frame.to_ndarray(format="rgb24").tobytes())
            frames += 1
    require(frames == record["frames"] == 125, path)
    require(rgb.hexdigest() == record["video_rgb"], f"{path} RGB24")
    with av.open(BytesIO(data)) as clip:
        audio = clip.streams.audio[0]
        require(audio.rate == record["sample_rate"] == 44100, path)
        samples = np.concatenate([f.to_ndarray() for f in clip.decode(audio=0)], axis=-1)
    require(samples.shape == (2, 441000) and record["samples"] == 441000, path)
    require(sha256(samples.tobytes()).hexdigest() == record["audio_pcm"], f"{path} PCM")


def checks(args):
    groups = {}
    seen = set()
    for study, expected in [("A800", 9), ("A800-20261229", 6), ("H200", 4)]:
        manifest = f"{study}/results.json" if study != "H200" else "H200-verification.json"
        table = json.loads((ROOT / manifest).read_text(encoding="utf-8"))
        rows = table["files"] if study == "H200" else table["requests"]
        require(len(rows) == expected, study)
        for row in rows:
            if study == "A800":
                subpath = row["path"]
            elif study == "A800-20261229":
                subpath = f"{row['build']}/{row['case']}.mp4"
            else:
                subpath = f"{row['role']}.mp4"
            path = ROOT / study / subpath
            require(path.resolve().is_relative_to(ROOT) and path not in seen, path)
            seen.add(path)
            data = path.read_bytes()
            require(sha256(data).hexdigest() == row["mp4"], path)
            if args.originals and study == "H200":
                url = row["url"]
                require(re.fullmatch(r"https://github\.com/user-attachments/assets/[0-9a-f-]{36}", url), url)
                with urlopen(url, timeout=90) as response:
                    require(response.read(len(data) + 1) == data, url)
            if args.decode:
                decoded(data, row, path)
            key = study, row["width"], row["height"]
            reference = groups.setdefault(key, data)
            require(data == reference, path)
        print(f"{study} passed for {len(rows)} files")
    require(len(groups) == 5, "study and resolution groups")
    require(seen == set(ROOT.rglob("*.mp4")), "MP4 inventory")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decode", action="store_true", help="verify decoded RGB24 and stereo PCM using PyAV and NumPy")
    parser.add_argument("--originals", action="store_true", help="compare copies with all four H200 attachment URLs")
    checks(parser.parse_args())
