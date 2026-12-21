"""Make the spoken-alert clips once: assets/voice/<lang>/<item>.wav

    python tools/make_voice_clips.py                    # Hindi clips with gTTS (needs internet once)
    python tools/make_voice_clips.py --force            # make them again
    python tools/make_voice_clips.py --use-recording helmet my_voice.m4a   # your own recording

gTTS gives MP3; ffmpeg turns it (or your phone recording) into the plain PCM WAV that
Windows can play. Setup only: pip install gTTS, and ffmpeg on PATH. The clips are not
committed to git; every installation makes its own.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
VOICE_DIR = APP_DIR / "assets" / "voice"

# Devanagari, so the Hindi voice pronounces it correctly. "Dhyan dein" first catches attention.
TEXTS = {
    "hi": {
        "helmet": "ध्यान दें। कृपया हेलमेट पहनिए।",
        "vest": "ध्यान दें। कृपया सेफ्टी जैकेट पहनिए।",
        "shoes": "ध्यान दें। कृपया सेफ्टी जूते पहनिए।",
        "gloves": "ध्यान दें। कृपया दस्ताने पहनिए।",
        "goggles": "ध्यान दें। कृपया सुरक्षा चश्मा पहनिए।",
        "mask": "ध्यान दें। कृपया मास्क पहनिए।",
        "generic": "ध्यान दें। कृपया सुरक्षा का सामान पहनिए।",
    },
}


def to_wav(src: Path, dst: Path) -> None:
    """Any audio file -> 16-bit mono 22.05 kHz PCM WAV (what winsound plays), slightly louder."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        sys.exit("ffmpeg not found. Install it (https://ffmpeg.org) and put it on PATH.")
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(src), "-ac", "1", "-ar", "22050",
                    "-acodec", "pcm_s16le", "-af", "loudnorm=I=-14:TP=-1.0", str(dst)], check=True)


def make_tts(lang: str, force: bool) -> int:
    try:
        from gtts import gTTS
    except ImportError:
        sys.exit("gTTS is not installed: pip install gTTS")
    made = 0
    with tempfile.TemporaryDirectory() as tmp:
        for item, text in TEXTS[lang].items():
            dst = VOICE_DIR / lang / f"{item}.wav"
            if dst.exists() and not force:
                print(f"  keep  {dst.relative_to(APP_DIR)}")
                continue
            mp3 = Path(tmp) / f"{item}.mp3"
            gTTS(text, lang=lang).save(str(mp3))
            to_wav(mp3, dst)
            print(f"  made  {dst.relative_to(APP_DIR)}  ({text})")
            made += 1
    return made


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lang", default="hi", choices=sorted(TEXTS))
    p.add_argument("--force", action="store_true", help="overwrite existing clips")
    p.add_argument("--use-recording", nargs=2, metavar=("ITEM", "FILE"),
                   help="use your own recording for one item (any format ffmpeg reads)")
    args = p.parse_args(argv)

    if args.use_recording:
        item, src = args.use_recording
        if item not in TEXTS[args.lang]:
            sys.exit(f"unknown item '{item}'; use one of: {', '.join(TEXTS[args.lang])}")
        dst = VOICE_DIR / args.lang / f"{item}.wav"
        to_wav(Path(src), dst)
        print(f"  saved {dst.relative_to(APP_DIR)}")
        return 0

    n = make_tts(args.lang, args.force)
    print(f"Done: {n} clip(s) made. Test one with: python -m safeeye test-voice --item helmet")
    return 0


if __name__ == "__main__":
    sys.exit(main())
