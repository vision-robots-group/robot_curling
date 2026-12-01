#!/usr/bin/env python3
"""Make the sound files for tools/sound/sound_node.py (Mac only: uses macOS `say` and `afconvert`).

  python3 tools/sound/make_sounds.py                 # phrases (+ the song if tools/sound/song.mp3 exists)
  python3 tools/sound/make_sounds.py --song ~/Music/made_in_romania.mp3
  python3 tools/sound/make_sounds.py --upload        # + copy everything to the rover (container must be running)

The song is YOUR file (any format macOS plays: mp3, m4a, wav); it is converted to tools/sound/wav/song.wav.
--upload copies tools/sound/wav/*.wav to the rover container (/home/ws/ugv_ws/sounds) over the `rover-docker`
SSH connection (no password with the bringup tab open). If the container is recreated: upload again.
"""
import argparse
import glob
import os
import subprocess
import sys
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
WAV = os.path.join(HERE, 'wav')
ROVER_DIR = '/home/ws/ugv_ws/sounds'

# key -> text. The keys are what sound_node.py plays (event -> one of its keys, at random).
PHRASES = {
    'obstacle_1': 'Get out of my way!',
    'obstacle_2': "Did you get your driver's license from a cereal box?",
    'obstacle_3': 'Coming through!',
    'park_1': 'This is NOT a parking spot!',
    'park_2': "It's too crowded in here...",
    'park_3': 'Someone is sitting on my spot!',
    'speed_1': 'I am speed!',
    'speed_2': 'Ka-chow!',
    'done_1': 'Yeeeeeeeeeeey!',
    'done_2': 'Nailed it!',
    'done_3': 'Parked like a pro!',
}


def clean_wav(src, dst):
    """Re-write a WAV with a plain 44-byte header (sound_node.py resumes the song at a byte offset)."""
    with wave.open(src, 'rb') as w:
        params, frames = w.getparams(), w.readframes(w.getnframes())
    with wave.open(dst, 'wb') as w:
        w.setparams(params)
        w.writeframes(frames)
    return params


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--song', default=os.path.join(HERE, 'song.mp3'), help='your song file')
    ap.add_argument('--voice', default='', help='macOS voice (say -v ? lists them), default: system voice')
    ap.add_argument('--upload', action='store_true', help='copy the WAV files into the rover container')
    a = ap.parse_args()
    if sys.platform != 'darwin':
        sys.exit('needs macOS (say, afconvert)')
    os.makedirs(WAV, exist_ok=True)
    for key, text in PHRASES.items():
        tmp = os.path.join(WAV, key + '.tmp.wav')
        cmd = ['say', '-o', tmp, '--data-format=LEI16@22050'] + (['-v', a.voice] if a.voice else []) + [text]
        subprocess.run(cmd, check=True)
        clean_wav(tmp, os.path.join(WAV, key + '.wav'))
        os.remove(tmp)
    print(f'{len(PHRASES)} phrases -> {WAV}')
    if os.path.exists(a.song):
        tmp = os.path.join(WAV, 'song.tmp.wav')
        subprocess.run(['afconvert', '-f', 'WAVE', '-d', 'LEI16@44100', '-c', '2', a.song, tmp], check=True)
        p = clean_wav(tmp, os.path.join(WAV, 'song.wav'))
        os.remove(tmp)
        print(f'song: {a.song} -> song.wav ({p.nframes / p.framerate:.0f} s)')
    else:
        print(f'no song file ({a.song}): phrases only. Put your mp3 there or give --song FILE')
    if a.upload:
        files = sorted(glob.glob(os.path.join(WAV, '*.wav')))
        subprocess.run(['ssh', 'rover-docker', f'mkdir -p {ROVER_DIR}'], check=True)
        subprocess.run(['scp', '-q'] + files + [f'rover-docker:{ROVER_DIR}/'], check=True)
        print(f'uploaded {len(files)} files to rover-docker:{ROVER_DIR}')


if __name__ == '__main__':
    main()
