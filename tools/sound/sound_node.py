#!/usr/bin/env python3
"""Fun sounds during a run: your song while driving, and 2-3 phrases per run (started by run_mac.sh --sound).

  tools/sound/sound_node.py --player rover      # the rover's speaker (aplay over the rover-docker SSH connection)
  tools/sound/sound_node.py --player mac        # the Mac's speakers (Gazebo runs)

Make the files first: python3 tools/sound/make_sounds.py [--song FILE] [--upload]
Listens only (agent log lines on /rosout, /cmd_vel), never commands the rover.
  song      starts when the rover starts driving, stops at DONE (or when this node stops)
  phrases   obstacle avoided / parking (target occupied, creep) / fast straight driving / DONE;
            at most --max-phrases while driving (default 2) + one at DONE, >= --gap s apart, each kind once
The rover's aplay plays one sound at a time: a phrase pauses the song, which then goes on from the same second.
"""
import argparse
import os
import random
import signal
import subprocess
import sys
import time
import wave

import rclpy
from geometry_msgs.msg import Twist
from rcl_interfaces.msg import Log
from rclpy.executors import ExternalShutdownException

HERE = os.path.dirname(os.path.abspath(__file__))
WAV = os.path.join(HERE, 'wav')
ROVER_DIR = '/home/ws/ugv_ws/sounds'
KINDS = {'obstacle': 3, 'park': 3, 'speed': 2, 'done': 3}     # kind -> number of phrase files (make_sounds.py)


class Player:
    """Plays WAV files on the rover (aplay through ssh rover-docker) or on the Mac (afplay)."""

    def __init__(self, where, device, dry=False):
        self.where, self.device, self.dry = where, device, dry
        self.song = None            # Popen of the song
        self.song_t0 = None         # wall time the song (re)started, minus the offset it started at
        song = os.path.join(WAV, 'song.wav')
        self.song_info = None
        if os.path.exists(song):
            with wave.open(song) as w:
                self.song_info = (w.getframerate(), w.getnchannels(), w.getsampwidth())

    def _cmd(self, name, offset_s=0):
        if self.where == 'mac':
            return ['afplay', os.path.join(WAV, name + '.wav')]
        path = f'{ROVER_DIR}/{name}.wav'
        if offset_s > 0 and self.song_info:   # resume the song: raw samples from the second it stopped at
            rate, ch, width = self.song_info
            bps = rate * ch * width
            remote = (f'dd if={path} bs={bps} skip={int(offset_s)} 2>/dev/null | '
                      f'aplay -q -D {self.device} -t raw -f S16_LE -r {rate} -c {ch}')
        else:
            remote = f'aplay -q -D {self.device} {path}'
        return ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=3', 'rover-docker', remote]

    def _stop_remote_song(self):
        if self.where == 'rover':
            subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=3', 'rover-docker', "pkill -f '[a]play.*-t raw|[a]play.*song.wav'"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def start_song(self, offset_s=0.0):
        if self.song_info is None or self.song is not None:
            return
        if self.where == 'mac' and offset_s > 0:
            # afplay cannot start in the middle: the Mac mixes sounds anyway, so it is never paused there
            return
        cmd = self._cmd('song', offset_s)
        if self.dry:
            print('[dry] song:', ' '.join(cmd), flush=True)
            cmd = ['sleep', '600']
        self.song = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.song_t0 = time.time() - offset_s

    def stop_song(self):
        """Stop the song; returns how far it got (s)."""
        if self.song is None:
            return 0.0
        pos = time.time() - self.song_t0
        self.song.terminate()
        if not self.dry:
            self._stop_remote_song()
        self.song = None
        return pos

    def phrase(self, name):
        """Play one phrase to the end (blocking: a few seconds). The song pauses meanwhile on the rover."""
        paused = None
        if self.where == 'rover' and self.song is not None and self.song.poll() is None:
            paused = self.stop_song()
        if self.dry:
            print('[dry] phrase:', ' '.join(self._cmd(name)), flush=True)
        else:
            try:
                r = subprocess.run(self._cmd(name), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=15)
                if r.returncode != 0:
                    print(f'could not play {name}: {r.stderr.decode(errors="replace").strip()[-200:]}', flush=True)
            except subprocess.TimeoutExpired:
                print(f'could not play {name}: timeout (rover connection?)', flush=True)
        if paused is not None:
            self.start_song(paused)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--player', choices=('rover', 'mac'), default='rover')
    ap.add_argument('--device', default='plughw:CARD=Device,DEV=0',
                    help='rover ALSA device: the USB speaker by name (aplay -l: "USB PnP Audio Device"); card 3 is silent')
    ap.add_argument('--max-phrases', type=int, default=2, help='phrases while driving (+1 at DONE)')
    ap.add_argument('--gap', type=float, default=15.0, help='s between phrases')
    ap.add_argument('--no-song', action='store_true')
    ap.add_argument('--dry-run', action='store_true', help='print what would play (no sound)')
    a, _ = ap.parse_known_args()
    have = {k for k in KINDS if os.path.exists(os.path.join(WAV, f'{k}_1.wav'))}
    if not have:
        sys.exit(f'no sound files in {WAV}: run  python3 tools/sound/make_sounds.py  first')
    player = Player(a.player, a.device, a.dry_run)
    if a.no_song:
        player.song_info = None

    rclpy.init()
    node = rclpy.create_node('sound')
    st = {'said': set(), 'n': 0, 'last': 0.0, 'fast_since': None, 'driving': False, 'done': False}

    def say(kind):
        now = time.time()
        if kind not in have or kind in st['said']:
            return
        if kind != 'done' and (st['n'] >= a.max_phrases or now - st['last'] < a.gap or st['done']):
            return
        st['said'].add(kind)
        st['n'] += 1
        st['last'] = now
        name = f'{kind}_{random.randint(1, KINDS[kind])}'
        node.get_logger().info(f'sound: {name}')
        player.phrase(name)

    def on_log(m):
        if m.name != 'agent':
            return
        t = m.msg
        if t.startswith('Goal: ('):            # a new run: everything again
            player.stop_song()
            st.update(said=set(), n=0, last=0.0, fast_since=None, driving=False, done=False)
        elif '-> DONE' in t:
            st['done'] = True
            player.stop_song()
            say('done')
        elif 'CRUISE -> TURN_AWAY' in t or 'CRUISE -> CORNER' in t:
            say('obstacle')
        elif t.startswith('creep: last') or t.startswith('target occupied: parking at'):
            say('park')

    def on_cmd(m):
        now = time.time()
        if not st['driving'] and abs(m.linear.x) > 0.02 and not st['done']:
            st['driving'] = True
            player.start_song()
        if m.linear.x >= 0.27 and abs(m.angular.z) < 0.15:
            st['fast_since'] = st['fast_since'] or now
            if now - st['fast_since'] > 3.0:
                say('speed')
        else:
            st['fast_since'] = None

    node.create_subscription(Log, '/rosout', on_log, 50)
    node.create_subscription(Twist, '/cmd_vel', on_cmd, 10)
    node.get_logger().info(f'sound: {a.player} ({a.device if a.player == "rover" else "Mac speakers"}), '
                           f'song {"yes" if player.song_info else "no"}, phrases {sorted(have)}')
    def on_term(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_term)
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.2)    # wakes up often: stops (and silences the song) at once
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        player.stop_song()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
