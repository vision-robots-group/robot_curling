# Sounds during a run

Your song while the rover drives, plus 2–3 fun phrases per run (never more), through the rover's speaker.

## Once (on the Mac)
1. Put your song file here as `tools/sound/song.mp3` (any format macOS plays; it is **not** committed,
   see `.gitignore`), or pass it with `--song`.
2. Make the files and copy them to the rover (bringup tab open, so the SSH connection exists):
   ```
   python3 tools/sound/make_sounds.py --upload
   python3 tools/sound/make_sounds.py --song ~/Music/my_song.mp3 --upload
   ```
   Phrases are made with macOS `say` (other voice: `--voice Daniel`; list: `say -v ?`).
   If the rover's container is recreated, run it again with `--upload`.

## Each run
Add `--sound`:
```
tools/run_mac.sh --no-viewer --vmax 0.3 --goal penalty_mark --sound
tools/run_mac.sh --sim --goal penalty_mark --sound        # Gazebo: the Mac's speakers
```

| when | phrase (one of) |
|---|---|
| obstacle ahead (avoidance starts) | "Get out of my way!", "Did you get your driver's license from a cereal box?", "Coming through!" |
| target occupied / creeping into a spot | "This is NOT a parking spot!", "It's too crowded in here...", "Someone is sitting on my spot!" |
| 3 s straight at full speed | "I am speed!", "Ka-chow!" |
| DONE | "Yeeeeeeeeeeey!", "Nailed it!", "Parked like a pro!" |

At most 2 phrases while driving (15 s apart, each kind once) + 1 at DONE. The song starts when the rover
starts driving and stops at DONE. The rover plays one sound at a time: a phrase pauses the song, which then
continues from the same second. Change the texts in `make_sounds.py` (PHRASES) and run it again.

**Check** (no sound, prints what would play): `python3 tools/sound/sound_node.py --dry-run`.
No sound: the USB speaker is `plughw:CARD=Device,DEV=0` ("USB PnP Audio Device" in `aplay -l`; `plughw:3,0` = the
Jetson's internal chip plays without an error but is silent). Another speaker: `--device ...` default in
`sound_node.py`. Test from the Mac: `ssh rover-docker "aplay -D plughw:CARD=Device,DEV=0 /home/ws/ugv_ws/sounds/done_2.wav"`. The sound log: `logs/run_*/sound.log`.
