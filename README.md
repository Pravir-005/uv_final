# UV: a voice agent for Arch Linux

UV is a local, voice-controlled desktop assistant for Arch Linux (built for Hyprland). She speaks in a warm, slightly funny female voice, understands what you say even in noisy rooms, explains Arch as you go, and actually does things: opens apps, plays YouTube, controls volume and brightness, manages files, and places WhatsApp calls.

Everything except weather and WhatsApp runs on your own machine: speech recognition, the language model, and the voice.

> **Honest by design:** common commands run through a direct router, not the AI, and every tool reports its real result. If UV can't do something, she says so instead of pretending.

## Features

| Area | What UV can do |
|---|---|
| **Voice in** | Noise-reduced, strictly voice-activity-detected speech recognition (faster-whisper) biased toward Arch vocabulary and your contact names |
| **Voice out** | Natural female voice (Piper), spoken sentence by sentence, with a friendly personality that calls you "boss" |
| **Greeting** | Greets you on startup and on waking, with today's weather |
| **Barge-in** | Say "stop", "enough" or "quiet" while she talks and she stops and listens. A hotkey does the same |
| **Apps and web** | Opens or focuses any installed app without launching duplicates. Opens websites. Plays YouTube videos |
| **Media** | Play, pause, resume, next and previous for any browser or player |
| **System** | Volume, brightness, mute, battery, uptime, memory, disk, Wi-Fi, Bluetooth, lock screen, screenshot, time, date |
| **Keyboard and windows** | Scroll, press keys, type text, close, fullscreen or float windows |
| **Files** | Create folders, write, edit, move, open and delete (to the trash) inside your home folder |
| **Arch help** | Looks up the live Arch Wiki and explains the steps in her own words |
| **WhatsApp** | Voice or video calls to saved contacts through WhatsApp Web |
| **Focus mode** | "Focus mode on": short, quiet replies and a red visual |
| **Visual** | A living Möbius band: a heartbeat, watery ripples that follow your mouse, and vibration while she speaks |

## How it works

```
 microphone
     |
     v
 noise reduction -> voice activity detection -> faster-whisper (speech to text)
                                                     |
                                       +-------------+--------------+
                                       v                            v
                           direct command router            local LLM (Ollama)
                       (instant, cannot hallucinate)        + tool calling
                                       |                            |
                                       +-------------+--------------+
                                                     v
                                           tools: apps, files, system,
                                           media, web, WhatsApp, wiki
                                                     |
                                                     v
                                  Piper voice -> speakers (with barge-in)
                                                     |
                                                     v
                              UDP messages -> uv_ui.py (the Möbius band)
```

- **Direct router first.** Phrases like "open Firefox", "volume up" or "what's my battery" are handled by code, so they are instant and always real.
- **AI for everything else.** The local LLM handles open-ended requests. A guard rejects replies that claim an action without calling a tool, and replies that contain made-up placeholders.

## Requirements

- Arch Linux with Hyprland (Wayland). Most features also work elsewhere, but window control and keyboard input use `hyprctl` and `wtype`.
- Python 3.12 (see the note below).
- A microphone and speakers (headphones recommended).
- Roughly 8 GB of free RAM for the default models. A GPU is optional.

> **Why Python 3.12?** Some audio packages (`webrtcvad-wheels`, `piper-tts`) do not yet ship wheels for the newest Python on Arch. The steps below create a 3.12 environment without touching your system Python.

## Installation

### 1. System packages

```bash
sudo pacman -S --needed python portaudio kitty ollama chromium yt-dlp \
  brightnessctl wireplumber playerctl wtype networkmanager bluez-utils grim uv
```

### 2. Python environment

```bash
cd ~/uv
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install faster-whisper sounddevice soundfile numpy noisereduce \
  webrtcvad-wheels ollama piper-tts playwright pygame
```

Playwright is only used to drive your installed Chromium, so you do not need `playwright install`.

### 3. The language model

```bash
sudo systemctl enable --now ollama
ollama pull qwen2.5:7b
```

Any Ollama model with tool-calling support works. Set it with `LLM` in `uv.py`.

### 4. The voice

```bash
mkdir -p ~/.local/share/piper && cd ~/.local/share/piper
~/uv/.venv/bin/python -m piper.download_voices en_GB-jenny_dioco-medium
cd ~/uv
```

### 5. Your contacts (for WhatsApp calls)

Create `~/uv/contacts.json` with the country code and digits only, no `+`:

```json
{
  "mom": "919876543210",
  "arun": "919876543211"
}
```

Keep this file private. It is listed in the `.gitignore` section below.

### 6. Check your setup

```bash
~/uv/.venv/bin/python ~/uv/uv.py --check
```

This prints missing packages and live readings for volume, brightness, Wi-Fi, Bluetooth, battery and weather, without using voice. Fix anything it flags first.

## Running

```bash
~/uv/.venv/bin/python ~/uv/uv_ui.py &     # the visual (optional)
~/uv/.venv/bin/python ~/uv/uv.py          # UV herself
```

### Autostart and hotkeys (Hyprland)

Add to your Hyprland config:

```ini
exec-once = ~/uv/.venv/bin/python ~/uv/uv_ui.py --frameless
exec-once = ~/uv/.venv/bin/python ~/uv/uv.py
bind = SUPER, U, exec, pkill -USR1 -f uv.py          # wake UV instantly
bind = SUPER SHIFT, U, exec, pkill -USR2 -f uv.py    # make UV stop talking instantly
```

The hotkeys are the most reliable option in loud rooms, since they need no recognition.

## Using UV

Say **"Hey UV"** to wake her from sleep. While she is awake you can just talk. If it stays quiet for 25 seconds she goes to sleep and greets you again when you return.

| Say | UV does |
|---|---|
| "Open Firefox" / "Open Spotify" | Opens the app, or focuses it if it is already open |
| "Open YouTube" | Opens the site |
| "Play lo-fi music on YouTube" | Finds the top result and plays it |
| "Pause" / "Resume" / "Next song" | Controls the active player |
| "Scroll down" / "Scroll to the top" | Scrolls the focused window |
| "Volume up" / "Set volume to 30" / "Mute" | Changes the volume and reports the real level |
| "Brightness to 50 percent" | Sets and confirms the real brightness |
| "What's my battery?" / "System status" | Reads real values from your system |
| "Turn off Wi-Fi" / "Is Bluetooth on?" | Toggles or reports the real state |
| "Take a screenshot" / "Lock the screen" | Saves to `~/Pictures` / locks |
| "What's the weather?" / "What time is it?" | Answers directly |
| "Create a folder called Notes in Documents" | Creates it |
| "Make a file todo.txt saying buy milk" | Saves it |
| "Delete the Notes folder" | Asks first, then moves it to the trash |
| "Call mom on WhatsApp" | Confirms, then places the call |
| "How do I set up Bluetooth on Arch?" | Reads the Arch Wiki and explains |
| "Focus mode on" / "Focus mode off" | Quiet, one-sentence replies, red visual |
| "Go to sleep" | Says goodnight and waits for "Hey UV" |
| "Shut down UV" | Exits |

### Focus mode

"Focus mode on" is for when you are concentrating. UV keeps answers to one short sentence, drops the jokes and small talk, skips the weather on wake, and the visual turns red. "Focus mode off" restores normal behavior.

### Interrupting her

Say "stop", "enough", "quiet" or "shut up" while she is talking. She stops, beeps, and starts listening. With speakers (not headphones), UV can hear herself, so voice interruption is less reliable. The `SUPER SHIFT + U` hotkey always works.

## The visual (`uv_ui.py`)

A separate window that UV drives over local UDP (`127.0.0.1:47474`). If the window is not running, UV works normally.

- **Blue** is normal, **red** is focus mode, on a pure black background.
- A **heartbeat** pulse swells the band. It is slow while sleeping and fast while thinking.
- The band **vibrates with her real voice loudness** while she speaks.
- **Move the mouse over it** for watery ripples that travel around the twist. **Click** for a splash. The band tilts toward your pointer.

Options: `--frameless` removes the title bar, and `--low` lowers detail on slower machines. Test keys: `F` toggles focus, `Space` toggles speaking, and `Esc` or `Q` quits.

## Configuration

All settings are at the top of `uv.py`:

| Setting | Purpose |
|---|---|
| `LLM` | Ollama model used for open-ended requests |
| `STT_MODEL` | Whisper size (`small.en` default, `medium.en` is more accurate but slower) |
| `PIPER_MODEL` | Path to the voice model |
| `CITY` | City used for the weather |
| `WEATHER_REPEAT_MIN` | Do not repeat the weather if woken again within this many minutes (0 = always) |
| `BRIGHTNESS_DEVICE` | Set if `brightnessctl` picks the wrong panel (see `brightnessctl -l`) |
| `TERMINAL` | Terminal used for `sudo` commands |
| `STT_PROMPT` | Vocabulary hint for Whisper. Add song, artist, app and contact names you use often |

## Safety

UV has broad control, so these guards are built in:

- **Files:** limited to your home folder. Deleting moves items to the trash, so it is recoverable, and only after a spoken yes. `~/.ssh`, `~/.gnupg`, `~/.config`, `~/.local` and `~/uv` are protected. Overwrites and edits keep a `.bak` backup.
- **Commands:** destructive patterns (`rm -rf ~`, `mkfs`, `dd` to a disk, fork bombs) are always refused. Commands that change the system (`rm`, `mv`, `pacman -S/-R`, `systemctl`, and so on) need a spoken confirmation.
- **Passwords:** UV never handles them. `sudo` commands open in a terminal where you type the password yourself.
- **Keyboard control:** Super-key shortcuts are disabled so voice cannot trigger compositor binds.
- **Calls:** UV always asks before dialing.

Voice recognition and a small local model can make mistakes. Listen to confirmations before saying "yes".

## Troubleshooting

| Problem | Fix |
|---|---|
| Nothing happens, no `[tool]` or `[direct]` line | The AI answered without acting. Rephrase, or check the terminal for the `[tool]` and `->` lines to see what really ran |
| She never hears me | Wrong microphone. List devices with `python -c "import sounddevice as sd; print(sd.query_devices())"` and set `device=<index>` in `RawInputStream` |
| Mishears names or songs | Add them to `STT_PROMPT` |
| No voice | Look for `Piper error:` in the terminal. Check the `PIPER_MODEL` path |
| `ModuleNotFoundError` | Run with the venv: `~/uv/.venv/bin/python` |
| Brightness does nothing | Run `uv.py --check`, then set `BRIGHTNESS_DEVICE` |
| YouTube only opens search results | Install `yt-dlp` |
| Pause and resume do nothing | Install `playerctl` and make sure a player or video tab is open |
| Scrolling does nothing | Install `wtype`, and focus the target window first |
| WhatsApp cannot find the call button | The terminal and UV print the button labels she saw, so use them to adjust the selector in `whatsapp_call`. Make sure a call icon appears in WhatsApp Web |
| The visual is slow | Run with `--low` or shrink the window |

## Known limitations

- WhatsApp calling uses WhatsApp Web, so it depends on WhatsApp's page layout and on call support being enabled for your account. The first call needs a one-time QR scan and microphone permission.
- Voice interruption on speakers is unreliable without echo cancellation. Use headphones, PipeWire echo cancellation, or the hotkey.
- The 7B model is good but not perfect. Common commands are routed in code for exactly this reason.
- Weather uses the free wttr.in service, which needs an internet connection.

## Project layout

```
~/uv/
├── uv.py             # the agent: ears, voice, router, tools, brain
├── uv_ui.py          # the Möbius band visual
├── contacts.json     # your WhatsApp contacts (private, git-ignored)
└── README.md
```

## Recommended `.gitignore`

```
.venv/
__pycache__/
contacts.json
*.bak
```

## Roadmap

- Custom "Hey UV" wake word (openWakeWord)
- Streaming replies so she starts speaking sooner
- Tray or bar indicator for awake and asleep
- More skills: calendar, notes, package management by voice

## License

Choose a license before publishing, for example MIT.

## Acknowledgements

[faster-whisper](https://github.com/SYSTRAN/faster-whisper), [Piper](https://github.com/OHF-Voice/piper1-gpl), [Ollama](https://ollama.com), [Playwright](https://playwright.dev), [pygame](https://www.pygame.org), and the [Arch Wiki](https://wiki.archlinux.org).