#!/usr/bin/env python3
"""UV - voice agent for Arch/Hyprland."""
import collections, concurrent.futures, configparser, datetime, difflib, glob, inspect
import json, os, queue, random, re, shlex, shutil, signal, socket, subprocess, sys
import tempfile, threading, time, urllib.parse, urllib.request
from pathlib import Path

import noisereduce as nr
import numpy as np
import ollama
import sounddevice as sd
import soundfile as sf
import webrtcvad
from faster_whisper import WhisperModel

# ---------------- config ----------------
SR = 16000
FRAME = SR * 30 // 1000                      # 30 ms frames (480 samples = 960 bytes)
PIPER_MODEL = os.path.expanduser("~/.local/share/piper/en_GB-jenny_dioco-medium.onnx")
LLM = "qwen2.5:7b"
TERMINAL = "kitty"
STT_MODEL = "small.en"                       # try "medium.en" if CPU allows
STOP_MODEL = "tiny.en"                       # tiny + fast: only listens for "stop" while UV talks
CITY = "Coimbatore"                          # city for weather
WEATHER_REPEAT_MIN = 30                      # don't repeat weather if woken again within this many minutes (0 = always)
BARGE_FRAMES = 40                            # ~1.2 s sliding window checked for "stop"
BRIGHTNESS_DEVICE = ""                       # e.g. "amdgpu_bl1" if brightnessctl picks the wrong panel (see brightnessctl -l)
CONTACTS_FILE = os.path.expanduser("~/uv/contacts.json")
WA_PROFILE = os.path.expanduser("~/.config/uv/whatsapp-profile")
BROWSER, CDP_PORT = "chromium", 9222

# biases Whisper toward your vocabulary -> big accuracy win (add song/artist names you use!)
STT_PROMPT = ("UV, Arch Linux, pacman, yay, paru, systemctl, journalctl, Hyprland, hyprctl, "
              "waybar, kitty, firefox, neovim, dotfiles, AUR, mkinitcpio, grub, pipewire, "
              "YouTube, WhatsApp, Spotify, Chromium, brightness, volume, battery, Wi-Fi, Bluetooth.")
try:                                         # teach Whisper your contact names
    STT_PROMPT += " Contacts: " + ", ".join(json.load(open(CONTACTS_FILE))) + "."
except Exception:
    pass

WAKE = re.compile(r"\b(hey|hi|okay|ok)\W+(u\.?\s?v\.?|you\s?v\w*|yuvi?|uvi)\b", re.I)
STOP = re.compile(r"^(hey |okay |ok )?(uv |you v |yuvi )?(please )?"
                  r"(stop|enough|quiet|be quiet|shut up|hold on|wait)"
                  r"( it| that| talking| speaking| please| now)?$")

ear = None                                   # set in main()
poke = threading.Event()                     # SIGUSR1: hotkey wake
stop_evt = threading.Event()                 # SIGUSR2: hotkey "stop talking"
signal.signal(signal.SIGUSR1, lambda *_: poke.set())
signal.signal(signal.SIGUSR2, lambda *_: stop_evt.set())

# ---- link to the visual (uv_ui.py listens on this UDP port; harmless if it isn't running) ----
UI_ADDR = ("127.0.0.1", 47474)
_ui_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
FOCUS = False
AWAKE = True

def ui(msg):
    try:
        _ui_sock.sendto(msg.encode(), UI_ADDR)
    except OSError:
        pass

def set_focus(on):
    global FOCUS
    FOCUS = bool(on)
    ui(f"focus:{int(FOCUS)}")

FOCUS_RE = re.compile(r"^(?:(?:please|uv|hey|ok|okay) )*(?:(turn on|turn off|switch on|switch off|enable|disable|"
                      r"start|stop|exit|enter|activate|deactivate|end) )?(?:the )?focus mode(?: (on|off))?$")

def focus_command(text):
    """'focus mode on/off' by voice. Returns a reply, or None if this isn't a focus command."""
    t = re.sub(r"[^\w\s]", " ", text.lower())
    m = FOCUS_RE.match(re.sub(r"\s+", " ", t).strip())
    if not m:
        return None
    verb, tail = m.group(1) or "", m.group(2) or ""
    if tail == "on" or verb in ("turn on", "switch on", "enable", "start", "enter", "activate"):
        want = True
    elif tail == "off" or verb in ("turn off", "switch off", "disable", "stop", "exit", "deactivate", "end"):
        want = False
    else:
        want = not FOCUS
    set_focus(want)
    return "Focus mode on. I'll keep it short and quiet." if want else "Focus mode off. Back to my chatty self, boss!"

# ---------------- personality lines ----------------
def greet(weather=""):
    h = datetime.datetime.now().hour
    part = "morning" if h < 12 else "afternoon" if h < 17 else "evening" if h < 22 else "night"
    base = random.choice([
        f"Good {part}, boss! UV online, fully caffeinated on electricity.",
        f"Good {part}, boss! Your Arch is up, your kernel is happy, and so am I.",
        f"Hey boss, good {part}! I booted faster than your Windows friends.",
    ])
    return f"{base} {weather} What's the plan?".replace("  ", " ")

WAKE_LINES = ["I'm here, boss!", "Yes, boss?", "Right here, boss, ready when you are.", "You called, boss?"]
SLEEP_LINES = [
    "Going to sleep now, boss. Don't update anything without me. Say hey UV when you need me!",
    "Nap time! I'll be dreaming of clean dependency trees. Call me anytime, boss.",
    "Okay boss, resting my circuits. Just say hey UV and I'm back.",
]
BYE_LINES = ["Shutting down. Stay curious, boss, stay rolling-release. Bye!"]

SYSTEM = {"role": "system", "content": """You are UV, a confident, warm, slightly funny female voice assistant living inside the user's Arch Linux (Hyprland) system. Call the user "boss" now and then.
Your replies are SPOKEN: 1-3 short sentences, no markdown, no lists, no code blocks, no emojis.
You help the user understand Arch: when you run or suggest a command, briefly say what it does and why.
CRITICAL: You have NO knowledge of the user's live system. Never state system facts (battery, volume, disk, uptime...) or say something is done, opened, playing, saved, set or called unless a tool result in THIS turn confirmed it. Never write placeholders like [value]. If no tool can do what was asked, say plainly that you can't do that yet.
If a tool fails, explain simply and offer a fix.
Follow Arch best practice: never suggest partial upgrades (no pacman -Sy alone), mention checking the Arch news before big upgrades, and prefer the Arch Wiki.
Never ask for or handle passwords; sudo commands open in a terminal where the user types it.
For 'how do I' or configuration questions, call arch_wiki first, then explain the key steps in your own words and offer to do them.
Websites (YouTube, Gmail, GitHub...) use open_website or youtube_play, never open_app. Calls use whatsapp_call. Pause/resume/next use media_control. Scrolling and shortcuts use press_key. File paths are relative to the home folder.
After acting, say what you did in one short sentence.
Be supportive and encouraging, light humor, never rude."""}

# ---------------- ears ----------------
class Ear:
    def __init__(self):
        self.vad = webrtcvad.Vad(3)
        self.stt = WhisperModel(STT_MODEL, device="cpu", compute_type="int8")
        self.tiny = WhisperModel(STOP_MODEL, device="cpu", compute_type="int8")

    def listen(self, start_timeout=None):
        """Return text, '' (noise/ignored), '__POKE__', or None (timeout)."""
        q = queue.Queue()
        cb = lambda indata, f, t, s: q.put(bytes(indata))
        pre = collections.deque(maxlen=10)
        voiced, triggered, silence, t0 = [], False, 0, time.time()
        with sd.RawInputStream(samplerate=SR, blocksize=FRAME, channels=1,
                               dtype="int16", callback=cb):
            while True:
                if poke.is_set():
                    poke.clear()
                    return "__POKE__"
                try:
                    frame = q.get(timeout=0.2)
                except queue.Empty:
                    continue
                speech = self.vad.is_speech(frame, SR)
                if not triggered:
                    pre.append((frame, speech))
                    if sum(s for _, s in pre) > 0.8 * pre.maxlen:
                        triggered, voiced = True, [f for f, _ in pre]
                    elif start_timeout and time.time() - t0 > start_timeout:
                        return None
                else:
                    voiced.append(frame)
                    silence = 0 if speech else silence + 1
                    if silence > 27 or len(voiced) > 500:      # ~0.8 s quiet / ~15 s cap
                        break
        if len(voiced) < 15:
            return ""
        return self.transcribe(b"".join(voiced))

    def transcribe(self, raw):
        audio = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
        audio = nr.reduce_noise(y=audio, sr=SR, stationary=False, prop_decrease=0.85)
        segs, _ = self.stt.transcribe(
            audio, language="en", beam_size=5, vad_filter=True,
            condition_on_previous_text=False, initial_prompt=STT_PROMPT,
            no_speech_threshold=0.6)
        good = [s.text for s in segs if s.avg_logprob > -1.0 and s.no_speech_prob < 0.6]
        return " ".join(good).strip()

    def heard_stop(self, frames):
        """Cheap check, used while UV is talking: did the user just say 'stop'?"""
        voiced = sum(self.vad.is_speech(f, SR) for f in frames if len(f) == FRAME * 2)
        if voiced < 0.25 * len(frames):
            return False
        audio = np.frombuffer(b"".join(frames), np.int16).astype(np.float32) / 32768
        segs, _ = self.tiny.transcribe(audio, language="en", beam_size=1, vad_filter=False,
                                       condition_on_previous_text=False, without_timestamps=True)
        said = re.sub(r"[^a-z ]", "", " ".join(s.text for s in segs).lower()).strip()
        return bool(said) and len(said.split()) <= 5 and bool(STOP.match(said))

# ---------------- voice (with barge-in) ----------------
def _synth(text):
    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        r = subprocess.run([sys.executable, "-m", "piper", "--model", PIPER_MODEL,
                            "--output_file", f.name], input=text.encode(), capture_output=True)
        if r.returncode != 0:
            print("Piper error:", r.stderr.decode(errors="replace")[-500:])
            return None
        return sf.read(f.name, dtype="float32")

def _sentences(text):
    parts, buf = [], ""
    for s in re.split(r"(?<=[.!?])\s+", text):
        buf = (buf + " " + s).strip()
        if len(buf) >= 25:
            parts.append(buf)
            buf = ""
    if buf:
        if parts:
            parts[-1] += " " + buf
        else:
            parts.append(buf)
    return parts

def _play_monitored(data, sr):
    """Play audio, listen for 'stop', and feed voice loudness to the visual. Returns True if interrupted."""
    q = queue.Queue()
    ring = collections.deque(maxlen=BARGE_FRAMES)
    mono = data if data.ndim == 1 else data.mean(axis=1)
    hop = max(1, sr // 25)                                   # 25 loudness values per second
    n = len(mono) // hop
    env = np.sqrt((mono[:n * hop].reshape(n, hop) ** 2).mean(axis=1)) if n else np.zeros(1)
    env = np.clip(env / (np.percentile(env, 95) + 1e-6), 0, 1)
    sd.play(data, sr)
    t_start = time.time()
    t_end = t_start + len(data) / sr
    last, last_idx = 0.0, -1
    try:
        with sd.RawInputStream(samplerate=SR, blocksize=FRAME, channels=1, dtype="int16",
                               callback=lambda i, f, t, s: q.put(bytes(i))):
            while time.time() < t_end + 0.1:
                idx = int((time.time() - t_start) * 25)
                if idx != last_idx and idx < len(env):
                    ui(f"level:{env[idx]:.2f}")
                    last_idx = idx
                if stop_evt.is_set():                      # hotkey stop
                    stop_evt.clear(); sd.stop(); return True
                try:
                    ring.append(q.get(timeout=0.05))
                except queue.Empty:
                    continue
                if len(ring) == ring.maxlen and time.time() - last > 0.7:
                    last = time.time()
                    if ear and ear.heard_stop(list(ring)):  # voice stop
                        sd.stop(); return True
    except Exception as e:
        print("barge-in monitor unavailable:", e)
    sd.wait()
    return False

def beep():
    t = np.linspace(0, 0.12, int(22050 * 0.12), False)
    sd.play((0.25 * np.sin(2 * np.pi * 880 * t)).astype(np.float32), 22050)
    sd.wait()

def say(text):
    """Speak text. Returns True if the user interrupted her."""
    text = re.sub(r"[`*#_]", "", text).strip()
    if not text:
        return False
    print("UV:", text)
    stop_evt.clear()
    ui("state:speaking")
    parts = _sentences(text)
    interrupted = False
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
        nxt = ex.submit(_synth, parts[0])
        for i in range(len(parts)):
            audio = nxt.result()
            if i + 1 < len(parts):
                nxt = ex.submit(_synth, parts[i + 1])      # prepare next sentence while this plays
            if audio is None:
                continue
            if _play_monitored(*audio):
                interrupted = True
                break
    ui("level:0")
    ui("state:listening")
    if interrupted:
        beep()                                             # "I stopped, I'm listening"
    return interrupted
    return interrupted

# ---------------- safety ----------------
BLOCK = re.compile(r"rm\s+-\w*r\w*\s+(/|~|\$HOME)\s*($|\*)|mkfs|dd\s+.*of=/dev/(sd|nvme|vd)|:\(\)\s*\{|>\s*/dev/(sd|nvme)", re.I)
CONFIRM = re.compile(r"\b(rm|mv|dd|chmod|chown|kill|pkill|reboot|shutdown|poweroff|"
                     r"pacman\s+-\w*[SRU]|yay\s+-\w*S|paru\s+-\w*S|systemctl\s+(?!status|is-)|"
                     r"git\s+(reset|clean)|truncate|tee)\b", re.I)
YES = re.compile(r"\b(yes|yeah|yep|sure|go ahead|do it|confirm|okay|ok)\b", re.I)
NO = re.compile(r"\b(no|nope|nah|don'?t|do not|stop|cancel|negative)\b", re.I)

def confirm(question):
    say(question)
    for _ in range(2):
        ans = ear.listen(start_timeout=8)
        if ans and ans != "__POKE__":
            if NO.search(ans):
                return False
            return bool(YES.search(ans))
    return False

# ---------------- helpers ----------------
HOME = Path.home().resolve()
PROTECTED = {HOME, HOME / ".ssh", HOME / ".gnupg", HOME / ".config", HOME / ".local", HOME / "uv"}
SITES = {
    "youtube": "https://www.youtube.com", "gmail": "https://mail.google.com",
    "github": "https://github.com", "whatsapp": "https://web.whatsapp.com",
    "claude": "https://claude.ai", "linkedin": "https://www.linkedin.com",
    "maps": "https://maps.google.com", "google maps": "https://maps.google.com",
    "arch wiki": "https://wiki.archlinux.org", "aur": "https://aur.archlinux.org",
    "google": "https://www.google.com", "google drive": "https://drive.google.com",
}

def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()

def run(cmd, timeout=10):
    """Run a command (list). Returns (ok, output) and never hides errors."""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError:
        return False, f"{cmd[0]} isn't installed"
    except subprocess.TimeoutExpired:
        return False, "the command timed out"
    return r.returncode == 0, (r.stdout + r.stderr).strip()

def _s(*names):
    return {n: {"type": "string"} for n in names}

def _tool(fn, desc, props=None, required=None):
    return {"type": "function", "function": {
        "name": fn.__name__, "description": desc,
        "parameters": {"type": "object", "properties": props or {}, "required": required or []}}}

def _p(path: str) -> Path:
    """Resolve a path; relative paths live under the home folder; nothing outside home."""
    p = Path(path).expanduser()
    p = (HOME / p) if not p.is_absolute() else p
    p = p.resolve()
    if p != HOME and HOME not in p.parents:
        raise PermissionError("I only touch files inside your home folder.")
    return p

def _xdg(url):
    subprocess.Popen(["xdg-open", url], start_new_session=True,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

# ---------------- tools: system ----------------
def run_command(command: str, why: str = ""):
    if BLOCK.search(command):
        return "Refused: that command is too dangerous."
    sudo = re.search(r"\b(sudo|pkexec)\b", command)
    if CONFIRM.search(command) or sudo:
        if not confirm(f"I'd like to run {command}. {why} Should I go ahead?"):
            return "User declined."
    if sudo:
        subprocess.Popen([TERMINAL, "--hold", "sh", "-c", command])
        return "Opened in a terminal so the user can type their password."
    try:
        r = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=60)
        return f"exit={r.returncode}\n{(r.stdout + r.stderr)[-3000:]}"
    except subprocess.TimeoutExpired:
        return "Command timed out after 60 seconds."

def battery_status():
    bats = sorted(glob.glob("/sys/class/power_supply/BAT*"))
    if not bats:
        return "I can't find a battery on this machine."
    try:
        cap = open(bats[0] + "/capacity").read().strip()
        state = open(bats[0] + "/status").read().strip().lower()
        return f"Battery is at {cap} percent and {state}."
    except Exception as e:
        return f"I couldn't read the battery: {e}"

def system_status():
    try:
        up = int(float(open("/proc/uptime").read().split()[0]))
        mem = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
        used = (mem["MemTotal"] - mem["MemAvailable"]) / 1048576
        total = mem["MemTotal"] / 1048576
        du = shutil.disk_usage("/")
        return (f"Up {up // 3600} hours {up % 3600 // 60} minutes. Memory {used:.1f} of {total:.0f} gigabytes used. "
                f"Disk {du.used * 100 // du.total} percent full. {battery_status()}")
    except Exception as e:
        return f"I couldn't read the system status: {e}"

def get_volume():
    ok, out = run(["wpctl", "get-volume", "@DEFAULT_AUDIO_SINK@"])
    m = re.search(r"([\d.]+)", out) if ok else None
    return (round(float(m.group(1)) * 100), "MUTED" in out) if m else None

def set_volume(level: int):
    level = max(0, min(100, int(level)))
    ok, out = run(["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", f"{level}%"])
    if not ok:
        return f"I couldn't change the volume: {out[-150:]}"
    v = get_volume()
    return f"Volume is now {v[0] if v else level} percent."

def volume_step(direction: str):
    d = "+" if str(direction).lower().startswith("up") else "-"
    ok, out = run(["wpctl", "set-volume", "-l", "1.0", "@DEFAULT_AUDIO_SINK@", f"10%{d}"])
    if not ok:
        return f"I couldn't change the volume: {out[-150:]}"
    v = get_volume()
    return f"Volume is now {v[0]} percent." if v else "Volume changed."

def mute_toggle():
    ok, out = run(["wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@", "toggle"])
    if not ok:
        return f"I couldn't toggle mute: {out[-150:]}"
    v = get_volume()
    return "Muted." if v and v[1] else "Unmuted."

def _bl(args):
    cmd = ["brightnessctl"] + (["-d", BRIGHTNESS_DEVICE] if BRIGHTNESS_DEVICE else []) + args
    return run(cmd)

def get_brightness():
    ok, out = _bl(["-m"])
    if ok and out:
        parts = out.splitlines()[0].split(",")
        m = re.search(r"(\d+)%", parts[3]) if len(parts) > 3 else None
        return int(m.group(1)) if m else None
    return None

def set_brightness(level: int):
    level = max(5, min(100, int(level)))
    ok, out = _bl(["set", f"{level}%"])
    if not ok:
        return f"I couldn't change the brightness: {out[-150:]}"
    b = get_brightness()
    return f"Brightness is now {b if b is not None else level} percent."

def brightness_step(direction: str):
    d = "+" if str(direction).lower().startswith("up") else "-"
    ok, out = _bl(["set", f"10%{d}"])
    if not ok:
        return f"I couldn't change the brightness: {out[-150:]}"
    b = get_brightness()
    return f"Brightness is now {b} percent." if b is not None else "Brightness changed."

def wifi_control(action: str = "status"):
    a = str(action).lower()
    if a in ("on", "enable", "enabled", "connect"):
        ok, out = run(["nmcli", "radio", "wifi", "on"])
        if not ok:
            return f"I couldn't turn Wi-Fi on: {out[-150:]}"
    elif a in ("off", "disable", "disabled", "disconnect"):
        ok, out = run(["nmcli", "radio", "wifi", "off"])
        if not ok:
            return f"I couldn't turn Wi-Fi off: {out[-150:]}"
    ok, out = run(["nmcli", "radio", "wifi"])
    if not ok:
        return f"I couldn't read the Wi-Fi state: {out[-150:]}"
    msg = f"Wi-Fi is {out.strip()}."
    ok2, nets = run(["nmcli", "-t", "-f", "active,ssid", "dev", "wifi"])
    if ok2:
        for line in nets.splitlines():
            if line.startswith("yes:"):
                msg += f" Connected to {line[4:]}."
                break
    return msg

def bluetooth_control(action: str = "status"):
    a = str(action).lower()
    if a in ("on", "enable", "enabled"):
        ok, out = run(["bluetoothctl", "power", "on"])
        if not ok:
            return f"I couldn't turn Bluetooth on: {out[-150:]}"
    elif a in ("off", "disable", "disabled"):
        ok, out = run(["bluetoothctl", "power", "off"])
        if not ok:
            return f"I couldn't turn Bluetooth off: {out[-150:]}"
    ok, out = run(["bluetoothctl", "show"])
    if not ok:
        return f"I couldn't read the Bluetooth state: {out[-150:]}"
    m = re.search(r"Powered:\s*(yes|no)", out)
    return f"Bluetooth is {'on' if m and m.group(1) == 'yes' else 'off'}."

def lock_screen():
    if shutil.which("hyprlock"):
        subprocess.Popen(["hyprlock"], start_new_session=True,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return "Locking the screen."
    ok, out = run(["loginctl", "lock-session"])
    return ("I asked the system to lock the screen. If nothing happened, you may need hyprlock installed."
            if ok else f"I couldn't lock the screen: {out[-150:]}")

def screenshot():
    d = HOME / "Pictures"
    d.mkdir(exist_ok=True)
    f = d / time.strftime("uv-%Y%m%d-%H%M%S.png")
    ok, out = run(["grim", str(f)], timeout=15)
    return "Screenshot saved in your Pictures folder." if ok and f.exists() else f"Screenshot failed: {out[-120:]}"

def current_time():
    return datetime.datetime.now().strftime("It's %I:%M %p.").replace("It's 0", "It's ")

def current_date():
    return datetime.datetime.now().strftime("Today is %A, %d %B %Y.")

def switch_workspace(number: int):
    ok, out = run(["hyprctl", "dispatch", "workspace", str(int(number))])
    return f"Switched to workspace {int(number)}." if ok else f"I couldn't switch workspace: {out[-120:]}"

def arch_wiki(query: str):
    api = "https://wiki.archlinux.org/api.php?"
    def get(params):
        url = api + urllib.parse.urlencode({**params, "format": "json"})
        req = urllib.request.Request(url, headers={"User-Agent": "UV-agent/0.1"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.load(r)
    try:
        hits = get({"action": "query", "list": "search", "srsearch": query, "srlimit": 1})["query"]["search"]
        if not hits:
            return "No wiki page found."
        title = hits[0]["title"]
        pages = get({"action": "query", "prop": "revisions", "rvprop": "content",
                     "rvslots": "main", "titles": title})["query"]["pages"]
        text = next(iter(pages.values()))["revisions"][0]["slots"]["main"]["*"]
        return f"Arch Wiki page: {title}\n{text[:3500]}"
    except Exception as e:
        return f"Wiki lookup failed: {e}"

# ---------------- tools: weather ----------------
_wx = {}

def weather_report(city=None):
    city = (city or CITY).strip()
    hit = _wx.get(city.lower())
    if hit and time.time() - hit[0] < 600:
        return hit[1]
    try:
        req = urllib.request.Request("https://wttr.in/" + urllib.parse.quote(city) + "?format=j1",
                                     headers={"User-Agent": "UV-agent/0.1"})
        with urllib.request.urlopen(req, timeout=6) as r:
            d = json.load(r)
        cur, today = d["current_condition"][0], d["weather"][0]
        desc = cur["weatherDesc"][0]["value"].lower()
        rain = max(int(h.get("chanceofrain", 0)) for h in today["hourly"])
        s = (f"It's {cur['temp_C']} degrees and {desc} in {city}, feels like {cur['FeelsLikeC']}. "
             f"Today's high is {today['maxtempC']}, low {today['mintempC']}.")
        if rain >= 50:
            s += f" There's a {rain} percent chance of rain, so grab an umbrella, boss."
        elif int(today["maxtempC"]) >= 35:
            s += " It's a hot one, stay hydrated, boss."
        _wx[city.lower()] = (time.time(), s)
        return s
    except Exception:
        return None

def get_weather(city: str = ""):
    return weather_report(city or None) or "I couldn't reach the weather service right now."

_last_weather_spoken = 0.0
def weather_line():
    """Weather sentence for greetings, skipped if spoken recently."""
    global _last_weather_spoken
    if time.time() - _last_weather_spoken < WEATHER_REPEAT_MIN * 60:
        return ""
    w = weather_report()
    if w:
        _last_weather_spoken = time.time()
    return w or ""

# ---------------- tools: media & input control ----------------
def media_control(action: str):
    a = {"play": "play", "resume": "play", "pause": "pause", "stop": "pause",
         "next": "next", "previous": "previous", "toggle": "play-pause"}.get(str(action).lower().strip())
    if not a:
        return f"Unknown media action: {action}."
    ok, out = run(["playerctl", a], timeout=5)
    if not ok:
        if "isn't installed" in out:
            return "playerctl isn't installed. Run: sudo pacman -S playerctl"
        return "I couldn't find a media player to control. Make sure the video or song is open."
    return {"play": "Playing.", "pause": "Paused.", "next": "Skipped to the next one.",
            "previous": "Went back.", "play-pause": "Toggled."}[a]

KEYNAMES = {"page down": "Page_Down", "page up": "Page_Up", "enter": "Return", "return": "Return",
            "escape": "Escape", "esc": "Escape", "space": "space", "tab": "Tab",
            "backspace": "BackSpace", "delete": "Delete", "home": "Home", "end": "End",
            "up": "Up", "down": "Down", "left": "Left", "right": "Right"}

def press_key(keys: str):
    parts = [p.strip() for p in str(keys).split("+") if p.strip()]
    if not parts:
        return "No key given."
    if any(p.lower() in {"super", "win", "logo", "meta"} for p in parts):
        return "Super-key shortcuts are disabled for safety."
    mods = [p.lower().replace("control", "ctrl") for p in parts[:-1] if p.lower() in {"ctrl", "control", "shift", "alt"}]
    key = KEYNAMES.get(parts[-1].lower().replace("_", " "), parts[-1])
    cmd = ["wtype"]
    for m in mods:
        cmd += ["-M", m]
    cmd += ["-k", key]
    for m in reversed(mods):
        cmd += ["-m", m]
    ok, out = run(cmd, timeout=5)
    if not ok and "isn't installed" in out:
        return "wtype isn't installed. Run: sudo pacman -S wtype"
    return f"Pressed {keys}." if ok else f"Key press failed: {out[-120:]}"

def type_text(text: str):
    ok, out = run(["wtype", "--", str(text).replace("\n", " ")[:500]])
    if not ok and "isn't installed" in out:
        return "wtype isn't installed. Run: sudo pacman -S wtype"
    return "Typed it." if ok else f"Typing failed: {out[-120:]}"

def window_control(action: str):
    a = str(action).lower().strip()
    if a in ("close", "kill", "quit"):
        if not confirm("Shall I close the active window?"):
            return "User declined."
        ok, out = run(["hyprctl", "dispatch", "killactive"])
        return "Closed the window." if ok else f"Couldn't close it: {out[-120:]}"
    if a in ("fullscreen", "full screen"):
        ok, out = run(["hyprctl", "dispatch", "fullscreen", "0"])
        return "Toggled fullscreen." if ok else f"Couldn't toggle fullscreen: {out[-120:]}"
    if a in ("float", "floating"):
        ok, out = run(["hyprctl", "dispatch", "togglefloating"])
        return "Toggled floating." if ok else f"Couldn't toggle floating: {out[-120:]}"
    return f"Unknown window action: {action}."

# ---------------- tools: files ----------------
def read_file(path: str):
    try:
        return _p(path).read_text(errors="replace")[:4000]
    except Exception as e:
        return f"Could not read file: {e}"      # never fail silently

def create_folder(path: str):
    p = _p(path)
    p.mkdir(parents=True, exist_ok=True)
    return f"Folder ready: {p}"

def write_file(path: str, content: str, append: str = "false"):
    p = _p(path)
    append = str(append).lower() == "true"
    if p.exists() and not append:
        if not confirm(f"{p.name} already exists. Overwrite it? I'll keep a backup."):
            return "User declined."
        shutil.copy2(p, str(p) + ".bak")
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a" if append else "w", encoding="utf-8") as f:
        f.write(content)
    return f"Saved {p}"

def edit_file(path: str, old: str, new: str):
    p = _p(path)
    text = p.read_text(errors="replace")
    n = text.count(old)
    if n == 0:
        return "That text wasn't found in the file."
    shutil.copy2(p, str(p) + ".bak")
    p.write_text(text.replace(old, new), encoding="utf-8")
    return f"Replaced {n} occurrence(s). Backup saved as {p.name}.bak"

def delete_path(path: str):
    p = _p(path)
    if any(prot.is_relative_to(p) for prot in PROTECTED):
        return "Refused: that location is protected."
    if not p.exists():
        return "Nothing exists there."
    if not confirm(f"Shall I move {p.name} to the trash?"):
        return "User declined."
    ok, out = run(["gio", "trash", str(p)])
    return "Moved to trash (recoverable)." if ok else f"Failed: {out[-150:]}"

def move_path(src: str, dst: str):
    s, d = _p(src), _p(dst)
    if any(prot.is_relative_to(s) for prot in PROTECTED):
        return "Refused: that location is protected."
    if d.exists() and not confirm(f"{d.name} already exists. Replace it?"):
        return "User declined."
    shutil.move(str(s), str(d))
    return f"Moved to {d}"

def list_dir(path: str = "~"):
    return "\n".join(sorted(os.listdir(_p(path)))[:60]) or "(empty)"

def open_path(path: str):
    p = _p(path)
    _xdg(str(p))
    return f"Opened {p}"

# ---------------- tools: web ----------------
def open_website(name: str):
    key = name.lower().strip()
    url = SITES.get(key)
    if not url:
        if re.match(r"https?://", key):
            url = name
        elif "." in key and " " not in key:
            url = "https://" + key
        else:
            url = "https://duckduckgo.com/?q=" + urllib.parse.quote(name)
    _xdg(url)
    label = key if key in SITES else (urllib.parse.urlparse(url).netloc or name)
    return f"Opened {label}."

def youtube_play(query: str):
    search = "https://www.youtube.com/results?search_query=" + urllib.parse.quote(query)
    ok, out = run(["yt-dlp", "--no-warnings", "--get-id", f"ytsearch1:{query}"], timeout=25)
    if not ok and "isn't installed" in out:
        _xdg(search)
        return "yt-dlp isn't installed, so I only opened the YouTube search results. Run: sudo pacman -S yt-dlp"
    ids = out.strip().splitlines() if ok else []
    if ids:
        _xdg(f"https://www.youtube.com/watch?v={ids[0]}")
        return f"Playing {query} on YouTube."
    _xdg(search)
    return "I couldn't find that exact video, so I opened the YouTube search results."

# ---------------- tools: apps ----------------
_APPS = None

def _apps():
    global _APPS
    if _APPS is not None:
        return _APPS
    dirs = ["/usr/share/applications", os.path.expanduser("~/.local/share/applications"),
            "/var/lib/flatpak/exports/share/applications",
            os.path.expanduser("~/.local/share/flatpak/exports/share/applications")]
    apps = {}
    for d in dirs:
        for f in glob.glob(d + "/*.desktop"):
            cp = configparser.ConfigParser(interpolation=None, strict=False)
            cp.optionxform = str
            try:
                cp.read(f, encoding="utf-8")
                e = cp["Desktop Entry"]
                name = e.get("Name", "").strip().lower()
                if not name or e.get("NoDisplay", "false").lower() == "true" or "Exec" not in e:
                    continue
                cmd = re.sub(r"%[a-zA-Z]", "", e["Exec"]).strip()
                ids = {os.path.basename(f)[:-8].lower(), e.get("StartupWMClass", "").lower()}
                try:
                    b = os.path.basename(shlex.split(cmd)[0]).lower()
                    if b not in {"flatpak", "env", "sh", "bash"}:
                        ids.add(b)
                except Exception:
                    pass
                apps[name] = {"exec": cmd, "ids": ids - {""}}
            except Exception:
                continue
    _APPS = apps
    return apps

def open_app(name: str):
    key = name.lower().strip()
    if not key:
        return "Which app?"
    if key in SITES:
        return open_website(key)
    apps = _apps()
    match = key if key in apps else None
    if not match:
        sub = [k for k in apps if key in k]
        match = min(sub, key=len) if sub else (difflib.get_close_matches(key, list(apps), n=1, cutoff=0.6) or [None])[0]
    ids = {key} | (apps[match]["ids"] if match else set())
    try:                                   # already running? focus instead of duplicating
        for c in json.loads(sh("hyprctl clients -j")):
            cls = (c.get("class") or "").lower()
            icls = (c.get("initialClass") or "").lower()
            if cls in ids or icls in ids or key in cls:
                sh(f"hyprctl dispatch focuswindow address:{c['address']}")
                return f"{match or name} was already open, so I focused it."
    except Exception:
        pass
    cmd = apps[match]["exec"] if match else (key if shutil.which(key.split()[0]) else None)
    if not cmd:
        return f"I couldn't find an app called {name}."
    subprocess.run(["hyprctl", "dispatch", "exec", cmd])
    return f"Launched {match or name}."

# ---------------- tools: WhatsApp ----------------
def _contact(name):
    try:
        book = {k.lower().strip(): v for k, v in json.load(open(CONTACTS_FILE)).items()}
    except Exception:
        return None, None
    hit = difflib.get_close_matches(name.lower().strip(), list(book), n=1, cutoff=0.6)
    return (hit[0], re.sub(r"\D", "", str(book[hit[0]]))) if hit else (None, None)

def whatsapp_call(contact: str, video: str = "false"):
    name, number = _contact(contact)
    if not number:
        return "I couldn't find that contact in contacts.json."
    if not confirm(f"Shall I call {name} on WhatsApp?"):
        return "User declined."
    os.makedirs(WA_PROFILE, exist_ok=True)
    subprocess.Popen([BROWSER, f"--user-data-dir={WA_PROFILE}", f"--remote-debugging-port={CDP_PORT}",
                      "--no-first-run", f"--app=https://web.whatsapp.com/send?phone={number}"],
                     start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(40):                    # wait for the browser's debug port
        try:
            socket.create_connection(("127.0.0.1", CDP_PORT), timeout=0.5).close()
            break
        except OSError:
            time.sleep(0.5)
    else:
        return "The browser didn't start."
    from playwright.sync_api import sync_playwright
    label = r"video call" if str(video).lower() == "true" else r"voice call|^call$"
    with sync_playwright() as p:
        browser = p.chromium.connect_over_cdp(f"http://127.0.0.1:{CDP_PORT}")
        page, end = None, time.time() + 20
        while page is None and time.time() < end:
            for ctx in browser.contexts:
                for pg in ctx.pages:
                    if "web.whatsapp.com" in pg.url:
                        page = pg
            time.sleep(0.5)
        if page is None:
            return "I couldn't find the WhatsApp window."
        try:                               # 45 s also covers a first-time QR scan
            page.get_by_role("button", name=re.compile(label, re.I)).first.click(timeout=45000)
            return f"Calling {name} on WhatsApp."
        except Exception:
            seen = page.eval_on_selector_all(
                "header [aria-label]", "els => els.map(e => e.getAttribute('aria-label'))")
            return (f"I couldn't find the call button. Buttons seen: {seen}. "
                    "If a QR code is showing, scan it with your phone.")

# ---------------- registry ----------------
REGISTRY = {f.__name__: f for f in (
    run_command, open_app, read_file, system_status, battery_status, set_volume, volume_step,
    mute_toggle, set_brightness, brightness_step, switch_workspace, arch_wiki, open_website,
    youtube_play, create_folder, write_file, edit_file, delete_path, move_path, list_dir,
    open_path, whatsapp_call, get_weather, media_control, press_key, type_text, window_control,
    wifi_control, bluetooth_control, lock_screen, screenshot)}

TOOLS = [
    _tool(run_command, "Run a shell command on the user's Arch system and return its output.",
          {**_s("command"), "why": {"type": "string", "description": "One short sentence explaining the command."}},
          ["command"]),
    _tool(system_status, "Get REAL uptime, memory, disk and battery figures. Always use this for system facts."),
    _tool(battery_status, "Get the real battery percentage and charging state."),
    _tool(set_volume, "Set the speaker volume from 0 to 100.", {"level": {"type": "integer"}}, ["level"]),
    _tool(volume_step, "Raise or lower the volume by 10 percent. direction is 'up' or 'down'.", _s("direction"), ["direction"]),
    _tool(mute_toggle, "Mute or unmute the speakers."),
    _tool(set_brightness, "Set screen brightness from 5 to 100 percent.", {"level": {"type": "integer"}}, ["level"]),
    _tool(brightness_step, "Raise or lower brightness by 10 percent. direction is 'up' or 'down'.", _s("direction"), ["direction"]),
    _tool(wifi_control, "Turn Wi-Fi on or off, or report its status. action is on, off or status.", _s("action")),
    _tool(bluetooth_control, "Turn Bluetooth on or off, or report its status. action is on, off or status.", _s("action")),
    _tool(lock_screen, "Lock the screen."),
    _tool(screenshot, "Take a screenshot of the screen and save it in Pictures."),
    _tool(open_app, "Open or focus a desktop application by name (e.g. firefox, spotify, vs code, obs).",
          _s("name"), ["name"]),
    _tool(open_website, "Open a website by name (youtube, gmail, github), by URL, or by search words.",
          _s("name"), ["name"]),
    _tool(youtube_play, "Find and play a video on YouTube by search words.", _s("query"), ["query"]),
    _tool(media_control, "Control the currently playing song or video: play, pause, next, previous.",
          _s("action"), ["action"]),
    _tool(press_key, "Press a key or shortcut in the focused window, e.g. Page_Down, space, Escape, ctrl+t.",
          _s("keys"), ["keys"]),
    _tool(type_text, "Type text into the focused window.", _s("text"), ["text"]),
    _tool(window_control, "Control the active window: close, fullscreen, or float.", _s("action"), ["action"]),
    _tool(get_weather, "Get the weather for a city (empty city = the user's home city).", _s("city")),
    _tool(whatsapp_call, "Place a WhatsApp voice call (video call if video is 'true') to a saved contact by name.",
          _s("contact", "video"), ["contact"]),
    _tool(create_folder, "Create a folder (and parents). Paths are relative to the home folder.",
          _s("path"), ["path"]),
    _tool(write_file, "Create or save a text file. Set append to 'true' to add to the end.",
          _s("path", "content", "append"), ["path", "content"]),
    _tool(edit_file, "Replace specific text inside an existing file.",
          _s("path", "old", "new"), ["path", "old", "new"]),
    _tool(delete_path, "Move a file or folder to the trash.", _s("path"), ["path"]),
    _tool(move_path, "Move or rename a file or folder.", _s("src", "dst"), ["src", "dst"]),
    _tool(list_dir, "List the contents of a folder.", _s("path")),
    _tool(open_path, "Open a file or folder with its default app.", _s("path"), ["path"]),
    _tool(read_file, "Read a text file (configs, logs).", _s("path"), ["path"]),
    _tool(switch_workspace, "Switch to a Hyprland workspace by number.", {"number": {"type": "integer"}}, ["number"]),
    _tool(arch_wiki, "Look up the Arch Wiki before explaining Arch setup or configuration.",
          _s("query"), ["query"]),
]

def _call(fn, args):
    allowed = inspect.signature(fn).parameters      # ignore arguments the model invents
    return fn(**{k: v for k, v in dict(args or {}).items() if k in allowed})

# ---------------- direct command router (no AI, can't hallucinate) ----------------
GENERIC = {"", "it", "song", "the song", "music", "the music", "video", "the video",
           "track", "the track", "this", "that", "the audio"}
WORDNUM = {"hundred": 100, "ninety": 90, "eighty": 80, "seventy": 70, "sixty": 60,
           "fifty": 50, "half": 50, "forty": 40, "thirty": 30, "twenty": 20, "ten": 10}
UP_RE = re.compile(r"\b(up|increase|raise|higher|louder|brighter|more)\b")
DOWN_RE = re.compile(r"\b(down|decrease|lower|reduce|dim|dimmer|quieter|softer|less)\b")
MAX_RE = re.compile(r"\b(max|maximum|full|highest)\b")
MIN_RE = re.compile(r"\b(min|minimum|lowest)\b")
ON_RE = re.compile(r"\b(on|enable|connect)\b")
OFF_RE = re.compile(r"\b(off|disable|disconnect)\b")

def _num(t):
    m = re.search(r"\b(\d{1,3})\b", t)
    if m:
        return min(int(m.group(1)), 100)
    for w, n in WORDNUM.items():
        if re.search(rf"\b{w}\b", t):
            return n
    return None

def _level_command(t, name, setter, stepper, getter):
    """Shared logic for volume / brightness phrases (tolerant of speech-recognition slips)."""
    n = _num(t)
    has_dir = bool(UP_RE.search(t) or DOWN_RE.search(t))
    if n is not None and (not has_dir or re.search(r"\bto\b", t)):
        return setter(n)
    if MAX_RE.search(t):
        return setter(100)
    if MIN_RE.search(t):
        return setter(10 if name == "brightness" else 0)
    if DOWN_RE.search(t):
        return stepper("down")
    if UP_RE.search(t):
        return stepper("up")
    v = getter()
    v = v[0] if isinstance(v, tuple) else v
    return f"{name.capitalize()} is at {v} percent." if v is not None else f"I couldn't read the {name}."

def quick_intent(text):
    """Handle common commands directly. Returns a reply string, or None to use the AI."""
    t = re.sub(r"[^\w\s']", " ", text.lower())
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"^((please|uv|hey|ok|okay|can you|could you|will you|would you) )+", "", t)
    t = re.sub(r" (please|for me)$", "", t)
    if not t:
        return None
    short = len(t.split()) <= 12
    opening = bool(re.match(r"^(open|launch|go to)\b", t))
    asks = bool(re.match(r"^(is|are|check|what|which|status)\b", t) or "status" in t)

    # ----- media -----
    m = re.match(r"^(?:open |go to )?(?:youtube )?(?:and )?play (.+?)(?: on youtube| in youtube| from youtube)?$", t)
    if m:
        q = m.group(1).strip()
        return media_control("play") if q in GENERIC else youtube_play(q)
    if t == "play":
        return media_control("play")
    if t == "pause" or re.match(r"^(pause|stop)( (the|this|that|my))? (song|music|video|track|playback|audio|youtube)$", t):
        return media_control("pause")
    if re.match(r"^(resume|continue|unpause)( (the|this|that))?( (song|music|video|track|playback|audio))?$", t):
        return media_control("play")
    if re.match(r"^(next|skip)( (the|this))?( (song|track|video))?$", t):
        return media_control("next")
    if re.match(r"^(previous|last) (song|track|video)$|^previous$", t):
        return media_control("previous")
    if re.match(r"^(scroll|roll)\b", t):
        if "top" in t:
            return press_key("Home")
        if "bottom" in t:
            return press_key("End")
        if re.search(r"\bup\b", t):
            return press_key("Page_Up")
        if re.search(r"\bdown\b", t):
            return press_key("Page_Down")

    # ----- system settings -----
    if re.match(r"^(mute|unmute)( (the )?(sound|volume|audio|speakers))?$", t):
        return mute_toggle()
    if re.match(r"^turn (?:it |the volume )?(up|down)$", t):
        return volume_step(re.search(r"(up|down)$", t).group(1))
    if short and not opening and re.search(r"\bvolume\b|\blouder\b|\bquieter\b", t):
        return _level_command(t, "volume", set_volume, volume_step, get_volume)
    if short and not opening and re.search(r"\bbrightness\b|\bbrighter\b|\bdimmer\b|\bdim the screen\b", t):
        return _level_command(t, "brightness", set_brightness, brightness_step, get_brightness)
    if short and "battery" in t:
        return battery_status()
    if re.search(r"\b(system|computer|laptop|pc) (status|info|health|stats)\b|\bhow is my (system|computer|laptop|pc)\b|"
                 r"\b(disk|storage) space\b|\bhow much (ram|memory|storage|space)\b|\buptime\b|"
                 r"\b(memory|ram) usage\b", t):
        return system_status()
    if short and not opening and re.search(r"\bwi ?fi\b|\bwireless\b", t):
        return wifi_control("status" if asks else "on" if ON_RE.search(t) else "off" if OFF_RE.search(t) else "status")
    if short and not opening and re.search(r"\bbluetooth\b", t):
        return bluetooth_control("status" if asks else "on" if ON_RE.search(t) else "off" if OFF_RE.search(t) else "status")
    if t == "lock" or re.search(r"\block\b.*\b(screen|computer|laptop|system|pc)\b", t):
        return lock_screen()
    if re.search(r"\bscreen ?shot\b|\b(capture|grab) (the |my )?screen\b", t):
        return screenshot()
    if re.search(r"\bwhat(?:'s| is)? the time\b|\bwhat time is it\b", t):
        return current_time()
    if re.search(r"\bwhat(?:'s| is)? (?:the |today's )?(date|day)\b|\bwhat day is it\b|\btoday's date\b", t):
        return current_date()
    if re.search(r"\b(weather|temperature)\b", t) and len(t.split()) <= 9:
        m = re.search(r"\b(?:in|at|for) ([a-z ]+)$", t)
        return get_weather(m.group(1) if m else "")

    # ----- calls & apps -----
    m = re.match(r"^(?:whatsapp )?(?:video )?call (.+)$", t)
    if m:
        who = re.sub(r"\s*(on|using|via|in) what'?s ?app$", "", m.group(1)).strip()
        video = "video" in t[:t.index("call")]
        return whatsapp_call(who, "true" if video else "false")
    m = re.match(r"^(?:open|launch|start|run|go to) (?:the |my )?(.+?)(?: app| application)?$", t)
    if m:
        x = m.group(1).strip()
        if " and " in x or " then " in x:
            return None
        if re.search(r"\b(folder|file|directory|documents?|downloads?|pictures?|desktop)\b", x):
            return None
        return open_app(x)
    return None

def flair(s):
    return s if random.random() < 0.7 else s.rstrip(".") + ", boss."

# ---------------- brain ----------------
history = []
ACTION_CLAIM = re.compile(r"\b(done|opened|opening|launched|launching|playing|played|created|deleted|"
                          r"saved|scrolling|scrolled|stopping|stopped|resuming|resumed|calling|called|"
                          r"muted|paused|pausing|closed|closing|moved|renamed|typed|typing|checking|checked|"
                          r"setting|set to|adjust\w*|changed|changing|turned|turning|enabled|disabled|"
                          r"switched|started|starting|ran|running)\b", re.I)
PLACEHOLDER = re.compile(r"\[[A-Za-z ]{3,40}\]")
NEEDS_TOOL = re.compile(r"\b(open|launch|start|play|pause|resume|create|delete|remove|move|rename|edit|save|"
                        r"write|install|uninstall|update|upgrade|restart|reboot|call|type|press|scroll|close|"
                        r"set|turn|switch|enable|disable|mute|lock|screenshot|brightness|volume|battery|"
                        r"wifi|bluetooth|disk|memory|uptime|kernel|status|run|execute|kill)\b", re.I)
QUESTION = re.compile(r"^(how|what|why|when|where|who|which|explain|tell me|describe|is|are|does|do|should)\b", re.I)

def _role(m):
    return m.get("role") if isinstance(m, dict) else getattr(m, "role", None)

def _window():
    w = history[-14:]
    while w and _role(w[0]) == "tool":      # never start with an orphaned tool result
        w = w[1:]
    return w

def _sys():
    if not FOCUS:
        return SYSTEM
    return {"role": "system", "content": SYSTEM["content"] +
            "\nFOCUS MODE IS ON: the user is concentrating. Reply in ONE very short sentence, no jokes, no offers, no small talk."}

def think(user_text):
    history.append({"role": "user", "content": user_text})
    used_tool, corrected = False, False
    forced = bool(NEEDS_TOOL.search(user_text)) and not QUESTION.match(user_text.strip())
    for _ in range(8):
        msg = ollama.chat(model=LLM, messages=[_sys()] + _window(), tools=TOOLS,
                          options={"temperature": 0.2}).message
        if not msg.tool_calls:
            reply = re.sub(r"<think>.*?</think>", "", msg.content or "", flags=re.S).strip()
            bad = bool(ACTION_CLAIM.search(reply) or PLACEHOLDER.search(reply))
            if not used_tool and (bad or forced):
                if not corrected:                 # make it try again, and forget the fake reply
                    corrected = True
                    history.append({"role": "user", "content":
                                    "SYSTEM CHECK: this needs a real action or real data, but you called no tool. "
                                    "Call the right tool now. If no tool can do it, say plainly that you can't."})
                    continue
                if bad:
                    return "Sorry boss, I couldn't actually do that one. Try saying it another way."
            history.append(msg)
            return reply
        history.append(msg)
        used_tool = True
        for call in msg.tool_calls:
            name, args = call.function.name, call.function.arguments
            fn = REGISTRY.get(name)
            try:
                result = _call(fn, args) if fn else "Unknown tool."
            except Exception as e:
                result = f"Tool error: {e}"
            print(f"[tool] {name} {dict(args or {})} -> {str(result)[:150]}")
            history.append({"role": "tool", "tool_name": name, "content": str(result)})
    return "I got a little tangled up there. Could you say that again?"

# ---------------- main loop ----------------
def welcome_back(was_asleep):
    say(random.choice(WAKE_LINES))
    if was_asleep:
        w = weather_line()
        if w:
            say(w)

def main():
    global ear, AWAKE
    threading.Thread(target=weather_report, daemon=True).start()   # warm the weather cache
    ui("state:idle"); ui("focus:0")
    ear = Ear()
    say(greet(weather_line()))
    AWAKE = True
    while True:
        ui("state:listening" if AWAKE else "state:sleep")
        text = ear.listen(start_timeout=25 if AWAKE else None)
        if text is None:                                  # quiet too long -> sleep
            say(random.choice(SLEEP_LINES)); AWAKE = False; continue
        if text == "__POKE__":
            welcome_back(not AWAKE and not FOCUS); AWAKE = True; continue
        if not text:
            continue
        print("You:", text)
        if not AWAKE:
            if not WAKE.search(text):
                continue
            rest = WAKE.sub("", text, count=1).strip(" ,.")
            was_asleep, AWAKE = True, True
            if len(rest) < 3:
                welcome_back(was_asleep and not FOCUS); continue
            text = rest                                   # wake word + command in one go
        low = text.lower()
        if STOP.match(re.sub(r"[^a-z ]", "", low).strip()):
            continue                                      # "stop" while idle: just keep listening
        if re.search(r"\b(go to sleep|good ?night|sleep now)\b", low):
            say(random.choice(SLEEP_LINES)); AWAKE = False; continue
        if re.search(r"\b(shut ?down|quit|exit) (uv|you ?v\w*)\b", low):
            say(random.choice(BYE_LINES)); ui("state:sleep"); break
        ui("state:thinking")
        try:
            reply = focus_command(text)
            if reply is None:
                reply = quick_intent(text)
                if reply is not None:
                    print(f"[direct] -> {reply[:150]}")
                    if not FOCUS:
                        reply = flair(reply)
                else:
                    reply = think(text)
            say(reply)
        except Exception as e:
            say(f"Something went wrong: {e}")

def selfcheck():
    """python uv.py --check : test system controls without voice."""
    need = {"wpctl": "wireplumber", "brightnessctl": "brightnessctl", "playerctl": "playerctl",
            "wtype": "wtype", "nmcli": "networkmanager", "bluetoothctl": "bluez-utils",
            "grim": "grim", "yt-dlp": "yt-dlp", "gio": "glib2", "hyprctl": "hyprland",
            "chromium": "chromium"}
    missing = [pkg for b, pkg in need.items() if not shutil.which(b)]
    print("Missing tools :", ", ".join(missing) or "none")
    if missing:
        print("Install with  : sudo pacman -S --needed", " ".join(missing))
    print("Status        :", system_status())
    print("Volume        :", get_volume())
    print("Brightness    :", get_brightness(), "(None = brightnessctl can't read it; try: brightnessctl -l)")
    print("Wi-Fi         :", wifi_control("status"))
    print("Bluetooth     :", bluetooth_control("status"))
    print("Weather       :", weather_report() or "unavailable")
    print("Router test   :", quick_intent("that brightness to 50%") if get_brightness() is not None else "skipped")

if __name__ == "__main__":
    selfcheck() if "--check" in sys.argv else main()