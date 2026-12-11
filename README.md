# Darner

> ## 🔧 Work in progress: Vulkan port
>
> This branch is an **in-progress port of Darner's graphics back end from Direct3D 12 to
> Vulkan.** The Vulkan host back end is being built up: the device, memory heaps, command
> streams, and SPIR-V shader emission are in place, and translated shaders now build into
> Vulkan modules and reach a window. **The game does not run yet on Vulkan** — the back end
> still lacks pieces needed to present and drive a full frame, so there is no playable build
> on this branch at the moment.
>
> What already works on this branch:
> - Vulkan instance/device bring-up with measured VRAM heaps
> - Guest `Present` reaching a Vulkan window
> - SPIR-V shader translation pipeline (modules, or named refusals)
> - Copyback, barriers, and readback paths for the bring-up sequence
>
> The `main` branch holds the working Direct3D 12 build that runs the game. If you want to
> **play**, use `main` and a release build from there — not this branch.
>
> Telemetry/build text on this branch reads **vulkan** (for example in the F3 panel's BUILD
> line) to make clear which back end is active.

**Darner runs an Xbox Series X|S game natively on a Windows PC.** It runs the game's own code
on your processor and stands in for the console's system and graphics, from files **you**
supply. It is in early development: one game runs, and it is a work in progress.

This is the build line that starts with **v2026.12.05.01-test**: Darner's menus, controls,
display and support features on a new base, CNF (see [What this build is](#what-this-build-is)).

> **Legally obtained games only.** This repository contains no game files, code or assets. You
> need a game you own, dumped by you from your own console. We only give help for legally
> obtained and dumped games, and we don't say where to get games. Darner is not affiliated with
> or endorsed by Microsoft, by any game's developer or publisher, by NVIDIA or by AMD.

> **Reporting a problem?** Please attach the logs from the run that went wrong. Without them
> we can only guess. The easy way is one zip:
>
> - **In the game**: F1, tab **TOOLS**, then **ZIP LOGS FOR A BUG REPORT**.
> - **After a crash**: in the folder with `darner.exe`, type `cmd` into File Explorer's address
>   bar and press Enter, then run `darner.exe zip-logs`.
>
> Either way File Explorer opens on `darner-logs-<date>-<time>.zip` in
> `%LOCALAPPDATA%\darner\data\reports\`: **attach that zip**. It holds the crash logs
> (`crashes.log` and the newest `*.crash.log` of the game's data folder) and the log of a start
> that failed, packed small, and nothing else (no saves, settings or game files). The user folder
> in paths is written as `%USERPROFILE%`; the user name elsewhere in the text is not replaced, so
> look through the files before you post them.
>
> This build writes no play log file of its own: what happened during the run is in the
> **console window** that opens with the game. Copy its text into your report as well (or the
> part around the problem).
>
> Also say which graphics card, driver, Windows version (10 or 11) and build you used (the
> BUILD line of the F3 panel).

## Frame generation: what your card supports

| Your card | Frame generation | Limits |
| --- | --- | --- |
| GeForce RTX 50 | **DLSS frame generation** | 2X, 3X or 4X |
| GeForce RTX 40 | **DLSS frame generation** | 2X. More only through the MFG Unlocker mod (F1, FORCE 3X ON RTX 40 (MOD)): a mod, not NVIDIA's, with less even pacing |
| GeForce RTX 20 and RTX 30 | **AMD FSR frame generation**, or **DLSS frame generation through the [MFG Unlocker](https://github.com/dashdogy/MFG-Unlocker) mod** (F1, MFG UNLOCKER) | FSR: 2X. The mod is someone else's, not made or supported by NVIDIA or by us |
| AMD, Intel and other cards | **AMD FSR frame generation** | 2X. Upscaling is FSR (FSR 4 on the AMD cards that have it, else FSR 3.1) |

- Frame generation needs **DLSS or FSR upscaling on** (F1, PICTURE, UPSCALER not OFF).
- **F1, FRAME GEN, FRAME GEN TYPE** picks DLSS or FSR frame generation. Either works with either
  upscaler. FRAME GENERATION turns it off or sets 2X to 4X.
- FSR needs AMD's FidelityFX files and DLSS needs NVIDIA's files. Both are fetched on request at
  the first start (see [Quick start](#quick-start-how-to-run-it)).
- <a id="mfg-unlocker"></a>**MFG Unlocker** is a mod by someone else. This build does **not**
  download it. Put its `MFGUnlocker.dll` into `%LOCALAPPDATA%\darner\mfg-unlocker\` (or beside
  `darner.exe`), then set **F1, FRAME GEN, MFG UNLOCKER (MOD, RTX 20/30)** to ON and restart. It
  is loaded only on an RTX 20 or 30 card with DLSS frame generation asked for at the start.
  NVIDIA does not support it: if the game fails, turn it off again.

## Quick start: how to run it

**The easy way: nothing to build**

1. Download the release. It holds `darner.exe` and a folder `shader-replace`.
2. Put **both** into the folder of **your own dump** of the game's Xbox Series folder, beside the
   game's executable and its `MicrosoftGame.config`. **`shader-replace` has to sit beside
   `darner.exe`**: without it the start stops and says which folders it looked in.
3. Double-click `darner.exe`. Windows may say the publisher is unknown (the file is not signed):
   "More info", then "Run anyway".

Started with nothing after its name, `darner.exe` plays: it reads `MicrosoftGame.config` for the
game's executable, beside itself, in the current folder, or in `DARNER_GAME_DIR`. From a command
prompt, `darner.exe play` does the same, and `darner.exe play "D:\Dump\<the game's exe>"` names
the executable. You can also drop the game's executable onto `darner.exe`.

**What the first start asks for**

The first start fetches what is missing, each from its maker, after asking in the console
(Enter is yes, `n` is no). These files are not part of Darner.

- **Microsoft's Direct3D 12 runtime** (the D3D12 Agility SDK, `D3D12Core.dll`, about 22 MB from
  nuget.org), into a `D3D12` folder beside `darner.exe`. Without it no Direct3D 12 device is
  made. `darner.exe get-d3d12` does the same by hand.
- **NVIDIA's DLSS and frame generation files** (about 70 MB from NVIDIA's Streamline on GitHub),
  on an NVIDIA card or when DLSS is asked for, into `%LOCALAPPDATA%\darner\nvidia-sdk`. Say no and
  the game runs without DLSS; you are not asked again. `darner.exe get-dlss` fetches them later.
- **AMD's FidelityFX files** for FSR upscaling and frame generation (about 85 MB from AMD's
  FidelityFX SDK on GitHub), on a card that is not NVIDIA's or when FSR is asked for, into
  `%LOCALAPPDATA%\darner\amd-fidelityfx`. `darner.exe get-fsr` fetches them later.

**The preload window**

Before the game starts, Darner makes the shader pipelines the game used in earlier runs, so
there are fewer stutters while you play. A window says how far it is and about how long it still
takes, with two buttons: **Play now** starts the game at once (what is not made yet is made beside
it and when needed) and **Quit**. The window shows when there is something new to make: a new
`darner.exe`, a new graphics driver, or many new pipelines since the last preload. Otherwise the
pipelines are made beside the game with no window. `DARNER_PRELOAD=0` never shows it,
`DARNER_PRELOAD=1` shows it at every start.

The very first start has nothing to preload: shaders are translated as the game asks for them,
so expect stutters in the first minutes. They get fewer from run to run.

**Where things are kept**

- `%LOCALAPPDATA%\darner\darner-settings.txt`: the switches file. One `DARNER_NAME=value` a line,
  read at every start of `darner play`. Several F1 rows write here.
- `%LOCALAPPDATA%\darner\data\<title id>\`: the game's saves, `settings.ini` (the F1 menu's
  settings), `bindings.ini` (the keys for mouse and keyboard) and `crashes.log`.
- `%LOCALAPPDATA%\darner\cache\`: translated shaders and pipelines (several GB).
- `%LOCALAPPDATA%\darner\nvidia-sdk`, `amd-fidelityfx`, `mfg-unlocker`: other makers' files.

To move the data or the cache folder to another drive: F1, TOOLS, **DARNER FOLDER** and **SHADER
CACHE FOLDER**, or `darner.exe folders --data "E:\Darner data" --cache "E:\Darner cache"`. The
next start moves the files over. `darner.exe folders` alone shows the folders in use and the
PC's drives. `DARNER_DATA_DIR` and `DARNER_CACHE_DIR` set in Windows win over both.

The first start of this build line deletes the switches file of the older Darner builds: those
switches belonged to the old renderer and mean nothing here.

**The commands**

| Command | What it does |
| --- | --- |
| `darner.exe` or `darner.exe play [exe]` | Plays the game (see the options below) |
| `darner.exe get-dlss` | Fetches NVIDIA's DLSS and frame generation files |
| `darner.exe get-fsr` | Fetches AMD's FSR files |
| `darner.exe get-d3d12` | Fetches Microsoft's Direct3D 12 runtime into `D3D12` beside `darner.exe` |
| `darner.exe zip-logs` | Zips the logs for a bug report and shows the zip in File Explorer |
| `darner.exe export-save <the game's exe> [--name NAME]` | Zips your save into `Saves` beside the game's executable, to share it |
| `darner.exe import-save <the game's exe> [NAME]` | Imports a save zip from that `Saves` folder at the next start (your current save is zipped first). Without a name it lists them |
| `darner.exe folders [--data DIR] [--cache DIR]` | Picks the data and cache folders for the next start (`default` goes back) |
| `darner.exe nv-profile [--mb 1024\|2048] [--remove] [--status]` | NVIDIA only: a driver profile with a larger shader heap (2 GiB by default) for `darner.exe`, against device losses when many pipelines exist. Writing it asks for administrator rights |

`darner play` options. Each one given wins over the settings file for that run; one not given
leaves the setting to the file:

| Option | Values |
| --- | --- |
| `--res` | `1440`, `1080to1440`, `4k`, `1080`, `720`, or a size such as `2560x1440` |
| `--dlss` | `off`, `dlaa`, `quality`, `balanced`, `performance`, `ultraperformance` (on a card that is not NVIDIA's, the size goes to FSR) |
| `--framegen` | `2` to `4` |
| `--fg-type` | `auto`, `dlss`, `fsr`, `fsr4` |
| `--reflex` | `off`, `on`, `boost` |
| `--fps` | a frame-rate cap from `1` to `1000` |
| `--series-s` | the game runs as the Series S |
| `--set NAME=VALUE` | any `DARNER_` switch for this start (repeatable; wins over the switches file) |

Only one `darner play` runs at a time. At the start, Darner asks for the name of the newest
release in the background and says in the console and at the top of the picture when there is a
newer one. Nothing is downloaded. `DARNER_UPDATE_CHECK=0` turns that off.

**Keys while you play**

| Key | What it does |
| --- | --- |
| **F1** | The settings menu (below) |
| **F2** | WHAT LIMITS FPS: a line at the top saying what holds the frame rate back and what may help. It also shows by itself for the first minute of a new build's first start |
| **F3** | The stats panel: frame times, the picture's settings, card, memory, CPU, PC specs, graphs |
| **F8** | Vehicle camera auto-centre on or off for this run (with mouse and keyboard) |
| **F9** | The performance panel: frame times and the slowest frames, card use, memory pools, pipelines made and being made |
| **Alt+Enter** | Fills the screen with a borderless window, and back. With FULLSCREEN (NO BORDER) ON it keeps the picture's shape with black bars; otherwise it stretches |

The game does not get F1, F2, F3 or F9.

**Mouse and keyboard**

Set **F1, CONTROLS, MOUSE AND KEYBOARD** to MOUSE AND KEYBOARD. The keys of `bindings.ini`
press the pad's buttons, triggers and left stick, the mouse aims the camera 1:1, and the pointer
is held in the window while you play. It is let go in the game's menus, on the map, with F1 open
and when the window is in the background; the keys still work there, and the mouse wheel moves
the d-pad up and down where nothing is bound to it. In a vehicle's driver seat, MoveUp and
MoveDown also press the right and left triggers.

`bindings.ini` sits beside the settings file (`%LOCALAPPDATA%\darner\data\<title id>\`) and is
written with the defaults the first time. **F1, CONTROLS, KEY BINDINGS** opens it in Notepad;
save it and the game reads it again at once. Every line is `Button = key, key`:

- Buttons: `MoveUp`, `MoveDown`, `MoveLeft`, `MoveRight`, `A`, `B`, `X`, `Y`, `LB`, `RB`, `LT`,
  `RT`, `LS`, `RS`, `Menu`, `View`, `DpadUp`, `DpadDown`, `DpadLeft`, `DpadRight`, and
  `LookUp`, `LookDown`, `LookLeft`, `LookRight` (the right stick from keys, unbound by default).
- Keys: `A`-`Z`, `0`-`9`, `Backspace`, `Tab`, `Enter`, `Shift`, `Ctrl`, `Alt`, `Esc`, `Space`,
  `Left`, `Up`, `Right`, `Down`, `Mouse1` to `Mouse5`, `WheelUp`, `WheelDown`, or a Windows
  virtual key code such as `0xA2`. Letters count by their place on the keyboard (W, A, S, D
  are Z, Q, S, D on AZERTY).
- `Sensitivity` is used only where the mouse drives the right stick (the 1:1 aim uses F1's MOUSE
  SENSITIVITY).

The defaults: WASD move, Mouse1 RT, Mouse2 LT, Shift or Enter A, R or Backspace B, Space X, F Y,
Tab LB, Q RB, Ctrl LS, Mouse3 RS, Esc Menu, V View, the arrow keys the d-pad.

`DARNER_MNK_BINDINGS` names another bindings file. `DARNER_NATIVE_MOUSE=0` turns the 1:1 aim off
(the mouse then moves the right stick).

**Pads**

- **Xbox pads** (XInput).
- **DualSense, DualSense Edge and DualShock 4**, over USB or Bluetooth, read directly. On a
  DualSense the game's trigger effects, light bar and rumble reach the pad.
- **Generic HID pads** (no-name "USB Gamepad" pads and the like). If the buttons come out wrong,
  `DARNER_PAD_LOG=1` logs what the pad sends, and `DARNER_PAD_BUTTONS=` with 12 button numbers
  (A, B, X, Y, LB, RB, LT, RT, View, Menu, LS, RS) sets its layout.
- **The Stadia controller**.
- With no pad connected, the keyboard drives a stand-in pad.

When `SDL3.dll` is beside `darner.exe` (or in the folder `DARNER_SDL_PATH` names), pads come
through SDL instead; DualSense trigger effects work either way. A remapper such as Steam Input or
DS4Windows can show one pad twice: PlayStation pads are read directly only while XInput lists
none, unless `DARNER_DUALSENSE=1`.

**Building it yourself instead**

Install [Rust](https://rustup.rs), the
[Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) with
"Desktop development with C++", and the Windows SDK (its `dxc` compiles the replacement shaders).
Then:

```powershell
git clone -b Merge https://git.gtahub.st/TrustNo1/Darner
cd Darner
cargo build --release -p darner
```

The program is `target\release\darner.exe`; the build compiles `shaders\replace` into
`target\shader-replace`, which a build's `darner.exe` finds by itself. To play a build of your
own from your dump's folder, copy `darner.exe` and `target\shader-replace` there together.

## The F1 menu: every setting explained

Press **F1** while playing. The pages are tabs under the title: **Q** and **E**, **Tab**, **Page
Up** and **Page Down**, or **Left** and **Right** with the tabs picked turn them. **Up** and
**Down** pick a row, **Left** and **Right** change it, **Enter** runs a button, **Esc** closes.
The lines at the bottom say what the picked row does.

The mouse works too: point at a row, a tab or a button, and click. Clicking a row's left arrow
steps it back, anywhere else on the row steps it on. The wheel scrolls; a right click closes (or
goes back from the list of saves). With a pad, **B** closes and the shoulder buttons turn the
tabs. With `DARNER_MENU_PAD=1` pressing both sticks together opens and closes F1 too.

- **Changes are saved as you make them**: to `settings.ini`, or to `darner-settings.txt` for the
  rows `darner play` reads at the start (full screen, HDR, aspect ratio, console, video memory
  limit, workers, the F2 and F3 rows). The note at the bottom says whether a change is **ON NOW** or **APPLIES
  AT THE NEXT START**; **SAVE AND RESTART NOW** applies those at once.
- A row set by a `DARNER_` switch in the environment says so and cannot be changed in F1.
- While F1 is open the game gets no input, and the mouse pointer is free.

How to read the **Performance** column: **faster** or **slower** is the effect on frame rate;
**GPU** means work done by the graphics card, **CPU** by the processor; **VRAM** is the card's
memory.

### PICTURE

| Setting | Options | Default | What it does | Performance |
| --- | --- | --- | --- | --- |
| **RESOLUTION** | Series X: 3840X2160, 2560X1440, 1920X1080. Series S: 1920X1080, 1664X936, 1280X720 | the game's own | The size the game draws at and shows. Applies at the next start. | One of the largest GPU costs. 4K draws 2.25 times the pixels of 1440p and uses much more VRAM. |
| **CONSOLE** | SERIES X, SERIES S (FASTER) | **SERIES X** | Which console the game runs as. Series X: more detail at a bigger size. Series S: less detail, smaller, faster. Next start. | **Series S is much lighter** on GPU, CPU and memory. Use it on smaller cards or slower PCs. |
| **ASPECT RATIO** | AS THE RESOLUTION, 16:9, 16:10 (2304X1440), 21:9 (3440X1440), 32:9 (5120X1440), 4:3 (1920X1440), AUTO (THE MONITOR'S) | **AS THE RESOLUTION** | The picture's shape, at 1440 lines on Series X (not at 3840x2160), with the game's interface laid out for it. Pick your monitor's shape to fill it. Next start. | A wider picture draws more pixels. |
| **UPSCALER** | AUTO, OFF, DLSS, FSR | **AUTO** | What upscales the picture: NVIDIA DLSS (RTX), or AMD FSR (FSR 4 on the AMD cards that have it). AUTO uses the one the PC has. OFF: the game's own upscaling. | DLSS and FSR let the game draw a smaller picture: **faster**. |
| **DLSS/FSR4** | DLAA (NATIVE), QUALITY, BALANCED, PERFORMANCE, ULTRA PERFORMANCE | **PERFORMANCE** | How small the picture the game draws is before DLSS or FSR upscales it. DLAA draws at full size and only smooths edges. | Quality > Balanced > Performance > Ultra Performance, best looking to fastest. DLAA is the slowest. |
| **DLSS MODEL** | AUTO (BY MODE), E, F, J, K, L, M | **M** | The DLSS model that upscales. AUTO: what NVIDIA advises for the mode. NVIDIA cards. | Small differences in sharpness and ghosting. |
| **SHARPEN AMOUNT** | OFF, 0.1 to 1.0 | **OFF** | Sharpens the upscaled picture: FSR's own under FSR, NVIDIA Image Scaling under DLSS. Only with DLSS or FSR on. | Very small. |
| **RAY TRACING** | OFF, HARDWARE | **HARDWARE** | The game's ray traced light, shadows and reflections. HARDWARE: on the card's ray tracing cores (needs DXR tier 1.1; without it there is none). OFF: no ray is traced and no ray tracing structure is built. Next start. | OFF is faster and uses less VRAM; the light is flatter. |
| **NVIDIA REFLEX** | OFF, ON, ON + BOOST | **ON** | Cuts input lag by starting each frame as late as the card can take it. BOOST also keeps the card's clocks up. NVIDIA cards. | Less input lag; BOOST uses more power. |
| **FRAME RATE CAP** | 20 to 360, NONE | the game's own | The most frames a second. 30 is what the game runs at on the console. NONE: as many as the PC makes. | A cap your PC always reaches keeps pacing even and the card cooler. It never raises fps. |

### EFFECTS

| Setting | Options | Default | What it does |
| --- | --- | --- | --- |
| **AIM AND SPEED VIGNETTE** | ON, OFF | **ON** | OFF: no dark vignette when aiming or moving fast (the exposure stays as it is then too). Next start. |
| **LENS FLARE** | ON, OFF | **ON** | OFF: no lens flare. Next start. |
| **MOTION BLUR** | OFF, ON | the game's own | The game's motion blur. |
| **MOTION BLUR STRENGTH** | 0.25 to 2 | the game's own (1) | How strong the motion blur is, a factor on its length. |
| **MOTION BLUR LIMIT** | 4 to 32 | the game's own (16) | The longest blur. |
| **TEMPORAL ANTI-ALIASING** | 0, 1, 2 | the game's own (1) | The game's TAA: 0 turns it off, 1 is the game's own. |
| **GAMMA** | 0 to 30 | the game's own (15) | The picture's gamma. Lower is darker. |

None of these change performance much.

### MEMORY

| Setting | Options | Default | What it does | Performance |
| --- | --- | --- | --- | --- |
| **TEXTURE QUALITY** | FULL, 1 LEVEL DOWN, 2 LEVELS DOWN | **FULL** | Streamed textures one or two levels coarser: blurrier up close, each level takes about three quarters off the nearest textures' memory. For a card whose memory fills (the VRAM row of F3). | **Less VRAM.** |
| **VIDEO MEMORY LIMIT** | AUTO, 4 GB, 6 GB, 8 GB, 10 GB, 12 GB | **AUTO** | The most video memory the game aims to use. AUTO: what Windows says the card has. Lower leaves room for other programs, but textures may load later. Next start. | Set it **below** your card's size if other programs need room. Higher than the card has does not help. |

### FRAME GEN

Frame generation adds frames made between the game's own frames. Motion looks smoother, the game
itself does not run faster, and your input gets a little more delay.

| Setting | Options | Default | What it does | Performance |
| --- | --- | --- | --- | --- |
| **FRAME GENERATION** | OFF, 2X, 3X, 4X | **OFF** | How many frames are shown for each one the game makes. Needs DLSS or FSR upscaling on. 3X and more need an RTX 50 (or the mod). FSR makes 2X at most. | Raises the **shown** fps, not the game's own. Costs some GPU time and VRAM. Best when the game already reaches 30 fps or more. |
| **FRAME GEN TYPE** | AUTO, DLSS, FSR | **AUTO** | Which frame generation: NVIDIA DLSS (RTX 40 and later) or AMD FSR. Either works with either upscaler. | Either raises the shown fps; try both. |
| **FRAME GEN PAUSED IN MOVIES** | PAUSED, ON | **PAUSED** | PAUSED: no frames are made while a movie plays full screen (they make its borders and cuts flicker). A video on a screen in the world does not pause it. | None. |
| **MFG UNLOCKER (MOD, RTX 20/30)** | OFF, ON | **OFF** | A mod, not ours: DLSS frame generation on RTX 20 and 30 cards. You supply its DLL (see [above](#mfg-unlocker)). NVIDIA does not support it. Next start. | Like DLSS frame generation, on cards NVIDIA does not offer it for. |
| **FORCE 3X ON RTX 40 (MOD)** | OFF, ON | **OFF** | Loads the same mod on an RTX 40, so more than 2X may be offered there. No flip metering on RTX 40: pacing is less even than 2X. Next start. | More shown frames, less even pacing. |

### DISPLAY

| Setting | Options | Default | What it does |
| --- | --- | --- | --- |
| **FULLSCREEN (NO BORDER)** | OFF, ON, "ON, STRETCHED" | **OFF** | ON: the game fills the screen in a borderless window, with black bars where the screen is another shape. STRETCHED: no bars. OFF: a window (Alt+Enter still fills the screen). Next start. |
| **HDR (TURN ON WINDOWS HDR)** | OFF, ON | **OFF** | ON: the game renders HDR for your screen's brightness. Turn on HDR in Windows first. Next start. |
| **SKIP INTRO VIDEOS** | OFF, ON | **OFF** | Skips the logos and intro videos at the start. Videos during play still play. Next start. |
| **WHAT LIMITS FPS (F2)** | OFF, ON | **OFF** | The line at the top that says what holds the frame rate back and what may help. Changes at once; F2 does the same while you play. |

### STATS

The F3 panel. Every row changes at once.

| Setting | Options | Default | What it does |
| --- | --- | --- | --- |
| **STATS PANEL (F3)** | OFF, ON | **OFF** | The panel of numbers in a top corner. F3 turns it on or off while you play. |
| **FPS AND FRAME TIME** | SHOWN, HIDDEN | **SHOWN** | Frames a second, how long a frame takes, the longest recent frame (stutters show there). |
| **CONSOLE AND BUILD** | SHOWN, HIDDEN | **SHOWN** | Which console the game runs as, and which build of Darner this is. |
| **RESOLUTION, DLSS, RAYS** | SHOWN, HIDDEN | **SHOWN** | The size drawn and shown, the upscaler, frame generation, Reflex, ray tracing. |
| **GPU TIME AND DRAWS** | SHOWN, HIDDEN | **SHOWN** | How long the card works on a frame and how long the game waits for it. A busy GPU means the card limits your fps. |
| **GAME RAM AND VRAM** | SHOWN, HIDDEN | **SHOWN** | The game's memory, the video memory it uses out of what Windows gives it, and shared memory. |
| **CPU USE AND FREE RAM** | SHOWN, HIDDEN | **SHOWN** | How busy the CPU is (the game and the whole PC), free RAM, and how much more can be committed. |
| **PC SPECS (CPU, RAM, GPU)** | SHOWN, HIDDEN | **SHOWN** | Your CPU and its clock, your RAM, your GPU and its video memory. Handy in bug reports. |
| **GRAPHS** | SHOWN, HIDDEN | **SHOWN** | The last two minutes as graphs (fps, CPU, RAM, VRAM) and two bars: where a frame's time goes against 30 fps, and what fills VRAM. Point at a part for its name. |
| **WHAT THE PANEL COSTS** | HIDDEN, SHOWN | **HIDDEN** | How many microseconds the panel itself takes a frame. For testing. |

### CONTROLS

| Setting | Options | Default | What it does |
| --- | --- | --- | --- |
| **MOUSE AND KEYBOARD** | GAMEPAD, MOUSE AND KEYBOARD | **GAMEPAD** | MOUSE AND KEYBOARD: the keys of `bindings.ini` press the pad, the mouse aims 1:1 and is held in the window. GAMEPAD: pads, and the keyboard's stand-in pad. At once. |
| **BUTTON PROMPTS** | AUTO, XBOX, PLAYSTATION, KEYS | **AUTO** | The pictures of the game's button prompts: Xbox buttons, a PlayStation pad's symbols, or the keys `bindings.ini` binds. Next start. |
| **VEHICLE AUTO-CENTER** | OFF, ON | not set: off with mouse and keyboard, the game's own with a pad | ON: the camera swings back behind a vehicle you drive. OFF: it stays where you turned it. F8 switches it while you play with mouse and keyboard. |
| **MOUSE SENSITIVITY** | 0.25X to 4X | **1X** | How far the camera turns for a mouse move, as a multiple of the 1:1 aim. |
| **INVERT MOUSE UP/DOWN** | OFF, ON | **OFF** | ON: mouse forward looks down. |
| **ENGLISH KEYBOARD** | OFF, ON | **OFF** | ON: an English keyboard layout (and no input method) in the game window, so another language's input method does not take the keys. |
| **MAP KEY SPEED** | 0.25, 0.4, 0.5 (DEFAULT), 0.75, 1 (FULL) | **0.5** | How far the keys push the stick on the map and in menus, so WASD moves the selection slower. On foot the keys are not changed. |
| **MOUSE CAPTURE** | OFF, ON | **OFF** | ON: while you play with a pad, the mouse stays in the game window and its pointer is hidden. Mouse and keyboard always holds it. |
| **KEY BINDINGS** | ENTER OPENS | (a button) | Opens `bindings.ini` in Notepad. Save it and the game reads it again at once. |

None of these change performance.

### TOOLS

| Row or button | What it does |
| --- | --- |
| **PRECOMPILE WORKERS** (AUTO, 2 to 16) | Threads that make the shader pipelines, in the preload window and while the game runs. AUTO: three quarters of the CPU's threads. Fewer use less memory. Next start. |
| **DARNER FOLDER** | Where saves, the settings file and crash logs are kept. The next start copies them over (the old folder is kept). |
| **SHADER CACHE FOLDER** | Where translated shaders and pipelines are kept (several GB). The next start moves the cache there. |
| **CLEAR SHADER CACHE (RESTARTS THE GAME)** | Deletes the translated shaders and pipelines and restarts. They are made again as the game needs them: expect stutters for a while. Saves are kept. Enter twice. |
| **RESET ALL TO PLAY DEFAULTS** | Every setting of every page back to its default, written at once. Some apply at the next start. Saves are kept. Enter twice. |
| **EXPORT SAVE (TO SAVES IN THE GAME FOLDER)** | Zips your save into `Saves` in the game's folder, to share it. Your settings are left out. |
| **IMPORT SAVE (PICK FROM SAVES)** | Put a save zip into that `Saves` folder, press Enter here and pick it from the list. The game restarts with it. |
| **ZIP LOGS FOR A BUG REPORT** | Zips the logs and shows the zip in File Explorer, to attach to an issue. No saves, settings or game files. |

These buttons are on every page:

| Button | What it does |
| --- | --- |
| **CLOSE** | Closes the menu. Changes are already saved. |
| **SAVE AND CLOSE GAME** | Saves the settings and closes the game. Progress since your last in-game save is lost. Enter twice. |
| **SAVE AND RESTART NOW** | Saves the settings and starts the game again with them. Progress since your last in-game save is lost. Enter twice. |
| **SAVE FOR NEXT START** | Saves the settings (they are saved as you change them anyway). |

### ADVANCED

The game's own settings that the other pages do not show: **RENDER SCALE (THE GAME'S)** (its own
render size while DLSS and FSR are off), **SYNC INTERVAL**, and a long list marked **UNTESTED**:
shadow, lighting, reflection, water, texture-distance, detail and ray-tracing levels of the game's
settings. Each is written into the game's settings as it is, but what an UNTESTED one changes on
a PC is not known. Leave them at their defaults unless you are testing, and use **RESET ALL TO
PLAY DEFAULTS** if something goes wrong.

### Quick advice

- **Slow?** Turn on WHAT LIMITS FPS (F2) first.
  - If it says **the card (GPU)**: use DLSS or FSR at PERFORMANCE, lower RESOLUTION, then try
    SERIES S.
  - If it says **the CPU**: SERIES S helps the most. Resolution and upscaling help little;
    frame generation smooths the motion without speeding up the game.
- **Stutters in the first minutes**: shaders are still being made. Let the preload window finish
  at the next start.
- **Short of video memory**: TEXTURE QUALITY 1 LEVEL DOWN, SERIES S, and VIDEO MEMORY LIMIT a
  little under your card's size.
- **Picture broken after an update**: TOOLS, CLEAR SHADER CACHE, then RESET ALL TO PLAY DEFAULTS
  if it is still broken.
- **Device lost on an NVIDIA card after a while**: `darner.exe nv-profile` once (it asks for
  administrator rights).

## The DARNER_ switches

Most players never need these: the F1 menu covers the settings worth changing. A switch goes into
`%LOCALAPPDATA%\darner\darner-settings.txt` as a line `DARNER_NAME=value` (every start), or onto
the start line as `darner.exe play --set DARNER_NAME=value` (that start). A switch for a setting
of F1 wins over the menu.

**The F1 settings as switches**

| Switch | What it sets |
| --- | --- |
| `DARNER_RESOLUTION` | RESOLUTION, as `2560x1440` |
| `DARNER_CONSOLE` | `series-s` for CONSOLE Series S |
| `DARNER_ASPECT` | ASPECT RATIO: `16:9`, `16:10`, `21:9`, `32:9`, `4:3`, `auto` |
| `DARNER_UPSCALER` | UPSCALER: `off`, `dlss`, `fsr` |
| `DARNER_UPSCALER_SCALE` | The render size as a part of the output, 0.33 to 1 (DLSS/FSR4) |
| `DARNER_DLSS_PRESET` | DLSS MODEL: `auto`, `e`, `f`, `j`, `k`, `l`, `m` |
| `DARNER_SHARPENING` | SHARPEN AMOUNT: `off` or 0.1 to 1 |
| `DARNER_REFLEX` | NVIDIA REFLEX: `off`, `on`, `boost` |
| `DARNER_RT` | RAY TRACING: `off` (no ray is traced, nothing is built), `hardware` (default; needs DXR tier 1.1) |
| `DARNER_FRAME_RATE` | FRAME RATE CAP: 1 to 1000 (1000: none) |
| `DARNER_NO_AIM_VIGNETTE` | `1`: AIM AND SPEED VIGNETTE off |
| `DARNER_NO_LENS_FLARE` | `1`: LENS FLARE off |
| `DARNER_TEXTURE_DETAIL` | TEXTURE QUALITY |
| `DARNER_CARD_BUDGET_MB` | VIDEO MEMORY LIMIT in MB (1024 or more) |
| `DARNER_FRAME_GENERATION` | FRAME GENERATION: `off`, `2x`, `3x`, `4x` |
| `DARNER_FRAME_GENERATOR` | FRAME GEN TYPE: `dlss`, `fsr` |
| `DARNER_MOVIE_FRAME_GENERATION` | FRAME GEN PAUSED IN MOVIES: `paused`, `on` |
| `DARNER_MFG_UNLOCKER` | MFG UNLOCKER: `on` |
| `DARNER_FORCE_MFG_RTX40` | `1`: FORCE 3X ON RTX 40 |
| `DARNER_FULLSCREEN` | `1` borderless full screen with bars, `stretch` without |
| `DARNER_HDR` | `1`: HDR |
| `DARNER_SKIP_BINK` | `1`: skip the intro videos; `all` also skips the menu's looping backgrounds |
| `DARNER_ADVISOR` | `1`: WHAT LIMITS FPS from the start |
| `DARNER_PANEL` | `1`: the F3 panel from the start |
| `DARNER_PANEL_FPS`, `_GAME`, `_PICTURE`, `_GPU`, `_MEMORY`, `_CPU`, `_SPECS`, `_GRAPHS`, `_COST` | `0` hides, `1` shows that part of the F3 panel |
| `DARNER_CONTROLS` | `gamepad` or `mouse and keyboard` |
| `DARNER_PROMPTS` | BUTTON PROMPTS: `xbox`, `playstation`, `keys` |
| `DARNER_VEHICLE_AUTO_CENTRE` | VEHICLE AUTO-CENTER: `off`, `on` |
| `DARNER_MOUSE_SENS` | MOUSE SENSITIVITY, as a multiple |
| `DARNER_MOUSE_INVERT_Y` | `1`: invert mouse up/down |
| `DARNER_IME_ENGLISH` | `1`: ENGLISH KEYBOARD |
| `DARNER_KEY_STICK_MENU` | MAP KEY SPEED, 0.1 to 1 |
| `DARNER_MOUSE_CAPTURE` | `1`: MOUSE CAPTURE |
| `DARNER_PIPELINE_WORKERS` | PRECOMPILE WORKERS |

**Start, folders and files**

| Switch | What it does |
| --- | --- |
| `DARNER_GAME_DIR` | The folder of your dump, when `darner.exe` is somewhere else |
| `DARNER_DATA_DIR` | The data folder (saves, settings, crash logs) |
| `DARNER_CACHE_DIR` | The cache folder (translated shaders, pipelines) |
| `DARNER_PRELOAD` | `0` no preload window, `1` the window at every start |
| `DARNER_UPDATE_CHECK` | `0`: no check for a newer release |
| `DARNER_SHADER_REPLACE` | Another `shader-replace` folder |
| `DARNER_DLSS_PATH` | The folder with NVIDIA's DLSS files |
| `DARNER_FSR_PATH` | The folder with AMD's FidelityFX files |
| `DARNER_MFG_UNLOCKER_DLL` | The MFG Unlocker DLL's path |
| `DARNER_KEEP_AWAKE` | `0`: the power plan may turn the screen off during play |
| `DARNER_ICON` | `0` no game icon on the window, or a path to an `.ico` or `.png` |
| `DARNER_DARK_TITLE` | `1` always a dark title bar, `0` the system's own (default: follows Windows) |

**Display**

| Switch | What it does |
| --- | --- |
| `DARNER_FULLSCREEN_RES` | `WIDTHxHEIGHT`: the area full screen covers, from the monitor's top left corner |
| `DARNER_FULLSCREEN_BARS` | `0`: no black window behind the bars (the desktop shows there) |
| `DARNER_HDR_PAPER_WHITE` | HDR: the interface's brightness in nits, 80 to 500 (150) |
| `DARNER_HDR_MAX_NITS` | HDR: your screen's peak brightness, in place of what Windows reports |
| `DARNER_UI_LAYOUT` | `0`: the interface is not laid out for ASPECT RATIO or 2560x1440 |
| `DARNER_UI_PCT` | The size of F1 and the panels, in percent (50 or more) |
| `DARNER_PERF_OVERLAY` | `1`: the F9 panel from the start |
| `DARNER_ADVISOR_FIRST` | `0`: WHAT LIMITS FPS never shows by itself on a new build |

**Input**

| Switch | What it does |
| --- | --- |
| `DARNER_MNK_BINDINGS` | Another bindings file |
| `DARNER_NATIVE_MOUSE` | `0`: no 1:1 aim; the mouse moves the right stick |
| `DARNER_MENU_PAD` | `1`: both sticks pressed together open and close F1 |
| `DARNER_SDL` | `0`: pads are not read through SDL |
| `DARNER_SDL_PATH` | The folder with `SDL3.dll` |
| `DARNER_DUALSENSE` | `0` reads no PlayStation pad, `1` reads them beside XInput pads |
| `DARNER_DS_TRIGGERS` | `0`: no DualSense trigger effects, light bar or vehicle notch |
| `DARNER_DS_LIGHTBAR` | A fixed light bar colour: `#RRGGBB`, `red`, `amber`, `magenta`, `white` |
| `DARNER_DS_TRIGGER_RUMBLE` | `wall`: trigger rumble as a wall rather than a vibration |
| `DARNER_GENERIC_PADS` | `0`: no generic HID pads |
| `DARNER_PAD_BUTTONS` | A generic pad's 12 button numbers |
| `DARNER_PAD_LOG` | `1`: log what a generic pad sends |
| `DARNER_HID_PADS` | `0`: no Stadia controller |

**For bug reports**

| Switch | What it does |
| --- | --- |
| `DARNER_LOG` | The log's filter, e.g. `debug` |
| `DARNER_D3D12_DRED` | `1`: Direct3D 12's device-removed data in the crash log after a device loss |
| `DARNER_DLSS_LOG` | `1`: NVIDIA NGX's own log lines |

## What this build is

This Darner is built on **CNF**'s translation and rendering: its loader, its stand-ins for the
console's system, its Direct3D 12 renderer, lighting and memory code are CNF's. Darner's
menus, controls, display and support features are ported onto it: the F1 menu, the F2 advisor
and F3 panel, mouse and keyboard with `bindings.ini`, the PlayStation, generic and Stadia pads,
full screen, aspect ratio and HDR, the preload window, the first-start fetches and update check,
save export and import, the logs zip and the crash reports. See [CREDITS.md](CREDITS.md).

## Credits

- **CNF**: the base of this build (translation, rendering, lighting, memory).
- **Darner**'s player features, and everyone who sent them as pull requests: they are named in
  [CREDITS.md](CREDITS.md).
- Third-party work inside the source, each credited in the file that uses it: **FFmpeg**
  (LGPL-2.1-or-later, the XMA audio decoder), **Mesa** and **AMD addrlib** (MIT, GPU opcode names
  and texture layouts), **AMD's D3D12 Memory Allocator** (MIT) and **NVIDIA Image Scaling**
  (MIT).
- NVIDIA's DLSS, Streamline and Reflex files, AMD's FidelityFX files and Microsoft's Direct3D 12
  runtime belong to their makers. They are not part of this program: each is fetched from its
  maker on request.

## License

GPL-3.0-or-later, as CNF and Darner. See [LICENSE](LICENSE).
