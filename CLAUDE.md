# FishingPal

Windows-only Python. Always use the venv interpreter.

## Commands

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe autofish.py              # run the bot (needs Palworld; --debug / --live / --nogui)
.venv\Scripts\python.exe calibrate.py --learn samples\   # headless color learning
```

Tests: no pytest, lint or typecheck. Each module has a headless `_self_test()`; run all three after a change:

```powershell
.venv\Scripts\python.exe vision.py                # detection on synthetic frames
.venv\Scripts\python.exe controller.py            # closed-loop control sim
.venv\Scripts\python.exe autofish.py --self-test  # controller cases + engagement debounce
```

To run one test, run that module. To add one, add an `assert` to its `_self_test()`.

## Conventions

- Settings: `Config.load` layers code defaults < `calibration.json` (committed, colors only) < `config.json` (gitignored, per machine). Write through `Config.persist(path, colors=..., local=...)` so `--config <file>` is honored; don't call `save()` directly from new code.
- A new setting goes in three places in `config.py`: the dataclass field, `from_dict`, and `to_dict`. Miss `from_dict` and it saves but never loads. Add it to the DETAILS.md settings table too.
- Detection sizes are fractions of the captured frame, never pixel constants, so they hold at any resolution and `capture_scale`.

## Gotchas

- The live bot detects with `MinigameTracker`/`detect_minigame` only. `calibrate.py` still previews with the older `detect`/`find_band`/`locate_bar`, so "OK" in calibration doesn't prove the bot will detect it.
- Jump rejection lives in `MinigameTracker` (it recovers after `track_grace`). Don't add a second one in the controller: it froze on a stale fish position before.
- Working copies are CRLF (`core.autocrlf=true`). `sed -i` in Git Bash strips the CRs; use the Edit tool for source edits.
- Pyright "cannot resolve cv2/numpy" errors only mean it isn't using `.venv`. They're not real failures.
- Nothing here exercises the game: hotkeys, overlay, mouse input and real detection need a live Palworld catch. Say so when reporting.
