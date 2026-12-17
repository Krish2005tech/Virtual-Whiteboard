# Virtual Whiteboard v3

Draw in the air with your webcam using hand tracking. Runs on CPU only (no GPU needed).

## Setup
Requires Windows Python 3.10–3.12.

```
py -3.12 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run
```
.\venv\Scripts\python.exe main.py
```

## Controls
| Gesture / Key | Action |
|---|---|
| Index + middle finger up | Select mode – hover RED / BLUE / ERASER in the top bar |
| Only index finger up | Draw with selected color, or erase (circle eraser) |
| `c` | Clear canvas |
| `q` / `Esc` | Quit |

## Tuning (top of `main.py`)
- `DETECT_W` – smaller = faster detection (e.g. 256)
- `DETECT_EVERY` – set to 2 to run detection every other frame
- `SMOOTH` – higher = steadier line, slightly more lag
- `BRUSH`, `ERASER_R` – brush thickness / eraser radius
