# Choreographer Studio

Give it a song and it teaches you a dance. A 3D robot performs steps matched to the beat and mood of your music, and your camera can check how well you follow.

**Try it now: https://choreographer-studio.pages.dev**

![Choreographer Studio](docs/studio.png)

**Everything runs in your browser.** Your songs and videos are never uploaded, and you do not need an account or an API key.

## What it does

- **Finds the beat, sections and mood** of any MP3, WAV, M4A, OGG or FLAC file.
- **Writes a full routine** in 8-counts, with names, cues and difficulty for every step. *New steps* gives you another one.
- **Seven kinds of movement**: music driven, AI dance, three styles of AI dance, a remix of steps from your own videos, and steps chosen by your own AI.
- **Learns from dance videos** you have permission to use. It follows one dancer and copies the movement to the robot.
- **Teaches at your speed**: loop a step, slow it down, mirror it, look from any side.
- **Camera coach** scores your arms, legs and timing.
- **YouTube practice** with a beat grid you tap or type.
- **Export** the stage as a video, or save the dance as a file.

## Use your own AI (optional)

Open **Movement → My own AI**. The AI only chooses which steps go where. It receives tempo and mood numbers, never your song or its title.

| Connection | What you need |
| --- | --- |
| Google Gemini, OpenAI, Anthropic, OpenRouter | An API key. It stays in your browser and goes only to that company |
| Ollama | Set `OLLAMA_ORIGINS` to the address of the site, then restart Ollama |
| Atomic Chat | Start its local API server |
| Any OpenAI-compatible server | Its address, such as `http://localhost:8080/v1` |

Your browser may ask whether the site can reach apps on your device. Choose **Allow** for a local model. Command-line coding assistants are not model servers, so connect the model behind them instead.

## Run it on your computer

You need [Node.js](https://nodejs.org) 22 or newer.

```bash
npm install
npm run dev
```

Open the address it prints. The first song needs an internet connection, because the page fetches the Python runtime and the body tracker once.

## How it works

| Folder | What is in it |
| --- | --- |
| `src/` | The page: React and three.js |
| `engine/` | The dance engine in Python. [Pyodide](https://pyodide.org) runs it inside a Web Worker |
| `public/models/` | A sound recognition model and the AI dance model |
| `training/` | How the AI dance model was made, so you can make a better one |

1. The page decodes the recording. `engine/beat_analyzer.py` finds beats and sections, and YAMNet labels the sound.
2. `engine/adaptive.py` picks gestures and footwork for each 8-count. For AI dance, `engine/learned_motion.py` samples the model instead.
3. Leg geometry plants the feet, drops the hips on each beat and keeps the knees natural.
4. `src/engine/robot.ts` draws the robot.

## Help improve it

Bug reports, ideas and pull requests are welcome. Start with [CONTRIBUTING.md](CONTRIBUTING.md).

## Licence

[Common Public Attribution License 1.0](LICENSE). You may use, change and sell it. You must keep the credit **"Choreographer Studio by Muhammad Usama"** visible in the interface with a link to this repository, and share the source of your changed version.

Other people's work used here is listed in [NOTICE](public/NOTICE.txt).
