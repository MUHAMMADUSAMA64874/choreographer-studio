# Contributing

Thank you for helping. Small, focused changes are the easiest to accept.

## Before you start

- **Found a bug?** Open an issue with the steps to repeat it. Do not attach music or videos you do not own.
- **Have a bigger idea?** Open an issue first, so nobody does work that cannot be merged.

## Make a change

```bash
npm install
npm run dev                          # the page
pip install numpy scipy pytest       # only for engine tests
```

Check your work before you open a pull request. The same checks run on GitHub.

```bash
npm run check                        # types, page tests and build
python -m pytest engine/tests        # the dance engine
npm run e2e                          # a real browser (needs Google Chrome)
```

## Rules

- **Only add material that anyone may use commercially.** This covers code, models, motion data, music and 3D files. Name the source and licence in `public/NOTICE.txt`. Research-only or non-commercial data cannot be accepted, even for training.
- Keep the movement on the beat and the feet on the floor. The engine tests measure both.
- Prefer less code. Use what is already there before adding a package.
- `engine/rig.py` and `src/engine/joints.ts` describe the same legs. Change them together.
- By opening a pull request you agree that your work is shared under the project's [licence](LICENSE).

## Add a gesture

Add its shape to `_SHAPES` and `_GESTURES` in `engine/adaptive.py`, then place it in `_ARM_MAP` by effort, openness, flow, regional character and sharpness. The planner starts using it straight away.

## Train the AI dance

See [training/README.md](training/README.md).
