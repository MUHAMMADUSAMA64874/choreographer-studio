# Training the AI dance

The model turns noise and a request (style, energy, tempo) into 16 half-count poses. It learned from two sources that allow commercial use: dance recordings in the CMU motion capture database, and dances written by this project's own planner.

```bash
pip install torch numpy scipy onnx onnxruntime
git clone --depth 1 https://github.com/una-dinosauria/cmu-mocap
python training/prepare_data.py --cmu cmu-mocap/data
python training/train.py --out training/runs/motion
cp training/runs/motion/motion_flow.onnx public/models/motion.onnx
```

A normal computer is enough. Training continues where it stopped if you run it again.

**The best way to improve it is more real dance.** CMU has only a few minutes of Indian dance. If you can record dancers who agree in writing to this use, open an issue. On the site, **Library, Save my steps** saves what Studio learned from your own dance videos. Put those files in a folder and add `--shared FOLDER` to `prepare_data.py`. Steps copied from YouTube are never included, because they belong to their choreographers.
