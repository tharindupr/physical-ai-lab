# Fallbacks

Saved model outputs, replayed when `lab.nvidia.USE_FALLBACK = True` or automatically when an API call fails.
Each file is named after the `tag` passed to `nvidia.chat`, `nvidia.vlm` or `nvidia.predict_video` (for example `03_stepB_0.json`, `04_look_default.json`, `05_cosmos_push.mp4`).

To record them, run the **instructor** notebooks with a real key and `RECORD_FALLBACKS=1` in `.env`. Then commit this folder.
The notebooks fix the random seed for `reset(randomise=True)`, so replayed outputs match the scenes students see.
