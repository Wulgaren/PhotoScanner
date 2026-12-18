# PhotoScanner

AI-powered photo curation that learns your taste from your Apple Photos library. Twitter/X image curation uses the same model. Everything runs locally on your Mac.

## Setup (once)

Python **3.10–3.13** (not 3.14+; `osxphotos` cannot use 3.14 yet).

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Grant Terminal/Python access to Photos: System Settings → Privacy & Security → Photos.

Optional: put photos you consider bad in `BadPhotos/` so training has negative examples.

Twitter curator: copy `config.example.json` to `config.json` and fill in the Discord token and channel IDs. Full flags are in [`src/README.md`](src/README.md).

## Run

```bash
./photoscanner.sh
```

That uses `venv` and opens a numbered menu:

1. **Guided cycle** — Train → Scan → Review → Learn (skip any step)
2. **Pick a tool** — one job (including move-to-album, captions, find wallpaper, Twitter, summarize)
3. **Reviewing** — finish the phone window: Save IDs → To Delete album → optional MEGA backup map → confirm deleted → Learn → Train → rescore and publish the next window

Each job shows the equivalent `python` command, then runs it. Last dates and thresholds are remembered. After a cycle or a single tool, you are back at the shell.

## What it does

- Trains on favorited photos (and `BadPhotos/` / feedback)
- Scores later photos and groups bursts/series
- Browser review for keep/delete (never auto-deletes the best shot in a series)
- Optional phone photo review site in the private `interactivephotoreview` repo
- Learns from what you rescue vs leave in “To Delete”
- Optional Twitter/X curator via Discord

The feedback loop now actually learns: Scan saves a small feature vector for every photo it flags, so photos you later **delete** become hard negatives and **rescues** stay positives (a deleted photo's image is gone from Photos by then, but its vector survived). Train reports cross-validated AUC (`.cache/train_metrics.json`) and derives the Scan flag threshold from your own rescue/delete decisions instead of a fixed guess. The preference head is an MLP, which beat the previous RandomForest by ~0.13 AUC. Advanced: `src/train_finetune.py` can fine-tune the CLIP backbone itself.

Preference embeddings use **CLIP ViT-B/16** (`vit_base_patch16_clip_224.openai`) via `timm` — strong for personal taste, and practical on Apple Silicon (MPS) when training on thousands of photos. After upgrading, re-run Train once so features and `.cache/aesthetic_model.pkl` match the new backbone.

**iCloud Optimize:** when originals are not on disk, Train and Scan fall back to real review thumbs in `.cache/review_thumbs/` (matched via Photos path strings and prior scan/session UUID→path). Placeholder `missing_*.jpg` files are never used. Full-res images are downscaled to the same max edge (900) before embedding so goods and bads share one domain. Rebuild the feature cache after the Train preprocess change (Train clears it automatically when the preprocess tag changes).

Scripts, flags, and internals: [`src/README.md`](src/README.md).
