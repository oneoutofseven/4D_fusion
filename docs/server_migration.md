# Git and server migration

This project uses Git for source code and `rsync` for datasets, checkpoints,
caches, and outputs. The generated assets are intentionally excluded from Git.

## Repository layout

- The outer repository owns `src`, `scripts`, `configs/docs`, and tests.
- MonoFusion and EgoMono4D are pinned Git submodules.
- Local backend changes are stored in `patches/`.
- `scripts/bootstrap_third_party.sh` checks out exact dependency revisions and
  applies those patches idempotently.

The outer repository hides the expected patched/dirty state of the two backend
submodules. Inspect backend changes explicitly with `git -C
third_party/MonoFusion status` or `git -C third_party/EgoMono4D status`.

Do not run `git add -f` on datasets or model weights. They are several GB and
do not belong in normal Git history.

## Publish the source repository

Create an empty private repository on GitHub, GitLab, or an internal Git
server, then run from this directory:

```bash
git remote add origin <private-repository-url>
git push -u origin main
```

## Restore source on another server

```bash
git clone <private-repository-url> 4D_fusion
cd 4D_fusion
bash scripts/bootstrap_third_party.sh
```

Do not add `--recursive` here. MonoFusion contains large development-only
nested submodules; the bootstrap script initializes only those required by the
pipeline.

The bootstrap script never overwrites a third-party checkout containing local
changes at an unexpected revision.

## Transfer large assets

From the old server, replace `USER`, `HOST`, and `/NEW/ROOT`:

```bash
rsync -aP --info=progress2 \
  /mnt/sdb/hsy/xcz/dataset/Ego-Exo4D/ \
  USER@HOST:/NEW/ROOT/dataset/Ego-Exo4D/

rsync -aP --info=progress2 \
  third_party/EgoMono4D/cache/ \
  USER@HOST:/NEW/ROOT/4D_fusion/third_party/EgoMono4D/cache/

rsync -aP --info=progress2 \
  third_party/MonoFusion/preproc/checkpoints/ \
  USER@HOST:/NEW/ROOT/4D_fusion/third_party/MonoFusion/preproc/checkpoints/
```

Preprocessed MonoFusion data can also be transferred to avoid recomputation:

```bash
rsync -aP --info=progress2 \
  third_party/MonoFusion/data/ \
  USER@HOST:/NEW/ROOT/4D_fusion/third_party/MonoFusion/data/
```

## Environments and paths

Recreate the `monofusion` and `egomono4d` Conda environments on the new
server. If their Python executables are not under `/mnt/sdb/hsy/miniconda3`,
pass them explicitly:

```bash
python scripts/run_monofusion_egoexo.py --stage all \
  --python /NEW/CONDA/envs/monofusion/bin/python \
  --egomono-python /NEW/CONDA/envs/egomono4d/bin/python \
  --gpus 0 --egomono-gpu 0 --train-gpu 0
```
