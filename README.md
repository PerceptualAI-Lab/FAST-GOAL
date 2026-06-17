# FAST-GOAL: Fast and Efficient Global-local Object Alignment Learning
Implementation of the paper: [FAST-GOAL: Fast and Efficient Global-local Object Alignment Learning](https://arxiv.org/abs/2605.26615)

---

## 🏋️ Weights

Download our fine-tuned weights from the links below:

* 🔍 ViT-Base16 Model: FAST-GOAL method fine-tuned with GLIT-100k
    * [Download link](https://drive.google.com/file/d/1l0MbYfka_qQmUFpylwnEA2hQQ9vYGarm/view?usp=drive_link)

---

## 🐳 Docker

We provide a pre-built Docker image that contains all the dependencies (PyTorch, Lightning, transformers, deepspeed, etc.) needed to run FLISM and the FAST-GOAL training/evaluation pipeline.

> Replace `tagname` with the actual tag you want to use.

### 1. Pull the image

```bash
docker pull qkenr0804/fast_goal:tagname
```

### 2. Run a container with GPU access

Mount the repository (and your datasets) into the container so the code and data are available inside:

```bash
docker run --gpus all -it --rm \
    --shm-size=16g \
    -v $(pwd):/workspace \
    -w /workspace \
    qkenr0804/fast_goal:tagname \
    /bin/bash
```

* `--gpus all` : exposes all GPUs to the container (required for training/inference).
* `--shm-size=16g` : enlarges shared memory, needed for multi-worker DataLoaders.
* `-v $(pwd):/workspace` : mounts the current directory (the cloned repo) into `/workspace`.
* `-w /workspace` : sets the working directory inside the container.

Once you are inside the container shell, you can run any of the commands in the sections below (FLISM → Training → Evaluation).

> **Note (image maintainers):** the image is published with
> `docker push qkenr0804/fast_goal:tagname`. End users only need `docker pull` / `docker run`.

---

## 📦 Dataset Preparation (Building GLIT-100k)

GLIT-100k is built from a subset of Meta's **SA-1B** dataset by running our **FLISM** pipeline.

### Step 1. Download the SA-1B subset

Download SA-1B from the official page:

* [Segment Anything (SA-1B) downloads](https://ai.meta.com/datasets/segment-anything-downloads/)

You only need the following shards:

```
sa_000002
sa_000003
sa_000028
sa_000029
sa_000129
sa_000130
sa_000131
sa_000132
sa_000133
sa_000134
```

Extract all of them so that every image (`sa_*.jpg`) is placed under a single folder named `SA_1B`:

```
./SA_1B/
    sa_2750000.jpg
    sa_2750001.jpg
    ...
```

You also need the caption file `SA_1B_captions_no_reasoning_refine.jsonl` placed in the working directory (each line contains an `image_file` and a `description` field).

```
./SA_1B/                                  # extracted images
./SA_1B_captions_no_reasoning_refine.jsonl  # captions
```

> The paths above are the defaults used in `FLISM/FLISM.py`
> (`images_path = "./SA_1B"`, `annotations_path = "./SA_1B_captions_no_reasoning_refine.jsonl"`).
> If you store the data elsewhere, edit these variables at the top of the script.

### Step 2. Run FLISM to generate GLIT-100k

FLISM runs YOLOS object detection + CLIP matching to pair image regions with caption sentences, producing the GLIT-100k annotation JSON.

```bash
python FLISM/FLISM.py
```

This writes the result to:

```
Long_Caption_SA_100k_FLISM_time_test/all_matched_results_detailed.json
```

That JSON file **is** the GLIT-100k dataset used for training. The run is resumable: if the output file already exists, already-processed images are skipped automatically.

Finally, move/rename the generated file to the path expected by the trainer (or pass it explicitly with `--dataset` in the next step):

```bash
mkdir -p datasets
cp Long_Caption_SA_100k_FLISM_time_test/all_matched_results_detailed.json datasets/GLIT_100k.json
```

---

## 🚀 Training (FAST-GOAL)

Once GLIT-100k is ready, fine-tune CLIP with the FAST-GOAL method using `FAST_GOAL.py`.

```bash
python FAST_GOAL.py \
    --dataset datasets/GLIT_100k.json \
    --model openai/clip-vit-base-patch16 \
    --output_dir finetune_out_GLIT_100k/fast_goal_base16 \
    --batch_size 64 \
    --epochs 10 \
    --world_size 4
```

Key arguments (see `get_args_parser()` in `FAST_GOAL.py` for the full list):

| Argument | Default | Description |
|---|---|---|
| `--dataset` | `datasets/GLIT_100k.json` | Path to the GLIT-100k JSON produced by FLISM |
| `--model` | `openai/clip-vit-base-patch16` | Base CLIP model to fine-tune |
| `--output_dir` | `finetune_out_GLIT_100k/...` | Where checkpoints are saved |
| `--batch_size` | `64` | Batch size **per GPU** |
| `--epochs` | `10` | Number of training epochs |
| `--world_size` | `4` | Number of GPUs (DDP) |
| `--new_max_token` | `248` | Extended text token length (Long-CLIP positional embeddings) |
| `--image_size` | `224` | Input image size |
| `--init_lr` / `--min_lr` | `5e-6` / `0` | Cosine LR schedule bounds |
| `--gradient_accumulation_steps` | `1` | Gradient accumulation steps |

Training logs to Weights & Biases (`wandb`). After each epoch, both a HuggingFace-format checkpoint and a full `state_dict` (`*_full.pth`) are saved under `--output_dir`.

> **Pipeline order:** always run **FLISM first** to build GLIT-100k, **then** run **FAST_GOAL.py** for training.

---

## 📈 Evaluation

Evaluate retrieval performance with your fine-tuned weights using the scripts in `EVAL/`.

General benchmark (DCI / DOCCI / ShareGPT4V, etc.):

```bash
python EVAL/retrieval_goal_base16.py \
    --dataset DCI_all \
    --model B \
    --ckpt <path/to/your/weight.pth>
```

COCO retrieval (5 captions per image):

```bash
python EVAL/retrieval_goal_coco_base16.py \
    --model B \
    --ckpt <path/to/your/weight.pth>
```

`--model` accepts `B` (ViT-B/16), `L`, `L-336`, or `G`. Each script prints Text-to-Image and Image-to-Text Recall@{1,5,25,50}.

---

## 📝 Citation

If you find this work useful in your research, please consider citing:

```bibtex
@inproceedings{Hyungyu_2026_TIP,
  author={Hyungyu Choi, Young Kyun Jang, Chanho Eom},
  title={FAST-GOAL: Fast and Efficient Global-local Object Alignment Learning},
  booktitle={IEEE Transactions on Image Processing (IEEE/TIP)},
  year={2026}
}
```