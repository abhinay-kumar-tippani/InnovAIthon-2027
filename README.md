# Small Brain, Big Reasoning

Innov-AI-thon 2027 · Epoch, IIT Hyderabad · Experiment sft2000

A rank-16 LoRA adapter for Qwen3-1.7B matched the base model at 79/200 while reducing empty answers from 27 to 8. The full public development score was 373/1,000. This includes the sample. No hidden score is claimed.

## Reproduce training

Use a fresh Kaggle GPU notebook with one visible Tesla T4. Attach the official starter kit and Kaggle model qwen-lm/qwen-3/transformers/1.7b version 1. Set KIT to the extracted folder containing data and original scripts. Training used Python 3.13.16 and a CUDA 13 compatible runtime. Run from the repo root.

~~~sh
export KIT=/kaggle/working/small_brain_big_reasoning_starter_kit
export MODEL=/kaggle/input/models/qwen-lm/qwen-3/transformers/1.7b/1
export CUDA_VISIBLE_DEVICES=0 PYTHONHASHSEED=42
python -m pip install -r training_versions.txt
python train_sft.py --model "$MODEL" --train "$KIT/data/train.jsonl" --out run --n 2000 --micro-bs 2 --grad-accum 8 --lr 0.0002
~~~

The sampler shuffles with seed 0. Seed 42 is set before adapter initialisation. Training used one epoch, FP16 and a sequence limit of 1,536. No external training examples were used. GPU kernels and library versions may affect numerical reproducibility.

## Offline inference

Verify the recorded weights before extraction. With the organiser libraries installed, run:

~~~sh
python verify_weights.py sft2000-weights.zip
python -m zipfile -e sft2000-weights.zip weights
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0
python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/
python validate.py out/predictions.csv test_inputs.jsonl out/generations.jsonl
~~~

For a fresh smoke test copy data/dev_unlabeled.jsonl to test_inputs.jsonl. For newly trained weights copy the model into weights/base and run/adapter into weights/adapter in a separate directory. The adapter merges before generation. Only the model generates answers. The starter solver uses greedy decoding, a four-repeat line stop and a 1,024-token cap. Compare out/run_info.json to logs/weight_manifest.json by relative filename. The reference count is 1,720,574,976 merged parameters.

## Audit recorded outputs without a GPU

~~~sh
python -m zipfile -e evidence.zip results
python -X utf8 audit.py results "$KIT"
python -X utf8 evaluate.py results/tuned1000/predictions.csv "$KIT/data/dev.jsonl" --details
~~~

The audit checks starter file hashes and recreates ID and question pairs from dev.jsonl. The official dev_unlabeled file uses different IDs. The sample uses random.Random(42) with 25 rows per family in sorted family order. Experiment.ipynb is the working snapshot. Use the commands above for a clean run. The original logs and manifest are also in evidence.zip under project/logs.

## Attribution

Epoch, IIT Hyderabad supplied the dataset, evaluation, validation, solver and training template. The training script adds explicit seed control. The Qwen team supplied Qwen3-1.7B under Apache 2.0 (Qwen-LICENSE.txt). ChatGPT and Skydive assisted with notebook development, execution, packaging, analysis, documentation and demo production. The underlying Skydive model was not recorded. No AI service is called at inference. Keep competition artifacts private.
