# SFT2000 offline verification

The [Kaggle version 2 output](https://www.kaggle.com/code/abhinaykumartippani/innovaithon-experiment-01/output?scriptVersionId=388834161&select=sft2000-weights.zip) contains the 4.16 GB archive. Choose the individual file **sft2000-weights.zip**. The page also includes other experiment files. Keep the notebook private. This link requires Kaggle access and does not grant access to anyone.

The archive is 4,160,655,629 bytes. Its SHA-256 is `0ef0c3ff3e9333e24a85ed4abf8aec5ef7b5766adf032a398ee9c669867699c3`. The [weight manifest](logs/weight_manifest.json) records the three individual hashes used in run_info.json. The [Qwen licence](Qwen-LICENSE.txt) accompanies the model.

## Offline rehearsal on 27 December 2026

The official solver and validator matched the starter kit checksums. With Kaggle Internet off, we extracted the export into an empty temporary weights directory, set a fresh Hugging Face cache, enabled offline mode, and exposed one Tesla T4. The downloaded ZIP and the archive tested on Kaggle had identical SHA-256 hashes.

| Check | Result |
| --- | --- |
| Eight-question smoke test | Valid, 7 non-empty answers, 33.8 seconds of solver time |
| Full dev_unlabeled.jsonl | Valid, 1,000 predictions and 1,000 generations |
| Non-empty answers | 971 |
| Blank answers | 29 |
| Mean generated tokens | 166.107 per question |
| Solver wall time | 1,216.8 seconds |
| Merged parameters | 1,720,574,976 |
| Weight hashes | Both base shards and adapter matched the training manifest |

The full run used Python 3.13.16, PyTorch 2.11.0+cu130 and Transformers 5.20.2. The validator passed again after download. This test checks offline execution and file validity. The 37.3% score in the [report](Technical-Report.pdf) comes from a separate public evaluation with the original labelled development IDs. The hidden score remains unknown.

## Repeat the full test

Run from the repository root in the offline GPU environment described in the [README](README.md). Point KIT at the extracted official starter kit. Use a fresh working directory for the extracted weights.

~~~sh
python verify_weights.py sft2000-weights.zip
python -m zipfile -e sft2000-weights.zip weights
export HF_HOME="$(mktemp -d)" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0
cp "$KIT/data/dev_unlabeled.jsonl" test_inputs.jsonl
python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/
python validate.py out/predictions.csv test_inputs.jsonl out/generations.jsonl
~~~

Compare the three hashes from out/run_info.json to the manifest by their paths relative to weights/. For a dataset already extracted by Kaggle, use the directory containing both base/ and adapter/ as the weights directory.
