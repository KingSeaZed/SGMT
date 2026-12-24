# SGMT: Semantic-Guided Gated Multi-Scale Transport

SGMT is a semi-supervised visible-infrared person re-identification method trained with labeled visible images and unlabeled infrared images. In the reference-assisted evaluation, an infrared query is paired with a coarse appearance description, while the visible gallery is encoded from RGB images alone.

## Dependencies

- **PyTorch and torchvision** for training and image transforms. Install a matching pair for your CUDA runtime.
- **Transformers** for the RoBERTa-base encoder and tokenizer. The code loads both from a local model directory.
- **NLTK** for tokenization and part-of-speech tagging in the text-alignment losses. Install the tokenizer and English tagger data required by your NLTK version.
- **NumPy and scikit-learn** for array operations and Gaussian-mixture confidence estimation.

Other dependencies used by the code are Pillow, PyYAML, EasyDict, einops, and tensorboardX.

## Data and text resources

1. Obtain SYSU-MM01 and RegDB from their maintainers. Set `dataset_path` in the dataset YAML to the parent directory of `SYSUMM01/` and `RegDB/`, with a trailing slash. Retain the SYSU-MM01 camera folders and `exp/` files, and the RegDB `idx/` split files.
2. Obtain the coarse appearance descriptions and identity mappings from [YYDS](https://github.com/dyhBUPT/YYDS). Save them as JSON objects in `references/` (or set `SGMT_REFERENCE_DIR`): `sysu_descriptions.json` and `regdb_descriptions.json` map benchmark person IDs to descriptions; `sysu_label_to_pid.json` maps contiguous SYSU training labels to benchmark person IDs. JSON keys are integer IDs written as strings.
3. Place the local RoBERTa-base model and tokenizer in `pretrained/roberta-base/`, or set `SGMT_ROBERTA_PATH`. Set `file_name` in each YAML to a writable output directory.

## Training

Run the commands from the directory containing `main_train.py` and `config/`.

```bash
python main_train.py --config config/config_sysu.yaml
python main_train.py --config config/config_regdb.yaml --trial 1
```

The second command trains one RegDB split. Train a separate model for each `--trial` from `1` to `10` for the ten-split evaluation.

## Evaluation

```bash
python main_test_origin.py --config config/config_sysu.yaml --resume --resume_path /path/to/sysu/best_checkpoint.pth
python main_test_origin.py --config config/config_regdb.yaml --resume --resume_path '/path/to/regdb/trial_{trial}/best_checkpoint.pth'
```

- **SYSU-MM01:** Set `mode` to `all` or `indoor` in the YAML. The evaluation averages ten single-shot gallery samplings from the selected search setting.
- **RegDB:** The default direction is infrared-to-visible (`thermaltovisible`). The script evaluates splits 1 through 10. The literal `{trial}` in the checkpoint path is replaced by the split number. Check that all ten files are available before evaluation.

## Acknowledgments

The semi-supervised training pipeline builds on MUCG. The reference-assisted setup and coarse descriptions follow [YYDS](https://github.com/dyhBUPT/YYDS). The classifier-based label assignment follows [OTLA](https://github.com/wjm-wjm/OTLA-ReID).
