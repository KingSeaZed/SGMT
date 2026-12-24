# SGMT: Semantic-Guided Gated Multi-Scale Transport

SGMT is a semi-supervised visible-infrared person re-identification method trained with labeled visible images and unlabeled infrared images. In the reference-assisted evaluation, an infrared query is paired with a coarse appearance description, while the visible gallery is encoded from RGB images alone.

## Requirements

Reference environment:

- Python 3.8.13
- PyTorch 1.10.0+cu113
- torchvision 0.11.0+cu113
- Transformers 4.33.3

Also install `numpy`, `scikit-learn`, `nltk`, `Pillow`, `PyYAML`, `easydict`, `einops`, and `tensorboardX`. Install the NLTK Punkt tokenizer and English POS tagger data for your NLTK version.

## Data preparation

1. Put `SYSUMM01/` and `RegDB/` under `dataset_path` in the YAML (include the trailing slash). Keep the original `exp/` and `idx/` splits.
2. `utils_new.py` loads the [YYDS](https://github.com/dyhBUPT/YYDS) text resources from `references/` (override: `SGMT_REFERENCE_DIR`).

   | File | Contents |
   | --- | --- |
   | `sysu_descriptions.json`, `regdb_descriptions.json` | Person ID to description |
   | `sysu_label_to_pid.json` | SYSU training label to person ID |

3. Put RoBERTa-base in `pretrained/roberta-base/` (override: `SGMT_ROBERTA_PATH`).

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
