## TRAINING
### Basic testing command:
```bash
python main.py --train_dataset_size 16 --eval_dataset_size 16 --players_num 3 --epoch_num 10 --device cpu --model_path checkpoints/basic_test.pt
```

### Commands for training the models with sampling of the signal space (Outdated)
```bash
python main.py --players_num 2 --player_report_class invert_value --strategy SELF_REPORT --trainer DSIC --epoch_num 30 --hidden_dim 32 --train_batch_size 256 --train_dataset_size 25600 --player_accuracy 1 --independent_accuracy 0.7 --true_value_distribution bernoulli
python main.py --players_num 2 --player_report_class invert_value --strategy OTHER_REPORT --compatibility DSIC --epoch_num 30 --hidden_dim 32 --train_batch_size 256 --train_dataset_size 25600
python main.py --players_num 2 --player_report_class invert_value --strategy SELF_REPORT --compatibility BIC --epoch_num 30 --num_hidden_layers 3 --hidden_dim 64 --train_batch_size 512 --train_dataset_size 25600 --player_accuracy 1 --independent_accuracy 0.7 --true_value_distribution bernoulli --get_regrets_mode binary
python main.py --players_num 2 --player_report_class invert_value --strategy OTHER_REPORT --compatibility BIC --epoch_num 30 --hidden_dim 32 --train_batch_size 256 --train_dataset_size 25600
python main.py --players_num 2 --player_report_class invert_value --strategy SELF_REPORT --compatibility EPIC --epoch_num 30 --hidden_dim 32 --train_batch_size 256 --train_dataset_size 25600
python main.py --players_num 2 --player_report_class invert_value --strategy OTHER_REPORT --compatibility EPIC --epoch_num 30 --hidden_dim 32 --train_batch_size 256 --train_dataset_size 25600
```

### Commands for training the model with config
```bash
python main.py --config training_configs/ExactBic.json
```

### Command for creating models for a graph with different independent_accuracy values
```bash
./create_many_models.sh
```

## EVALUATION

### Debug?
```bash
python debug.py --config training_configs/ExactBic.json
```

### Write out results of the model on all possible inputs.
```bash
python write_out.py --config training_configs/Write_out.json
```

### Graphs
```bash
python evaluate.py --model checkpoints/model_20261105_221938_p3_hl3_hd64_ep30_strat-SELF_REPORT_compat-BIC.pt --resolution 500 --output images/epic_heatmaps.png
python evaluate.py --resolution 500 --output images/argmax_heatmap.png
```
