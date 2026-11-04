Entropy cluster.
https://entropy-doc.mimuw.edu.pl/registeringusers.html

Articles:
https://arxiv.org/pdf/1706.03459
Selecting a winner with external referees

https://www.ifaamas.org/Proceedings/aamas2018/pdfs/p354.pdf :
RegretNet with bic constraints. There is empirical "interim" regret constrained

https://www.ijcai.org/proceedings/2018/0036.pdf
https://www.ijcai.org/Proceedings/16/Papers/068.pdf

https://arxiv.org/abs/2511.11157

This repository has code for representing games similar to the game from “Selecting a winner with external referees”,
and mechanisms for making decisions as torch models. These mechanisms can be trained, which is the main purpose
the repository.

The training can be started with the following commands:

Basic testing command:
```bash
python main.py --train_dataset_size 16 --eval_dataset_size 16 --players_num 3 --epoch_num 10 --device cpu --model_path checkpoints/basic_test.pt
```

Default command:
```bash
python main.py 
```

Commands for training the models:
```bash
python main.py --players_num 2 --player_report_class invert_value --strategy SELF_REPORT --compatibility DSIC --epoch_num 30 --hidden_dim 32 --train_batch_size 256 --train_dataset_size 25600
python main.py --players_num 2 --player_report_class invert_value --strategy OTHER_REPORT --compatibility DSIC --epoch_num 30 --hidden_dim 32 --train_batch_size 256 --train_dataset_size 25600
```
```bash
python main.py --players_num 3 --player_report_class invert_value --strategy SELF_REPORT --compatibility BIC --epoch_num 50 --hidden_dim 32 --train_batch_size 256 --train_dataset_size 25600 --player_accuracy 1 --independent_accuracy 0.77
```
```bash
python main.py --players_num 2 --player_report_class invert_value --strategy OTHER_REPORT --compatibility BIC --epoch_num 30 --hidden_dim 32 --train_batch_size 256 --train_dataset_size 25600
python main.py --players_num 2 --player_report_class invert_value --strategy SELF_REPORT --compatibility EPIC --epoch_num 30 --hidden_dim 32 --train_batch_size 256 --train_dataset_size 25600
python main.py --players_num 2 --player_report_class invert_value --strategy OTHER_REPORT --compatibility EPIC --epoch_num 30 --hidden_dim 32 --train_batch_size 256 --train_dataset_size 25600
```

Commands for evaluating the models:
```bash
python evaluate.py --model checkpoints/model_20261104_001946_p2_hl2_hd32_ep30_strat-SELF_REPORT_compat-BIC.pt --resolution 500 --output images/epic_heatmaps.png
python evaluate.py --resolution 500 --output images/argmax_heatmap.png
```

## Specifics of training

## Metrics recorded
1. Misreport gradient ascent plots: (where misreports are, heatmap of score, where true report is) - can be done at inference
2. Heatmap of allocation for two players - can be done at inference Done
3. Bar graph of regret and revenue for different architectures on the same problem - can be done at inference
4. Compare with optimal design when it is known - can be done at inference
5. rgt(90%) = value of regret such that for 90% of valuations lower is achieved - can be done at inference


# TOOD GENERAL
1. Test the code
1.1. Develop commands for all the necessary training setups Done
1.2. Test locally for a short epoch
1.3. Develop the metric measurment 
1.3.1 Misreport gradient ascent plots: (where misreports are, heatmap of score, where true report is)
1.3.2. Heatmap of allocation for two players Done
1.3.4. Compare with optimal design when it is known Done
1.3.5. rgt(90%) = value of regret that such that for 90% of valuations lower is achieved 
2. Train all the models
2.1. Create slurm script for training on cluster
2.2. Testing on entropy cluster
2.3. Check the specs, for how many training epoch we want
2.4. Run on entropy cluster
2.5. Add results graphs to document
3. Different architecture comparisons