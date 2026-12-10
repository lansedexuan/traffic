# Full TSC-DelayLight baseline (tshub port)

Paper: Pang et al., *Scalable Reinforcement Learning Framework for Traffic Signal
Control Under Communication Delays*, IEEE OJVT 2024, DOI
10.1109/OJVT.2024.3368693. Code: `Traffic-Alpha/TSC-DelayLight`.

## Files

- `full_env.py`: `TSCDelayLightEnv` on tshub `choose_next_phase`; 8 movement x 8
  feature observation `[flow, mean_occupancy, max_occupancy, is_s, num_lane,
  min_green, is_now_phase, is_next_phase]`; reward `2 - mean(lane halting number)`.
- `full_models.py`: `SCNN` and `Inference_SCNN` (Stage-2 action refinement).
- `train_full.py`: SB3 PPO + VecNormalize; `--eval_freq 0` disables the
  in-training EvalCallback (recommended for pilots).
- `eval_full.py`: deterministic fixed-seed tripinfo evaluation.

## Commands

```bash
# training (SUMO 1.24 from the system, not eclipse-sumo 1.16)
SUMO_HOME=/usr/share/sumo \
PYTHONPATH=/usr/share/sumo/tools:$PWD/src \
PATH=/usr/share/sumo/bin:$PATH \
python src/tsc_thesis/baselines/tsc_delaylight/train_full.py \
  --scenario train_four_345 --model inference_scnn \
  --total_timesteps 100000 --num_envs 4 --vec_env subproc \
  --n_steps 2048 --batch_size 256 --eval_freq 0 --seed 1 \
  --tag tdl_full_train_four_345_inference_scnn_100k

# evaluation
SUMO_HOME=/usr/share/sumo \
PYTHONPATH=/usr/share/sumo/tools:$PWD/src \
PATH=/usr/share/sumo/bin:$PATH \
python src/tsc_thesis/baselines/tsc_delaylight/eval_full.py \
  --model artifacts/tscdl/<tag>/model/final_model.zip \
  --vecnorm artifacts/tscdl/<tag>/model/vec_normalize.pkl \
  --scenario train_four_345 --model_name inference_scnn \
  --episodes 20 --seed_start 1001 --tag <eval-tag>
```

## Known deviations from the original code

- `aiolos` is unavailable; observations are reconstructed from tshub
  `lane_state` (`vehicle_count`, `occupancy`, `halting_number`).
- `min_green` is a binary current-phase proxy (tshub does not expose the aiolos
  min-green field).
- `Inference_SCNN`'s hard-coded 4-phase masks match `4phases.net.xml`; the
  training command fixes that net and randomizes the route.
- Only the `inference_scnn` variant is ported; the Predict-LSTM variant
  (`train_predict.py` + `models/predict.py`) is still pending.
