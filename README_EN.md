# UMA-Pacer for UAF

A training assistant model for the UAF scenario in Umamusume: Pretty Derby

[中文版](README.md)

UMA-Pacer for UAF provides neural network weights for the UAF scenario in Umamusume: Pretty Derby. It starts from the model released by [hzyhhzy/UmaAi](https://github.com/hzyhhzy/UmaAi) and is trained further on self-play data.

Like the original project, this is a training assistant: it suggests what to do each turn, while players decide their own training goals. The model itself optimizes only for **evaluation points** (the final rating score).

Compared with the original, this project improves the model's evaluation point performance, but focuses more on making the simulation closer to the game (such as support card chain events and skill points from races) and on optimizing for support cards and decks commonly used in UAF. Overall, it is better suited to common Team Stadium and Champions Meeting decks. It may not work as well with less common support cards or decks, especially decks without Ryoka Tsurugi (都留岐涼花).

This project only shares model weights, documentation, and small patches for the original project's input code and simulator rules. It does not include training data, tools for reading game data, a ready-to-run program, or any automation features.

## Source

- **Gen0 comes from [hzyhhzy/UmaAi](https://github.com/hzyhhzy/UmaAi) and was not trained by this project.** It was converted from `db/model.onnx` in that project's UAF branch (commit [`5af30fd`](https://github.com/hzyhhzy/UmaAi/commit/5af30fd), 2024-04-14). Only the file format was changed; no further training was done.
- **Gen1–Gen3 were trained one generation after another, starting from Gen0.** They were not trained from scratch.

Many thanks to the original author for sharing the code and model.

## Models

| Model | Description |
|---|---|
| Gen0 | The original author's model, with only the file format converted |
| Gen1 | Trained from Gen0, focusing on better search and higher-quality training data |
| Gen2 | Trained from Gen1, focusing on simulator fixes and more training data |
| Gen3 | Trained from Gen2, focusing on covering more characters and further increasing the training data |

Each model folder contains:

- `model.txt`: weights in text format, for the CUDA backend
- `model.pth`: PyTorch weights, which can be used for further training

For details on the inputs and outputs, and how they differ from the original project, see [INPUT.md](INPUT.md) (in Chinese). The patches are in the [patches](patches) folder.

## Results

In simulator evaluations, performance improved steadily with each generation from Gen0 to Gen3.

For Gen1–Gen3, the top priority was to match the actual game more closely, so the gains in evaluation points are modest. However, in simulator tests, search still performed clearly better than using Gen2 or Gen3 directly, so there is still room for improvement.

The generation-to-generation evaluations **did not use search and were not run in the actual game**. They used an evaluation setup that simulates the game. For detailed results and evaluation conditions, see [TRAINING.md](TRAINING.md) (in Chinese).

## Before You Use It

1. **The input code and simulator rules differ from the original project.** You may not see the same improvements if you use these models directly with the original program. To use Gen1–Gen3, first apply `nn-input.patch`, which adds the 4 required input columns. To use the modified simulator rules, also apply `simulator-rules.patch`. See [INPUT.md](INPUT.md) (in Chinese) for the differences and instructions.
2. **Loading these models in the original program has not been tested.** `model.txt` has the same structure as the original project's `db/model.txt`. However, the original project uses the ONNX backend by default, which cannot read the files provided here directly. No ONNX files are provided.
3. **The simulator does not match the game exactly.** Model outputs are for reference only and do not represent actual in-game scores.
4. **The model may suggest races that you cannot actually enter.** Gen1–Gen3 only use the turn number to decide whether racing is possible. Character aptitudes and the race calendar were not used in their training, so please check before entering a race.

For the training process, main changes, and technical details of each generation, see [TRAINING.md](TRAINING.md) (in Chinese).

## Current Plans

Updated on 2026-12-01. Plans may change.

- **Gen4 (in progress):** This generation will add character aptitudes and a race calendar that match the game, so the model will know whether there is a suitable race on the current turn and whether it can be entered. Race rewards will also differ between G1 and G2/G3 races.
- **Input program (not started):** A program that lets users enter data manually and get suggestions from the model. Work will begin after the UAF scenario is released on the Chinese server.

---

*This English README was written by AI, based on the Chinese version. If there are any differences, please refer to the [Chinese version](README.md).*
