# UMA-Pacer for UAF

赛马娘 UAF 剧本育成辅助模型

[English](README_EN.md)

UMA-Pacer for UAF 是赛马娘 UAF 剧本的神经网络权重，以 [hzyhhzy/UmaAi](https://github.com/hzyhhzy/UmaAi) 公开的模型为起点，用自对弈数据训练得到。

和原作者相同，这是一个育成辅助模型，提供回合选择参考，培养目标由玩家决定。模型的目标只以**评价点**为优先。
和原版相比，除了模型评价点性能上的优化，更多的重点在优化对游戏的模拟（如支援卡连续事件、比赛获得的 pt），和针对UAF常见支援卡和卡组的优化。总体来说，这个项目会更适合常见竞技场/大赛卡组，对于不常见的支援卡、配卡（尤其是不带凉花），可能没有很好的适配。

这个项目仅共享模型权重、说明、针对原项目输入和模拟器规则的小补丁、网络结构的 Python 参考代码，以及模型输入要用到的比赛日历和马娘适应性数据，不含训练数据、游戏数据读取和自动操作功能。仓库文件里没有可以直接运行的程序，[Releases](https://github.com/QuincyFier/UMA-Pacer-for-UAF/releases/tag/umalite-engine-1.0) 里有给 UmaLite 用的 AI 引擎包。

## 在 UmaLite 里使用

UmaLite 是一个育成面板，AI 引擎和模型需要自己下载，再导入。

1. 到 [Releases](https://github.com/QuincyFier/UMA-Pacer-for-UAF/releases/tag/umalite-engine-1.0) 下载引擎包和模型。UAF 需要 `UmaLite-UAF-DirectML-1.0.zip` 和 `Gen6.onnx`。
2. 打开 UmaLite 的「AI」页，选好剧本，分别导入引擎和模型。zip 不用解压。
3. 点「启动」。

那里也有凯旋门的引擎包。凯旋门不属于本项目的模型，只是引擎一起放在这里，模型要到原项目下载，链接在 Release 页面。

## 来源

- **Gen0 来自 [hzyhhzy/UmaAi](https://github.com/hzyhhzy/UmaAi)，不是本项目训练的。** 它由该项目 UAF 分支的 `db/model.onnx`（提交 [`5af30fd`](https://github.com/hzyhhzy/UmaAi/commit/5af30fd)，2024-04-14）转换而来，只转换了格式，没有继续训练。
- **Gen1 以后的模型都从 Gen0 一代代接着训练**，不是从零开始。

在此感谢原作者公开代码和模型。

## 模型

| 模型 | 说明 |
|---|---|
| Gen0 | 原作者的模型，只转换了格式 |
| Gen1 | 从 Gen0 训练，改进搜索，提高训练数据的质量 |
| Gen2 | 从 Gen1 训练，修正模拟器，增加训练数据 |
| Gen3 | 从 Gen2 训练，覆盖更多马娘，继续增加训练数据 |
| Gen4 | 从 Gen3 训练，加入和游戏一致的马娘适应性和赛事日历，比赛收益区分 G1 和 G2/G3 |
| Gen4h | 和 Gen4 用同一批数据从 Gen3 训练，网络加上相谈头（EMT 结构） |
| gen5h1 | 第 5 代的 EMT 版本：由 Gen4h 生成数据，从 Gen4h 接着训练，和 EMTC 比过之后没有选它 |
| Gen5 | 由 Gen4h 生成数据，从 Gen4h 训练，网络再加上大会头（EMTC 结构），数据也更多 |
| Gen6 | 由 Gen5 和 Gen6 的候选生成数据，从 Gen5 训练，结构不变，数据更多，并改善了激进度为 0 时的估分 |

每个文件夹里有：

- `model.txt`：文本格式的权重，用于 CUDA 后端
- `model.pth`：PyTorch 权重，可以用来继续训练

Gen6 另外有 ONNX 格式的 `Gen6.onnx`，放在 [Releases](https://github.com/QuincyFier/UMA-Pacer-for-UAF/releases/tag/umalite-engine-1.0) 里，权重和 `gen6` 文件夹里的相同。

输入和输出的说明、与原项目的差别，见 [INPUT.md](INPUT.md)；对应的补丁在 [patches](patches) 文件夹里，比赛日历和马娘适应性数据在 [data](data) 文件夹里。

Gen0–Gen4 是原项目的网络结构（EM），Gen4h 和 gen5h1 加了相谈头（EMT），Gen5、Gen6 再加了大会头（EMTC）。各结构加了什么，见 [STRUCTURE.md](STRUCTURE.md)；Python 参考代码在 [reference](reference) 文件夹里。

## 效果

在模拟器评估中，从 Gen0 到 Gen6，性能逐代稳步提升。
目前的1-3代，优化模型对实际游戏的贴合是第一要务，对于比赛评价点的提升不会太大，不过在模拟器测试中，Gen2、Gen3 的搜索结果仍明显优于直接使用模型，还有继续提升的空间。

评估时**不开搜索，也不是游戏实测**，而是套用模拟游戏的评估模板。具体结果和评估条件见 [TRAINING.md](TRAINING.md)。

## 使用前请注意

1. **输入代码和模拟器规则与原项目不同。** 直接换用原项目的程序时，不一定有同样的提升。使用 Gen1–Gen4 需要先打上 `nn-input.patch`，补上 4 列输入；Gen4 起还要另外填比赛日历的 2 列。Gen4h、gen5h1 是 EMT 结构，Gen5、Gen6 是 EMTC 结构，原项目的程序都读不了，需要参考 [STRUCTURE.md](STRUCTURE.md) 自己实现。想使用修改后的模拟器规则，再打上 `simulator-rules.patch`。具体差别和用法见 [INPUT.md](INPUT.md)。
2. **还没有用原项目的程序试过加载。** EM 模型的 `model.txt` 除了第一行的结构名（本项目写 `EM`，原项目写 `ems`，补丁让原项目两种都认），结构和原项目的 `db/model.txt` 一致，但原项目默认使用 ONNX 后端，不能直接读取仓库里的文件。Releases 里有 Gen6 的 ONNX 文件，但它是 EMTC 结构，供 UmaLite 的 UAF 引擎使用，没有用原项目的程序试过。
3. **模拟器和游戏不完全一致。** 输出仅供参考，不代表实际育成分数。
4. **模型可能推荐实际参加不了的比赛。** Gen0–Gen3 只按回合判断能不能比赛，训练时没有使用马娘适应性和赛事日历，使用时请自行确认。Gen4 起的模型要靠输入告诉它这回合能不能跑、有没有 G1，这两列填错时建议也会出错。

每一代的训练过程、主要改动和技术细节，见 [TRAINING.md](TRAINING.md)。

## 本次更新

更新于 2026-12-22。

- 新增 **Gen6**：从 Gen5 接着训练，网络结构不变（EMTC），用了更多训练数据。在模拟器评估中，它比 Gen5 更强。
- 改善了激进度为 0 时育成后期估分偏低的问题。
- 在 [Releases](https://github.com/QuincyFier/UMA-Pacer-for-UAF/releases/tag/umalite-engine-1.0) 里提供 Gen6 的 ONNX 文件，以及给 UmaLite 用的 UAF 和凯旋门 AI 引擎包。
- 补上了马娘中文译名的来源和许可，见 [LICENSE.txt](LICENSE.txt)。
- 各结构加了什么，见 [STRUCTURE.md](STRUCTURE.md)；训练过程和评估结果见 [TRAINING.md](TRAINING.md)。

![EMTC 的命名](images/emtc-name.svg)

![EM、EMT、EMTC 的结构图](images/structure.svg)

## 目前的安排

更新于 2026-12-22，后续可能会调整。

- 目前的精力放在两个程序上：一个基于小黑板、能使用 AI 的软件，和一个自动化养马程序。
- Gen6 是目前计划中剧本更新前的最后一代，之后可能看情况小更新。
