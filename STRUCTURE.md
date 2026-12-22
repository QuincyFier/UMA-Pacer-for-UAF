# 网络结构：EM、EMT、EMTC

本项目用到三种网络结构，后一种都是在前一种上加一个“头”：

![EMTC 的命名](images/emtc-name.svg)

| 结构 | 组成 | 模型 |
|---|---|---|
| **EM** | 原项目的结构（原项目叫 `ems`） | Gen0–Gen4 |
| **EMT** | EM + 相谈头（**T**alk） | Gen4h、gen5h1 |
| **EMTC** | EMT + 大会头（**C**ompetition） | Gen5、Gen6 |

三种结构的**输入都是同样的 1121 列，输出都是同样的 56 列**（见 [INPUT.md](INPUT.md)）。新加的头不需要额外的输入：它们用到的特征都是从这 1121 列里直接算出来的。参数都是 `(1, 256, 2, 256, 256)`。

## 图解

![EM、EMT、EMTC 的结构图](images/structure.svg)

- **EM**：输出就是输出层的结果。
- **EMT**：在 50 个训练动作（10 种相谈方式 × 5 种训练）的分数上，再加相谈头算出的一项。休息、外出、比赛和 3 个价值输出不变。
- **EMTC**：在 EMT 的基础上，53 个动作的分数再加大会头算出的一项。3 个价值输出不变。

新加的头一开始的权重都是 0，所以刚从 EM 换成 EMT（或从 EMT 换成 EMTC）时，输出和原来完全相同，再接着训练。

## 相谈头加了什么

EM 只看得到相谈前的颜色，要自己推算“换色以后会怎样”。相谈头把这一步直接算好：对每个训练动作，按相谈后的颜色算出 34 个特征，例如：

- 相谈后有几个训练是同色、同色加成和红色 buff 的加成有多少；
- 各项五维和技能点的大致增加量；
- 训练等级能涨多少，离下一次大会要求的等级还差多少；
- 颜色总等级会不会跨过 50 的整数倍；
- 这次相谈的消耗、剩下的次数、离下次补充还有几回合。

网络从隐藏特征 h 算出 49 个权重（相谈方式 10 个、训练 5 个、特征 34 个），每个训练动作加上“相谈方式的权重 + 训练的权重 + 34 个特征 · 对应的权重”。

五维的数值是近似值：只按同色加成和支援卡倍率计算，没有算马娘加成、上限和取整。

## 大会头加了什么

UAF 大会在第 23、35、47、59、71 回合结束时举行，要求 15 项（3 种颜色 × 5 种训练）等级都达到 10、20、30、40、50。大会头对每个动作，算出做完以后离要求还差多少（36 个特征），例如：

- 动作的种类（5 种训练、休息、外出、比赛）；
- 做完以后还有几项没达到要求、一共差多少级、是否全部达到；
- 同样的数，分别乘上“大会就在这回合结束时”和“大会在下回合结束时”；
- 如果下回合还有机会：缺的几项能不能靠下回合的颜色和相谈补上。

网络从隐藏特征 h 算出 36 个权重，每个动作加上“36 个特征 · 对应的权重”。

## 参考代码

[`reference`](reference) 文件夹里是 PyTorch 的参考实现：

| 文件 | 内容 |
|---|---|
| [`model.py`](reference/model.py) | EM、EMT、EMTC 三种结构的定义 |
| [`talk_features.py`](reference/talk_features.py) | 相谈特征，`feats(x)` 返回 `[行数, 50, 34]` |
| [`comp_features.py`](reference/comp_features.py) | 大会特征，`feats(x)` 返回 `[行数, 53, 36]` |

读取模型：

```python
import torch
import model  # 在 reference 文件夹里运行

d = torch.load("gen4h/model.pth", map_location="cpu")
net = model.ModelDic[d["model_type"]](*d["model_param"])
net.load_state_dict(d["state_dict"])
net.eval()
out = net(x)  # x: [行数, 1121] 的 float32 张量
```

这些代码和训练时用的代码，在 512 个真实局面上对 Gen0、Gen4、Gen4h、gen5h1、Gen5 和 Gen6 的输出逐位相同，两组特征也逐位相同。

- 这里只有 Python 版本，没有 CUDA 的实现，也没有导出 ONNX 的代码。Gen6 导出好的 ONNX 文件在 [Releases](https://github.com/QuincyFier/UMA-Pacer-for-UAF/releases/tag/umalite-engine-1.0) 里。原项目的程序（包括打了补丁的）**读不了 EMT 和 EMTC**。
- `model.txt` 里 EMT 多出的权重写在最后（`talkhead_w`、`talkhead_b`），EMTC 再接着写 `comphead_w`、`comphead_b`，格式和其他层相同。
- 特征的规则按原项目 `Game.cpp` 的写法整理，**没有和游戏逐项核对**。
