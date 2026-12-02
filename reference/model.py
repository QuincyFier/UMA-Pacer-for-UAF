# Reference PyTorch definitions of the three network types used by UMA-Pacer for UAF.
# See STRUCTURE.md for a diagram and an explanation of what each type adds.
#
#   EM   (called "ems" in hzyhhzy/UmaAi): encoder + MLP, unchanged from the original project. Gen0-Gen4.
#   EMT  = EM + talk head (Talk).                Gen4h, gen5h1.
#   EMTC = EMT + competition head (Competition). No model of this type is released yet.
#
# Input: [batch, 1121] (see INPUT.md). Output: [batch, 56] (53 policy logits + 3 value outputs).
# The talk and competition heads read nothing but the same 1121 inputs; the input format is the same for all three types.
#
# Loading a released model:
#   import torch, model
#   d = torch.load("gen4h/model.pth", map_location="cpu")
#   net = model.ModelDic[d["model_type"]](*d["model_param"])
#   net.load_state_dict(d["state_dict"]); net.eval()
#
# Note: model.txt (for the CUDA backend) is written from the same weights, but encoder_0.lin_Q and linBeforeMLP2 are divided
# by 6 there; model.pth holds the weights exactly as below.
import torch
import torch.nn as nn

import talk_features
import comp_features

Game_Input_C = 1121
Game_Input_C_Global = 587
Game_Input_C_Card = 89
Game_Card_Num = 6
Game_Output_C = 56
assert Game_Input_C == Game_Input_C_Global + Game_Card_Num * Game_Input_C_Card


class EncoderLayerSimple(nn.Module):
    def __init__(self, inout_c, global_c):
        super().__init__()
        self.inout_c = inout_c
        self.lin_Q = nn.Linear(inout_c, inout_c, bias=False)
        self.lin_V = nn.Linear(inout_c, inout_c, bias=False)
        self.lin_global = nn.Linear(global_c, inout_c, bias=False)

    def forward(self, x, gf):
        y = x.view(x.shape[0] * x.shape[1], x.shape[2])
        q = self.lin_Q(y).view(x.shape[0], x.shape[1], self.inout_c)
        v = self.lin_V(y).view(x.shape[0], x.shape[1], self.inout_c)
        att = torch.relu(torch.bmm(x, q.transpose(1, 2))) / x.shape[1]
        y = torch.bmm(att, v)
        y = torch.relu(y + self.lin_global(gf).view(x.shape[0], 1, self.inout_c))
        return y + x


class ResnetLayer(nn.Module):
    def __init__(self, inout_c, mid_c):
        super().__init__()
        self.lin1 = nn.Linear(inout_c, mid_c, bias=False)
        self.lin2 = nn.Linear(mid_c, inout_c, bias=False)

    def forward(self, x):
        y = torch.relu(self.lin1(x))
        y = torch.relu(self.lin2(y))
        return y + x


class Model_EncoderMlpSimple(nn.Module):
    """EM: global input -> global features; each of the 6 support cards -> one token; a few encoder layers over the tokens;
    mean over tokens; MLP; one linear output layer (53 policy logits + 3 value outputs)."""

    def __init__(self, encoderB, encoderF, mlpB, mlpF, globalF):
        super().__init__()
        self.model_type = "EM"
        self.model_param = (encoderB, encoderF, mlpB, mlpF, globalF)
        self.encoderF = encoderF
        self.inputheadGlobal1 = nn.Linear(Game_Input_C_Global, globalF, bias=False)
        self.inputheadGlobal2 = nn.Linear(globalF, encoderF, bias=False)
        self.inputheadCard = nn.Linear(Game_Input_C_Card, encoderF, bias=False)
        self.encoderTrunk = nn.ModuleList([EncoderLayerSimple(encoderF, globalF) for _ in range(encoderB)])
        self.linBeforeMLP1 = nn.Linear(globalF, mlpF, bias=False)
        self.linBeforeMLP2 = nn.Linear(encoderF, mlpF, bias=False)
        self.mlpTrunk = nn.ModuleList([ResnetLayer(mlpF, mlpF) for _ in range(mlpB)])
        self.outputhead = nn.Linear(mlpF, Game_Output_C)

    def hidden(self, x):
        """The last hidden layer [batch, mlpF]."""
        x1 = x[:, :Game_Input_C_Global]
        x2 = x[:, Game_Input_C_Global:].reshape(-1, Game_Input_C_Card)
        gf = torch.relu(self.inputheadGlobal1(x1))
        h = self.inputheadGlobal2(gf).view(-1, 1, self.encoderF) + self.inputheadCard(x2).view(-1, Game_Card_Num, self.encoderF)
        h = torch.relu(h)
        for block in self.encoderTrunk:
            h = block(h, gf)
        h = h.mean(dim=1)
        h = torch.relu(self.linBeforeMLP2(h) + self.linBeforeMLP1(gf))
        for block in self.mlpTrunk:
            h = block(h)
        return h

    def forward(self, x):
        return self.outputhead(self.hidden(x))


class Model_EncoderMlpTalk(Model_EncoderMlpSimple):
    """EMT = EM + talk head. For each of the 50 training actions (10 talk choices x 5 trainings) the network adds f . w to the
    logit: f = 49 numbers (talk one-hot 10, training one-hot 5, and the 34 talk_features, i.e. what the training would look like
    after the talk, computed from the input); w = talkhead(last hidden layer). The other 6 outputs (rest, outing, race and the
    3 value outputs) are those of EM. talkhead starts at 0, so an EMT made from an EM gives the same outputs."""

    def __init__(self, encoderB, encoderF, mlpB, mlpF, globalF):
        super().__init__(encoderB, encoderF, mlpB, mlpF, globalF)
        self.model_type = "EMT"
        self.talkhead = nn.Linear(mlpF, 15 + len(talk_features.NAMES))
        nn.init.zeros_(self.talkhead.weight)
        nn.init.zeros_(self.talkhead.bias)

    def talk(self, x, h):
        """The talk head's addition to the 50 training logits [batch, 50]."""
        w = self.talkhead(h)
        f = talk_features.feats(x)                      # [batch, 50, 34]
        z = w[:, :10, None] + w[:, None, 10:15]         # the two one-hots: [batch, talk, training]
        return z.reshape(-1, 50) + torch.bmm(f, w[:, 15:, None]).squeeze(2)

    def forward(self, x):
        h = self.hidden(x)
        out = self.outputhead(h)
        return torch.cat([out[:, :50] + self.talk(x, h), out[:, 50:]], dim=1)


class Model_EncoderMlpTalkComp(Model_EncoderMlpTalk):
    """EMTC = EMT + competition head. For each of the 53 actions the network also adds f . v to the logit: f = the 36
    comp_features (what the action does to the next UAF competition, computed from the input); v = comphead(last hidden layer).
    The value outputs are those of EMT. comphead starts at 0, so an EMTC made from an EMT gives the same outputs."""

    def __init__(self, encoderB, encoderF, mlpB, mlpF, globalF):
        super().__init__(encoderB, encoderF, mlpB, mlpF, globalF)
        self.model_type = "EMTC"
        self.comphead = nn.Linear(mlpF, len(comp_features.NAMES))
        nn.init.zeros_(self.comphead.weight)
        nn.init.zeros_(self.comphead.bias)

    def forward(self, x):
        h = self.hidden(x)
        out = self.outputhead(h)
        v = self.comphead(h)
        c = torch.bmm(comp_features.feats(x), v[:, :, None]).squeeze(2)  # [batch, 53]
        return torch.cat([out[:, :50] + self.talk(x, h) + c[:, :50], out[:, 50:53] + c[:, 50:], out[:, 53:]], dim=1)


ModelDic = {
    "EM": Model_EncoderMlpSimple,
    "EMT": Model_EncoderMlpTalk,
    "EMTC": Model_EncoderMlpTalkComp,
    "ems": Model_EncoderMlpSimple,  # the name used by hzyhhzy/UmaAi and by files released before 2026-12-02
}
