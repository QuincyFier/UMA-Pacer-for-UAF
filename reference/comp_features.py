# Competition features for the EMTC competition head (reference/model.py, STRUCTURE.md).
# What each of the 53 actions does to the next UAF competition, computed only from the network input (INPUT.md).
# A competition runs at the end of turns 23 / 35 / 47 / 59 / 71 and needs all 15 (colour, training) levels >= 10 / 20 / 30 / 40 / 50
# (Game::uaf_runCompetition). After an action the levels are:
#   training (talk k, training j): every training with j's colour after the talk gains its level gain (capped at 100) (Game::applyTraining);
#   outing: +1 on all 15 if it is a Liang Hua outing (unlocked, fewer than 5 used; Game::handleFriendOutgoing); a plain outing: none;
#   rest, race: none.
# feats(x) -> [rows, 53, 36]:
#   0-7    the action kind (5 trainings, rest, outing, race)
#   8-14   after the action: items below the target, levels missing, none below, items 1-3 below, items 4-6 below, change in items
#          below, the next training gets +3 (rest, outing and race do that: uaf_lastTurnNotTrain); 0 after turn 71
#   15-21  the same times "the competition is at the end of this turn", 22-28 times "... of the next turn"
#   29-35  can it be made up next turn (on the turn before a competition; the first also on every turn with one ahead): colours with
#          items below; the chance next turn's colours (each training 1/3 per colour) and the talks left allow bringing all of them
#          to one colour; that chance times "the most missing <= 3 (+3 if this action is not a training)" and "<= 6 (+3)"; talks left
#          next turn; the most missing; items below in exactly one colour
import sys
import numpy as np
import torch
import talk_features as TF

COMP = torch.tensor([23, 35, 47, 59, 71])
BASE = ['items below the target', 'levels missing', 'no item below the target', 'items 1-3 below', 'items 4-6 below',
        'items below, change', 'next training +3']
NEXT = ['colours with items below the target', 'next turn: colours can be arranged', 'next turn: fixable, gain 3 (+3)',
        'next turn: fixable, gain 6 (+3)', 'next turn: talks left', 'next turn: most levels missing', 'next turn: items below in one colour']
NAMES = (['kind %d' % k for k in range(8)] + BASE + [n + ', competition this turn' for n in BASE] +
         [n + ', competition next turn' for n in BASE] + NEXT)
KIND = torch.tensor([k % 5 if k < 50 else k - 45 for k in range(53)])


def after_levels(x):  # levels after each action [N, 53, 3, 5]; target [N]; turns to the competition d [N]; levels now; Liang Hua outing
    r = TF.parse(x); N, dv = len(x), x.device
    lv = r['lv']
    cc = TF.colours(r['col'])  # [N, 10, 5] colour of each training after each talk
    gain = r['gain']
    A = lv[:, None].expand(N, 53, 3, 5).clone()
    for k in range(10):
        for j in range(5):
            c = cc[:, k, j]
            linked = cc[:, k] == c[:, None]
            new = A[:, 5 * k + j].clone()
            row = torch.gather(new, 1, c[:, None, None].expand(N, 1, 5)).squeeze(1)
            add = torch.where(linked, torch.minimum(gain, (100 - row).clamp(min=0)), torch.zeros_like(row))
            new.scatter_(1, c[:, None, None].expand(N, 1, 5), (row + add)[:, None])
            A[:, 5 * k + j] = new
    lh = (x[:, 442:444].max(1).values > 0.5) & (x[:, 444:447].argmax(1) >= 2) & (x[:, 447:453].argmax(1) < 5)
    A[:, 51] = torch.where(lh[:, None, None], (lv + 1).clamp(max=100), lv)
    n = torch.searchsorted(COMP.to(dv), r['turn'])
    d = torch.where(n < 5, COMP.to(dv)[n.clamp(max=4)] - r['turn'], torch.full_like(n, 99))
    return A, r['target'], d, lv, lh, r


def p_colour(k, talks):  # chance that k given trainings can all be brought to one colour next turn
    k = k.double(); t = talks
    return torch.where(k == 0, torch.ones_like(k), torch.where(t >= 2, torch.ones_like(k),
                       torch.where(t == 1, 2 * (2 / 3) ** k - (1 / 3) ** k, (1 / 3) ** k))).float()


def feats(x):
    A, target, d, lv, _, r = after_levels(x)
    N, dv = len(x), x.device
    has = (target > 0).float()[:, None]
    T = target[:, None, None, None].float()
    miss = (T - A).clamp(min=0)  # [N, 53, 3, 5]
    below = miss > 0
    short = below.float().sum((2, 3))
    short0 = (lv < target[:, None, None]).float().sum((1, 2))[:, None]
    nontrain = (torch.arange(53, device=dv) >= 50).float()[None].expand(N, -1)
    f = torch.stack([short / 5, miss.sum((2, 3)) / 30, (short == 0).float(), ((miss > 0) & (miss <= 3)).float().sum((2, 3)) / 5,
                     ((miss > 3) & (miss <= 6)).float().sum((2, 3)) / 5, (short - short0) / 5, nontrain], 2) * has[..., None]
    now, nxt1 = (d == 0).float()[:, None, None], (d == 1).float()[:, None, None]
    kind = torch.nn.functional.one_hot(KIND.to(dv), 8).float()[None].expand(N, -1, -1)
    # can it be made up next turn
    nCol = below.any(3).float().sum(2)
    mmax = miss.amax((2, 3))
    cost = torch.cat([TF.COST.to(dv).repeat_interleave(5), torch.zeros(3, dtype=torch.long, device=dv)])
    talks = (r['remain'][:, None] - cost[None]).clamp(min=0)
    p = torch.where(nCol <= 1, p_colour(short, talks), torch.zeros_like(short))
    g = 3 + 3 * nontrain
    nxt = (d == 1).float()[:, None]
    e = torch.stack([nCol / 3 * has, p * nxt, p * (mmax <= g).float() * nxt, p * (mmax <= g + 3).float() * nxt,
                     talks.float() / 3 * nxt, mmax / 10 * nxt, (nCol == 1).float() * nxt], 2)
    out = torch.cat([kind, f, f * now, f * nxt1, e], 2)
    assert out.shape[2] == len(NAMES), (out.shape, len(NAMES))
    return out


