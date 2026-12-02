# Talk features for the EMT and EMTC talk head (reference/model.py, STRUCTURE.md).
# For each of the 50 training actions (10 talk choices x 5 trainings): what the training would look like after its talk
# (consultation), computed only from the network input (INPUT.md). feats(x) -> [rows, 50, 34], in the order of NAMES.
# Rules follow Game.cpp of hzyhhzy/UmaAi (xiangtanAndRecalculate, calculateTrainingValue, the level gain in applyTraining).
# The values are those of the colours after the talk; the stat values are approximations: the link bonuses times the card
# multiplier (no uma bonus, caps or rounding), not a full recalculation. Colours: 0 blue, 1 red, 2 yellow.
import sys
import numpy as np
import torch

FROM = torch.tensor([-1, 0, 0, 1, 1, 2, 2, -1, -1, -1])
TO = torch.tensor([-1, 1, 2, 0, 2, 0, 1, 0, 1, 2])
COST = torch.tensor([0, 1, 1, 1, 1, 1, 1, 2, 2, 2])
LINK = torch.tensor([[0., 0, 10, 20, 25, 30], [0., 0, 20, 30, 35, 40]])  # normal, summer camp
RED = torch.tensor([0., 0, 30, 45, 54, 60])
REFILL = torch.tensor([11, 23, 35, 47, 59, 71])  # talks are set to 3 after these turns
COMP = torch.tensor([23, 35, 47, 59, 71])  # competitions: every item needs level 10, 20, 30, 40, 50
NAMES = (['linked trainings = %d' % n for n in range(1, 6)] + ['linked, change', 'link bonus %', 'link bonus change x main stat', 'red buff bonus %',
         'red buff change x main stat'] + ['link gain stat %d' % i for i in range(5)] + ['link gain pt', 'level gain, sum', 'level gain, capped at 100',
         'items newly at the target', 'progress to the target', 'items still below the target', 'colour total crosses a 50'] +
         ['crosses, colour %d' % c for c in range(3)] + ['left to the next 50'] + ['colour %d' % c for c in range(3)] +
         ['cost', 'talks left after', 'turns to the refill', 'cost x turns to the refill', 'colour already lost an item'])


def parse(x):
    r = dict(turn=x[:, 60:138].argmax(1), col=x[:, 284:299].reshape(-1, 5, 3).argmax(2), remain=x[:, 420:424].argmax(1))
    lv = x[:, 299:419].reshape(-1, 3, 5, 8)
    r['lv'], r['atTarget'] = (lv[..., 0] * 50).round(), lv[..., 7]
    r['gain'] = (x[:, 557:562] * 5).round()
    r['buff'] = x[:, 424:442].reshape(-1, 3, 6).argmax(2)
    r['total'] = (x[:, 456:495].reshape(-1, 3, 13)[..., 0] * 250).round()
    r['main'] = x[:, 517:552].reshape(-1, 5, 7)[:, range(5), range(5)]  # main stat of each training, x 0.02
    r['mult'] = x[:, 572:577] + 1
    r['lost'] = x[:, 569:572]
    t = r['turn']
    r['summer'] = (((t >= 36) & (t <= 39)) | ((t >= 60) & (t <= 63))).long()
    d = t.device
    i = torch.searchsorted(REFILL.to(d), t)  # the first refill at or after this turn (6: none left)
    r['toRefill'] = torch.where(i < 6, REFILL.to(d)[i.clamp(max=5)] - t, torch.zeros_like(t))
    n = torch.searchsorted(COMP.to(d), t)
    r['target'] = torch.where(n < 5, 10 + 10 * n, torch.full_like(n, 0))
    return r


def colours(col):  # [rows, 5] -> [rows, 10 talks, 5]
    d = col.device
    f, to = FROM.to(d)[None, :, None], TO.to(d)[None, :, None]
    c = col[:, None, :]
    change = (to >= 0) & ((f == -1) | (f == c))
    return torch.where(change, to, c.expand(-1, 10, -1))


def legal(r):  # Game::isXiangtanLegal and the "talk must concern this training" rule of Game::isLegal
    col, d = r['col'], r['col'].device
    have = torch.stack([(col == c).any(1) for c in range(3)], 1)
    ok = torch.zeros(len(col), 10, 5, dtype=torch.bool, device=d)
    for k in range(10):
        if k == 0: base = torch.ones(len(col), dtype=torch.bool, device=d)
        elif k <= 6: base = have[:, FROM[k]]
        else: base = have[:, [c for c in range(3) if c != TO[k]]].all(1)
        base = base & (COST[k] <= r['remain'])
        for a in range(5):
            ok[:, k, a] = base if not 1 <= k <= 6 else base & ((col[:, a] == FROM[k]) | (col[:, a] == TO[k]))
    return ok.reshape(-1, 50)


def feats(x):
    r = parse(x); d = x.device; N = len(x)
    cc = colours(r['col'])  # [N, 10, 5]
    link = cc[:, :, :, None] == cc[:, :, None, :]  # [N, 10, a, t]: t has the colour of a after the talk
    n = link.sum(3)
    n0 = n[:, :1].expand_as(n)
    lv = torch.gather(r['lv'][:, None].expand(-1, 10, -1, -1), 2, cc[:, :, None, :].expand(-1, -1, 1, -1)).squeeze(2)  # level of t in its new colour
    lv = lv[:, :, None, :].expand(-1, -1, 5, -1)
    gain = r['gain'][:, None, None, :].expand(-1, 10, 5, -1)
    L = link.float()
    target = r['target'][:, None, None, None].float()
    capped = torch.minimum(gain, (100 - lv).clamp(min=0))
    before, after = (lv < target), (lv + capped < target)
    tab = LINK.to(d)[r['summer']]  # [N, 6]
    pct = torch.gather(tab, 1, n.reshape(N, -1)).reshape(n.shape)
    pct0 = torch.gather(tab, 1, n0.reshape(N, -1)).reshape(n.shape)
    redOn = (r['buff'][:, 1] > 0).float()[:, None, None]
    red, red0 = RED.to(d)[n] * redOn, RED.to(d)[n0] * redOn
    main, mult = r['main'][:, None].expand(-1, 10, -1), r['mult'][:, None].expand(-1, 10, -1)
    g = torch.where(lv < 30, 1., torch.where(lv < 50, 2., 3.))
    other = L * (1 - torch.eye(5, device=d))[None, None] * (n >= 2)[..., None]
    linkStat = other * g * mult[..., None] / 5
    tot = torch.gather(r['total'][:, None].expand(-1, 10, -1), 2, cc)  # total of the action's colour
    G = (L * capped).sum(3)
    cross = (torch.floor((tot + G) / 50) - torch.floor(tot / 50)).clamp(0, 2)
    onehotC = torch.nn.functional.one_hot(cc, 3).float()
    cost = COST.to(d)[None, :, None].expand(N, -1, 5).float()
    ref = r['toRefill'][:, None, None].expand(N, 10, 5).float() / 12
    lost = torch.gather(r['lost'][:, None].expand(-1, 10, -1), 2, cc)
    f = [torch.nn.functional.one_hot(n - 1, 5).float()] + [v[..., None] for v in (
        (n - n0).float() / 2, pct / 30, (pct - pct0) / (100 + pct0) * main, red / 60, (red - red0) / (100 + red0) * main)]
    f += [linkStat] + [v[..., None] for v in (
        (n - 1).clamp(min=0).float() * mult / 5, (L * gain).sum(3) / 30, G / 30, (L * (before & ~after)).sum(3) / 5,
        (L * torch.minimum(capped, (target - lv).clamp(min=0))).sum(3) / 30, (L * after).sum(3) / 5, cross)]
    f += [cross[..., None] * onehotC, (50 - (tot + G) % 50)[..., None] / 50, onehotC] + [v[..., None] for v in (
        cost / 2, (r['remain'][:, None, None] - cost) / 3, ref, cost * ref, lost)]
    f = torch.cat(f, 3).reshape(N, 50, -1)
    assert f.shape[2] == len(NAMES), (f.shape, len(NAMES))
    return f


