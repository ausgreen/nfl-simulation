"""A game's players for the simulator (engine.simulate(..., players=slate)): each team's active players with their
target and carry weights per situation and their target profiles (players.tables), and, filled in by the simulation,
each player's numbers in every simulated game.

    slate = Slate.build([{0: home_players, 1: away_players}, ...], target_mult, carry_mult)  # one dict per start row
    simulate(tb, start, n, players=slate)
    slate.result   # (rows, n, 2, P, len(STATS)): from the start state on, plus slate.start (stats so far)
    slate.first_td # (rows, n): team * P + player of the first offensive touchdown from the start state on, -1 none

A team's players: a DataFrame with player_id, name, pos, p_target, p_carry, prof0..prof{len(OUTCOMES) - 1}
(tables.pregame's columns) and optionally `qb` (True for the starting QB: kneels are his) and now_<stat> for each of
STATS (what he has so far in a game under way; prefixed so that a frame's own targets / carries columns, a past
game's totals, are never taken for them).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .tables import EXIT_PER_GAME, GAIN_EDGES, OUTCOMES, ROLE_SD, SITUATIONS

STATS = ["targets", "receptions", "rec_yds", "rec_td", "carries", "rush_yds", "rush_td"]
TGT, REC, RECY, RECTD, CAR, RUSHY, RUSHTD = range(len(STATS))
_EDGES = np.array(GAIN_EDGES[1:])
GROUPS = ("WR", "TE", "RB", "QB", "OTH")


@dataclass
class Slate:
    ids: list  # per row: (team 0's player ids, team 1's)
    names: list
    tw: np.ndarray  # (rows, 2, situations, P) target weight
    cw: np.ndarray  # (rows, 2, situations, P) carry weight
    prof: np.ndarray  # (rows, 2, P, outcomes)
    qb: np.ndarray  # (rows, 2) the starting QB's index (-1: none listed)
    start: np.ndarray  # (rows, 2, P, stats)
    exit_h: np.ndarray  # (rows, 2, P) chance of leaving over a whole game (tables.EXIT_PER_GAME; 0: out already gets 0 weights)
    role_sd: np.ndarray  # (rows, 2, P) sd of the log role multiplier for the game (tables.ROLE_SD)
    no_target: tuple = (0.127, 0.02)  # chance an incompletion / interception has no receiver (tables.fit_no_target)
    group: np.ndarray | None = None  # (rows, 2, P) position group (GROUPS): who takes over a player who left
    result: np.ndarray | None = None
    first_td: np.ndarray | None = None
    seed_offset: int = field(default=7919)

    @property
    def size(self) -> int:
        return self.tw.shape[-1]

    @classmethod
    def build(cls, rows: list[dict], target_mult: pd.DataFrame, carry_mult: pd.DataFrame,
              exits: bool = True, no_target: tuple = (0.127, 0.02)) -> "Slate":
        P = max(len(r[k]) for r in rows for k in (0, 1))
        S, O = len(SITUATIONS), len(OUTCOMES)
        R = len(rows)
        tw, cw = np.zeros((R, 2, S, P)), np.zeros((R, 2, S, P))
        prof = np.full((R, 2, P, O), 1.0 / O)
        qb = np.full((R, 2), -1)
        start = np.zeros((R, 2, P, len(STATS)))
        exit_h, role_sd = np.zeros((R, 2, P)), np.zeros((R, 2, P))
        ids, names = [], []
        for i, r in enumerate(rows):
            ids.append(tuple(list(r[k].player_id) for k in (0, 1)))
            names.append(tuple(list(r[k].get("name", r[k].player_id)) for k in (0, 1)))
            for k in (0, 1):
                d = r[k].reset_index(drop=True)
                n = len(d)
                for s, sit in enumerate(SITUATIONS):
                    mt = d.pos.map(target_mult.loc[sit]).fillna(1.0).to_numpy() if sit in target_mult.index else 1.0
                    mc = d.pos.map(carry_mult.loc[sit]).fillna(1.0).to_numpy() if sit in carry_mult.index else 1.0
                    tw[i, k, s, :n] = d.p_target.to_numpy() * mt
                    cw[i, k, s, :n] = d.p_carry.to_numpy() * mc
                prof[i, k, :n] = d[[f"prof{j}" for j in range(O)]].to_numpy()
                exit_h[i, k, :n] = d.pos.map(EXIT_PER_GAME).fillna(0.0).to_numpy() if exits else 0.0
                role_sd[i, k, :n] = d.pos.map(ROLE_SD).fillna(0.0).to_numpy() if exits else 0.0
                if "out" in d:  # already out of this game: no more targets or carries
                    tw[i, k, :, :n] *= ~d.out.fillna(False).to_numpy(bool)
                    cw[i, k, :, :n] *= ~d.out.fillna(False).to_numpy(bool)
                if "qb" in d and d.qb.any():
                    qb[i, k] = int(np.flatnonzero(d.qb.to_numpy())[0])
                for j, c in enumerate(STATS):
                    if f"now_{c}" in d:
                        start[i, k, :n, j] = d[f"now_{c}"].fillna(0).to_numpy()
        group = np.full((R, 2, P), len(GROUPS) - 1)
        for i, r in enumerate(rows):
            for k in (0, 1):
                group[i, k, :len(r[k])] = r[k].pos.map({g: j for j, g in enumerate(GROUPS)}).fillna(len(GROUPS) - 1).to_numpy()
        return cls(ids, names, tw, cw, prof, qb, start, exit_h, role_sd, tuple(no_target), group)

    # --- used by engine.simulate -------------------------------------------------------------------------------

    def begin(self, n: int, seed: int, clock: np.ndarray) -> None:
        """Before the first snap; clock: (rows * n) game seconds left at the start state."""
        R = self.tw.shape[0]
        self._n = n
        self.rng = np.random.default_rng(seed + self.seed_offset)  # its own stream: team outcomes don't change
        # each simulated game: a role multiplier per player (mean 1), and when he leaves (game clock; -1: he stays).
        # Exits come at a uniform time over a whole game, so from a state with c seconds left (he hasn't left yet) the
        # chance he leaves is h c/3600 / (1 - h + h c/3600), at a uniform time over what's left.
        sd = np.repeat(self.role_sd, n, axis=0)
        self._role = np.exp(self.rng.normal(size=sd.shape) * sd - sd ** 2 / 2)
        h = np.repeat(self.exit_h, n, axis=0)
        c = np.clip(np.asarray(clock, float), 0, 3600)[:, None, None]
        frac = c / 3600.0
        p_left = h * frac / np.maximum(1 - h + h * frac, 1e-9)
        leaves = self.rng.random(h.shape) < p_left
        self._exit = np.where(leaves, self.rng.random(h.shape) * c, -1.0)
        self._shape = (R * n, 2, self.size, len(STATS))
        self._idx, self._w = [], []
        self._first = np.full(R * n, -1, dtype=np.int32)

    @staticmethod
    def situation(y, dn, tg, ck) -> np.ndarray:
        """tables.situation from the engine's state: yards to goal, down, to go, game clock."""
        left = np.where(ck > 1800, ck - 1800, ck)
        conds = [(tg >= y) & (y <= 10), y <= 20, (dn >= 3) & (tg >= 7), (dn >= 3) & (tg <= 2), left <= 120]
        return np.select(conds, list(range(len(conds))), default=len(conds))

    def _pick(self, w: np.ndarray) -> np.ndarray:
        cum = np.cumsum(w, axis=1)
        tot = cum[:, -1:]
        j = (self.rng.random(len(w))[:, None] * tot > cum[:, :-1]).sum(1)
        return np.where(tot[:, 0] > 0, j, -1)

    def _add(self, g, team, j, stats: dict) -> None:
        """acc[g, team, j, stat] += value for each stat (np.add.at per snap was half the simulator's time)."""
        base = ((g * 2 + team) * self.size + j) * len(STATS)
        for k, v in stats.items():  # collected; added up once in finish()
            self._idx.append(base + k)
            self._w.append(np.broadcast_to(np.asarray(v, float), base.shape))

    def _first_td(self, g: np.ndarray, team: np.ndarray, j: np.ndarray, td: np.ndarray) -> None:
        hit = td & (j >= 0) & (self._first[g] < 0)
        self._first[g[hit]] = team[hit] * self.size + j[hit]

    def _weights(self, w, g, row, team, ck) -> np.ndarray:
        """(plays, P) weights w with each player's role multiplier, 0 once he has left; a player who left hands his
        weight to the rest of his position group (an RB's carries to the other RBs, not the QB), if any are left."""
        w = w * self._role[g, team]
        on = ck[:, None] > self._exit[g, team]
        if on.all():
            return w
        oh = np.eye(len(GROUPS))[self.group[row, team]]  # (plays, P, groups)
        before = np.einsum("pj,pjg->pg", w, oh)
        after = np.einsum("pj,pjg->pg", w * on, oh)
        scale = np.where(after > 0, before / np.maximum(after, 1e-12), 0.0)
        return w * on * np.einsum("pjg,pg->pj", oh, scale)

    def targets(self, g, row, team, sit, complete, gain, td, ck, picked) -> None:
        """Passes thrown (completions, incompletions, interceptions: `picked`) in games g (indices into rows * n) at
        clock ck. Some incompletions and interceptions had no receiver (`no_target`): nobody's target."""
        if not len(g):
            return
        u = self.rng.random(len(g))
        keep = complete | (u >= np.where(picked, self.no_target[1], self.no_target[0]))
        g, row, team, sit, complete, gain, td, ck = (v[keep] for v in (g, row, team, sit, complete, gain, td, ck))
        if not len(g):
            return
        oc = np.where(complete, 1 + np.searchsorted(_EDGES, gain, side="right"), 0)
        w = self._weights(self.tw[row, team, sit], g, row, team, ck) * self.prof[row, team, :, oc]
        j = self._pick(w)
        ok = j >= 0
        g, team, j, complete, gain, td = g[ok], team[ok], j[ok], complete[ok], gain[ok], td[ok]
        self._add(g, team, j, {TGT: 1.0, REC: complete, RECY: np.where(complete, gain, 0.0), RECTD: complete & td})
        self._first_td(g, team, j, complete & td)

    def carries(self, g, row, team, sit, gain, td, ck, kneel=None) -> None:
        """Runs (designed runs and scrambles; kneels are the QB's) in games g at clock ck."""
        if not len(g):
            return
        j = self._pick(self._weights(self.cw[row, team, sit], g, row, team, ck))
        if kneel is not None:
            j = np.where(kneel, self.qb[row, team], j)
        ok = j >= 0
        g, team, j, gain, td = g[ok], team[ok], j[ok], gain[ok], td[ok]
        self._add(g, team, j, {CAR: 1.0, RUSHY: gain, RUSHTD: td})
        self._first_td(g, team, j, td)

    def finish(self) -> None:
        R, n = self.tw.shape[0], self._n
        size = int(np.prod(self._shape))
        acc = np.bincount(np.concatenate(self._idx), weights=np.concatenate(self._w), minlength=size) if self._idx \
            else np.zeros(size)
        self.result = acc.reshape(R, n, 2, self.size, len(STATS)) + self.start[:, None]
        self.first_td = self._first.reshape(R, n)
        del self._idx, self._w, self._first, self._role, self._exit

    # --- reading the results -----------------------------------------------------------------------------------

    def player(self, row: int, team: int, player_id: str) -> np.ndarray:
        """(n, stats) one player's simulated numbers."""
        return self.result[row, :, team, self.ids[row][team].index(player_id)]
