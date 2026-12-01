"""Simulator time with and without the player layer, one game, 2 x 4000 simulations."""
import sys, time
sys.argv = ["x", "2025_11_KC_DEN"]
exec(open("experiments/player_model/one_game.py").read().split("res = np.concatenate")[0])
for label, use in (("without", False), ("with", True)):
    t = time.perf_counter()
    for _ in range(3):
        E.simulate(setup.tb, ko, 4000, seed=3, points=True, **({"players": Slate.build([team, team], mt, mc)} if use else {}))
    print(label, f"{(time.perf_counter() - t) / 3:.2f} s")
