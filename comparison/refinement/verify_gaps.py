"""Exact checks of the two strict envelope gaps and common pairwise plan.

Run with Python 3.10+ from any directory. No third-party dependencies.
"""
import csv
from fractions import Fraction as F
from functools import cache
from itertools import product
from math import prod
from pathlib import Path


def check(condition):
    if not condition:
        raise ArithmeticError("Exact verification failed")


delta = F(1, 10)
worlds = list(product((0, 1), repeat=3))


def verify(two):
    # Third bit is the orientation in the first experiment, a label in the second.
    prices = (10, 10, 1, 1) if two else (10, 10, 10)
    eps = F(1, 5) if two else F(11, 100)
    targets = [F(7*x+3*y if two else 5*x+3*y+2*h, 10) for x,y,h in worlds]
    penalties = [(F(100, 3) if x == y else F(300, 41)) if two else
                 (F(160, 3) if t in (0, F(3, 10), F(7, 10), 1) else 0)
                 for (x,y,h),t in zip(worlds, targets)]
    floors = {}

    @cache
    def solve(state):
        # -1 means unpurchased. Each observation has a state-independent law
        # given the world, so all query orders share the same continuation.
        def prob(w, j, o):
            if not two or j < 2:
                return F(w[j] == o)
            return delta if w[j-2] ^ w[2] ^ o else 1-delta

        sig = tuple(j for j,o in enumerate(state) if o != -1)
        weights = [prod((prob(w,j,state[j]) for j in sig), start=F(1))/8
                   for w in worlds]
        mass = sum(weights)
        if not mass:
            return F(0)

        def stop(loss):
            return min(sum(p*l for p,l,t in zip(weights, loss, targets)
                           if not left <= t <= left+2*eps) for left in targets)

        floors[sig] = min(floors.get(sig, 1), stop([1]*8)/mass)
        val = stop(penalties)
        for j,o in enumerate(state):
            if o == -1:
                val = min(val, prices[j]*mass + sum(
                    solve(state[:j]+(b,)+state[j+1:]) for b in (0, 1)))
        return val

    bound = solve((-1,)*len(prices))
    check(bound == (10 if two else 20))
    optimum = bound-delta*sum(penalties)/8
    slope = F(400, 9) if two else 32
    check(all(sum(prices[j] for j in sig)+slope*risk >= bound
              for sig,risk in floors.items()))
    a,b,q = ((2,3),(0,),F(5,9)) if two else ((),(0,1),F(4,25))
    check(q*floors[a]+(1-q)*floors[b] == delta)
    envelope = q*sum(prices[j] for j in a)+(1-q)*sum(prices[j] for j in b)
    check(envelope == bound-delta*slope < optimum)
    check((envelope, optimum) == ((F(50,9),F(980,123)) if two
                                   else (F(84,5),F(52,3))))

    # Independently enumerate the proposed policy's terminal outcomes.
    total = F(0)
    for (x,y,h),t in zip(worlds, targets):
        err = F(0)
        if two:
            u = F(250,369)
            total += (1-u)*10
            check(abs(F(2+7*x,10)-t) <= eps)
            for e,f in product((0,1), repeat=2):
                p = u*delta**(e+f)*(1-delta)**(2-e-f)
                agree = (x ^ h ^ e) == (y ^ h ^ f)
                total += p*(12 if agree else 2)
                if not agree:
                    err += p*sum(F(n,50) for d,n in [(2,9),(5,32),(9,9)]
                                 if abs(F(d,10)-t) > eps)
        else:
            total += F(13,15)*20
            check(abs(F(5*x+3*y+1,10)-t) <= eps)
            err = F(2,15)*sum(abs(F(5*i+3*j+1,10)-t) > eps
                              for i,j in product((0,1), repeat=2))/4
        check(err <= delta)
    check(total/8 == optimum)
    print(f"{len(prices)} actions, {len(floors)} signatures: "
          f"envelope {envelope}, optimum {optimum}")


def common_plan():
    with (Path(__file__).parent/"results"/"checks.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        z = F(row["gold_inclusion"])
        n,eta,costs = (list(map(F,row[k].split())) for k in ("n","eta","costs"))
        check(len(n) == len(eta) == len(costs) == int(row["m"]))
        check(0 <= z <= 1)
        for p,e in zip(n,eta):
            check(0 <= p <= 1-z and p*e+(1-z-p)/2 == F(row["delta"]))
        check(z*F(row["G"])+sum(p*c for p,c in zip(n,costs)) == F(row["relaxation"]))
    check(len(rows) == 158)
    print(f"{len(rows)} exact common purchase plan checks passed")


if __name__ == "__main__":
    verify(True)
    verify(False)
    common_plan()
