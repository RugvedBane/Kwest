
import json
import os
from collections import deque

BASE = '/kaggle/input/competitions/santa-2026'
# fallback search for data dir
def find_file(name):
    for root,_,files in os.walk('/kaggle/input'):
        if name in files:
            return os.path.join(root,name)
    return None

puzzles_path = find_file('puzzles.csv')
print("puzzles:", puzzles_path)

import pandas as pd

df = pd.read_csv(puzzles_path)
print(df.shape, df.columns.tolist())
print(df.head(3).to_string())

def parse_json_col(s):
    return json.loads(s)

# ---------- Solver ----------
# Strategy: BFS over values. State = value. We track for each value the
# instruction path (list of (op,i,j,d)) and register assignment.
# Simpler: build a set of reachable values with a "recipe" (op, a, b) where
# a,b are values. Then reconstruct instructions assigning registers.

def solve_puzzle(start_vals, targets, value_limit, max_states=200000, time_budget=2.0):
    t0 = time.time()
    targets = list(targets)
    target_set = set(targets)
    start_set = set(start_vals)
    # already covered
    covered = set(v for v in start_vals if v in target_set)
    remaining = target_set - covered
    if not remaining:
        return []  # nothing to do

    # recipe[value] = (op, a, b) meaning value = a op b ; start values have recipe None
    recipe = {}
    for v in start_vals:
        recipe[v] = None
    frontier = list(dict.fromkeys(start_vals))
    all_vals = set(start_vals)

    # We'll do BFS expanding pairs. To keep it tractable, cap number of values.
    # Use a queue of values; for each new value combine with all known values.
    q = deque(frontier)
    found = {}  # target -> value (value equals target)
    # We want to reach each target. BFS by instruction count.
    # Do layered BFS: level = number of instructions to produce value.
    level = {v:0 for v in start_vals}
    # We'll expand: pop value u, combine with all existing values w
    # This is O(n^2) but with caps ok for baseline.
    vals_list = list(dict.fromkeys(start_vals))
    head = 0
    while head < len(vals_list):
        if time.time()-t0 > time_budget:
            break
        if len(vals_list) > max_states:
            break
        u = vals_list[head]; head += 1
        # combine u with all current values (including itself)
        snapshot = vals_list[:]  # current known
        for w in snapshot:
            for op in ('+','-','*','/'):
                r = None
                if op=='+':
                    r = u+w
                elif op=='-':
                    if u>w: r=u-w
                elif op=='*':
                    r = u*w
                elif op=='/':
                    if w!=0 and u%w==0: r=u//w
                if r is None: continue
                if r<=0 or r>value_limit: continue
                if r in recipe: continue
                recipe[r] = (op,u,w)
                level[r] = level[u]+1
                vals_list.append(r)
                if r in remaining:
                    found[r]=r
                if len(vals_list)>max_states:
                    break
            if len(vals_list)>max_states: break
        if len(found)==len(remaining):
            break

    # Now reconstruct instructions for all found targets.
    # We need to assign registers. Use a simple allocator: keep a dict value->reg.
    # Registers 0..len(start)-1 hold start values.
    reg_of = {}
    for i,v in enumerate(start_vals):
        reg_of.setdefault(v, i)
    next_reg = len(start_vals)
    instructions = []
    produced = set(start_vals)

    def ensure_value(v):
        # returns register holding v, emitting instructions as needed
        nonlocal next_reg
        if v in reg_of:
            return reg_of[v]
        op,a,b = recipe[v]
        ra = ensure_value(a)
        rb = ensure_value(b)
        # need a destination register
        if next_reg < 48:
            d = next_reg; next_reg+=1
        else:
            # reuse a register not holding a needed value; simplest: reuse 47
            d = 47
        instructions.append([op, ra, rb, d])
        reg_of[v] = d
        return d

    # produce all targets that were found
    for t in remaining:
        if t in recipe:
            ensure_value(t)
    return instructions

# quick test on practice
results = {}
for idx,row in df.iterrows():
    sv = json.loads(row['starting_values'])
    tg = json.loads(row['targets'])
    vl = int(row['value_limit'])
    prog = solve_puzzle(sv,tg,vl, max_states=50000, time_budget=1.0)
    results[row['id']] = prog
    if idx<5:
        print(row['id'], "targets",len(tg),"instr",len(prog))

print("done sample")
