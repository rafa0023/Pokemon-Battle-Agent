"""Generate environment/sim_data.py (species, learnsets, wild encounters, trainer parties)
from a pret/pokered checkout. Usage: python gen_sim_data.py POKERED_DIR OUT_FILE"""
import glob
import os
import pprint
import re
import sys

root, out = sys.argv[1], sys.argv[2]
TYPE_IDS = {"NORMAL": 0, "FIGHTING": 1, "FLYING": 2, "POISON": 3, "GROUND": 4, "ROCK": 5, "BIRD": 6,
            "BUG": 7, "GHOST": 8, "FIRE": 20, "WATER": 21, "GRASS": 22, "ELECTRIC": 23,
            "PSYCHIC_TYPE": 24, "ICE": 25, "DRAGON": 26}


def read(p):
    return open(os.path.join(root, p)).read()


# move const name -> id (order of data/moves/moves.asm)
MOVE_IDS = {"NO_MOVE": 0}
for m in re.finditer(r"^\s*move\s+(\w+),", read("data/moves/moves.asm"), re.M):
    MOVE_IDS[m.group(1)] = len(MOVE_IDS)

# internal species id -> const name
internal = {}
for m in re.finditer(r"^\s*const\s+(\w+)\s*;\s*\$([0-9A-Fa-f]+)", read("constants/pokemon_constants.asm"), re.M):
    internal[int(m.group(2), 16)] = m.group(1)

# EvosMoves label per internal id
labels = re.findall(r"^\s*dw\s+(\w+)EvosMoves", read("data/pokemon/evos_moves.asm"), re.M)
evos_text = read("data/pokemon/evos_moves.asm")


def learnset(label):
    block = evos_text.split(f"\n{label}EvosMoves:")[1].split("EvosMoves:")[0]
    learn = block.split("; Learnset")[1]
    moves = []
    for m in re.finditer(r"db\s+(\d+),\s*(\w+)", learn):
        moves.append((int(m.group(1)), MOVE_IDS[m.group(2)]))
    return moves


species = {}
for path in glob.glob(os.path.join(root, "data/pokemon/base_stats/*.asm")):
    t = open(path).read()
    name = re.search(r"db DEX_(\w+)", t).group(1)
    stats = [int(x) for x in re.search(r"db\s+(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)", t).groups()]
    t1, t2 = re.search(r"db (\w+), (\w+) ; type", t).groups()
    start = re.search(r"db (\w+), (\w+), (\w+), (\w+) ; level 1 learnset", t).groups()
    dex = None
    species[name] = {"base": tuple(stats), "types": (TYPE_IDS[t1], TYPE_IDS[t2]),
                     "start_moves": [MOVE_IDS[x] for x in start if x != "NO_MOVE"]}
for iid, const in internal.items():
    if const in species:
        species[const]["id"] = iid
        species[const]["learnset"] = learnset(labels[iid - 1])
dex_order = re.findall(r"base_stats/(\w+)\.asm", read("data/pokemon/base_stats.asm"))
for name, s in species.items():
    assert "id" in s, name

# wild grass encounters per map
wild = {}
for path in sorted(glob.glob(os.path.join(root, "data/wild/maps/*.asm"))):
    t = open(path).read()
    grass = t.split("def_grass_wildmons")[1].split("end_grass_wildmons")[0]
    mons = [(int(a), b) for a, b in re.findall(r"db\s+(\d+),\s*(\w+)", grass)]
    if mons:
        wild[os.path.basename(path)[:-4]] = mons

# trainer parties: class -> list of parties [(level, species), ...]
trainers = {}
cls = None
for line in read("data/trainers/parties.asm").splitlines():
    m = re.match(r"^(\w+)Data:", line)
    if m:
        cls = m.group(1)
        trainers[cls] = []
        continue
    m = re.match(r"^\s*db\s+(.*?)(;.*)?$", line)
    if cls and m:
        vals = [v.strip() for v in m.group(1).split(",") if v.strip()]
        if vals and vals[-1] == "0":
            vals = vals[:-1]
        if not vals:
            continue
        if vals[0] == "$FF":
            party = [(int(vals[i]), vals[i + 1]) for i in range(1, len(vals), 2)]
        else:
            party = [(int(vals[0]), s) for s in vals[1:]]
        if all(s in species for _, s in party):
            trainers[cls].append(party)

high_crit = [MOVE_IDS[x] for x in re.findall(r"db (\w+)", read("data/battle/critical_hit_moves.asm"))
             if x in MOVE_IDS]

with open(out, "w") as f:
    f.write('"""Generated from pret/pokered by environment/tools/gen_sim_data.py. Do not edit by hand."""\n\n')
    f.write("MOVE_IDS = " + pprint.pformat(MOVE_IDS, compact=True) + "\n\n")
    f.write("# name -> base (hp, atk, def, spd, spc), types, start_moves, id (internal), learnset [(level, move)]\n")
    f.write("SPECIES = " + pprint.pformat(species, compact=True) + "\n\n")
    f.write("WILD = " + pprint.pformat(wild, compact=True) + "\n\n")
    f.write("TRAINERS = " + pprint.pformat(trainers, compact=True) + "\n\n")
    f.write("HIGH_CRIT_MOVES = " + repr(high_crit) + "\n")
print(len(species), "species,", len(wild), "wild maps,", sum(map(len, trainers.values())), "trainer parties")
