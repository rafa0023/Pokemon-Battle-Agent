"""Generate environment/gen1_data.py from a pret/pokered checkout. Usage: python gen_data.py POKERED_DIR OUT_FILE"""
import re, sys, pprint
root, out = sys.argv[1], sys.argv[2]
TYPE_IDS = {"NORMAL":0,"FIGHTING":1,"FLYING":2,"POISON":3,"GROUND":4,"ROCK":5,"BIRD":6,"BUG":7,"GHOST":8,
            "FIRE":20,"WATER":21,"GRASS":22,"ELECTRIC":23,"PSYCHIC_TYPE":24,"ICE":25,"DRAGON":26}
moves = {}
mid = 0
for line in open(f"{root}/data/moves/moves.asm"):
    m = re.match(r"\s*move\s+(\w+),\s*(\w+),\s*(\d+),\s*(\w+),\s*(\d+),\s*(\d+)", line)
    if m:
        mid += 1
        name, eff, pw, typ, acc, pp = m.groups()
        moves[mid] = (name, eff, int(pw), TYPE_IDS[typ], int(acc), int(pp))
mult = {"SUPER_EFFECTIVE":2.0,"NOT_VERY_EFFECTIVE":0.5,"NO_EFFECT":0.0}
chart = {}
for line in open(f"{root}/data/types/type_matchups.asm"):
    m = re.match(r"\s*db\s+(\w+),\s*(\w+),\s*(\w+)", line)
    if m and m.group(3) in mult:
        chart[(TYPE_IDS[m.group(1)], TYPE_IDS[m.group(2)])] = mult[m.group(3)]
with open(out, "w") as f:
    f.write('"""Gen 1 data generated from pret/pokered by environment/tools/gen_data.py. Do not edit by hand."""\n\n')
    f.write("# type name -> in-game type id (as stored in RAM)\n")
    f.write("TYPE_IDS = " + pprint.pformat(TYPE_IDS) + "\n\n")
    f.write("# move id -> (name, effect, power, type_id, accuracy_percent, max_pp)\n")
    f.write("MOVES = " + pprint.pformat(moves) + "\n\n")
    f.write("# (attacking type id, defending type id) -> multiplier; missing pairs are 1.0\n")
    f.write("TYPE_CHART = " + pprint.pformat(chart) + "\n")
print(len(moves), "moves,", len(chart), "matchups")
