"""A fake emulator memory for tests that don't need the ROM."""
from environment import ram
from environment.gen1_data import TYPE_IDS


class FakeMem:
    def __init__(self):
        self.m = bytearray(0x10000)

    def read_u8(self, a):
        return self.m[a]

    def read_range(self, a, n):
        return bytes(self.m[a:a + n])

    def write(self, a, data):
        self.m[a:a + len(data)] = bytes(data)


def battle_struct(species, hp, max_hp, level, types, moves, pp, status=0):
    b = bytearray(ram.BATTLE_STRUCT_SIZE)
    b[0] = species
    b[1:3] = hp.to_bytes(2, "big")
    b[4] = status
    b[5], b[6] = types
    b[8:12] = bytes(moves)
    b[14] = level
    b[15:17] = max_hp.to_bytes(2, "big")
    b[17:25] = bytes([0, 20] * 4)
    b[25:29] = bytes(pp)
    return b


def party_mon(hp, max_hp):
    d = bytearray(ram.PARTY_STRUCT_SIZE)
    d[1:3] = hp.to_bytes(2, "big")
    d[34:36] = max_hp.to_bytes(2, "big")
    return d


T = TYPE_IDS


def squirtle_vs_charmander(enemy_hp=20):
    """Squirtle (Tackle, Tail Whip, Bubble) vs a wild Charmander."""
    mem = FakeMem()
    mem.write(ram.W_IS_IN_BATTLE, [1])
    # Tackle=33, Tail Whip=39, Bubble=145
    mem.write(ram.W_BATTLE_MON, battle_struct(0xB1, 30, 33, 12, (T["WATER"], T["WATER"]),
                                              [33, 39, 145, 0], [35, 30, 0, 0]))
    mem.write(ram.W_ENEMY_MON, battle_struct(0xB0, enemy_hp, 30, 10, (T["FIRE"], T["FIRE"]),
                                             [10, 45, 0, 0], [35, 40, 0, 0]))
    mem.write(ram.W_PLAYER_MON_STAT_MODS, [7] * 6)
    mem.write(ram.W_ENEMY_MON_STAT_MODS, [7] * 6)
    mem.write(ram.W_PARTY_COUNT, [1])
    mem.write(ram.W_PARTY_MONS, party_mon(33, 33))
    mem.write(ram.W_PLAYER_MON_NUMBER, [0])
    return mem
