# usage: python3 -I ngram_consts.py
import math
MASK = (1 << 64) - 1
GAMMA, M1, M2 = 0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB

def splitmix64(v):
    v = (v + GAMMA) & MASK
    v = ((v ^ (v >> 30)) * M1) & MASK
    v = ((v ^ (v >> 27)) * M2) & MASK
    return (v ^ (v >> 31)) & MASK

def is_prime(v):
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    return all(v % d for d in range(3, math.isqrt(v) + 1, 2))

half = ((1 << 63) - 1) // 248320 // 2
mults = [2 * (splitmix64((1234 + GAMMA * (i + 1)) & MASK) % half) + 1 for i in range(3)]
sizes, p = [], 10_000_000 - 1
for _ in range(16):
    p += 1
    while not is_prime(p):
        p += 1
    sizes.append(p)
print(mults)
print(sizes)