float sign_of(uint seed, uint d) {
    uint x = (d + 1u) * seed;
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    return ((x & 1u) == 0u) ? 1.0 : -1.0;
}
