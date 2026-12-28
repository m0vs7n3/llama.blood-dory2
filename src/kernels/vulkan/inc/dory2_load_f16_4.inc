vec4 load_f16_4_pk(uint base_word, uint lane) {
    vec2 a = unpackHalf2x16(b3.w[base_word + lane * 2u]);
    vec2 b = unpackHalf2x16(b3.w[base_word + lane * 2u + 1u]);
    return vec4(a.x, a.y, b.x, b.y);
}
vec4 load_f16_4_pv(uint base_word, uint lane) {
    vec2 a = unpackHalf2x16(b4.w[base_word + lane * 2u]);
    vec2 b = unpackHalf2x16(b4.w[base_word + lane * 2u + 1u]);
    return vec4(a.x, a.y, b.x, b.y);
}
vec4 load_f16_4_bx(uint base_word, uint lane) {
    vec2 a = unpackHalf2x16(b5.w[base_word + lane * 2u]);
    vec2 b = unpackHalf2x16(b5.w[base_word + lane * 2u + 1u]);
    return vec4(a.x, a.y, b.x, b.y);
}
