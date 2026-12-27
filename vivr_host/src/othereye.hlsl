// The eye the game did not draw this frame for, made from this frame (othereye.rs).
//
// 1. guide:   the depth at the picture's own size, and where each point was in the made eye's own
//             last picture (from the game's motion, with the eye's shift taken out).
// 2. edges:   the soft edge of a near thing goes with the thing; what is next to it, whose
//             colour is mixed with it, is not used.
// 3. scatter: every point of the frame lands where the other eye sees it; the nearest stays.
//    (hand:   when the last picture is older than the motion, how the hand moved since.)
// 4. fill:    the made picture where something landed.
// 5. holes:   where nothing did: the made eye's own last picture at the place that point had in it.
//
// Depth is reversed (near / distance): 0 is the sky.
//
// How step 1 picks the depth and the motion for a pixel (the surface its colour is of, never a mix
// over an edge), and how it places a point with the last picture's camera when the motion does not
// lead there, are adapted from larp-vr's pd_prepare.inl v0.9.31 (GPL-3.0,
// github.com/egaliTechnology/larp-vr). The rest is our own.

cbuffer C : register(b0) {
    uint2 active;        // the part of the depth and the motion that is drawn
    uint2 size;          // the picture
    float2 jitter;       // a point is in the depth at its place plus this (depth pixels)
    float2 old_jitter;   // the last picture's
    float2 motion_scale; // the motion's units to depth pixels
    float shift;         // pixels to the side for a point at the near plane
    uint flags;          // 1: there is a last picture, 2: the motion leads to it, 4: colours show what was used
    float4 old_right;    // the last picture's camera seen from the made eye's (rows; w: the way there)
    float4 old_up;
    float4 old_back;
    float2 extent;       // half the picture at 1 m
    float near_plane;
    float bar;           // the picture's black bar at each side, left out (pixels)
    float full;          // the picture's width with them
    float3 unused;
};

Texture2D<float>  depth     : register(t0);
Texture2D<float4> motion    : register(t1);
Texture2D<float4> color     : register(t2);
Texture2D<float4> old_color : register(t3);
Texture2D<float>  old_depth : register(t4);
Texture2D<float>  guide     : register(t5);
Texture2D<float2> way       : register(t6);
Texture2D<float>  shaped    : register(t7);
Texture2D<uint>   landed    : register(t8);

RWTexture2D<float>  out_guide  : register(u0);
RWTexture2D<float2> out_way    : register(u1);
RWTexture2D<float>  out_shaped : register(u2);
RWTexture2D<uint>   out_landed : register(u3);
RWTexture2D<float4> result     : register(u4);

SamplerState edge : register(s0);

float3 frame_px(int2 p) { return color.Load(int3(p.x + int(bar), p.y, 0)).rgb; }

int2 inside(int2 p) { return clamp(p, int2(0, 0), int2(size) - 1); }

// Of four depths in a row, the middle two are of one surface that goes on. A flat thing's depth
// changes evenly along a line however steep it is, and a step from one thing to another does not.
bool goes_to(float before, float a, float b, float after) {
    if (a < 0 || b < 0) return false;
    float by = b - a;
    if (abs(by) <= 0.03 * max(a, b)) return true;
    if (abs(by) > 0.3 * max(a, b)) return false;
    return (before >= 0 && abs(a - before - by) < 0.3 * abs(by)) || (after >= 0 && abs(after - b - by) < 0.3 * abs(by));
}

// How a still point of the made picture moved since the made eye's last one, from the cameras.
// `z` 0: only what the turn of the head did.
float2 with_head(float2 at, float z) {
    float2 p = at + 0.5;
    float3 v = float3((p / float2(size) * 2 - 1) * float2(extent.x, -extent.y), -1);
    float3 q = float3(dot(old_right.xyz, v), dot(old_up.xyz, v), dot(old_back.xyz, v));
    q += float3(old_right.w, old_up.w, old_back.w) * (z / near_plane);
    if (-q.z <= 0.1) return 0;
    return (0.5 + float2(0.5, -0.5) / extent * q.xy / -q.z) * float2(size) - p;
}

// --- 1 ---

[numthreads(8, 8, 1)]
void guide_cs(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= size)) return;
    float2 ratio = float2(size) / float2(active);
    float2 at = (float2(id.xy) + 0.5) / ratio + jitter - 0.5;
    int2 base = int2(floor(at));
    float2 f = at - float2(base);
    int2 last = int2(active) - 1;
    int2 t[4];
    float z[4], w[4];
    float low = 1, high = 0, most = -1;
    int owner = 0;
    [unroll] for (int i = 0; i < 4; i++) {
        int2 o = int2(i & 1, i >> 1);
        t[i] = clamp(base + o, int2(0, 0), last);
        float2 k = lerp(1 - f, f, float2(o));
        w[i] = k.x * k.y;
        z[i] = saturate(depth.Load(int3(t[i], 0)));
        low = min(low, z[i]);
        high = max(high, z[i]);
        if (w[i] > most) { most = w[i]; owner = i; }
    }
    // At an edge: the surface this colour is of.
    [branch] if (high - low > max(1e-6, high * 0.02)) {
        float3 mine = frame_px(int2(id.xy));
        float best = 1e9;
        [unroll] for (int j = 0; j < 4; j++) {
            int2 c = inside(int2((float2(t[j]) + 0.5 - jitter) * ratio));
            float3 d = abs(frame_px(c) - mine);
            float score = dot(d, float3(0.25, 0.5, 0.25)) + 0.025 * (1 - w[j]);
            if (w[j] > 0 && score < best) { best = score; owner = j; }
        }
    }
    // A speck: a drop on a window or in the air writes a depth of its own, and the picture shows no
    // more than what is around it. Left as it is, it would be torn out of the window: it goes with
    // what is behind it. (A twig is as small, but has its own colour.)
    static const int2 RING[8] = {int2(-4, 0), int2(4, 0), int2(0, -4), int2(0, 4),
                                 int2(-3, -3), int2(3, -3), int2(-3, 3), int2(3, 3)};
    int farther = 0;
    [unroll] for (int r = 0; r < 8; r++) {
        farther += depth.Load(int3(clamp(t[owner] + RING[r], int2(0, 0), last), 0)) < z[owner] * 0.97 ? 1 : 0;
    }
    [branch] if (farther >= 4) {
        float3 mine = frame_px(int2(id.xy));
        int alike = 0;
        float beside = -1;
        int2 from = t[owner];
        [loop] for (int r = 0; r < 8; r++) {
            int2 c = clamp(t[owner] + RING[r], int2(0, 0), last);
            float cz = saturate(depth.Load(int3(c, 0)));
            if (cz >= z[owner] * 0.97) continue;
            float3 d = abs(frame_px(inside(int2((float2(c) + 0.5 - jitter) * ratio))) - mine);
            if (dot(d, float3(0.25, 0.5, 0.25)) > 0.06) continue;
            alike++;
            if (cz > beside) { beside = cz; from = c; }
        }
        if (alike >= 4) {
            t[owner] = from;
            z[owner] = beside;
            w[owner] = 1;
        }
    }
    float mine_z = z[owner];
    float4 total = 0;
    [unroll] for (int n = 0; n < 4; n++) {
        if (abs(z[n] - mine_z) > max(1e-6, mine_z * 0.02)) continue;
        // (The motion leads to the picture before, the other eye's: from there the eye's shift
        // is taken out again, and what is left is how the point moved for the made eye.)
        float2 m = motion.Load(int3(t[n], 0)).xy * motion_scale * ratio;
        if (!all(abs(m) < float2(size))) m = float2(shift * z[n], 0);
        total += float4(z[n], m.x - shift * z[n], m.y, 1) * w[n];
    }
    total /= max(total.w, 1e-6);
    if (!(flags & 2)) {
        // The last picture is older than the motion: as if the world stood still, and what is
        // nearer than a metre went with the head.
        total.yz = with_head(float2(float(id.x) + shift * total.x, id.y), total.x < near_plane ? total.x : 0);
    }
    out_guide[id.xy] = total.x;
    out_way[id.xy] = clamp(total.yz, -16000.0, 16000.0);
}

// --- 2 ---

float4 around(int2 p, int2 corner) {
    return guide.GatherRed(edge, (float2(p) + float2(corner)) / float2(size));
}
float top(float4 v) { return max(max(v.x, v.y), max(v.z, v.w)); }

[numthreads(8, 8, 1)]
void edges_cs(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= size)) return;
    int2 p = int2(id.xy);
    out_landed[id.xy] = 0;
    float z = guide.Load(int3(p, 0));
    float4 a = around(p, int2(0, 0)), b = around(p, int2(1, 0));
    float4 c = around(p, int2(0, 1)), d = around(p, int2(1, 1));
    float close = max(max(top(a), top(b)), max(top(c), top(d)));
    float4 low4 = min(min(a, b), min(c, d));
    float low = min(min(low4.x, low4.y), min(low4.z, low4.w));
    float o = z;
    if (close > z * 1.05 + 1e-5) {
        o = close;
    } else {
        float wide = top(around(p, int2(-1, -1)));
        wide = max(wide, top(around(p, int2(1, -1))));
        wide = max(wide, top(around(p, int2(2, -1))));
        wide = max(wide, top(around(p, int2(-1, 1))));
        wide = max(wide, top(around(p, int2(2, 1))));
        wide = max(wide, top(around(p, int2(-1, 2))));
        wide = max(wide, top(around(p, int2(1, 2))));
        wide = max(wide, top(around(p, int2(2, 2))));
        if (wide > z * 1.05 + 1e-5) { out_shaped[id.xy] = -1; return; }
    }
    // The last bit: at a near thing's edge.
    uint bits = asuint(o) & ~1u;
    if (low < o * 0.95 - 1e-5) bits |= 1u;
    out_shaped[id.xy] = asfloat(bits);
}

// --- 3 ---

// Depth in the high 20 bits (never 0), the column it came from in the low 12.
uint packed(float z, int x) { return (max(asuint(z) >> 10, 1u) << 12) | uint(x); }

[numthreads(8, 8, 1)]
void scatter_cs(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= size)) return;
    int x = int(id.x), y = int(id.y);
    float z0 = shaped.Load(int3(x, y, 0));
    if (z0 < 0) return;
    float z1 = x + 1 < int(size.x) ? shaped.Load(int3(x + 1, y, 0)) : -1;
    float a = float(x) + shift * z0;
    float before = x > 0 ? shaped.Load(int3(x - 1, y, 0)) : -1;
    float after = x + 2 < int(size.x) ? shaped.Load(int3(x + 2, y, 0)) : -1;
    if (!goes_to(before, z0, z1, after)) {
        // (The end of a side that is turned away is not seen either.)
        float older = x > 1 ? shaped.Load(int3(x - 2, y, 0)) : -1;
        if (goes_to(older, before, z0, z1) && 1 + shift * (z0 - before) < 0) return;
        int p = int(floor(a + 0.5));
        if (p >= 0 && p < int(size.x)) InterlockedMax(out_landed[int2(p, y)], packed(z0, x));
        return;
    }
    float b = float(x + 1) + shift * z1;
    if (b < a) return; // the side turned away
    int from = max(int(ceil(a)), 0), to = min(min(int(floor(b)), from + 64), int(size.x) - 1);
    [loop] for (int q = from; q <= to; q++) {
        float t = b > a ? saturate((float(q) - a) / (b - a)) : 0;
        InterlockedMax(out_landed[int2(q, y)], packed(lerp(z0, z1, t), x));
    }
}

// --- (when the last picture is older than the motion) ---

// The game or the headset was late for a moment, and the frame in between is not here: nothing says how
// the hand and what it holds moved since. Looked for: the one way, for all of it, that takes what the
// made eye sees of them now to what it saw then, by their depth. One group, and only for such a
// picture. The answer goes in a row of `landed` under the picture: the way (five numbers, see `held_was`),
// then, for each tile of the picture, 1 where it does not explain what is there (the other hand moved by
// itself).

// What an arm reaches: the floor and the walls are not much farther.
#define HELD (near_plane / 0.8)

static const uint2 TILES = uint2(16, 9);
static const uint2 GRID = uint2(80, 45); // five by five for a tile
static const uint SAMPLES = 3600;

groupshared float seen_z[SAMPLES];
groupshared uint coarse_best;
groupshared uint fine_best;
groupshared uint last_best;
groupshared uint held_sum;
groupshared uint held_count;
groupshared uint held_low_x;
groupshared uint held_low_y;
groupshared uint held_high_x;
groupshared uint held_high_y;
static float held_z = 0; // how near what is held is, on the whole

// (Not in straight rows: along an edge each falls at another part of its square, so that the edge is
// placed far closer than a square, 48 pixels at 4K.)
static float2 area_from = 0, area_size = float2(size); // the part of the picture they are spread over
int2 sample_at(uint i) {
    float2 c = float2(i % GRID.x, i / GRID.x);
    return int2(area_from + (c + 0.05 + 0.9 * frac(c.yx * 0.618034)) * area_size / float2(GRID));
}

// Where a held thing's point was in the last picture, for one way of all of it: by so much to the side as
// it is near (`by.xy`: for a thing at the eye), by `by.zw` more however near (it turned), and `then` times
// as near as now.
float2 held_was(float2 c, float z, float4 by, float then) {
    float2 middle = (float2(size) - 1) * 0.5;
    return middle + (c + with_head(c, 0) - middle) * then + by.xy * z + by.zw;
}

// The last picture's depth where a way leads from a point; below 0: past the border.
float old_z_of(uint i, float4 by, float then) {
    float z = seen_z[i];
    float2 o = held_was(float2(sample_at(i)), z > HELD ? z : held_z, by, then);
    if (any(o < 0) || any(o > float2(size) - 1)) return -1;
    return old_depth.Load(int3(clamp(int2(floor((o + 0.5) * float2(active) / float2(size) + old_jitter)), int2(0, 0), int2(active) - 1), 0));
}

// How badly a way explains one point: 0 to 1; below 0: neither picture has the hand there. `steep`: how
// little the depth may differ, once what was `then` times as near is taken as far as now.
float mismatch(uint i, float4 by, float steep, float then) {
    float a = seen_z[i];
    if (a < 0) return -1; // (a hole: not known)
    float b = old_z_of(i, by, then);
    if (b < 0) return a > HELD ? 0.5 : -1; // (past the border: not known either)
    if (a <= HELD && b <= HELD) return -1;
    if (a <= HELD || b <= HELD) return 1;
    b /= then;
    return min(1, steep * abs(a - b) / max(a, b));
}

// How many times as near it all was then, if a way is right: the hand comes and goes, too.
float nearer_then(float4 by, float then) {
    float sum = 0, count = 0;
    [loop] for (uint k = 0; k < SAMPLES; k++) {
        float now = seen_z[k];
        if (now <= HELD) continue;
        float was = old_z_of(k, by, then);
        if (was <= HELD || abs(now - was) > 0.25 * now) continue;
        sum += was / now;
        count++;
    }
    return count > 0 ? sum / count : 1;
}

// (In pixels of a picture 2160 high: as far as 640 to a side and 384 up or down, then within 48.)
float2 coarse_way(uint i) { return (float2(i % 40, i / 40) - float2(20, 12)) * (32 * size.y / 2160.0); }
float2 fine_way(uint i) { return (float2(i % 32, i / 32) - 16) * (3 * size.y / 2160.0); }

// (Last within 15, for eight shares, 1 down to -0.75, of it that are the same however near a point is.)
float4 last_way(uint i, float2 from) {
    float2 by = from + (float2(i % 11, i / 11 % 11) - 5) * (3 * size.y / 2160.0) / held_z;
    float same = 1 - float(i / 121) * 0.25;
    return float4(by * (1 - same), by * same * held_z);
}

// What the frame has at the points (what landed: its depth).
void look(uint i) {
    [loop] for (uint a = i; a < SAMPLES; a += 1024) {
        uint v = out_landed[sample_at(a)];
        seen_z[a] = v == 0 ? -1 : asfloat((v >> 12) << 10);
    }
}

[numthreads(1024, 1, 1)]
void hand_cs(uint i : SV_GroupIndex) {
    if (i == 0) {
        coarse_best = 0xffffffff;
        fine_best = 0xffffffff;
        last_best = 0xffffffff;
        held_sum = 0;
        held_count = 0;
        held_low_x = 0xffffffff;
        held_low_y = 0xffffffff;
        held_high_x = 0;
        held_high_y = 0;
    }
    look(i);
    [loop] for (uint a = i; a < SAMPLES; a += 1024) {
        if (seen_z[a] <= HELD) continue;
        uint2 c = uint2(sample_at(a));
        InterlockedAdd(held_sum, uint(min(seen_z[a], 1) * 65536));
        InterlockedAdd(held_count, 1);
        InterlockedMin(held_low_x, c.x);
        InterlockedMin(held_low_y, c.y);
        InterlockedMax(held_high_x, c.x);
        InterlockedMax(held_high_y, c.y);
    }
    GroupMemoryBarrierWithGroupSync();
    held_z = held_count > 0 ? float(held_sum) / 65536 / float(held_count) : HELD;
    if (i < 1000) {
        float2 by = coarse_way(i) / held_z;
        float sum = 0;
        [loop] for (uint k = 0; k < SAMPLES; k += (k % GRID.x) + 2 >= GRID.x ? GRID.x + 2 : 2) sum += max(0, mismatch(k, float4(by, 0, 0), 6, 1));
        InterlockedMin(coarse_best, (uint(min(sum * 64 + length(by) * held_z * 100 / size.y, 4000000.0)) << 10) | i);
    }
    GroupMemoryBarrierWithGroupSync();
    float2 from = coarse_way(coarse_best & 1023) / held_z;
    float about = nearer_then(float4(from, 0, 0), 1);
    GroupMemoryBarrierWithGroupSync();
    // (Now close together, where the hand is.)
    if (held_count > 0) {
        float2 margin = float2(size) / float2(GRID) * 1.5;
        area_from = max(float2(held_low_x, held_low_y) - margin, 0);
        area_size = min(float2(held_high_x, held_high_y) + margin, float2(size) - 1) - area_from;
    }
    look(i);
    GroupMemoryBarrierWithGroupSync();
    {
        float2 by = from + fine_way(i) / held_z;
        float then = nearer_then(float4(by, 0, 0), about);
        float sum = 0;
        [loop] for (uint k = 0; k < SAMPLES; k++) sum += max(0, mismatch(k, float4(by, 0, 0), 30, then));
        InterlockedMin(fine_best, (uint(min(sum * 64 + length(by) * held_z * 100 / size.y, 4000000.0)) << 10) | i);
    }
    GroupMemoryBarrierWithGroupSync();
    from += fine_way(fine_best & 1023) / held_z;
    // (And how much of it is the same however near.)
    [branch] if (i < 968) {
        float4 by = last_way(i, from);
        float then = nearer_then(by, about);
        float sum = 0;
        [loop] for (uint k = 0; k < SAMPLES; k++) sum += max(0, mismatch(k, by, 30, then));
        InterlockedMin(last_best, (uint(min(sum * 64 + length(by.zw) * 100 / size.y, 4000000.0)) << 10) | i);
    }
    GroupMemoryBarrierWithGroupSync();
    area_from = 0;
    area_size = float2(size);
    look(i);
    GroupMemoryBarrierWithGroupSync();
    float4 found = last_way(last_best & 1023, from);
    float then = nearer_then(found, about);
    if (i < 5) out_landed[uint2(i, size.y)] = asuint(i < 4 ? found[i] : then);
    if (i < TILES.x * TILES.y) {
        // (Of what is held in and around the tile now: how much was not there.)
        int2 first = (int2(i % TILES.x, i / TILES.x) - 1) * 5;
        float bad = 0, count = 0;
        [loop] for (int k = 0; k < 225; k++) {
            int2 c = first + int2(k % 15, k / 15);
            if (any(c < 0) || any(c >= int2(GRID))) continue;
            uint n = uint(c.y) * GRID.x + uint(c.x);
            float m = mismatch(n, found, 6, then);
            if (m < 0 || seen_z[n] <= HELD) continue;
            count++;
            // (Something nearer then: the made eye sees more of a near thing's side than the frame shows.)
            if (old_z_of(n, found, then) < seen_z[n]) bad += m;
        }
        out_landed[uint2(5 + i, size.y)] = bad >= 3 && bad > 0.4 * count ? 1 : 0;
    }
}

// --- 4 and 5 ---

// The depth of what landed at a point; below 0: nothing did.
float made_z(int2 p) {
    uint v = landed.Load(int3(p, 0));
    return v == 0 ? -1 : asfloat((v >> 12) << 10);
}

#ifdef MISSED
// Where a held thing's point was in the last picture, and how many times as near.
float held_then() { return asfloat(landed.Load(int3(4, size.y, 0))); }
float2 held_was(float2 c, float z) {
    float4 by;
    [unroll] for (int i = 0; i < 4; i++) by[i] = asfloat(landed.Load(int3(i, size.y, 0)));
    return held_was(c, z, by, held_then());
}
#endif

// How a point of the frame moved since the made eye's last picture. (The hand: `hand_cs`.)
float2 way_at(int2 s) {
    float2 m = way.Load(int3(s, 0));
#ifdef MISSED
    float z = guide.Load(int3(s, 0));
    float2 c = float2(float(s.x) + shift * z, s.y);
    if (z > HELD) m = held_was(c, z) - c;
#endif
    return m;
}

// How what landed at a point moved since the made eye's last picture.
float2 moved(int2 p) {
    int2 s = int2(landed.Load(int3(p, 0)) & 4095u, p.y);
    float z = shaped.Load(int3(s, 0));
    float2 m = way_at(s);
    if (guide.Load(int3(s, 0)) < z * 0.97 - 1e-6) {
        // A soft edge given to the near thing beside it: that thing's.
        [unroll] for (int i = 0; i < 9; i++) {
            int2 q = inside(s + int2(i % 3, i / 3) - 1);
            if (guide.Load(int3(q, 0)) >= z * 0.999) m = way_at(q);
        }
    }
    return m;
}

int2 old_texel(float2 p) {
    return clamp(int2(floor((p + 0.5) * float2(active) / float2(size) + old_jitter)), int2(0, 0), int2(active) - 1);
}
float old_z(float2 p) { return old_depth.Load(int3(old_texel(p), 0)); }
// The nearest and the farthest around a place of the last picture.
float2 old_range(float2 p) {
    int2 t = old_texel(p);
    float2 r = float2(1, 0);
    [unroll] for (int i = 0; i < 9; i++) {
        float z = old_depth.Load(int3(clamp(t + int2(i % 3, i / 3) - 1, int2(0, 0), int2(active) - 1), 0));
        r = float2(min(r.x, z), max(r.y, z));
    }
    return r;
}
// The same, and a ring wider: a soft edge or a thin twig reaches past its depth.
float2 old_wide(float2 p) {
    int2 t = old_texel(p);
    float2 r = old_range(p);
    [unroll] for (int i = 0; i < 8; i++) {
        int2 o = i < 4 ? int2(i & 1 ? 2 : -2, i & 2 ? 2 : -2) : (i < 6 ? int2(i & 1 ? 2 : -2, 0) : int2(0, i & 1 ? 2 : -2));
        float z = old_depth.Load(int3(clamp(t + o, int2(0, 0), int2(active) - 1), 0));
        r = float2(min(r.x, z), max(r.y, z));
    }
    return r;
}
// How the hand and what it holds moved is not known here (`hand_cs`): none of what the last picture has
// of them is used.
#ifdef MISSED
static bool held_gone = false;
#endif
bool in_old(float2 p) {
    bool there = (flags & 1) && all(p >= 0) && all(p <= float2(size) - 1);
#ifdef MISSED
    [branch] if (there && held_gone) {
        int2 t = old_texel(p);
        float near = 0;
        [loop] for (int i = 0; i < 9; i++) {
            near = max(near, old_depth.Load(int3(clamp(t + (int2(i % 3, i / 3) - 1) * 2, int2(0, 0), int2(active) - 1), 0)));
        }
        there = near <= HELD;
    }
#endif
    return there;
}
float3 old_at(float2 p) { return old_color.SampleLevel(edge, (p + float2(0.5 + bar, 0.5)) / float2(full, size.y), 0).rgb; }

// Whether a near thing goes on, in the last picture, from its edge (`from`, as far as `z`) to `to`:
// its hidden side can lie much farther than its edge (a gun held up to the eye), but the way there
// has no step, and what is behind it has one. `floor_z`: what is behind; `step`: how much of its
// depth it keeps from one place to the next.
bool goes_on(float2 from, float2 to, float z, float floor_z, float step) {
    float len = length(to - from);
    int steps = clamp(int(ceil(len * 0.5)), 1, 24);
    float now = z;
    [loop] for (int i = 1; i <= steps; i++) {
        float2 r = old_range(lerp(from, to, float(i) / float(steps)));
        // (Something nearer yet in front of it: not its own side.)
        float next = r.y;
        if (next > now * 1.15 && next > z * 1.15) return false;
        if (next < now * step || next <= floor_z) return false;
        now = min(next, z);
    }
    return true;
}

// How many points of the made picture lie between a point of the frame and the ones beside it (1: as
// it was). At a slant they can be too far apart to be joined, and still be of one thing.
float drawn_out(int s, int y) {
    float z = shaped.Load(int3(s, y, 0));
    float most = 1;
    [unroll] for (int i = -1; i <= 1; i += 2) {
        float beside = s + i >= 0 && s + i < int(size.x) ? guide.Load(int3(s + i, y, 0)) : -1;
        if (beside > 0 && min(z, beside) > 0.75 * max(z, beside)) most = max(most, 1 + shift * (beside - z) * i);
    }
    return most;
}

// The first point to a side where something landed; -1: none.
int side_of(int2 p, int dir) {
    static const int STEPS[20] = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 160, 256, 448, 700, 950, 1250, 1600};
    int before = 0;
    [loop] for (int i = 0; i < 20; i++) {
        int x = p.x + dir * STEPS[i];
        // (The last look is at the border.)
        bool out_of = x < 0 || x >= int(size.x);
        int far = out_of ? (dir > 0 ? int(size.x) - 1 - p.x : p.x) : STEPS[i];
        if (far <= before) return -1;
        if (made_z(int2(p.x + dir * far, p.y)) >= 0) {
            int lo = before, hi = far;
            [loop] for (int k = 0; k < 8 && hi - lo > 1; k++) {
                int mid = (lo + hi) / 2;
                if (made_z(int2(p.x + dir * mid, p.y)) >= 0) hi = mid; else lo = mid;
            }
            return p.x + dir * hi;
        }
        if (out_of) return -1;
        before = far;
    }
    return -1;
}

// The same, less near the middle of a side than at its edge: a thing is made of flat pieces, and from
// one to the next the slant jumps.
float drawn_out_around(int s, int y) {
    static const int2 AROUND[12] = {int2(-34, 0), int2(34, 0), int2(-10, 0), int2(10, 0), int2(-20, -12), int2(20, 12),
                                    int2(-20, 12), int2(20, -12), int2(0, -10), int2(0, 10), int2(-8, -28), int2(8, 28)};
    float z = shaped.Load(int3(s, y, 0));
    float2 sum = float2(smoothstep(1.2, 2.2, drawn_out(s, y)), 1);
    [loop] for (int i = 0; i < 12; i++) {
        if (i == 4 && sum.x <= 0) return 0;
        int2 c = int2(s, y) + AROUND[i];
        if (any(c < 0) || any(c >= int2(size)) || abs(shaped.Load(int3(c, 0)) - z) > 0.15 * z) continue;
        sum += float2(smoothstep(1.2, 2.2, drawn_out(c.x, c.y)), 1);
    }
    return smoothstep(0.1, 0.9, sum.x / sum.y);
}

// (A thing that passes by is not as far at both its ends.)
bool as_same(float2 a, float2 b) { return all(abs(a - b) < 1.5 + 0.05 * max(length(a), length(b))); }

// How what is behind a hole moved, from its far side (`from`; `dir`: away from the hole). One point
// alone can be a spoke of a wheel that turns, or a speck: what most of it there did.
float2 moved_behind(int2 from, int dir) {
    static const int2 BESIDE[20] = {int2(24, -40), int2(90, 0), int2(24, 40), int2(160, -20), int2(50, -90), int2(50, 90), int2(240, 30),
                                    int2(120, 60), int2(120, -60), int2(6, -140), int2(6, 140), int2(320, 0), int2(200, -110), int2(200, 110),
                                    int2(60, 20), int2(60, -20), int2(400, 40), int2(300, -60), int2(12, 80), int2(12, -80)};
    float2 own = moved(from);
    float z = made_z(from);
    // (The world, that stands still: its own way is right. And a car is not told by the ground.)
    if (as_same(own, with_head(float2(from), z))) return own;
    float2 all_of[20];
    int count = 0, alike = 0, still = 0;
    [loop] for (int i = 0; i < 20; i++) {
        if (i == 4 && alike >= 3) return own;
        int2 c = from + BESIDE[i] * int2(dir, 1);
        if (any(c < 0) || any(c >= int2(size))) continue;
        float cz = made_z(c);
        if (abs(cz - z) > 0.15 * z) continue;
        float2 m = moved(c);
        if (as_same(m, with_head(float2(c), cz))) { still++; continue; }
        all_of[count++] = m;
        if (as_same(m, own)) alike++;
    }
    // (Nothing there moved like it, and more stood still: the way of the hand, that was before it.)
    if (alike == 0 && still >= 4 && still > count) return with_head(float2(from), z);
    int most = alike;
    float2 best = own;
    [loop] for (int k = 0; k < count; k++) {
        int same = 0;
        [loop] for (int j = 0; j < count; j++) same += as_same(all_of[k], all_of[j]) ? 1 : 0;
        if (same - 1 > max(most, 2 * alike)) { most = same - 1; best = all_of[k]; }
    }
    return best;
}

// The frame's colour at a place between two points of a line.
float3 frame_at(int2 p) {
    uint v = landed.Load(int3(p, 0));
    int x = int(v & 4095u), last = int(size.x) - 1;
    float z0 = shaped.Load(int3(x, p.y, 0)), z1 = x < last ? shaped.Load(int3(x + 1, p.y, 0)) : -1;
    float3 c0 = frame_px(int2(x, p.y));
    float before = x > 0 ? shaped.Load(int3(x - 1, p.y, 0)) : -1;
    float after = x + 2 <= last ? shaped.Load(int3(x + 2, p.y, 0)) : -1;
    if (!goes_to(before, z0, z1, after)) return c0;
    float a = shift * z0, b = 1 + shift * z1;
    float t = b > a ? saturate((float(p.x - x) - a) / (b - a)) : 0;
    float3 c1 = frame_px(int2(min(x + 1, last), p.y));
    float3 d0 = frame_px(int2(max(x - 1, 0), p.y));
    float3 d1 = frame_px(int2(min(x + 2, last), p.y));
    // (Catmull-Rom, kept within the four: a plain mix would leave the made eye softer.)
    float3 c = c0 + 0.5 * t * (c1 - d0 + t * (2 * d0 - 5 * c0 + 4 * c1 - d1 + t * (3 * (c0 - c1) + d1 - d0)));
    return clamp(c, min(min(c0, c1), min(d0, d1)), max(max(c0, c1), max(d0, d1)));
}

float4 show(float3 c, float3 mark) { return float4((flags & 4) ? lerp(c, mark, 0.7) : c, 1); }

// A thing this far at this column of the made picture is past the frame's border: that the frame does
// not show it says nothing.
bool past_border(int x, float z) {
    float at = float(x) - shift * z;
    return at < 0 || at > size.x - 1.0;
}

// Made into two passes, with HOLES (where nothing landed) and without it: the many points where
// something did are not slowed down by what only the others need. (The whole of it in the pass itself,
// not in a function they share: the Windows compiler loses a `return` out of two loops there.)
// And each again with MISSED, for a last picture older than the motion (`hand_cs` ran).
#ifdef HOLES
static const bool hole = true;
#else
static const bool hole = false;
#endif
// (No [branch] on an `if` that this settles: that compiler gives it to the ones inside, twice then.)

[numthreads(8, 8, 1)]
void fill_cs(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= size)) return;
    int2 p = int2(id.xy);
    float z = made_z(p);
    if ((z < 0) != hole) return;
    float2 pf = float2(p);
    int width = int(size.x);
    // The made eye sees more of this side of near things than the frame does: they are looked
    // for the other way.
    int dir = shift > 0 ? 1 : -1;
    int toward = p.x, away = p.x;
    int far_x = -1, other_x = -1;
    float far_z = z;
    bool crack = false;
    if (hole) {
        toward = side_of(p, dir);
        away = side_of(p, -dir);
        far_x = toward;
        if (away >= 0) {
            if (toward < 0) far_x = away;
            else if (made_z(int2(away, p.y)) <= made_z(int2(toward, p.y))) { far_x = away; other_x = toward; }
            else other_x = away;
        }
        far_z = far_x >= 0 ? made_z(int2(far_x, p.y)) : 0;
        // A crack in one thing: what is at both sides of it (below, if it is not a near thing's side).
        crack = other_x >= 0 && abs(toward - away) <= 4
             && abs(made_z(int2(other_x, p.y)) - far_z) <= 0.1 * far_z + 1e-5;
    }

#ifdef MISSED
    uint2 tile = uint2(p) * TILES / size;
    held_gone = landed.Load(int3(5 + tile.y * TILES.x + tile.x, size.y, 0)) != 0;
    // (Its own side is not known then: what is at both ends of a gap in it.)
    if (hole && held_gone && other_x >= 0 && abs(toward - away) <= 160 && far_z > near_plane / 1.5
        && made_z(int2(other_x, p.y)) > near_plane / 1.5) crack = true;
#endif

    // What is at both sides of the hole moved as one (all of it stood still, or it is one thing):
    // then so did what is in it, and this eye's last picture has it. (Something as far as neither
    // may be a third thing, that moves: `as_one` waits for that to be looked at.)
    float far_limit = 0;
    bool as_one = false;
    float2 behind_way = hole && !crack && far_x >= 0 ? moved_behind(int2(far_x, p.y), far_x > p.x ? 1 : -1) : 0;
    if (hole && !crack && other_x >= 0 && (flags & 1)) {
        float other_z = made_z(int2(other_x, p.y));
        float2 a = behind_way, b = moved(int2(other_x, p.y));
        float2 o = pf + a;
        // (Nearer than both sides: something that was before it then, and is not now.)
        if (all(abs(a - b) < 1.5) && in_old(o)) {
            float d = old_z(o);
            if (abs(d - far_z) < 0.04 * far_z + 1e-5 || abs(d - other_z) < 0.04 * other_z) {
                result[p] = show(old_at(o), float3(0, 0.6, 0.6));
                return;
            }
            // (Farther than an arm reaches, that is somebody or something who stood there; if they walked
            // away, `gone` says so.)
            as_one = d < max(other_z, near_plane / 1.5) || past_border(p.x, d);
        }
        // (For what stood still, below: how near it can be. The near side, if it moved by itself,
        // is not a part of that.)
        bool world = all(abs(b - with_head(float2(other_x, p.y), other_z)) < 1.5);
        far_limit = other_z * (world ? 1.15 : 0.8);
        // The near side moved by itself (a car that comes out from behind the gun): as much of it as
        // this eye saw reaches as far as its own way says, over what was behind it then.
        [branch] if (!world) {
            float2 m = moved_behind(int2(other_x, p.y), other_x > p.x ? 1 : -1);
            float2 its = pf + m;
            if (in_old(its)) {
                float d = old_z(its);
                float floor_z = far_z * 1.05 + 1e-5;
                if (d > max(floor_z, other_z * 0.7) && d < other_z * 1.3
                    && goes_on(float2(other_x, p.y) + m, its, other_z, floor_z, 0.8)) {
                    result[p] = show(old_at(its), float3(1, 0.6, 0.8));
                    return;
                }
            }
        }
    }

    // A near thing that the frame's border cuts goes on past it, and this eye sees more of it: moved
    // as what the border cut of it, in this row or in one above or below. (Asked first of the last
    // picture, that has none of it for most points.)
    int rim = shift > 0 ? 0 : width - 1;
    [branch] if ((flags & 1) && past_border(p.x, 1)) {
        float2 at = pf + with_head(pf, 0);
        float any_near = max(old_z(at), max(max(old_z(at + float2(64, 0)), old_z(at - float2(64, 0))),
                                            max(old_z(at + float2(0, 64)), old_z(at - float2(0, 64)))));
        // (What an arm reaches: the floor by the player's feet is not much farther than that.)
        float least = max(near_plane / 0.8, (far_x < 0 ? 0 : far_z) * 1.12);
        [branch] if (any_near > least) {
            static const int ROWS[11] = {0, -24, 24, -72, 72, -160, 160, -320, 320, -640, 640};
            [loop] for (int i = 0; i < 11; i++) {
                int y = p.y + ROWS[i];
                if (y < 0 || y >= int(size.y)) continue;
                float rim_z = shaped.Load(int3(rim, y, 0));
                if (rim_z <= least) {
                    // (The arm itself goes on there, and `behind_way` is its way.)
                    if (i == 0 && rim_z > near_plane / 0.8) break;
                    continue;
                }
                float2 m = way_at(int2(rim, y));
                [branch] if (i > 0 || guide.Load(int3(rim, y, 0)) < rim_z * 0.97) {
                    // Past the thing's end at the border: as it moved there, and on as that changed
                    // along it. (A row picked by its distance alone would leave a step.)
                    int end = y, past = p.y;
                    [loop] for (int k = 0; k < 10 && abs(past - end) > 1; k++) {
                        int mid = (past + end) / 2;
                        if (shaped.Load(int3(rim, mid, 0)) > max(least, rim_z * 0.3)) end = mid; else past = mid;
                    }
                    int back = p.y > y ? -1 : 1;
                    if (i == 0 && guide.Load(int3(inside(int2(rim, y - 3)), 0)) > rim_z * 0.9) back = -1;
                    // (Not its soft edge, that has the motion of what is behind.)
                    int2 one = inside(int2(rim, end + back * 3)), two = inside(int2(rim, end + back * 35));
                    float one_z = guide.Load(int3(one, 0)), two_z = guide.Load(int3(two, 0));
                    if (one_z > max(least, rim_z * 0.3)) {
                        m = way_at(one);
                        if (abs(two_z - one_z) < 0.1 * one_z && two.y != one.y) {
                            float2 by = (m - way_at(two)) / float(one.y - two.y);
                            if (all(abs(by) < 0.5)) m += by * clamp(p.y - one.y, -200, 200);
                        }
                    }
                }
                float2 q = pf + m;
                float d = in_old(q) ? old_z(q) : 0;
                // (Not what hangs on it.)
                if (d > rim_z * 4) continue;
                if (d > least && past_border(p.x, d)) {
                    result[p] = show(old_at(q), hole ? float3(0, 0.5, 1) : float3(1, 1, 0));
                    return;
                }
                break;
            }
        }
    }

    // A near thing just beside: is this a part of it that the frame does not show?
    float near_z = -1;
    float2 near_way = 0;
    [branch] if (toward >= 0 && (flags & 1)) {
        static const int NEAR[11] = {1, 3, 6, 9, 16, 24, 36, 48, 68, 96, 160};
        // (In a hole: what is within reach of the hand first. A crack in the ground beside a gun is as
        // much of the gun's side as the ground there.)
        int before = -1;
#ifdef HOLES
        [loop]
#endif
        for (int look = hole ? 0 : 1; look < 2; look++) {
            // (Within an arm's reach before anything else: between the gun and what is far there can be a
            // truck, whose edge is a step too.)
            float need = max(far_z * 1.05, near_plane / 1.2);
            float less = max(far_z * 1.05, hole ? (look == 1 ? 0.0005 : 1) : 0.01);
            int found = -1, other = -1;
            [loop] for (int i = hole ? -1 : 0; i < 11; i++) {
                int x = toward + dir * (i < 0 ? 0 : NEAR[max(i, 0)]);
                if (x < 0 || x >= width) break;
                float there = made_z(int2(x, p.y));
                if (there > (hole && look == 1 ? less : need)) { found = x; break; }
                if (other < 0 && there > less) other = x;
            }
            if (found < 0) found = other;
            if (found == before) break;
            before = found;
            [branch] if (found >= 0) {
                float limit = made_z(int2(found, p.y));
                float halfway = (limit + far_z) * 0.5;
                limit = max(limit * 0.85, halfway);
                int lo = p.x, hi = found;
                [loop] for (int k = 0; k < 18 && abs(hi - lo) > 1; k++) {
                    int mid = (lo + hi) / 2;
                    if (made_z(int2(mid, p.y)) > limit) hi = mid; else lo = mid;
                    // (Within a gun that points away, that is no step: its end is farther on.)
                    if (abs(hi - lo) <= 1 && limit > halfway && made_z(int2(lo, p.y)) > max(halfway, made_z(int2(hi, p.y)) * 0.97)) {
                        limit = halfway;
                        hi = lo;
                        lo = p.x;
                    }
                }
                near_z = made_z(int2(hi, p.y));
                // (A step, not a floor or a wall that comes nearer little by little.)
                float beside = made_z(int2(lo, p.y));
                if (beside >= 0 && beside > near_z * 0.97) near_z = -1;
                int2 e = int2(hi, p.y);
                int2 e2 = inside(int2(hi + dir * 3, p.y));
                if (abs(made_z(e2) - near_z) < 0.15 * near_z) e = e2;
                near_way = moved(e);
                float2 q = pf + near_way;
                [branch] if (near_z > 0 && in_old(q)) {
                    // (Halfway to what is behind, or a little nearer than that when it is far off.)
                    float behind_z = max(min((far_z + near_z) * 0.5, far_z * 1.12), near_z * 0.25);
                    // The side goes away from the eye: what is not the head's turn is less there.
                    float side_z = old_z(q);
#ifdef MISSED
                    // (Which point of the side this is, by its own depth. One of the side turned away now
                    // leads back to somewhere else.)
                    if (near_z > HELD) {
                        float2 last = q;
                        [loop] for (int n = 0; n < 6; n++) {
                            last = q;
                            if (in_old(q)) q = held_was(pf, max(old_z(q) / held_then(), HELD));
                        }
                        if (any(abs(q - last) > 2) || !in_old(q)) near_z = -1;
                    } else
#endif
                    if (side_z > behind_z && side_z < near_z) {
                        float2 turn = with_head(pf, 0);
                        float2 nearer = pf + turn + (near_way - turn) * (side_z / near_z);
                        if (in_old(nearer) && old_z(nearer) > behind_z) q = nearer;
                    }
                    // (If it moved as what is behind it did, the place is sure, and a finger before a gun
                    // is a step that can be taken.)
                    float2 back_way = hole ? (crack ? moved(int2(far_x, p.y)) : far_x >= 0 ? behind_way : 1e6) : moved(p);
                    float d = old_z(q);
                    // (Nor is it far off for the hand and what it holds, that a breath moves a little.)
                    float apart = max(abs(near_way.x - back_way.x), abs(near_way.y - back_way.y));
                    bool held = near_z > near_plane / 1.5;
                    float step = apart < (held && d > near_plane / 1.5 ? 12 : 1.5) ? 0.5 : 0.8;
                    // (Past the frame's border: any part of the hand or of what it holds.)
                    if (d > max(near_plane / 1.5, far_z * 1.12) && past_border(p.x, d)) {
                        result[p] = show(old_at(q), hole ? float3(0, 0.5, 1) : float3(1, 1, 0));
                        return;
                    }
                    if (near_z > 0 && (hole || d > behind_z)) {
                        if (goes_on(float2(hi, p.y) + near_way, q, near_z, behind_z, step)) {
                            result[p] = show(old_at(q), hole ? float3(0, 0.5, 1) : float3(1, 1, 0));
                            return;
                        }
                    }
                    // Its edge, softer than its depth: as this eye had it.
                    if ((!hole || held) && old_range(q).y > max(behind_z, near_z * 0.5) && apart < 12) {
                        result[p] = show(old_at(q), float3(1, 0.7, 0.3));
                        return;
                    }
                    // What is behind, where this eye had the near thing's edge before it moved that little:
                    // from beside it, as it moved.
                    if (hole && held && apart > 0.75 && apart < 12 && abs(d - far_z) < 0.06 * far_z + 1e-5
                        && old_wide(pf + back_way).y > max(far_z * 1.12, near_plane / 1.5)) {
                        result[p] = show(old_at(q), float3(0.7, 0.5, 0.3));
                        return;
                    }
                }
                // What is behind, seen through a crack of the near thing: not there.
                if (!hole && near_z > 0.01 && far_z < near_z * 0.8 && abs(hi - p.x) <= 24) {
                    int up = 0, down = 0;
                    [unroll] for (int v = 2; v >= 1; v--) {
                        if (p.y >= v && abs(made_z(p - int2(0, v)) - near_z) < 0.1 * near_z) up = v;
                        if (p.y + v < int(size.y) && abs(made_z(p + int2(0, v)) - near_z) < 0.1 * near_z) down = v;
                    }
                    if (up > 0 && down > 0) {
                        result[p] = show(lerp(frame_at(p - int2(0, up)), frame_at(p + int2(0, down)), float(up) / float(up + down)), float3(1, 1, 1));
                        return;
                    }
                    [loop] for (int c = 1; c <= 3; c++) {
                        int2 o = int2(p.x - dir * c, p.y);
                        if (o.x < 0 || o.x >= width || abs(hi - p.x) > 3 || abs(made_z(o) - near_z) > 0.1 * near_z) continue;
                        float t = float(c) / float(c + abs(hi - p.x));
                        result[p] = show(lerp(frame_at(o), frame_at(int2(hi, p.y)), t), float3(1, 1, 1));
                        return;
                    }
                    // All still, or nearly (a breath moves the gun), the gun and what is behind it: this eye's
                    // own last picture is what it sees now too. (The sight's glass has no depth: drawn from
                    // the frame it would be cut.)
                    float2 m = moved(p);
                    float2 o = pf + m;
                    if (all(abs(near_way - m) < 6) && in_old(o) && in_old(q)) {
                        // (Not the near thing where it was then: from beside it, as it moved.)
                        if (old_range(o).y > near_z * 0.4 && any(abs(near_way - m) > 0.75)) o = q;
                        float d = old_z(o);
                        if (abs(d - z) < 0.04 * z + 1e-5 || (d > near_z * 0.4 && d < near_z * 1.1)) {
                            result[p] = show(old_at(o), float3(0.3, 1, 0.8));
                            return;
                        }
                    }
                }
            }
        }
    }
    if (crack) {
        float t = float(p.x - away) / float(toward - away);
        result[p] = show(lerp(frame_at(int2(away, p.y)), frame_at(int2(toward, p.y)), t), float3(1, 1, 1));
        return;
    }

    if (!hole) {
        // The soft edge of a near thing is mixed with what is behind it for the frame's eye; the
        // made eye's own last picture has it with what is behind it there.
        int s = int(landed.Load(int3(p, 0)) & 4095u);
        [branch] if ((asuint(shaped.Load(int3(s, p.y, 0))) & 1u) && (flags & 1)) {
            float2 q = pf + moved(p);
            if (in_old(q) && abs(old_wide(q).y - z) < 0.12 * z + 1e-5) {
                result[p] = show(old_at(q), float3(1, 0, 1));
                return;
            }
        }
        // (Only what is so near that it can be.)
        float slant = 0;
        [branch] if ((flags & 1) && abs(shift) * z > 24) {
            // (What hardly moved, whole: its shine is this eye's too, and does not come and go from one
            // picture to the next. Only where the motion says how it moved.)
            float2 m = moved(p);
            slant = flags & 2 ? 1 - smoothstep(6, 20, max(abs(m.x), abs(m.y))) : 0;
            if (slant < 1) slant = max(slant, drawn_out_around(s, p.y));
            // (Little by little too where the frame's border cuts a near thing and the rest is this eye's.)
            slant = max(slant, 1 - float(shift > 0 ? s : width - 1 - s) / 48);
        }
        [branch] if (slant > 0) {
            // A side the frame sees at a slant, drawn out over what this eye sees of it: this eye
            // had it whole, if the same thing is there. (Little by little: a shine is not in the
            // same place for both eyes, and a border between them would be seen.)
            float2 q = pf + moved(p);
            float2 r = old_range(q);
            if (in_old(q) && (abs(old_z(q) - z) < 0.12 * z || abs(r.x - z) < 0.08 * z || abs(r.y - z) < 0.08 * z)) {
                result[p] = show(lerp(frame_at(p), old_at(q), slant), float3(0.5, 0.5, 0));
                return;
            }
        }
        result[p] = float4(frame_at(p), 1);
        return;
    }

    if (far_x < 0) { // (a line with nothing near: this eye's own, or the frame as it is.)
        float2 o = pf + with_head(pf, 0);
        [branch] if (in_old(o)) {
            float2 nearer = pf + with_head(pf, old_z(o));
            result[p] = show(old_at(in_old(nearer) ? nearer : o), float3(0, 0.3, 0));
            return;
        }
        result[p] = show(frame_px(p), float3(1, 0, 0));
        return;
    }

    // Something that passes by, between the gun and what is far: the edge of a car's roof, or who is in
    // it, seen against what is behind its windows. If its way leads to a thing as far as it, that
    // was there.
    float2 q = pf + behind_way;
    bool sure = in_old(q) && abs(old_z(q) - far_z) < 0.04 * far_z && !as_same(behind_way, with_head(float2(far_x, p.y), far_z));
    [branch] if ((flags & 1) && !sure) {
        static const int2 BY[12] = {int2(8, -20), int2(8, 20), int2(40, 0), int2(24, -60), int2(24, 60), int2(120, 0),
                                    int2(80, -110), int2(80, 110), int2(16, 160), int2(16, -160), int2(240, 60), int2(240, -60)};
        [loop] for (int i = 0; i < 24; i++) {
            int from = i & 1 ? other_x : far_x;
            if (from < 0) continue;
            int2 c = int2(from, p.y) + BY[i >> 1] * int2(from > p.x ? 1 : -1, 1);
            if (any(c < 0) || any(c >= int2(size))) continue;
            float cz = made_z(c);
            // (Not the hand or what it holds: that is looked for above.)
            if (cz < far_z * 1.1 + 1e-5 || cz > near_plane) continue;
            float2 m = moved(c);
            if (as_same(m, with_head(float2(c), cz))) continue;
            float2 o = pf + m;
            if (in_old(o) && abs(old_z(o) - cz) < 0.12 * cz) {
                result[p] = show(old_at(o), float3(0.4, 0.2, 0));
                return;
            }
        }
    }

    // What is behind, seen by this eye the last time.
    bool seen = in_old(q);
    float2 range = seen ? old_wide(q) : float2(0, 0);
    bool behind = seen && (range.y <= far_z * 1.06 + 1e-5 || other_x < 0);
    // (Past the frame's border, where nothing says what is there: any part of the hand or the gun.)
    bool deeper = seen && old_z(q) < (other_x < 0 ? min(far_z * 0.8, near_plane / 1.5) : far_z * 0.8);
    if (other_x < 0) far_limit = near_plane / 1.5;
    if (behind && !deeper) {
        result[p] = show(old_at(q), float3(0, 1, 0));
        return;
    }
    // Something else was there: with the motion of something as far as it, if that moves by itself.
    float2 alike = -1;
    bool gone = false;
    [branch] if (seen) {
        static const int FAR[8] = {1, 4, 8, 16, 32, 64, 128, 256};
        float want = old_z(q);
        int aside = (far_x > p.x ? -1 : 1) * width / 96;
        float limit = other_x >= 0 ? made_z(int2(other_x, p.y)) * 1.03 : 1;
        [loop] for (int turn = 0; turn < 2; turn++) {
            float best = 1e9;
            int2 pick = int2(-1, -1);
            [loop] for (int k = 0; k < 48; k++) {
                int r = FAR[k / 6];
                int2 c = p;
                switch (k % 6) {
                case 0: c.x = far_x + (far_x > p.x ? r : -r); break;
                case 1: c.x = other_x + (far_x > p.x ? -r : r); if (other_x < 0) c.x = -1; break;
                case 2: c.y -= r; break;
                case 3: c.y += r; break;
                // (What walked out of this column is a little to the near side, above or below.)
                case 4: c += int2(aside, -r); break;
                default: c += int2(aside, r); break;
                }
                if (any(c < 0) || any(c >= int2(size))) continue;
                float cz = made_z(c);
                if (cz < 0) continue;
                float off = abs(cz - want) / max(want, 1e-6);
                float score = off * 200 + float(r) * 0.5;
                if (off < 0.15 && score < best) { best = score; pick = c; }
            }
            if (pick.x < 0) break;
            float2 o = pf + moved(pick);
            if (!in_old(o)) break;
            float there = old_z(o);
            // (Nearer than the near side: only what still stands where it stood.)
            bool mover = any(abs(moved(pick) - with_head(float2(pick), made_z(pick))) > 1.5);
            if (abs(there - made_z(pick)) < 0.15 * there && (there <= limit || !mover)) {
                alike = o;
                if (gone || mover) {
                    result[p] = show(old_at(o), float3(0, 1, 1));
                    return;
                }
                break;
            }
            // (It was there and has moved away: its old place is not to be used. If that is what was
            // there, and not another thing as far: it is seen where its way leads.)
            [branch] if (mover && !gone) {
                int2 now = int2(round(q - moved(pick)));
                float now_z = all(now >= 0) && all(now < int2(size)) ? made_z(now) : -1;
                gone = now_z < 0 ? all(abs(pick - p) < width / 24) : abs(now_z - want) < 0.15 * want;
            }
            want = there;
        }
    }
    if (as_one && !gone) {
        result[p] = show(old_at(q), float3(0, 0.6, 0.6));
        return;
    }
    // Something else that stood still: where the cameras say it was, if what is there is as far as
    // that.
    [branch] if (seen && far_limit > 0 && !gone) {
        float2 o = q;
        float d = old_z(o);
        [loop] for (int i = 0; i < 3; i++) {
            o = pf + with_head(pf, d);
            if (!in_old(o)) break;
            float there = old_z(o);
            if (abs(there - d) <= 0.05 * d + 1e-5) {
                if (old_wide(o).y > far_limit) break;
                result[p] = show(old_at(o), float3(0, 0.3, 0));
                return;
            }
            d = there;
        }
    }
    // Next to the near thing's edge in the last picture: that edge.
    [branch] if (near_z > 0) {
        float2 n = pf + near_way;
        if (in_old(n)) {
            float2 r = old_range(n);
            float2 wide = float2(4, 0) * float2(size) / float2(active);
            float most = max(r.y, max(old_z(n + wide), old_z(n - wide)));
            if (most > near_z * 0.7 && r.y < near_z * 1.1) {
                result[p] = show(old_at(n), float3(1, 0.5, 0));
                return;
            }
        }
    }
    // Its soft edge reaches a little into what is behind: from just beside, then.
    [branch] if (seen && !deeper) {
        float2 unit = float2(size) / float2(active);
        static const int SIDE[4] = {3, 5, 9, 15};
        [loop] for (int b = 0; b < 16; b++) {
            float2 by = float2(b & 2 ? 0 : (b & 1 ? -1 : 1), b & 2 ? (b & 1 ? -1 : 1) : 0) * unit * SIDE[b >> 2];
            if (!in_old(q + by)) continue;
            float2 r = old_wide(q + by);
            if (r.y <= far_z * 1.06 + 1e-5 && r.x >= far_z * 0.8) {
                result[p] = show(old_at(q + by), float3(0.5, 1, 0.5));
                return;
            }
        }
    }
    if (alike.x >= 0) {
        result[p] = show(old_at(alike), float3(0, 1, 1));
        return;
    }
    if (behind) {
        result[p] = show(old_at(q), float3(0, 0.6, 0));
        return;
    }
    // Whatever this eye had there, if it was not the near thing itself: a little out of place is
    // better than a piece of what is beside.
    float thing = (near_z > 0 ? near_z : other_x >= 0 ? made_z(int2(other_x, p.y)) : 1) * 0.8;
    [branch] if (seen && old_z(q) < thing) {
        // (From just beside, if the near thing's soft edge was there.)
        float2 o = q;
        float2 unit = float2(size) / float2(active);
        [loop] for (int k = 0; k < 8 && old_range(o).y >= thing; k++) {
            float2 by = q + float2(k & 2 ? 0 : (k & 1 ? -1 : 1), k & 2 ? (k & 1 ? -1 : 1) : 0) * unit * (k < 4 ? 2 : 4);
            if (in_old(by) && old_range(by).y < thing) o = by;
        }
        result[p] = show(old_at(o), float3(0.6, 0.3, 1));
        return;
    }
    // From beside it, away from the near thing: what this eye saw there was that thing.
    [branch] if (seen && other_x >= 0) {
        static const int ASIDE[10] = {4, 8, 12, 18, 26, 38, 56, 80, 112, 160};
        [loop] for (int k = 0; k < 10; k++) {
            float2 o = q + float2(far_x > p.x ? ASIDE[k] : -ASIDE[k], 0);
            if (!in_old(o)) continue;
            if (old_range(o).y < thing) {
                result[p] = show(old_at(o), float3(0.6, 0.3, 1));
                return;
            }
        }
    }
    // Never seen by this eye: what is next to the hole on the far side, mirrored.
    int out_dir = far_x > p.x ? 1 : -1;
    int m = far_x + out_dir * (abs(far_x - p.x) + 1);
    if (m < 0 || m >= width || made_z(int2(m, p.y)) < 0 || abs(made_z(int2(m, p.y)) - far_z) > 0.1 * far_z) {
        m = far_x;
    }
    result[p] = show(frame_at(int2(m, p.y)), float3(1, 0, 0));
}
