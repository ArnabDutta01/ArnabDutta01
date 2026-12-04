#!/usr/bin/env python3
"""Render assets/duel.gif: an anime-style energy fight drawn as a glyph matrix.

Each frame is drawn as a hidden high-resolution scene (Pillow), averaged down to one value per cell,
then every cell becomes a glyph (0 1 X > $ / and solid blocks) on a dim dot grid.
Two original fighters: power-up -> dash -> clash -> rapid teleport exchange -> beam struggle. The blue fighter
overpowers the clash and knocks the rival out, backflips off the top of the screen, drops back in right in front
of the camera with a big smile and winks (close-up face in the style of a stern anime captain: curtain
bangs, undercut, cravat), then dashes off the left edge in a white flash with a smear, shockwaves and speed lines.

  python3 assets/src/duel_gif.py          # needs Pillow and numpy; writes assets/duel.gif
"""
import math
import os
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

COLS, ROWS = 112, 44          # glyph grid
CW, CH = 8, 10                # output pixels per cell
SSX, SSY = 4, 5               # hidden-canvas pixels per cell (same 4:5 shape as an output cell)
CWID, CHEI = COLS * SSX, ROWS * SSY
FRAMES, FRAME_MS = 160, 70
F_EXPL, F_SMOKE, F_FLIP, F_OFF, F_DROP = 81, 89, 97, 105, 119
F_WINK, F_DASH, F_FADE = 132, 143, 154
SEED = 7

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

PALETTE = [
    (8, 9, 12),       # 0 background
    (30, 33, 42),     # 1 dot grid
    (62, 66, 78),     # 2 dim glyph
    (128, 133, 146),  # 3 mid glyph
    (220, 223, 230),  # 4 bright glyph
    (255, 255, 255),  # 5 white block
    (40, 104, 255),   # 6 blue block      (hero energy)
    (138, 180, 255),  # 7 light blue glyph
    (139, 92, 246),   # 8 violet block    (rival energy)
    (196, 181, 253),  # 9 light violet glyph
    (232, 235, 242),  # 10 flash background
    (26, 28, 34),     # 11 flash glyph
    (52, 60, 92),     # 12 hair dim
    (130, 145, 190),  # 13 hair glyph
    (78, 92, 140),    # 14 hair block
]
GLYPHS = ["dot", "/", ".", "'", "$", ">", "0", "1", "X", "block"]
G = {g: i for i, g in enumerate(GLYPHS)}

# Poses: joint positions, x forward (towards the opponent), y up is negative, feet at y=0.
POSES = {
    "stance": dict(head=(4, -88), neck=(2, -77), hip=(-2, -46), eA=(14, -64), hA=(24, -72), eB=(-4, -60), hB=(8, -62),
                   kA=(12, -24), fA=(20, 0), kB=(-12, -22), fB=(-20, 0)),
    "charge": dict(head=(0, -90), neck=(0, -79), hip=(0, -46), eA=(15, -62), hA=(17, -47), eB=(-15, -62), hB=(-17, -47),
                   kA=(10, -22), fA=(16, 0), kB=(-10, -22), fB=(-16, 0)),
    "dash": dict(head=(26, -72), neck=(18, -66), hip=(-14, -48), eA=(36, -66), hA=(52, -66), eB=(4, -56), hB=(-6, -50),
                 kA=(-30, -40), fA=(-48, -36), kB=(-26, -30), fB=(-44, -22)),
    "punch": dict(head=(8, -86), neck=(4, -76), hip=(-4, -46), eA=(24, -74), hA=(44, -74), eB=(-10, -62), hB=(-2, -56),
                  kA=(14, -24), fA=(26, -2), kB=(-14, -22), fB=(-24, 0)),
    "kick": dict(head=(-8, -84), neck=(-6, -74), hip=(0, -46), eA=(4, -62), hA=(14, -68), eB=(-16, -60), hB=(-24, -66),
                 kA=(22, -52), fA=(46, -62), kB=(-6, -22), fB=(-12, 0)),
    "hit": dict(head=(-14, -80), neck=(-8, -72), hip=(2, -46), eA=(4, -80), hA=(-6, -92), eB=(-18, -62), hB=(-28, -70),
                kA=(12, -22), fA=(18, 0), kB=(-6, -22), fB=(-4, 0)),
    "beam": dict(head=(6, -78), neck=(2, -68), hip=(-8, -40), eA=(18, -60), hA=(34, -58), eB=(16, -55), hB=(32, -53),
                 kA=(14, -20), fA=(26, 0), kB=(-22, -18), fB=(-36, 0)),
    "crouch": dict(head=(12, -66), neck=(8, -57), hip=(-6, -28), eA=(-8, -42), hA=(-20, -34), eB=(-12, -44), hB=(-24, -36),
                   kA=(16, -16), fA=(10, 0), kB=(4, -14), fB=(-8, 0)),
    "jump": dict(head=(-2, -90), neck=(-1, -79), hip=(0, -46), eA=(-4, -96), hA=(-6, -114), eB=(-8, -94), hB=(-10, -112),
                 kA=(4, -22), fA=(2, 0), kB=(-4, -22), fB=(-6, 2)),
    "tuck": dict(head=(8, -72), neck=(5, -63), hip=(-2, -40), eA=(16, -54), hA=(20, -40), eB=(12, -52), hB=(16, -38),
                 kA=(18, -58), fA=(6, -40), kB=(14, -56), fB=(2, -38)),
}
HAIR = [(-10, 2), (-24, -4), (-12, -7), (-21, -19), (-6, -13), (-4, -26), (4, -13), (13, -21), (10, -6), (14, 1)]

HERO_X, RIVAL_X, HOME_Y = 92, CWID - 92, 188
DOWN_X = 386                  # where the beaten rival lies


def lerp(a, b, t):
    return a + (b - a) * t


def ease_in(t):
    return t * t


def ease_out(t):
    return 1 - (1 - t) ** 2


class Canvas:
    """Hidden scene: body (white), two energy colours, motion trails and a white-hot layer."""

    def __init__(self):
        self.layers = {k: Image.new("L", (CWID, CHEI), 0) for k in ("body", "blue", "violet", "trail", "hot", "hair")}
        self.draw = {k: ImageDraw.Draw(v) for k, v in self.layers.items()}

    def fighter(self, layer, pose, x, y, face, value=255, s=1.0, rot=0.0):
        d = self.draw[layer]
        ca, sa = math.cos(math.radians(rot)), math.sin(math.radians(rot))

        def spin(ox, oy):  # offset from the hip, turned by rot
            return ox * ca - oy * sa, ox * sa + oy * ca

        def tr(px, py):
            ox, oy = spin(face * px * s, (py + 46) * s)
            return x + ox, y - 46 * s + oy

        P = {k: tr(px, py) for k, (px, py) in POSES[pose].items()}

        def limb(a, b, w):
            w = max(1, int(w * s))
            d.line([P[a], P[b]], fill=value, width=w)
            bx, by = P[b]
            d.ellipse([bx - w / 2, by - w / 2, bx + w / 2, by + w / 2], fill=value)

        nx, ny = POSES[pose]["neck"]
        sh = tr(nx, ny + 4)
        P["sh"] = sh
        limb("neck", "hip", 15)
        d.ellipse([sh[0] - 11 * s, sh[1] - 5 * s, sh[0] + 11 * s, sh[1] + 9 * s], fill=value)  # chest
        for e, h in (("eA", "hA"), ("eB", "hB")):
            limb("sh", e, 7)
            limb(e, h, 6)
            hx, hy = P[h]
            d.ellipse([hx - 4.5 * s, hy - 4.5 * s, hx + 4.5 * s, hy + 4.5 * s], fill=value)  # fist
        for k, f in (("kA", "fA"), ("kB", "fB")):
            limb("hip", k, 9)
            limb(k, f, 8)
        hx, hy = P["head"]
        d.ellipse([hx - 9 * s, hy - 10 * s, hx + 9 * s, hy + 9 * s], fill=value)
        d.polygon([(hx + ox, hy + oy) for ox, oy in (spin(face * px * s, py * s) for px, py in HAIR)], fill=value)
        return P

    def burst(self, layer, cx, cy, r, value=255, rays=10, rng=None):
        d = self.draw[layer]
        rng = rng or random
        for i in range(rays):
            a = i * 2 * math.pi / rays + rng.uniform(-0.2, 0.2)
            ln = r * rng.uniform(0.6, 1.4)
            d.line([(cx, cy), (cx + math.cos(a) * ln, cy + math.sin(a) * ln)], fill=value, width=3)
        d.ellipse([cx - r * 0.35, cy - r * 0.35, cx + r * 0.35, cy + r * 0.35], fill=value)

    def ring(self, layer, cx, cy, r, value=255, width=4):
        self.draw[layer].ellipse([cx - r, cy - r * 0.8, cx + r, cy + r * 0.8], outline=value, width=width)

    def disc(self, layer, cx, cy, r, value=255):
        self.draw[layer].ellipse([cx - r, cy - r, cx + r, cy + r], fill=value)

    def beam(self, layer, x0, x1, y, w, core_w):
        lo, hi = min(x0, x1), max(x0, x1)
        self.draw[layer].rectangle([lo, y - w / 2, hi, y + w / 2], fill=210)
        self.draw["hot"].rectangle([lo, y - core_w / 2, hi, y + core_w / 2], fill=255)

    def speed_lines(self, x, y, face, rng, n=7):
        for _ in range(n):
            yy = y - rng.uniform(10, 90)
            ln = rng.uniform(30, 90)
            x0 = x - face * rng.uniform(15, 40)
            self.draw["trail"].line([(x0, yy), (x0 - face * ln, yy)], fill=150, width=2)

    def aura(self, layer, body_layer_img, strength, f, rng, outside=False):
        """Rising flame field around the silhouette in `body_layer_img` (only outside it when `outside`)."""
        if strength <= 0:
            return
        m = body_layer_img.filter(ImageFilter.MaxFilter(13))
        arr = np.asarray(m, dtype=np.float32) / 255
        acc = arr.copy()
        for k in range(1, 6):
            acc = np.maximum(acc, np.roll(arr, -6 * k, axis=0) * (1 - k * 0.15))
        noise = np.asarray(
            Image.fromarray((np.random.default_rng(SEED + f).random((CHEI // 8, CWID // 6)) * 255).astype(np.uint8))
            .resize((CWID, CHEI), Image.BILINEAR), dtype=np.float32) / 255
        flame = acc * (noise > 0.45) * strength * 200
        if outside:
            flame = flame * (np.asarray(body_layer_img) < 40)
        cur = np.asarray(self.layers[layer], dtype=np.float32)
        self.layers[layer] = Image.fromarray(np.maximum(cur, flame).astype(np.uint8))
        self.draw[layer] = ImageDraw.Draw(self.layers[layer])

    def cells(self):
        out = {}
        for k, img in self.layers.items():
            if k in ("blue", "violet", "hot"):
                glow = img.filter(ImageFilter.GaussianBlur(3))
                img = Image.fromarray(np.maximum(np.asarray(img), (np.asarray(glow) * 0.9).astype(np.uint8)))
            out[k] = np.asarray(img.resize((COLS, ROWS), Image.BOX), dtype=np.float32) / 255
        return out


FACE_Y, FACE_S = 80, 6.5      # close-up: eye-line height and pixels per face unit


def draw_face(c, cx, cy, s, wink=0.0):
    """Close-up of the winner, in the style of a stern anime captain: centre-parted curtain bangs over an undercut,
    narrow half-lidded steel-blue eyes with tired lines under them, flat brows, a closed smile, white cravat.
    Drawn like the fighters: bright strokes on a dim fill. Face units: eye line at y=0, x from the centre.
    The viewer's right eye winks."""

    def P(pts):
        return [(cx + x * s, cy + y * s) for x, y in pts]

    def poly(layer, pts, v):
        c.draw[layer].polygon(P(pts), fill=v)

    def line(layer, pts, w, v, sharp=False):
        c.draw[layer].line(P(pts), fill=v, width=max(1, round(w * s)), joint=None if sharp else "curve")

    def ell(layer, x, y, rx, ry, v):
        c.draw[layer].ellipse([cx + (x - rx) * s, cy + (y - ry) * s, cx + (x + rx) * s, cy + (y + ry) * s], fill=v)

    skin = 42

    def tri(t, peak):  # straight-sided bump: rises to 1 at `peak`, falls back to 0
        return t / peak if t < peak else (1 - t) / (1 - peak)
    # jacket, neck, cravat
    poly("body", [(-52, 40), (-42, 24), (-14, 17), (14, 17), (42, 24), (52, 40)], 34)
    for sd in (-1, 1):
        line("body", [(sd * 42, 24), (sd * 14, 17)], 0.6, 150)
        line("body", [(sd * 14, 18), (sd * 8.5, 30)], 0.8, 170)                                   # lapels
    poly("body", [(-5.6, 10), (5.6, 10), (6.0, 20), (-6.0, 20)], skin)                            # slim neck
    for sd in (-1, 1):
        line("body", [(sd * 5.6, 12), (sd * 6.0, 19)], 0.6, 150)
    poly("body", [(-9.5, 17), (9.5, 17), (11.5, 21.5), (6, 31), (0, 34), (-6, 31), (-11.5, 21.5)], 235)  # cravat
    line("body", [(-5, 21), (-2, 30)], 0.7, 40)
    line("body", [(4.5, 21), (1.5, 29)], 0.7, 40)
    line("body", [(-10, 19.4), (10, 19.4)], 0.5, 90)
    # face: slim, cheeks straight down to a defined jaw angle, then straight jawlines to a narrow chin
    outline = [(-13.8, -6), (-14.0, 0.5), (-13.1, 6.4), (-10.6, 11.4), (-2.6, 16.6), (0, 17.0),
               (2.6, 16.6), (10.6, 11.4), (13.1, 6.4), (14.0, 0.5), (13.8, -6)]
    poly("body", [(-13.8, -20)] + outline + [(13.8, -20)], skin)
    line("body", outline, 0.75, 215, sharp=True)
    for sd in (-1, 1):                                                                              # jaw/cheek planes
        line("body", [(sd * 10.6, 4.6), (sd * 12.2, 7.6)], 0.4, 100, sharp=True)              # cheekbone
    for sd in (-1, 1):                                                                              # ears
        line("body", [(sd * 14.5, -1.2), (sd * 16.5, -0.4), (sd * 16.2, 3.2), (sd * 14.6, 5.4)], 0.6, 170, sharp=True)
    for sd in (-1, 1):  # brows: thin, flat, pulled down toward the nose
        dr = 0.7 * wink if sd == 1 else 0.0
        line("body", [(sd * 2.6, -2.9 + dr), (sd * 6.0, -3.9 + dr), (sd * 12.0, -4.3 + dr)], 0.85, 240, sharp=True)
    ts = np.linspace(0, 1, 11)
    for sd in (-1, 1):  # eyes: narrow, sharp, half-lidded
        inner, outer = (sd * 2.8, 0.6), (sd * 12.0, -0.3)
        base = [(lerp(inner[0], outer[0], t), lerp(inner[1], outer[1], t)) for t in ts]
        wing = (outer[0] + sd * 1.6, outer[1] - 1.1)
        closed = wink if sd == 1 else 0.0
        if closed < 0.75:
            op = 1 - closed / 0.75
            top = [(x, y - 2.1 * op * tri(t, 0.38) ** 0.8) for (x, y), t in zip(base, ts)]       # heavy-lidded
            bot = [(x, y + 1.1 * op * tri(t, 0.55)) for (x, y), t in zip(base, ts)]
            poly("body", top + bot[::-1], 0)                                                       # dark eye
            ix, iy = lerp(inner[0], outer[0], 0.42), lerp(inner[1], outer[1], 0.42) - 0.4
            ell("blue", ix, iy, 2.1, 2.1, 255)                                                     # steel-blue iris
            ell("blue", ix, iy, 0.85, 0.85, 0)                                                     # pupil
            ell("hot", ix + 0.8, iy - 0.8, 0.75, 0.75, 255)                                        # glint
            for trim in (bot + [(outer[0], outer[1] + 3), (inner[0], inner[1] + 3)],               # lids trim the iris
                         top + [(outer[0], outer[1] - 3), (inner[0], inner[1] - 3)]):
                poly("blue", trim, 0)
                poly("hot", trim, 0)
            line("body", top + [wing], 1.3, 255, sharp=True)                                       # heavy upper lid
            line("body", bot, 0.45, 150, sharp=True)                                               # lower lid
            line("body", [(x, y - 1.2) for x, y in top[2:]], 0.4, 130, sharp=True)                # lid crease
        else:
            line("body", [(x, y + 0.8 * tri(t, 0.45)) for (x, y), t in zip(base, ts)] + [wing], 1.3, 255, sharp=True)
        line("body", [(sd * 4.8, 3.0), (sd * 7.8, 3.4), (sd * 10.6, 2.7)], 0.5, 120)               # tired lines
    line("body", [(0.6, 4.0), (2.0, 8.0), (-0.3, 8.4)], 0.65, 175, sharp=True)                     # nose
    # closed smile: one curved line, a touch higher on the winking side, with creases at the corners
    L, R = (-6.6, 10.0), (6.8, 9.2)
    ms = np.linspace(0, 1, 17)
    smile = [(lerp(L[0], R[0], t), lerp(L[1], R[1], t) + 2.6 * math.sin(math.pi * t)) for t in ms]
    line("body", smile, 0.85, 240)                                                                 # mouth
    line("body", [(x, y + 1.6) for x, y in smile[6:11]], 0.4, 120)                                # lower lip
    for (x, y), sd in ((L, -1), (R, 1)):                                                           # smile creases
        line("body", [(x + sd * 0.2, y - 1.4), (x + sd * 0.9, y), (x + sd * 0.6, y + 1.4)], 0.45, 170)
    # hair: dome, centre-parted curtain bangs ending in points, shaved undercut at the sides
    ell("body", 0, -25, 17.8, 10, 0)
    ell("hair", 0, -25, 17.8, 10, 255)
    sheaf = [(-0.4, -30), (-8, -31), (-14.8, -25), (-17.0, -16), (-16.8, -6), (-15.6, 3.6), (-14.4, -4.4),
             (-13.6, 3.0), (-12.4, -4.8), (-10.4, -1.8), (-9.4, -6.6), (-6.6, -3.6), (-5.6, -8.4), (-3.4, -1.6),
             (-3.0, -11.0), (-1.4, -16.0), (-0.4, -21)]
    side = [(-17.6, -7), (-14.6, -4.6), (-14.6, -1.4), (-16.8, -0.8)]
    strands = [[(-1.6, -24), (-2.6, -14), (-3.4, -1.6)], [(-4, -26), (-5.8, -15), (-6.6, -3.6)],
               [(-7.5, -26), (-9.4, -14), (-10.4, -1.8)], [(-11, -25), (-13, -12), (-13.6, 3.0)],
               [(-14.2, -21), (-15.6, -10), (-15.6, 3.6)]]
    for sd in (-1, 1):
        m = lambda pts: [(-sd * x, y) for x, y in pts]  # noqa: E731  (sd=-1 keeps the left side as written)
        poly("body", m(side), 0)
        poly("hair", m(side), 80)
        poly("body", m(sheaf), 0)
        poly("hair", m(sheaf), 255)
        for st in strands:
            line("hair", m(st), 0.45, 120)


def face_silhouette(c):
    """Where the close-up face covers the scene."""
    return Image.fromarray(np.maximum(np.asarray(c.layers["body"]), np.asarray(c.layers["hair"])))


def scene(f, rng, state):
    """Draw frame f. Returns (canvas, effects dict)."""
    c = Canvas()
    fx = dict(shake=(0, 0), lift=0.0, invert=False, fade=1.0)
    contact = (CWID / 2, HOME_Y - 74)

    def solo(pose, x, y, face, rot=0.0):
        img = Image.new("L", (CWID, CHEI), 0)
        tmp = Canvas()
        tmp.layers["body"] = img
        tmp.draw["body"] = ImageDraw.Draw(img)
        P = tmp.fighter("body", pose, x, y, face, rot=rot)
        return img, P

    def rival_down(layer="body", value=210):
        """The beaten rival, flat on his back with a few embers rising off him."""
        c.fighter(layer, "hit", DOWN_X, HOME_Y + 39, -1, value=value, rot=90)
        if layer == "body" and rng.random() < 0.5:
            state["parts"].append(dict(x=DOWN_X + rng.uniform(-30, 30), y=HOME_Y - 8, vx=rng.uniform(-0.5, 0.5),
                                       vy=-rng.uniform(1.5, 3), life=7, layer="violet"))

    def particles_step():
        alive = []
        for p in state["parts"]:
            p["x"] += p["vx"]
            p["y"] += p["vy"]
            p["vy"] += p.get("g", 0)
            p["life"] -= 1
            if p["life"] > 0 and 0 <= p["x"] < CWID and 0 <= p["y"] < CHEI:
                sz = p.get("sz", 2)
                c.draw[p["layer"]].rectangle([p["x"], p["y"], p["x"] + sz, p["y"] + sz], fill=255)
                alive.append(p)
        state["parts"] = alive

    def spawn(x, y, n, layer, speed=6, life=8, g=0.0, sz=2):
        for _ in range(n):
            a = rng.uniform(0, 2 * math.pi)
            v = rng.uniform(0.3, 1) * speed
            state["parts"].append(dict(x=x, y=y, vx=math.cos(a) * v, vy=math.sin(a) * v * 0.7,
                                       life=rng.randint(life // 2, life), layer=layer, g=g, sz=sz))

    if f < 15:  # power-up
        a = ease_out(f / 14)
        for x, face, en in ((HERO_X, 1, "blue"), (RIVAL_X, -1, "violet")):
            img, _ = solo("charge", x, HOME_Y, face)
            c.aura(en, img, a, f, rng)
            c.fighter("body", "charge", x, HOME_Y, face)
            if rng.random() < 0.7:
                state["parts"].append(dict(x=x + rng.uniform(-25, 25), y=HOME_Y - rng.uniform(0, 40), vx=0,
                                           vy=-rng.uniform(4, 8), life=6, layer=en))
        if f >= 10:
            fx["shake"] = (rng.choice((-1, 1)), 0)
        if f == 14:
            fx["lift"] = 0.15

    elif f < 23:  # dash with afterimages
        t = ease_in((f - 15) / 7)
        hx, rx = lerp(HERO_X, contact[0] - 52, t), lerp(RIVAL_X, contact[0] + 52, t)
        y = lerp(HOME_Y, HOME_Y - 6, t)
        for k in (1, 2, 3):
            tk = ease_in(max(0, (f - 15 - k) / 7))
            c.fighter("trail", "dash", lerp(HERO_X, contact[0] - 52, tk), y, 1, value=200 - 45 * k)
            c.fighter("trail", "dash", lerp(RIVAL_X, contact[0] + 52, tk), y, -1, value=200 - 45 * k)
        c.fighter("body", "dash", hx, y, 1)
        c.fighter("body", "dash", rx, y, -1)
        c.speed_lines(hx, y, 1, rng)
        c.speed_lines(rx, y, -1, rng)

    elif f < 27:  # clash
        k = f - 23
        c.fighter("body", "punch", contact[0] - 46, HOME_Y, 1)
        c.fighter("body", "punch", contact[0] + 46, HOME_Y, -1)
        if k == 0:
            fx["invert"] = True
            spawn(*contact, 45, "hot", speed=14, life=12, g=0.4)
        c.burst("hot", *contact, 34 - 6 * k, rng=rng)
        c.ring("trail", *contact, 18 + 30 * k, value=220, width=5)
        c.ring("blue", contact[0] - 4, contact[1], 10 + 26 * k, value=180, width=3)
        c.ring("violet", contact[0] + 4, contact[1], 8 + 24 * k, value=180, width=3)
        fx["shake"] = ((-2, 1), (2, -1), (-1, 1), (1, 0))[k]
        fx["lift"] = 0.2 if k == 1 else 0.0

    elif f < 47:  # rapid teleport exchange
        i, sub = divmod(f - 27, 4)
        if "hits" not in state:
            hrng = random.Random(SEED)
            state["hits"] = [(hrng.uniform(150, 300), hrng.uniform(80, 125)) for _ in range(5)]
        cx, cy = state["hits"][i]
        attacker = "hero" if i % 2 == 0 else "rival"
        move = ("punch", "kick")[i % 3 == 2]
        afce = 1 if attacker == "hero" else -1
        hand = POSES[move]["fA" if move == "kick" else "hA"]
        ax, ay = cx - afce * hand[0], cy - hand[1]
        dx, dy = cx + afce * 16, cy + 80
        layer = "trail" if sub == 3 else "body"
        val = 120 if sub == 3 else 255
        c.fighter(layer, move, ax, ay, afce, value=val)
        c.fighter(layer, "hit", dx, dy, -afce, value=val)
        if sub == 0:
            px, py = state["hits"][i - 1] if i else contact
            c.draw["trail"].line([(px, py), (cx, cy)], fill=170, width=10)
            c.burst("hot", cx, cy, 30, rng=rng)
            spawn(cx, cy, 20, "hot", speed=10, life=8)
            fx["lift"] = 0.18
            fx["shake"] = (rng.choice((-1, 1)), rng.choice((-1, 1)))
        elif sub == 1:
            c.ring("hot", cx, cy, 22, value=230, width=3)
            c.burst("blue" if attacker == "hero" else "violet", cx, cy, 20, value=200, rng=rng)

    elif f < 59:  # knockback, then charge beams
        t = (f - 47) / 11
        hx, rx = lerp(contact[0] - 70, HERO_X - 12, ease_out(t)), lerp(contact[0] + 70, RIVAL_X + 12, ease_out(t))
        y = lerp(HOME_Y - 20, HOME_Y, ease_out(t))
        pose = "hit" if f < 50 else "beam"
        for x, face, en in ((hx, 1, "blue"), (rx, -1, "violet")):
            if pose == "beam":
                img, P = solo("beam", x, y, face)
                c.aura(en, img, 0.6, f, rng)
                ox, oy = P["hA"][0] + face * 6, P["hA"][1] + 2
                r = 3 + 11 * (f - 50) / 8
                c.disc(en, ox, oy, r)
                c.disc("hot", ox, oy, r * 0.45)
                for _ in range(3):  # sparks pulled into the orb
                    a = rng.uniform(0, 2 * math.pi)
                    state["parts"].append(dict(x=ox + math.cos(a) * 40, y=oy + math.sin(a) * 30, vx=-math.cos(a) * 9,
                                               vy=-math.sin(a) * 7, life=4, layer=en))
            else:
                c.fighter("trail", "hit", x - face * 18, y, face, value=140)
            c.fighter("body", pose, x, y, face)
        state["beam_y"] = y

    elif f < 81:  # beam struggle
        y = HOME_Y
        k = f - 59
        _, Ph = solo("beam", HERO_X - 12, y, 1)
        _, Pr = solo("beam", RIVAL_X + 12, y, -1)
        hpx, hpy = Ph["hA"][0] + 6, Ph["hA"][1] + 2
        rpx, rpy = Pr["hA"][0] - 6, Pr["hA"][1] + 2
        mx = CWID / 2 + 22 * math.sin(max(0, k - 5) / 3.2)
        push = ease_in(min(1, max(0, (k - 13) / 8)))         # the hero surges and drives the clash home
        mx = lerp(mx, rpx - 6, push)
        if k == 13:
            fx["lift"] = 0.22
            spawn(hpx, hpy, 30, "blue", speed=12, life=10)
        ext = min(1, k / 4)
        w = 13 + 4 * math.sin(f * 1.7)
        c.beam("blue", hpx, lerp(hpx, mx, ext), hpy, w + 10 * push, 4 + 4 * push)
        c.beam("violet", rpx, lerp(rpx, mx, ext), rpy, (w + 2 * math.cos(f * 1.3)) * (1 - 0.6 * push), 4)
        for x, face, en, pw in ((HERO_X - 12, 1, "blue", 0.75 + 0.6 * push), (RIVAL_X + 12, -1, "violet", 0.75 - 0.5 * push)):
            img, _ = solo("beam", x, y, face)
            c.aura(en, img, pw, f, rng)
            c.fighter("body", "beam", x, y, face)
        if ext >= 1:
            r = 16 + 7 * abs(math.sin(f * 0.9))
            c.disc("blue", mx - 4, hpy, r + 4)
            c.disc("violet", mx + 4, hpy, r + 2)
            c.disc("hot", mx, hpy, r * 0.7)
            spawn(mx, hpy, 6, "hot", speed=12, life=7)
            c.burst("hot", mx, hpy, r * 1.8, value=200, rays=8, rng=rng)
            fx["shake"] = (rng.choice((-1, 0, 1)), rng.choice((-1, 0, 1)))
            if k % 5 == 0:
                fx["lift"] = 0.15
        state["mx"], state["my"] = mx, hpy

    elif f < F_SMOKE:  # the blast lands on the rival and throws him down
        k = f - F_EXPL
        mx, my = state.get("mx", CWID / 2), state.get("my", HOME_Y - 56)
        if k == 0:
            fx["invert"] = True
            spawn(mx, my, 60, "hot", speed=18, life=14, g=0.3, sz=3)
        r = 22 + 15 * k
        c.disc("hot", mx, my, r, value=max(40, 255 - 32 * k))
        c.ring("trail", mx, my, r + 22, value=230, width=8)
        c.ring("blue", mx, my, r + 8, value=200, width=5)
        c.ring("violet", mx, my, r + 14, value=200, width=5)
        t = k / 7
        rx = lerp(RIVAL_X + 12, DOWN_X, ease_out(t))
        ry = lerp(HOME_Y, HOME_Y + 39, t) - 34 * math.sin(math.pi * t)
        c.fighter("body", "hit", rx, ry, -1, rot=90 * ease_in(t))
        pose = "beam" if k < 4 else "stance"
        img, _ = solo(pose, HERO_X - 12, HOME_Y, 1)
        c.aura("blue", img, 0.8 - 0.07 * k, f, rng)
        c.fighter("body", pose, HERO_X - 12, HOME_Y, 1)
        fx["lift"] = 0.0 if k == 0 else max(0, 0.2 - 0.04 * k)
        fx["shake"] = (rng.choice((-2, 2)), rng.choice((-1, 1))) if k < 5 else (0, 0)
        if k == 7:
            spawn(DOWN_X, HOME_Y, 16, "trail", speed=7, life=10, g=0.3)  # dust where he lands

    elif f < F_FLIP:  # smoke clears: the winner stands, the rival stays down
        k = f - F_SMOKE
        lo = np.random.default_rng(SEED).random((ROWS // 4 + 2, COLS // 6 + 2)) * 255
        blob = np.asarray(Image.fromarray(lo.astype(np.uint8)).resize((COLS + 12, ROWS + 8), Image.BILINEAR),
                          dtype=np.float32) / 255
        blob = blob[8 - min(8, k):8 - min(8, k) + ROWS, k:k + COLS]          # drift up and sideways
        yy, xx = np.mgrid[0:ROWS, 0:COLS]
        mx, my = state.get("mx", CWID / 2) / SSX, state.get("my", HOME_Y - 56) / SSY
        fall = np.clip(1 - np.hypot((xx - mx) / 40, (yy - my) / 18), 0, 1)
        state["smoke"] = np.clip(blob * 1.6 - 0.5, 0, 1) * fall
        state["smoke_level"] = max(0.0, 0.7 - 0.09 * k)
        rival_down()
        img, _ = solo("stance", HERO_X - 12, HOME_Y, 1)
        c.aura("blue", img, max(0.15, 0.5 - 0.06 * k), f, rng)
        c.fighter("body", "stance", HERO_X - 12, HOME_Y, 1)

    elif f < F_OFF:  # backflip straight up and out of the top of the frame
        k = f - F_FLIP
        state["smoke_level"] = 0
        rival_down()
        pose, dy, dx, rot = [("crouch", 0, 0, 0), ("crouch", 4, 0, 0), ("jump", -34, -2, 0), ("tuck", -80, -6, -105),
                             ("tuck", -108, -10, -220), ("tuck", -124, -13, -325), ("jump", -205, -16, -360),
                             ("jump", -330, -18, -360)][k]
        x, y = HERO_X - 12 + dx, HOME_Y + dy
        hist = state.setdefault("flip", [])
        for age, (gp, gx, gy, gr) in enumerate(reversed(hist[-2:])):  # afterimages
            c.fighter("trail", gp, gx, gy, 1, value=130 - 50 * age, rot=gr)
        img, _ = solo(pose, x, y, 1, rot)
        c.aura("blue", img, (0.5, 1.0, 1.0)[k] if k < 3 else 0.3, f, rng)
        c.fighter("body", pose, x, y, 1, rot=rot)
        hist.append((pose, x, y, rot))
        if k == 1:  # wind-up: energy pulled in, the ground glows
            c.ring("blue", x, HOME_Y, 30, value=220, width=3)
            for _ in range(12):
                a = rng.uniform(0, 2 * math.pi)
                state["parts"].append(dict(x=x + math.cos(a) * 55, y=HOME_Y - 40 + math.sin(a) * 40,
                                           vx=-math.cos(a) * 14, vy=-math.sin(a) * 10, life=3, layer="blue"))
            fx["shake"] = (0, rng.choice((-1, 1)))
        if k == 2:  # launch: ground flare, dust, shockwave
            c.burst("hot", x, HOME_Y - 6, 46, rays=14, rng=rng)
            c.draw["hot"].line([(x - 150, HOME_Y - 2), (x + 150, HOME_Y - 2)], fill=240, width=3)
            spawn(x, HOME_Y, 40, "trail", speed=13, life=12, g=0.35)
            spawn(x, HOME_Y - 20, 26, "blue", speed=14, life=9)
            fx["lift"] = 0.22
            fx["shake"] = (2, rng.choice((-2, 2)))
            state["launch"] = (x, f)
        if "launch" in state and 1 <= f - state["launch"][1] <= 4:
            lx, j = state["launch"][0], f - state["launch"][1]
            for layer, r0, w0 in (("trail", 34, 7), ("blue", 24, 5)):
                r = r0 + 34 * j
                c.draw[layer].ellipse([lx - r, HOME_Y - r * 0.22, lx + r, HOME_Y + r * 0.22], outline=230 - 40 * j,
                                      width=max(2, w0 - j))
            hw = 150 - 35 * j
            c.draw["hot"].line([(lx - hw, HOME_Y - 2), (lx + hw, HOME_Y - 2)], fill=200 - 40 * j, width=2)
            c.draw["blue"].line([(lx, HOME_Y), (lx, max(0, y - 30))], fill=200 - 40 * j, width=max(2, 10 - 2 * j))
            fx["shake"] = ((-2, 1), (1, -1), (-1, 1), (1, 0))[j - 1]
        if k >= 2:
            for _ in range(6):  # air rushing past
                lx, ly = x + rng.uniform(-30, 30), y - 46 + rng.uniform(10, 70)
                c.draw["trail"].line([(lx, ly), (lx, ly + rng.uniform(25, 60))], fill=150, width=2)

    elif f < F_DROP:  # off screen for a second; then a glint, growing as he falls back toward the camera
        k = f - F_OFF
        rival_down()
        if k < 4:
            for _ in range(6 - k):
                lx = HERO_X - 30 + rng.uniform(-25, 25)
                c.draw["trail"].line([(lx, 0), (lx, rng.uniform(30, 110 - 20 * k))], fill=140 - 25 * k, width=2)
        if k < 9 and rng.random() < 0.8:
            state["parts"].append(dict(x=rng.uniform(40, 140), y=rng.uniform(0, 20), vx=rng.uniform(-0.6, 0.6),
                                       vy=rng.uniform(2, 4), life=12, layer="blue"))
        if k >= 9:
            g = (k - 8) / 5
            gx, gy = CWID / 2, 14 + 26 * g
            c.disc("blue", gx, gy, 3 + 12 * g)
            c.disc("hot", gx, gy, (3 + 12 * g) * 0.45)
            if k >= 11:
                c.burst("hot", gx, gy, 14 + 18 * g, value=200, rays=8, rng=rng)

    elif f < F_DASH:  # lands right in front of the camera: close-up, a beat, a quick wink, smiling all along
        k = f - F_DROP
        cy = FACE_Y + ((-220, -95, 16, 6)[k] if k < 4 else 0)
        rival_down("trail", 120)
        if k < 2:  # falling: air streaks
            for _ in range(14):
                lx = CWID / 2 + rng.uniform(-170, 170)
                ly = rng.uniform(-60, max(-40, cy - 14 * FACE_S))
                c.draw["trail"].line([(lx, ly), (lx, ly + rng.uniform(60, 150))], fill=200, width=2)
        if 2 <= k <= 4:  # impact lines bursting out from behind him
            for i in range(28):
                a = i * 2 * math.pi / 28 + rng.uniform(-0.06, 0.06)
                r0, r1 = rng.uniform(150, 200), rng.uniform(260, 360)
                c.draw["trail"].line([(CWID / 2 + math.cos(a) * r0, cy + 40 + math.sin(a) * r0 * 0.7),
                                      (CWID / 2 + math.cos(a) * r1, cy + 40 + math.sin(a) * r1 * 0.7)],
                                     fill=230 - 50 * (k - 2), width=3)
        wink = {0: 0.5, 1: 1.0, 2: 1.0, 3: 1.0, 4: 0.5}.get(f - F_WINK, 0.0)
        draw_face(c, CWID / 2, cy, FACE_S, wink)
        sil = face_silhouette(c)
        tr = np.asarray(c.layers["trail"]).copy()
        tr[np.asarray(sil) > 20] = 0                       # the face is in front of the background
        c.layers["trail"] = Image.fromarray(tr)
        c.draw["trail"] = ImageDraw.Draw(c.layers["trail"])
        c.aura("blue", sil, 1.0 if k < 7 else 0.4, f, rng, outside=True)
        if k == 2:  # touchdown
            fx["invert"] = True
            fx["shake"] = (3, 3)
            for x0 in range(0, CWID, 9):
                state["parts"].append(dict(x=x0, y=CHEI - 4, vx=rng.uniform(-8, 8), vy=-rng.uniform(3, 9), life=12,
                                           layer="trail", g=0.45, sz=3))
            spawn(CWID / 2, CHEI - 10, 40, "hot", speed=18, life=12, g=0.5)
            spawn(CWID / 2, CHEI - 30, 30, "blue", speed=16, life=10, g=0.3)
        if 3 <= k < 10:  # shake dies away; ground shockwave and a horizontal flare
            j = k - 3
            fx["shake"] = ((-3, -2), (2, 2), (-2, 1), (1, -1), (-1, 1), (1, 0), (0, 0))[j]
            if j < 5:
                for layer, r0, w0 in (("trail", 90, 8), ("blue", 70, 6)):
                    r = r0 + 75 * j
                    c.draw[layer].ellipse([CWID / 2 - r, CHEI + 4 - r * 0.25, CWID / 2 + r, CHEI + 4 + r * 0.25],
                                          outline=max(60, 230 - 40 * j), width=max(2, w0 - j))
                hw = 230 - 40 * j
                c.draw["hot"].line([(CWID / 2 - hw, CHEI - 6), (CWID / 2 + hw, CHEI - 6)], fill=230 - 40 * j,
                                   width=max(1, 4 - j))
                for sx in (-1, 1):  # flares at the ends of the streak
                    c.burst("hot", CWID / 2 + sx * hw * 0.8, CHEI - 6, 16 - 3 * j, value=210, rays=6, rng=rng)
            if j == 0:
                fx["lift"] = 0.25
                c.burst("hot", CWID / 2, CHEI - 4, 60, rays=16, rng=rng)
        if 1 <= f - F_WINK <= 4:  # a small glint at the winking eye
            c.burst("hot", CWID / 2 + 14.2 * FACE_S, cy - 2.6 * FACE_S, (7, 11, 9, 5)[f - F_WINK - 1], value=230,
                    rays=4, rng=random.Random(3))

    else:  # still smiling, he dashes off the left edge: wind-up, flash and smear, shockwaves, speed lines
        k = f - F_DASH
        ox, oy = CWID / 2, FACE_Y + 60                     # where he stood (chest height, for the blast)
        rival_down("trail", 120)

        def face_sil(x):
            t = Canvas()
            draw_face(t, x, FACE_Y, FACE_S)
            return np.asarray(face_silhouette(t))

        def add(layer, arr):
            c.layers[layer] = Image.fromarray(np.maximum(np.asarray(c.layers[layer]), arr).astype(np.uint8))
            c.draw[layer] = ImageDraw.Draw(c.layers[layer])

        if k == 0:  # wind-up: rocks back a little, energy sucked in toward him
            x = ox + 16
            draw_face(c, x, FACE_Y, FACE_S)
            c.aura("blue", Image.fromarray(face_sil(x)), 1.0, f, rng, outside=True)
            for _ in range(22):
                a = rng.uniform(0, 2 * math.pi)
                state["parts"].append(dict(x=x + math.cos(a) * 200, y=oy + math.sin(a) * 110, vx=-math.cos(a) * 40,
                                           vy=-math.sin(a) * 22, life=3, layer="blue", sz=3))
            fx["shake"] = (0, 1)
        elif k == 1:  # launch: he is already at the edge, smeared back across the screen to where he stood
            x = 40
            sil = face_sil(x).astype(np.float32)
            dist = int(ox + 16 - x)
            smear = np.zeros_like(sil)
            for d in range(0, dist, 4):
                smear = np.maximum(smear, shift(sil, 0, d) * (0.95 - 0.55 * d / dist))
            add("trail", smear)
            add("blue", smear * 0.55)
            draw_face(c, x, FACE_Y, FACE_S)
            c.burst("hot", ox, oy, 110, rays=18, rng=rng)
            spawn(ox, oy, 60, "hot", speed=22, life=10, g=0.2, sz=3)
            fx["invert"] = True
            fx["shake"] = (1, -4)
        if k >= 1:  # rubble and dust kicked up where he pushed off, blown to the left
            if k <= 3:
                for _ in range(26 - 6 * k):
                    state["parts"].append(dict(x=ox + rng.uniform(-60, 120), y=CHEI - rng.uniform(2, 30),
                                               vx=-rng.uniform(12, 30), vy=-rng.uniform(1, 6), life=rng.randint(5, 10),
                                               layer="trail", g=0.5, sz=3))
        if 2 <= k <= 7:  # he is gone: the smear decays into speed lines, rings spread from the launch point
            j = k - 2
            for _ in range(max(0, 34 - 7 * j)):
                ly = rng.uniform(0, CHEI)
                lx = rng.uniform(-60, ox + 80 - 40 * j)
                ln = rng.uniform(120, 320) * (1 - 0.15 * j)
                c.draw["trail"].line([(lx, ly), (lx + ln, ly)], fill=max(60, 240 - 40 * j), width=2 if j else 3)
            if j < 2:
                for _ in range(10 - 5 * j):
                    ly = rng.uniform(30, CHEI - 20)
                    c.draw["hot"].line([(0, ly), (rng.uniform(80, 260), ly)], fill=230, width=2)
            for layer, r0, w0 in (("trail", 70, 9), ("blue", 50, 6), ("hot", 30, 3)):
                r = r0 + 70 * j
                c.draw[layer].ellipse([ox - r, oy - r * 0.7, ox + r, oy + r * 0.7], outline=max(50, 235 - 40 * j),
                                      width=max(1, w0 - j))
            if j < 3:  # sonic boom where he broke through the left edge
                for layer, r0 in (("blue", 30), ("hot", 14)):
                    r = r0 + 45 * j
                    c.draw[layer].arc([-r * 0.45, FACE_Y + 30 - r, r * 0.45, FACE_Y + 30 + r], -90, 90,
                                      fill=230 - 50 * j, width=max(2, 7 - 2 * j))
                c.burst("hot", 0, FACE_Y + 30, 60 - 18 * j, value=230, rays=9, rng=rng)
            fx["shake"] = ((-3, 3), (2, -2), (-1, 2), (1, -1), (0, 1), (0, 0))[j]
            if j == 0:
                fx["lift"] = 0.25
        if f >= F_FADE:
            fx["fade"] = max(0.0, 1 - (f - F_FADE + 1) / (FRAMES - F_FADE))

    particles_step()
    return c, fx


def glyph_tiles():
    font = ImageFont.truetype(FONT, 10)
    tiles = []
    for g in GLYPHS:
        im = Image.new("1", (CW, CH), 0)
        d = ImageDraw.Draw(im)
        if g == "dot":
            d.point((CW // 2, CH // 2), fill=1)
        elif g == "block":
            d.rectangle([1, 2, CW - 2, CH - 2], fill=1)
        else:
            d.text((CW / 2, CH / 2), g, font=font, fill=1, anchor="mm")
        tiles.append(np.asarray(im, dtype=bool))
    return np.stack(tiles)


def shift(a, dy, dx):
    """Move a grid by (dy, dx) cells without wrapping around the edges."""
    out = np.zeros_like(a)
    h, w = a.shape
    out[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = a[max(-dy, 0):h - max(dy, 0), max(-dx, 0):w - max(dx, 0)]
    return out


def to_glyphs(cells, fx, choice, rng_np, state):
    body, blue, violet, trail, hot, hair = (cells[k] for k in ("body", "blue", "violet", "trail", "hot", "hair"))
    v = np.maximum.reduce([body, blue, violet, hot, trail * 0.55, hair])
    if "smoke" in state and state.get("smoke_level", 0) > 0:
        v = np.maximum(v, state["smoke"] * state["smoke_level"])
    if fx["fade"] < 1:
        v = v * (rng_np.random(v.shape) < fx["fade"] * 1.15) * min(1.0, fx["fade"] * 1.4)
    jitter = rng_np.normal(0, 0.06, v.shape)
    v = np.clip(v + jitter * (v > 0.05), 0, 1)
    if fx["lift"] and not fx["invert"]:
        v = np.clip(v + fx["lift"] * rng_np.random(v.shape) ** 3 * 1.6, 0, 1)
    dy, dx = fx["shake"]
    v = shift(v, dy, dx)
    blue_d = shift((blue > body) & (blue >= violet) & (blue > hot * 0.8), dy, dx)
    violet_d = shift((violet > body) & (violet > blue) & (violet > hot * 0.8), dy, dx)
    hair_d = shift((hair > 0.05) & (hair >= body) & (hair > blue) & (hair > violet) & (hair > hot * 0.8)
                   & (hair > trail * 0.55), dy, dx)

    glyph = np.full(v.shape, G["dot"])
    color = np.full(v.shape, 1)
    sets = [
        (0.07, 0.20, ["/", ".", "'", "/"], 2, 2, 2, 12),
        (0.20, 0.40, ["$", "/", ">", "$"], 3, 7, 9, 13),
        (0.40, 0.66, ["0", "1", "X", ">"], 4, 7, 9, 13),
        (0.66, 1.01, ["block", "block", "block", "0", "X", "1"], 5, 6, 8, 14),
    ]
    for lo, hi, chars, cn, cb, cv, ch in sets:
        m = (v >= lo) & (v < hi)
        idx = (choice * len(chars)).astype(int) % len(chars)
        ids = np.array([G[ch] for ch in chars])[idx]
        glyph = np.where(m, ids, glyph)
        col = np.where(blue_d, cb, np.where(violet_d, cv, np.where(hair_d, ch, cn)))
        color = np.where(m, col, color)
    # light glyphs on energy: blocks keep the strong colour, characters use the light one
    color = np.where((glyph != G["block"]) & (color == 6), 7, color)
    color = np.where((glyph != G["block"]) & (color == 8), 9, color)
    color = np.where((glyph != G["block"]) & (color == 14), 13, color)
    bg = 0
    if fx["invert"]:
        bg = 10
        color = np.where(np.isin(color, (6, 7, 8, 9, 12, 13, 14)), color, 11)
        color = np.where(glyph == G["dot"], 3, color)
    return glyph, color, bg


def main():
    rng = random.Random(SEED)
    rng_np = np.random.default_rng(SEED)
    tiles = glyph_tiles()
    choice = rng_np.random((ROWS, COLS))
    state = {"parts": []}
    pal = sum(PALETTE, ()) + (0, 0, 0) * (256 - len(PALETTE))
    frames = []
    for f in range(FRAMES):
        reroll = rng_np.random((ROWS, COLS)) < 0.3
        choice = np.where(reroll, rng_np.random((ROWS, COLS)), choice)
        canvas, fx = scene(f, rng, state)
        glyph, color, bg = to_glyphs(canvas.cells(), fx, choice, rng_np, state)
        mask = tiles[glyph]                                   # ROWS, COLS, CH, CW
        pix = np.where(mask, color[:, :, None, None], bg).astype(np.uint8)
        pix = pix.transpose(0, 2, 1, 3).reshape(ROWS * CH, COLS * CW)
        im = Image.fromarray(pix, "P")
        im.putpalette(pal)
        frames.append(im)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "duel.gif")
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=FRAME_MS, loop=0, disposal=1, optimize=False)
    print(f"wrote {os.path.normpath(out)}: {COLS * CW}x{ROWS * CH}, {FRAMES} frames, {os.path.getsize(out) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
