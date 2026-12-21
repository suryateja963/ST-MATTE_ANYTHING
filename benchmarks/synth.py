"""
Synthetic video-matting test shots with an exact alpha.

Every shot is built from layers whose alpha we draw ourselves, then composited:
    plate = foreground_premultiplied + background * (1 - alpha)
so the alpha is the truth by construction. Nothing here uses private footage.
Hair, flyaways, motion blur, a sheer cape, a glass-like sphere, grain and JPEG damage are all drawn here.
The figure is a stylised person (head, hair, shoulders), not a photograph: results on it say how well a
pipeline keeps thin structures and soft edges, not how it does on real people.

Content is drawn in units of the picture height, so the same shot exists at any resolution.
"""
import math
import numpy as np
import cv2

SS = 2  # draw at 2x and average down, so every edge has exact partial alpha


def _bg(h, w, rng, kind):
    low = cv2.resize(rng.random((9, 16, 3)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    tex = cv2.resize(rng.random((h // 6 + 2, w // 6 + 2)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    fine = cv2.resize(rng.random((h // 2 + 2, w // 2 + 2)).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    amp = {"mid": 0.18, "dark": 0.05, "busy": 0.45}[kind]
    base = {"mid": 0.25 + 0.5 * low, "dark": 0.02 + 0.10 * low, "busy": 0.15 + 0.7 * low}[kind]
    bg = base + (tex[..., None] - 0.5) * amp + (fine[..., None] - 0.5) * amp * 0.5
    if kind == "busy":
        x = np.linspace(0, 40 * math.pi, w, dtype=np.float32)
        bg += 0.12 * np.sin(x)[None, :, None]
    return np.clip(bg, 0, 1).astype(np.float32)


def _layer_to_float(canvas_bgr, canvas_a, size):
    """Supersampled uint8 drawing -> premultiplied float colour + alpha at output size."""
    a = canvas_a.astype(np.float32) / 255.0
    pm = canvas_bgr.astype(np.float32) / 255.0 * a[..., None]
    pm = cv2.resize(pm, size, interpolation=cv2.INTER_AREA)
    a = cv2.resize(a, size, interpolation=cv2.INTER_AREA)
    return pm, a


def _over(top_pm, top_a, bot_pm, bot_a):
    return top_pm + bot_pm * (1 - top_a)[..., None], top_a + bot_a * (1 - top_a)


class Figure:
    """One stylised person. Static parts are drawn once; hair is redrawn every frame so it sways."""

    def __init__(self, H, W, seed, cx=0.5, dark_clothes=False, sheer_cape=False, glass_sphere=False, hair_count=2500, hair_light=False, shirt=None):
        self.H, self.W, self.seed = H, W, seed
        self.cx = cx
        self.hair_count = hair_count
        self.hair_light = hair_light
        self.rng = np.random.default_rng(seed)
        self.dark = dark_clothes
        s = SS
        Hs, Ws = H * s, W * s
        ccx = int(cx * W * s)
        body_c = np.zeros((Hs, Ws, 3), np.uint8)
        body_a = np.zeros((Hs, Ws), np.uint8)
        def P(x, y): return (int(ccx + x * H * s), int(y * H * s))
        def draw(poly_or_ellipse, color, alpha=255):
            kind, data = poly_or_ellipse
            if kind == "poly":
                cv2.fillPoly(body_c, [np.array([P(*p) for p in data], np.int32)], color, cv2.LINE_AA)
                cv2.fillPoly(body_a, [np.array([P(*p) for p in data], np.int32)], alpha, cv2.LINE_AA)
            else:
                (x, y), (rx, ry) = data
                cv2.ellipse(body_c, P(x, y), (int(rx * H * s), int(ry * H * s)), 0, 0, 360, color, -1, cv2.LINE_AA)
                cv2.ellipse(body_a, P(x, y), (int(rx * H * s), int(ry * H * s)), 0, 0, 360, alpha, -1, cv2.LINE_AA)
        shirt = shirt or ((25, 22, 20) if dark_clothes else (60, 90, 160))
        torso = [(-0.36, 1.0), (-0.34, 0.75), (-0.28, 0.64), (-0.12, 0.58), (0.12, 0.58), (0.28, 0.64), (0.34, 0.75), (0.36, 1.0)]
        draw(("poly", torso), shirt)
        # cloth stripes (inside the body only: drawn on colour where alpha is already set)
        stripe = np.zeros_like(body_a)
        for i in range(0, 40):
            y = 0.62 + i * 0.012
            cv2.line(stripe, P(-0.4, y), P(0.4, y + 0.02), 255, max(1, int(0.003 * H * s)), cv2.LINE_AA)
        mask = (stripe > 0) & (body_a > 200)
        body_c[mask] = (np.array(shirt) * 0.7).astype(np.uint8)
        draw(("poly", [(-0.05, 0.50), (-0.05, 0.62), (0.05, 0.62), (0.05, 0.50)]), (120, 150, 200))   # neck
        draw(("ellipse", ((0.0, 0.36), (0.105, 0.135))), (130, 165, 215))                              # head
        cv2.ellipse(body_c, P(-0.035, 0.36), (int(0.012 * H * s),) * 2, 0, 0, 360, (30, 30, 30), -1, cv2.LINE_AA)   # eyes
        cv2.ellipse(body_c, P(0.035, 0.36), (int(0.012 * H * s),) * 2, 0, 0, 360, (30, 30, 30), -1, cv2.LINE_AA)
        # glasses: thin frame, temples reach past the head outline
        for ex in (-0.05, 0.05):
            cv2.ellipse(body_c, P(ex, 0.365), (int(0.038 * H * s), int(0.03 * H * s)), 0, 0, 360, (15, 15, 15), max(1, int(0.003 * H * s)), cv2.LINE_AA)
            cv2.ellipse(body_a, P(ex, 0.365), (int(0.038 * H * s), int(0.03 * H * s)), 0, 0, 360, 255, max(1, int(0.003 * H * s)), cv2.LINE_AA)
        for sgn in (-1, 1):
            cv2.line(body_c, P(sgn * 0.088, 0.36), P(sgn * 0.14, 0.33), (15, 15, 15), max(1, int(0.003 * H * s)), cv2.LINE_AA)
            cv2.line(body_a, P(sgn * 0.088, 0.36), P(sgn * 0.14, 0.33), 255, max(1, int(0.003 * H * s)), cv2.LINE_AA)
        pm, a = _layer_to_float(body_c, body_a, (W, H))
        # sheer cape: a veil with a fine mesh, alpha about 0.3, hanging past the right shoulder
        if sheer_cape:
            cape_c = np.zeros((Hs, Ws, 3), np.uint8); cape_a = np.zeros((Hs, Ws), np.uint8)
            poly = np.array([P(0.2, 0.60), P(0.62, 0.75), P(0.66, 1.0), P(0.2, 1.0)], np.int32)
            cv2.fillPoly(cape_c, [poly], (230, 215, 200), cv2.LINE_AA)
            cv2.fillPoly(cape_a, [poly], 80, cv2.LINE_AA)
            step = max(3, int(0.006 * H * s))
            for k in range(0, Ws, step):
                cv2.line(cape_a, (k, 0), (k, Hs), 0, 1)
            cape_a[(np.arange(Hs) % step) == 0, :] = 0
            cape_a = cv2.GaussianBlur(cape_a, (0, 0), 0.6 * s)
            cp, ca = _layer_to_float(cape_c, cape_a, (W, H))
            pm, a = _over(pm, a, cp, ca)
        # glass-like sphere: nearly clear inside, brighter rim and a highlight
        if glass_sphere:
            gc = np.zeros((Hs, Ws, 3), np.uint8); ga = np.zeros((Hs, Ws), np.uint8)
            c = P(-0.52, 0.80); r = int(0.11 * H * s)
            cv2.circle(gc, c, r, (255, 250, 245), -1, cv2.LINE_AA); cv2.circle(ga, c, r, 28, -1, cv2.LINE_AA)
            cv2.circle(gc, c, r, (255, 255, 255), max(2, int(0.006 * H * s)), cv2.LINE_AA); cv2.circle(ga, c, r, 150, max(2, int(0.006 * H * s)), cv2.LINE_AA)
            cv2.ellipse(gc, (c[0] - r // 3, c[1] - r // 3), (r // 5, r // 8), -35, 0, 360, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.ellipse(ga, (c[0] - r // 3, c[1] - r // 3), (r // 5, r // 8), -35, 0, 360, 200, -1, cv2.LINE_AA)
            gp, gaa = _layer_to_float(gc, ga, (W, H))
            pm, a = _over(gp, gaa, pm, a)
        self.pm, self.a = pm.astype(np.float32), a.astype(np.float32)
        # hair strand roots: along the upper half of the head outline
        n = hair_count
        ang = self.rng.uniform(math.radians(-10), math.radians(190), n)           # 0 deg = right ear, 90 = top
        self.root = np.stack([0.0 + 0.100 * np.cos(ang), 0.36 - 0.130 * np.sin(ang)], 1)
        self.dirn = np.stack([np.cos(ang), -np.sin(ang)], 1)
        self.length = self.rng.uniform(0.06, 0.22, n)
        self.width = self.rng.uniform(0.0007, 0.0016, n)
        self.alpha = self.rng.uniform(0.45, 1.0, n)
        self.curl = self.rng.normal(0, 1, n)
        self.phase = self.rng.uniform(0, 2 * math.pi, n)
        fly = int(n * 0.12)                                                      # long, thin, faint flyaways
        self.length[:fly] *= 1.6; self.width[:fly] = 0.0005; self.alpha[:fly] = self.rng.uniform(0.2, 0.55, fly)
        base = np.array([20, 28, 45]) if not hair_light else np.array([120, 170, 215])
        self.color = np.clip(base + self.rng.normal(0, 8, (n, 3)), 0, 255).astype(np.uint8)

    def hair(self, t):
        """Hair layer for time t (frames): premultiplied colour and alpha at output size, drawn in a crop around the head."""
        H, W, s = self.H, self.W, SS
        x0 = int((self.cx - 0.40 * H / W) * W); x1 = int((self.cx + 0.40 * H / W) * W)
        x0, x1 = max(0, x0), min(W, x1)
        y0, y1 = int(0.0 * H), int(0.80 * H)
        cw, ch = x1 - x0, y1 - y0
        c = np.zeros((ch * s, cw * s, 3), np.uint8); al = np.zeros((ch * s, cw * s), np.uint8)
        ccx = self.cx * W - x0
        for i in range(self.hair_count):
            sway = 0.012 * math.sin(0.35 * t + self.phase[i])
            p0 = self.root[i]
            d = self.dirn[i]
            nrm = np.array([-d[1], d[0]])
            pts = []
            for u in np.linspace(0, 1, 7):
                # strands leave the head outward, then fall down under gravity, with some curl and sway
                x = p0[0] + d[0] * self.length[i] * u * 0.7 + nrm[0] * self.curl[i] * 0.02 * u + sway * u
                y = p0[1] + d[1] * self.length[i] * u * 0.7 + 0.55 * self.length[i] * u * u
                pts.append((int((ccx + x * H) * s), int((y * H - y0) * s)))
            col = tuple(int(v) for v in self.color[i])
            # a strand is drawn into a small throw-away patch, so partly transparent strands blend instead of overwrite
            th = max(1, int(round(self.width[i] * H * s)))
            arr = np.array(pts, np.int32)
            px0 = max(0, arr[:, 0].min() - th - 2); px1 = min(al.shape[1], arr[:, 0].max() + th + 3)
            py0 = max(0, arr[:, 1].min() - th - 2); py1 = min(al.shape[0], arr[:, 1].max() + th + 3)
            if px1 <= px0 or py1 <= py0:
                continue
            tmp = np.zeros((py1 - py0, px1 - px0), np.uint8)
            cv2.polylines(tmp, [arr - np.array([px0, py0], np.int32)], False, int(self.alpha[i] * 255), th, cv2.LINE_AA)
            sub = al[py0:py1, px0:px1]
            m = tmp > sub
            sub[m] = tmp[m]
            c[py0:py1, px0:px1][m] = col
        pm, a = _layer_to_float(c, al, (cw, ch))
        full_pm = np.zeros((H, W, 3), np.float32); full_a = np.zeros((H, W), np.float32)
        full_pm[y0:y1, x0:x1] = pm; full_a[y0:y1, x0:x1] = a
        return full_pm, full_a

    def frame(self, t):
        hp, ha = self.hair(t)
        return _over(hp, ha, self.pm, self.a)      # hair in front of the head and shoulders


def _pose(H, W, cx, dx, dy, rot_deg):
    m = cv2.getRotationMatrix2D((cx * W, 0.95 * H), rot_deg, 1.0)
    m[0, 2] += dx * W; m[1, 2] += dy * H
    return m


def _warp(pm, a, m, size):
    stack = np.concatenate([pm, a[..., None]], 2)
    out = cv2.warpAffine(stack, m, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return out[..., :3], out[..., 3]


CASES = {
    # name: dict(frames, people, background, motion, extras)
    "hair":          dict(desc="dense hair and flyaway strands, slow sway", bg="mid"),
    "hair_light":    dict(desc="hair against a bright busy background", bg="busy", hair_light=True),
    "motion_blur":   dict(desc="fast sideways movement, motion blur (8 sub-frames)", bg="mid", move=0.10, blur=8),
    "defocus":       dict(desc="defocused person (soft edges)", bg="mid", defocus=0.006),
    "sheer":         dict(desc="semi-transparent cape with a fine mesh", bg="mid", sheer=True),
    "glass":         dict(desc="glass-like sphere (nearly clear, bright rim)", bg="busy", glass=True),
    "dark_on_dark":  dict(desc="dark clothes and hair on a dark background", bg="dark", dark=True),
    "grain_jpeg":    dict(desc="film grain and heavy JPEG damage", bg="mid", grain=0.03, jpeg=45),
    "overlap":       dict(desc="two people crossing, the nearer one hides the other", bg="mid", two=True),
    "reenter":       dict(desc="person leaves the frame and comes back", bg="mid", leave=True),
}


def make_shot(case, H, W, n_frames=24, seed=1):
    """Return dict: plate (list of uint8 BGR), alpha {person: list of float32}, first-frame masks."""
    cfg = CASES[case]
    rng = np.random.default_rng(seed)
    bg = _bg(H, W, rng, cfg["bg"])
    figs = [Figure(H, W, seed + 11, cx=0.5, dark_clothes=cfg.get("dark", False), sheer_cape=cfg.get("sheer", False),
                   glass_sphere=cfg.get("glass", False), hair_light=cfg.get("hair_light", False))]
    names = ["A"]
    if cfg.get("two"):
        figs[0].cx = 0.32
        figs = [Figure(H, W, seed + 11, cx=0.32), Figure(H, W, seed + 29, cx=0.68, hair_light=True, shirt=(70, 150, 70))]
        names = ["A", "B"]
    plates, alphas = [], {n: [] for n in names}
    K = cfg.get("blur", 1)
    for f in range(n_frames):
        u = f / max(1, n_frames - 1)
        comp_pm = np.zeros((H, W, 3), np.float32); comp_a = np.zeros((H, W), np.float32)
        layers = []
        for i, fig in enumerate(figs):
            subs = []
            base_pm, base_a = fig.frame(f)
            for k in range(K):
                tt = f + (k / K - 0.5) * (1.0 if K > 1 else 0.0)
                uu = tt / max(1, n_frames - 1)
                move = cfg.get("move", 0.0)
                dx = move * math.sin(2 * math.pi * uu) + 0.012 * math.sin(2 * math.pi * uu * 1.5)
                dy = 0.006 * math.sin(2 * math.pi * uu * 2)
                rot = 2.5 * math.sin(2 * math.pi * uu * 0.8)
                if cfg.get("two"):
                    dx = (0.36 if i == 0 else -0.36) * math.sin(math.pi * uu) * 0.95   # they walk towards each other and cross
                    dy = 0.0 if i == 0 else 0.01
                    rot = 0.0
                if cfg.get("leave"):
                    dx = 0.75 * math.sin(math.pi * uu) ** 2 * 1.0 if 0.18 < uu < 0.82 else 0.0
                    dx = 0.85 * max(0.0, math.sin(math.pi * (uu - 0.15) / 0.7)) if 0.15 < uu < 0.85 else 0.0
                pm, a = _warp(base_pm, base_a, _pose(H, W, fig.cx, dx, dy, rot), (W, H))
                subs.append((pm, a))
            pm = sum(s[0] for s in subs) / K; a = sum(s[1] for s in subs) / K
            if cfg.get("defocus"):
                sg = cfg["defocus"] * H
                pm = cv2.GaussianBlur(pm, (0, 0), sg); a = cv2.GaussianBlur(a, (0, 0), sg)
            layers.append((pm, a))
        # composite back to front (figure 0 is behind; the last one is nearest)
        vis = []
        for i, (pm, a) in enumerate(layers):
            front = np.ones((H, W), np.float32)
            for j in range(i + 1, len(layers)):
                front *= (1 - layers[j][1])
            vis.append(a * front)
            comp_pm, comp_a = _over(pm, a, comp_pm, comp_a) if False else (pm + comp_pm * (1 - a)[..., None], a + comp_a * (1 - a))
        # comp built in back-to-front order above only if layers are listed back to front: they are
        plate = comp_pm + bg * (1 - comp_a)[..., None]
        if cfg.get("grain"):
            plate = plate + rng.normal(0, cfg["grain"], plate.shape).astype(np.float32)
        plate8 = (np.clip(plate, 0, 1) * 255 + 0.5).astype(np.uint8)
        if cfg.get("jpeg"):
            ok, enc = cv2.imencode(".jpg", plate8, [cv2.IMWRITE_JPEG_QUALITY, cfg["jpeg"]])
            plate8 = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        plates.append(plate8)
        for n, v in zip(names, vis):
            alphas[n].append(v.astype(np.float32))
    thr = 0.05 if (cfg.get("sheer") or cfg.get("glass")) else 0.5      # an artist's mask includes the sheer parts
    masks = {n: alphas[n][0] > thr for n in names}
    return {"plates": plates, "alpha": alphas, "masks": masks, "names": names}
