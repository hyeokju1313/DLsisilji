"""정책이 신호를 운영하는 모습을 GIF로 만든다(과제 안내: 강화학습은 최종 정책의 동작 영상 첨부).

예: python -m sigrl.make_gif --run runs/final8_base/ppo_s0 --scenario directional --compare formula_a1_b0.25 \
        --start-cycle 6 --cycles 8 --step 4 --out media/ppo_vs_formula.gif

그림 규칙: 차로별 대기 차량, 차로 신호(초록·노랑·빨강), 보행 녹색 횡단보도.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .agents import load_policy
from .compare import baseline, run_env_config
from .config import EnvConfig
from .controllers import FixedPlan, FormulaController, PolicyController, WebsterTOD
from .evaluate import run_episode
from .train import TEST_SEED_BASE

APP = ["N", "E", "S", "W"]
APP_KO = {"N": "북", "E": "동", "S": "남", "W": "서"}
DIR = {"N": (0, 1), "E": (-1, 0), "S": (0, -1), "W": (1, 0)}
THRU = {"N": 2, "S": 2, "E": 0, "W": 0}
LEFTP = {"N": 3, "S": 3, "E": 1, "W": 1}
PHASE_SHORT = ["P1 동서 직진", "P2 동서 좌회전", "P3 남북 직진", "P4 남북 좌회전"]
COL = {"bg": (249, 249, 249), "road": (233, 233, 233), "line": (255, 255, 255), "axis": (194, 194, 194),
       "veh": (61, 61, 61), "veh_r": (138, 138, 138), "veh_spill": (217, 72, 15), "text": (25, 25, 25), "text2": (102, 102, 102),
       "green": (10, 172, 35), "yellow": (251, 179, 21), "red": (220, 60, 61)}


def right(d):
    return (-d[1], d[0])


def font(size: int):
    for p in ("/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
              "/System/Library/Fonts/Supplemental/AppleGothic.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def schedule(greens, yellow, all_red):
    ph, st, ends = [], [], []
    for p, g in enumerate(greens):
        ph += [p] * g; st += [0] * g; ends.append(len(ph))
        ph += [p] * (yellow + all_red); st += [1] * yellow + [2] * all_red
    return ph, st, ends


def draw_junction(img: Image.Image, ox: int, oy: int, S: int, env, t: int):
    g = ImageDraw.Draw(img)
    sig = env.cfg.signal
    tr = env.trace
    C = sig.cycle
    k, tau = divmod(t, C)
    ph_l, st_l, ends = schedule(tr["greens"][min(k, len(tr["greens"]) - 1)], sig.yellow, sig.all_red)
    ph, st = ph_l[tau], st_l[tau]
    c = S / 2
    lw = S * 0.024
    med = lw * 0.5
    half = 4 * lw + med
    cw = lw * 1.3
    box = half + lw * 0.4
    stop = box + cw + 2
    P = lambda x, y: (ox + x, oy + y)
    g.rectangle([P(c - half, 0), P(c + half, S - 1)], fill=COL["road"])
    g.rectangle([P(0, c - half), P(S - 1, c + half)], fill=COL["road"])
    for a in APP:
        dd = DIR[a]; r = right(dd)
        for l in range(5):
            off = med + l * lw
            for side in (1, -1):
                x0, y0 = c - dd[0] * stop + r[0] * off * side, c - dd[1] * stop + r[1] * off * side
                x1, y1 = c - dd[0] * (S / 2) + r[0] * off * side, c - dd[1] * (S / 2) + r[1] * off * side
                g.line([P(x0, y0), P(x1, y1)], fill=COL["line"], width=1)
        g.line([P(c - dd[0] * stop, c - dd[1] * stop), P(c - dd[0] * S / 2, c - dd[1] * S / 2)], fill=COL["axis"], width=max(2, int(med)))
    ped = (["N", "S"] if ph == 0 else ["E", "W"] if ph == 2 else []) if st == 0 else []
    for a in APP:
        dd = DIR[a]; r = right(dd)
        fill = (150, 214, 160) if a in ped else COL["line"]
        n = 12
        for s in range(n):
            off = -half + (s + 0.5) * (2 * half / n)
            cx, cy = c - dd[0] * (box + cw / 2) + r[0] * off, c - dd[1] * (box + cw / 2) + r[1] * off
            w = cw * 0.8 if dd[0] != 0 else (2 * half / n) * 0.55
            h = (2 * half / n) * 0.55 if dd[0] != 0 else cw * 0.8
            g.rectangle([P(cx - w / 2, cy - h / 2), P(cx + w / 2, cy + h / 2)], fill=fill)
    vl, vw, gap = lw * 0.95, lw * 0.62, lw * 1.18
    max_show = int((S / 2 - stop - lw) // gap)
    q = tr["q"][t]
    h4 = tr["h4"][t]
    s2 = tr["s2"][t] if tr.get("s2") else None  # 2차로에서 기다리는 넘친 좌회전 차량 위치(비트)
    f_small = font(max(10, int(lw * 1.0)))
    for ai, a in enumerate(APP):
        dd = DIR[a]; r = right(dd)
        over = 0
        for l in range(1, 5):
            n = q[ai * 4 + l - 1]
            off = med + (l - 0.5) * lw
            head_right = l == 4 and (h4 >> ai) & 1
            for j in range(min(n, max_show)):
                dist = stop + lw * 0.2 + j * gap + vl / 2
                x, y = c - dd[0] * dist + r[0] * off, c - dd[1] * dist + r[1] * off
                w, h = (vl, vw) if dd[0] != 0 else (vw, vl)
                spilled = l == 2 and s2 is not None and j < 32 and (s2[ai] >> j) & 1
                fill = COL["veh_spill"] if spilled else COL["veh_r"] if (j == 0 and head_right) else COL["veh"]
                g.rounded_rectangle([P(x - w / 2, y - h / 2), P(x + w / 2, y + h / 2)], radius=2, fill=fill)
            over += max(0, n - max_show)
            lp = LEFTP[a] if l == 1 else THRU[a]
            col = (COL["green"] if st == 0 else COL["yellow"]) if (st != 2 and ph == lp) else COL["red"]
            sx, sy = c - dd[0] * (stop - lw * 0.1) + r[0] * off, c - dd[1] * (stop - lw * 0.1) + r[1] * off
            rr = lw * 0.25
            g.ellipse([P(sx - rr, sy - rr), P(sx + rr, sy + rr)], fill=col)
        edge, side = S / 2 - lw * 1.6, half + lw * 2.2
        lx, ly = c - dd[0] * edge - r[0] * side, c - dd[1] * edge - r[1] * side
        g.text(P(lx, ly), APP_KO[a] + "쪽", fill=COL["text2"], font=f_small, anchor="mm")
        if over:
            g.text(P(c - dd[0] * edge + r[0] * side, c - dd[1] * edge + r[1] * side), f"+{over}대", fill=COL["text"], font=f_small, anchor="mm")
    return ph, st, (ends[ph] - tau if st == 0 else 0), k


def render(envs: list, names: list[str], t: int, S: int = 440) -> Image.Image:
    pad, head = 16, 92
    W = pad + len(envs) * (S + pad)
    img = Image.new("RGB", (W, S + head + pad), COL["bg"])
    g = ImageDraw.Draw(img)
    f_title, f_text = font(17), font(13)
    for i, (env, name) in enumerate(zip(envs, names)):
        ox = pad + i * (S + pad)
        ph, st, remain, k = draw_junction(img, ox, head, S, env, t)
        q = env.trace["q"]
        wait = sum(sum(row) for row in q[: t + 1])
        arrived = sum(env.trace["arr"][: t + 1])
        greens = env.trace["greens"][min(k, len(env.trace["greens"]) - 1)]
        state = f"녹색 {remain}초 남음" if st == 0 else ("황색" if st == 1 else "전적색")
        g.text((ox, 10), name, fill=COL["text"], font=f_title)
        g.text((ox, 34), f"{k + 1}번째 주기 · {PHASE_SHORT[ph]} {state}", fill=COL["text2"], font=f_text)
        g.text((ox, 54), f"이번 주기 배분 {'/'.join(map(str, greens))}초 · 대기 {sum(q[t])}대 · 지금까지 평균 대기 {wait / max(arrived, 1):.1f}초",
               fill=COL["text2"], font=f_text)
    m, s = divmod(t, 60)
    g.text((W - pad, 10), f"{m}분 {s:02d}초", fill=COL["text2"], font=f_text, anchor="ra")
    return img


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="학습 실행 폴더(model_best.pt, config.json)")
    ap.add_argument("--scenario", default="surge")
    ap.add_argument("--seed-index", type=int, default=0)
    ap.add_argument("--compare", default="formula", help="formula, fixed, tod, none 또는 계수·측정을 바꾼 산식 이름(compare.baseline)")
    ap.add_argument("--compare-label", default=None)
    ap.add_argument("--start-cycle", type=int, default=6)
    ap.add_argument("--cycles", type=int, default=8)
    ap.add_argument("--step", type=int, default=4, help="프레임 사이 시뮬레이션 초")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--label", default="PPO")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    run = Path(args.run)
    seed = TEST_SEED_BASE + args.seed_index
    rc = run_env_config(run)
    # 비교 제어기는 학습 실행과 같은 교통 조건(신호, 흐름·좌회전 차로 길이, 수요)으로 돌린다
    cfg = EnvConfig(signal=rc.signal, flow=rc.flow, demand=rc.demand, n_cycles=rc.n_cycles)
    _, env_rl = run_episode(PolicyController(load_policy(run / "model_best.pt"), args.label), seed, args.scenario,
                            run_env_config(run), record=True)
    envs, names = [env_rl], [f"{args.label} ({run.name})"]
    if args.compare != "none":
        make = {"fixed": FixedPlan, "tod": WebsterTOD}.get(args.compare) or baseline(args.compare)
        label = args.compare_label or {"formula": "산식(기술설계서 6장)", "fixed": "현행 계획(고정)",
                                       "tod": "시간대별 고정"}.get(args.compare, args.compare)
        _, env_b = run_episode(make(), seed, args.scenario, cfg, record=True)
        envs, names = [env_b, env_rl], [label, names[0]]
    C = cfg.signal.cycle
    t0, t1 = args.start_cycle * C, min((args.start_cycle + args.cycles) * C, len(env_rl.trace["q"]))
    frames = [render(envs, names, t) for t in range(t0, t1, args.step)]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(1000 / args.fps), loop=0, optimize=True)
    print(f"wrote {out} ({len(frames)} frames, {out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
