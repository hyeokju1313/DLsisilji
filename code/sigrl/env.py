"""4방면 교차로 신호 시뮬레이터와 강화학습 환경.

모형(점 대기열, 1초 격자)
- 차로마다 선착순 대기열이 하나 있다. 차량은 도착한 초에 대기열 맨 뒤에 붙는다(주행 시간은 모형에 없다).
- 좌회전은 1차로, 우회전은 4차로에 선다. 직진은 2·3·4차로 중 대기열이 가장 짧은 차로에 선다.
- 녹색이 켜지면 출발 손실시간 뒤부터 포화 차두시간마다 맨 앞 차량이 빠진다. 4차로의 우회전 차량은
  보행자와 엇갈려 더 느리게 빠지고 그동안 뒤의 직진 차량도 기다린다(공용 차로).
- 적색일 때 4차로 맨 앞이 우회전 차량이면 일정 시간 멈춘 뒤 빠질 수 있다(적색 우회전). 가까운 횡단보도에
  보행 녹색이 켜진 현시에는 하지 않는다.
- 대기 = 초마다 대기열에 남은 차량 수의 합(차량 x 초). 주기가 끝날 때 남은 차량도 그때까지 기다린 시간이 들어간다.

강화학습 인터페이스는 Gymnasium과 같다: reset(seed, options) -> (obs, info),
step(action) -> (obs, reward, terminated, truncated, info). 한 step은 한 주기(160초)다.

MDP(보고서 2.3절)
- 상태(관측, _observe): 차로 16개마다 직전 주기 도착, 녹색 끝 잔류, 주기 끝 대기, 도착 지수평균(64)
  + 현시 4개의 현행 대비 녹색 편차(4) + 산식 제안(다음 녹색과 목표 녹색, 8) = 76차원(최종 모델)
- 행동(actions, action_mask): 0 = 그대로, 나머지 24개 = 현시 i에서 j로 2초 또는 5초 옮기기.
  최종 모델은 산식이 낸 다음 주기 녹색에서 옮긴다(residual). 범위를 벗어나는 행동은 가린다.
- 보상(step_greens): -(그 주기 동안 대기 차량 x 초) / 10,000
- 종료: 25주기가 지나면 시간 제한으로 끝난다(truncated). 주기, 황색, 전적색, 녹색 합 140초는 바뀌지 않는다.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from .config import (
    APPROACHES,
    LANE_PHASE,
    LANES_PER_APPROACH,
    N_LANES,
    PHASE_LANE_IDX,
    RTOR_BLOCK_PHASE,
    LANE_LABELS,
    EnvConfig,
)
from .demand import generate_arrivals, random_rates, scenario_rates
from .green_split import EngineConfig, GreenSplitController, MovementMeasure

GREEN, YELLOW, ALL_RED = 0, 1, 2
_LANE_IDS = LANE_LABELS  # 산식 엔진의 이동류 id(차로 하나 = 이동류 하나)


def cycle_schedule(greens, yellow: int, all_red: int):
    """한 주기의 초별 (현시, 등화)와 현시별 녹색 시작·끝(끝은 포함하지 않음)."""
    phase_of: list[int] = []
    state_of: list[int] = []
    starts, ends = [], []
    for p, g in enumerate(greens):
        starts.append(len(phase_of))
        phase_of += [p] * g
        state_of += [GREEN] * g
        ends.append(len(phase_of))
        phase_of += [p] * (yellow + all_red)
        state_of += [YELLOW] * yellow + [ALL_RED] * all_red
    return phase_of, state_of, starts, ends


class _Lane:
    __slots__ = ("q", "ready", "last_dep")

    def __init__(self):
        self.q: deque = deque()  # (도착 시각, 우회전 여부)
        self.ready = 0.0  # 다음 차량이 빠질 수 있는 가장 이른 시각
        self.last_dep = -10**9  # 마지막으로 차량이 빠진 시각


class SignalEnv:
    """한 step = 한 주기. 행동은 현시 사이로 녹색 몇 초를 옮기는 것(또는 그대로 두기)."""

    def __init__(self, cfg: EnvConfig | None = None, record: bool = False):
        self.cfg = cfg or EnvConfig()
        sig = self.cfg.signal
        if sum(sig.plan) != sig.total_green:
            raise ValueError(f"현행 계획 합 {sum(sig.plan)}이 녹색 합 {sig.total_green}과 다릅니다")
        self.n_phases = sig.n_phases
        self.bounds = sig.bounds()
        for p, (lo, hi) in enumerate(self.bounds):
            if not lo <= sig.plan[p] <= hi:
                raise ValueError(f"현시 {p}의 계획 {sig.plan[p]}초가 범위 {lo}~{hi} 밖입니다")
        if self.cfg.hint_spill_mode not in ("lane", "move", "est"):
            raise ValueError(f"hint_spill_mode는 lane, move, est 가운데 하나입니다: {self.cfg.hint_spill_mode}")
        if self.cfg.action_mode == "residual" and not self.cfg.obs_hint:
            raise ValueError("residual 행동은 산식 제안값을 관측에 넣어야 합니다(obs_hint=True)")
        if self.cfg.action_mode in ("move", "residual"):
            # 행동 0 = 그대로, 나머지 = (주는 현시 i, 받는 현시 j, 옮기는 초 s)
            # move는 현재 녹색에서, residual은 산식이 낸 다음 주기 녹색에서 옮긴다(행동 0 = 산식 그대로)
            self.actions: list = [None] + [
                (i, j, s) for s in self.cfg.action_steps for i in range(self.n_phases) for j in range(self.n_phases) if i != j
            ]
        elif self.cfg.action_mode == "target":
            # 행동 0 = 현행 계획, 나머지 = 계획 대비 편차(합 0). 허용 폭 B 안에서 target_step초 단위
            import itertools
            st, B = self.cfg.target_step, sig.max_change
            grid = list(range(-(B // st) * st, B + 1, st))
            devs = [d for d in itertools.product(grid, repeat=self.n_phases) if sum(d) == 0]
            devs.sort(key=lambda d: (any(d), d))
            self.actions = [("target", d) for d in devs]
        else:
            raise ValueError(f"모르는 행동 방식: {self.cfg.action_mode}")
        self.n_actions = len(self.actions)
        self.obs_dim = (4 if self.cfg.obs_ema else 3) * N_LANES + self.n_phases + (2 * self.n_phases if self.cfg.obs_hint else 0)
        self.record = record
        f = self.cfg.flow
        self._h = f.sat_headway
        self._h_right = f.sat_headway / f.right_factor
        self._lane4 = [a * LANES_PER_APPROACH + 3 for a in range(len(APPROACHES))]
        self._bay = int(f.left_bay)
        self._rtor_block = [RTOR_BLOCK_PHASE[a] for a in APPROACHES]
        self.k = 0
        self.t = 0

    # ------------------------------------------------------------------ 행동
    def base_greens(self) -> tuple[int, ...]:
        """행동이 옮기기 시작하는 녹색. move는 지금 녹색, residual은 산식이 낸 다음 주기 녹색."""
        return self.hint_next if self.cfg.action_mode == "residual" else self.greens

    def action_to_greens(self, action: int, greens=None) -> tuple[int, ...]:
        g = list(self.base_greens() if greens is None else greens)
        act = self.actions[int(action)]
        if act is None:
            return tuple(g)
        if act[0] == "target":
            return tuple(p + d for p, d in zip(self.cfg.signal.plan, act[1]))
        i, j, s = act
        g[i] -= s
        g[j] += s
        return tuple(g)

    def action_mask(self, greens=None) -> np.ndarray:
        """범위(최소·보행·최대 녹색, 현행 대비 허용 폭)를 지키는 행동만 True."""
        g = self.base_greens() if greens is None else greens
        mask = np.zeros(self.n_actions, dtype=bool)
        mask[0] = True
        for a, act in enumerate(self.actions[1:], start=1):
            if act[0] == "target":
                mask[a] = all(lo <= p + d <= hi for p, d, (lo, hi) in zip(self.cfg.signal.plan, act[1], self.bounds))
                continue
            i, j, s = act
            mask[a] = g[i] - s >= self.bounds[i][0] and g[j] + s <= self.bounds[j][1]
        return mask

    def check_greens(self, greens, within_bounds: bool = False) -> None:
        sig = self.cfg.signal
        if len(greens) != self.n_phases or sum(greens) != sig.total_green:
            raise ValueError(f"녹색 합이 {sig.total_green}초가 아닙니다: {greens}")
        for p, g in enumerate(greens):
            lo = max(sig.min_green[p], sig.ped_min_green[p])
            hi = sig.max_green[p]
            if within_bounds:
                lo, hi = self.bounds[p]
            if not lo <= g <= hi:
                raise ValueError(f"현시 {p} 녹색 {g}초가 범위 {lo}~{hi} 밖입니다")

    # ------------------------------------------------------------------ 에피소드
    def reset(self, seed: int | None = None, options: dict | None = None):
        options = options or {}
        cfg = self.cfg
        self.scenario = options.get("scenario", "random")
        demand_ss, noise_ss = np.random.SeedSequence(seed).spawn(2)
        drng = np.random.default_rng(demand_ss)
        if "rates" in options:
            rates = np.asarray(options["rates"], dtype=float)
        elif self.scenario == "random":
            rates = random_rates(cfg.demand, cfg.n_cycles, drng)
        else:
            rates = scenario_rates(self.scenario, cfg.demand, cfg.n_cycles, drng)
        self.rates = rates
        self.mean_rates = rates.mean(axis=0)
        self.arrivals = generate_arrivals(rates, cfg.signal.cycle, drng)
        self.noise_rng = np.random.default_rng(noise_ss)
        self.lanes = [_Lane() for _ in range(N_LANES)]
        self.t = 0
        self.k = 0
        self.greens = tuple(cfg.signal.plan)
        self.ema_arr = None
        self.hint_next = self.hint_target = None
        if cfg.obs_hint:
            # 산식 엔진(기술설계서 6장)을 환경 안에서 같이 돌려 제안값을 관측으로 준다
            from .controllers import formula_phases
            beta = cfg.ema_beta if cfg.hint_beta is None else cfg.hint_beta
            ec = EngineConfig(startup_loss=cfg.flow.startup_loss, alpha=cfg.hint_alpha, beta=beta,
                              max_change=cfg.signal.max_change)
            self._hint_engine = GreenSplitController(formula_phases(cfg.signal, cfg.flow), ec)
        self.ep = {
            "wait": 0.0, "arrived": 0, "departed": 0, "max_queue": 0, "delay_sum": 0,
            "wait_app": np.zeros(len(APPROACHES)), "arr_app": np.zeros(len(APPROACHES)),
            "residual_lane_cycles": 0, "lane_cycles": 0, "greens": [], "spilled": 0, "blocked_sec": 0,
        }
        self._spill_n = [0] * len(APPROACHES)  # 2차로에서 좌회전 차로를 기다리는 차량 수(방면별)
        self.trace = {"q": [], "sig": [], "dep": [], "h4": [], "arr": [], "greens": [], "cycle_wait": [], "s2": []} if self.record else None
        stats = self._run_cycle(self.greens)
        obs = self._observe(stats)
        return obs, self._info(stats)

    def step(self, action: int):
        if not self.action_mask()[int(action)]:
            raise ValueError(f"허용되지 않는 행동 {action}: {self.actions[int(action)]}, 현재 {self.greens}")
        return self.step_greens(self.action_to_greens(action))

    def step_greens(self, greens):
        if self.k >= self.cfg.n_cycles:
            raise RuntimeError("에피소드가 끝났습니다. reset()을 먼저 부르세요")
        greens = tuple(int(g) for g in greens)
        self.check_greens(greens)
        moved = sum(abs(a - b) for a, b in zip(greens, self.greens)) / 2
        self.greens = greens
        stats = self._run_cycle(greens)
        obs = self._observe(stats)
        # 보상: 이번 주기 총 대기(차량 x 초)에 음수. change_penalty는 실패한 시도(기본 0)
        reward = -stats["wait"] / self.cfg.reward_scale - self.cfg.change_penalty * moved
        # 종료: n_cycles(25)주기가 지나면 시간 제한으로 끝난다(terminated는 쓰지 않음)
        truncated = self.k >= self.cfg.n_cycles
        info = self._info(stats)
        if truncated:
            info["episode"] = self.episode_metrics()
        return obs, reward, False, truncated, info

    # ------------------------------------------------------------------ 시뮬레이션
    def _run_cycle(self, greens) -> dict:
        sig, flow = self.cfg.signal, self.cfg.flow
        C = sig.cycle
        phase_of, state_of, starts, ends = cycle_schedule(greens, sig.yellow, sig.all_red)
        lanes = self.lanes
        arr = self.arrivals[self.t:self.t + C]
        lane_arr = np.zeros(N_LANES, dtype=np.int64)
        lane_dep = np.zeros(N_LANES, dtype=np.int64)
        residual = np.zeros(N_LANES, dtype=np.int64)
        # 이동류 기준 산식(controllers.FormulaController의 spill_mode)이 쓰는 값. 강화학습 관측에는 넣지 않는다.
        spill_arr = np.zeros(len(APPROACHES), dtype=np.int64)  # 이번 주기에 2차로로 넘친 좌회전 도착(방면별)
        spill_res = np.zeros(N_LANES, dtype=np.int64)  # 그 차로 녹색이 끝날 때 2차로에서 좌회전 차로를 기다리던 차량(1·2차로)
        q_green_end = np.zeros((len(greens), N_LANES), dtype=np.int64)  # 현시마다 녹색이 끝날 때 모든 차로의 대기
        wait_lane = np.zeros(N_LANES, dtype=np.int64)
        delay_sum = 0
        h, h_r = self._h, self._h_right
        startup = flow.startup_loss
        rtor_on, rtor_wait = flow.rtor, flow.rtor_wait
        bay, spill_n = self._bay, self._spill_n
        rec = self.trace
        t0 = self.t
        qlen = [len(ln.q) for ln in lanes]
        for tau in range(C):
            t = t0 + tau
            p = phase_of[tau]
            st = state_of[tau]
            deps = [] if rec is not None else None
            # 1) 도착
            row = arr[tau]
            if row.any():
                for a in range(4):
                    n_l, n_t, n_r = int(row[a, 0]), int(row[a, 1]), int(row[a, 2])
                    if not (n_l or n_t or n_r):
                        continue
                    b = a * LANES_PER_APPROACH
                    if n_l and bay:
                        for _ in range(n_l):
                            # 좌회전 차로가 찼거나, 2차로 대기열이 좌회전 차로 입구를 넘었거나, 앞서 넘친 차량이
                            # 아직 2차로에 있으면 2차로 뒤에 선다(표시 None). 그 외에는 좌회전 차로로 간다.
                            if len(lanes[b].q) >= bay or len(lanes[b + 1].q) >= bay or spill_n[a]:
                                lanes[b + 1].q.append((t, None))
                                lane_arr[b + 1] += 1
                                spill_n[a] += 1
                                spill_arr[a] += 1
                                self.ep["spilled"] += 1
                            else:
                                lanes[b].q.append((t, False))
                                lane_arr[b] += 1
                    elif n_l:
                        lanes[b].q.extend([(t, False)] * n_l)
                        lane_arr[b] += n_l
                    for _ in range(n_t):
                        # 2·3·4차로 중 대기열이 가장 짧은 차로. 길이가 같으면 다음 출발이 가장 이른(가장 한가한) 차로
                        i = min((b + 1, b + 2, b + 3), key=lambda j: (len(lanes[j].q), lanes[j].ready, j))
                        lanes[i].q.append((t, False))
                        lane_arr[i] += 1
                    if n_r:
                        lanes[b + 3].q.extend([(t, True)] * n_r)
                        lane_arr[b + 3] += n_r
            # 1-2) 넘친 좌회전 차량: 2차로 맨 앞에 오면 좌회전 차로에 자리가 날 때 옮겨 간다(초당 1대)
            if bay:
                for a in range(4):
                    if not spill_n[a]:
                        continue
                    b = a * LANES_PER_APPROACH
                    ln2 = lanes[b + 1]
                    if ln2.q and ln2.q[0][1] is None:
                        if len(lanes[b].q) < bay:
                            at, _ = ln2.q.popleft()
                            lanes[b].q.append((at, False))
                            spill_n[a] -= 1
                        else:
                            self.ep["blocked_sec"] += 1
            # 2) 녹색 차로 출발
            if st == GREEN:
                green_idx = PHASE_LANE_IDX[p]
                first = tau == starts[p]
                for i in green_idx:
                    ln = lanes[i]
                    if first:
                        ln.ready = t + startup
                    if ln.q and t >= ln.ready - 1e-9 and ln.q[0][1] is not None:  # None = 좌회전 차로를 기다리는 차량(직진 막힘)
                        at, right = ln.q.popleft()
                        # 줄이 이어지면 차두시간을 누적하고(소수 차두시간 유지), 비어 있었으면 지금부터 계산한다
                        base_t = ln.ready if t - ln.ready < 1 else t
                        ln.ready = base_t + (h_r if right else h)
                        ln.last_dep = t
                        lane_dep[i] += 1
                        delay_sum += t - at
                        if deps is not None:
                            deps.append((i, int(right)))
                if tau == ends[p] - 1:
                    for i in green_idx:
                        residual[i] = len(lanes[i].q)
                        if bay and i % LANES_PER_APPROACH < 2:
                            spill_res[i] = spill_n[i // LANES_PER_APPROACH]
                    q_green_end[p] = [len(ln.q) for ln in lanes]
            # 3) 적색 우회전(4차로 맨 앞이 우회전 차량일 때)
            if rtor_on:
                for a, i in enumerate(self._lane4):
                    if st == GREEN and (LANE_PHASE[i] == p or self._rtor_block[a] == p):
                        continue  # 자기 녹색이거나 가까운 횡단보도에 보행 녹색
                    ln = lanes[i]
                    if ln.q and ln.q[0][1]:
                        head_since = max(ln.q[0][0], ln.last_dep)
                        if t - head_since >= rtor_wait:
                            at, _ = ln.q.popleft()
                            ln.last_dep = t
                            lane_dep[i] += 1
                            delay_sum += t - at
                            if deps is not None:
                                deps.append((i, 1))
            # 4) 대기 집계
            for i in range(N_LANES):
                qlen[i] = len(lanes[i].q)
                wait_lane[i] += qlen[i]
            if rec is not None:
                rec["q"].append(list(qlen))
                rec["sig"].append((p, st))
                rec["dep"].append(deps)
                rec["h4"].append(sum(1 << a for a, i in enumerate(self._lane4) if lanes[i].q and lanes[i].q[0][1]))
                rec["arr"].append(int(row.sum()))
                if bay:
                    s2 = []
                    for a in range(4):
                        bits = 0
                        for j, v in enumerate(lanes[a * LANES_PER_APPROACH + 1].q):
                            if j >= 32:
                                break
                            if v[1] is None:
                                bits |= 1 << j
                        s2.append(bits)
                    rec["s2"].append(s2)
        self.t += C
        self.k += 1
        queue_end = np.array([len(ln.q) for ln in lanes], dtype=np.int64)
        stats = {
            "wait": float(wait_lane.sum()), "wait_lane": wait_lane, "lane_arr": lane_arr, "lane_dep": lane_dep,
            "residual": residual, "queue_end": queue_end, "arrived": int(lane_arr.sum()),
            "departed": int(lane_dep.sum()), "delay_sum": delay_sum, "greens": tuple(greens),
            "spill_arr": spill_arr, "spill_res": spill_res, "q_green_end": q_green_end,
        }
        ep = self.ep
        ep["wait"] += stats["wait"]
        ep["arrived"] += stats["arrived"]
        ep["departed"] += stats["departed"]
        ep["delay_sum"] += stats["delay_sum"]
        ep["max_queue"] = max(ep["max_queue"], int(queue_end.sum()))
        ep["wait_app"] += wait_lane.reshape(4, LANES_PER_APPROACH).sum(axis=1)
        ep["arr_app"] += lane_arr.reshape(4, LANES_PER_APPROACH).sum(axis=1)
        ep["residual_lane_cycles"] += int((residual > 0).sum())
        ep["lane_cycles"] += N_LANES
        ep["greens"].append(tuple(greens))
        if rec is not None:
            rec["greens"].append(list(greens))
            rec["cycle_wait"].append(stats["wait"])
        return stats

    # ------------------------------------------------------------------ 관측
    def _noisy(self, x: np.ndarray) -> np.ndarray:
        s = self.cfg.obs_noise
        if s <= 0:
            return x.astype(float)
        noise = self.noise_rng.normal(0.0, s * np.maximum(x, 1.0))
        return np.maximum(np.rint(x + noise), 0.0)

    def _observe(self, stats: dict) -> np.ndarray:
        """관측 벡터. 대수는 obs_scale(20)로, 녹색 편차는 허용 폭(10초)으로 나눠 크기를 맞춘다."""
        arr = self._noisy(stats["lane_arr"])
        res = self._noisy(stats["residual"])
        que = self._noisy(stats["queue_end"])
        # 제어기(산식 엔진 등)가 쓰는 측정값. 강화학습 관측과 같은 값이다.
        self.last_measure = {"arrivals": arr, "residual": res, "queue": que,
                             # 넘침 관련 값은 측정 오차를 넣지 않은 참값이다(obs_noise > 0 실험에서는 주의)
                             "spill_arr": stats["spill_arr"], "spill_res": stats["spill_res"],
                             "q_green_end": stats["q_green_end"]}
        sc = self.cfg.obs_scale
        plan = np.asarray(self.cfg.signal.plan, dtype=float)
        g = (np.asarray(self.greens, dtype=float) - plan) / max(self.cfg.signal.max_change, 1)
        parts = [arr / sc, res / sc, que / sc]
        if self.cfg.obs_ema:
            # 산식 엔진과 같은 지수평균: 첫 주기는 그 값 그대로, 이후 beta * 이번 + (1 - beta) * 이전
            b = self.cfg.ema_beta
            self.ema_arr = arr.copy() if self.ema_arr is None else b * arr + (1 - b) * self.ema_arr
            parts.append(self.ema_arr / sc)
        parts.append(g)
        if self.cfg.obs_hint:
            eng = self._hint_engine
            # 엔진의 "현재 녹색"은 실제로 켠 녹색으로 맞춘다(정책이 산식과 다르게 켰을 수 있다)
            eng.current = {f"P{p + 1}": int(v) for p, v in enumerate(self.greens)}
            h_arr, h_res = arr, res
            if self.cfg.hint_spill_mode != "lane":
                # 넘침 환경: 산식 제안도 고친 측정(이동류 기준 또는 차로 대기 추정)으로 낸다
                from .controllers import movement_arrays
                h_arr, h_res = movement_arrays(self.last_measure, self.cfg.flow.left_bay, self.cfg.hint_spill_mode)
            meas = {lid: MovementMeasure(arrivals=float(h_arr[i]), residual=float(h_res[i])) for i, lid in enumerate(_LANE_IDS)}
            d = eng.step(meas)
            self.hint_next = tuple(int(d.greens[f"P{p + 1}"]) for p in range(self.n_phases))
            self.hint_target = tuple(float(d.target[f"P{p + 1}"]) for p in range(self.n_phases))
            B = max(self.cfg.signal.max_change, 1)
            parts.append((np.asarray(self.hint_next, dtype=float) - plan) / B)
            parts.append((np.asarray(self.hint_target, dtype=float) - plan) / B)
        return np.concatenate(parts).astype(np.float32)

    def _info(self, stats: dict) -> dict:
        return {"cycle": self.k, "greens": stats["greens"], "wait": stats["wait"],
                "arrived": stats["arrived"], "departed": stats["departed"],
                "queue": int(stats["queue_end"].sum())}

    def episode_metrics(self) -> dict:
        ep = self.ep
        arrived = max(ep["arrived"], 1)
        app_delay = ep["wait_app"] / np.maximum(ep["arr_app"], 1)
        queue_now = sum(len(ln.q) for ln in self.lanes)
        return {
            "avg_delay": ep["wait"] / arrived,  # 차량당 평균 대기(초/대), 아직 남은 차량 포함
            "total_wait": ep["wait"],
            "arrived": ep["arrived"],
            "departed": ep["departed"],
            "end_queue": queue_now,
            "max_queue": ep["max_queue"],
            "worst_approach_delay": float(app_delay.max()),
            "approach_delay": [float(x) for x in app_delay],
            "residual_ratio": ep["residual_lane_cycles"] / max(ep["lane_cycles"], 1),
            "spilled": ep["spilled"],  # 좌회전 차로가 차서 2차로에 선 좌회전 차량 수
            "blocked_sec": ep["blocked_sec"],  # 그 차량이 2차로 맨 앞에서 길을 막은 초(방면 합)
        }
