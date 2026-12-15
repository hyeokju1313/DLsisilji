"""정책 경사 계열 알고리즘 세 가지를 PyTorch로 직접 구현한다(RL 라이브러리를 쓰지 않는다).

같은 신경망(nets.ActorCritic), 같은 옵티마이저, 같은 하이퍼파라미터를 쓰고 학습 규칙만 다르다.
- reinforce(베이스라인): 크리틱 없이 에피소드 할인 수익 G_t로 정책 경사를 낸다.
- a2c                 : reinforce + 크리틱. GAE 이점으로 정책 경사를 내고 모은 자료로 한 번만 학습한다
                        (clip 없이 여러 번 학습하면 정책이 무너지기 쉽다).
- ppo(개선 모델)      : a2c + 확률 비 자르기(clip) + 같은 자료로 미니배치 학습을 여러 번(epochs) 한다.

순서는 Week12 교안의 "REINFORCE -> Actor-Critic -> A2C -> PPO"와 같다. 학습 한 번은
Trainer.collect(자료 모으기) -> Trainer.update(신경망 갱신)이며 train.py가 이를 반복한다.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, replace

import numpy as np
import torch

from .env import SignalEnv
from .nets import ActorCritic


@dataclass(frozen=True)
class AlgoConfig:
    algo: str = "ppo"
    gamma: float = 0.95  # 할인율. 한 step = 한 주기(160초). 최종은 개발 시드로 고른 0.6(기본 환경), 0.8(넘침 환경)
    gae_lambda: float = 0.95  # GAE lambda(이점 추정의 편향과 분산 조절)
    lr: float = 3e-4  # Adam 학습률
    clip: float = 0.2  # [근거] Week12 교안 "epsilon은 보통 0.1~0.2"
    epochs: int = 8  # PPO가 같은 자료로 학습하는 횟수
    minibatch: int = 128  # PPO 미니배치 크기(결정 수)
    episodes_per_update: int = 16  # 업데이트마다 모으는 에피소드(16 x 24 = 384 결정)
    ent_coef: float = 0.01  # 엔트로피 보너스 계수(탐색 유지)
    vf_coef: float = 0.5  # 가치 손실 계수
    max_grad_norm: float = 0.5  # 기울기 노름 자르기
    hidden: int = 128  # 은닉층 크기
    updates: int = 300  # 업데이트 횟수(최종은 2,000번 = 32,000 에피소드)
    lr_anneal: bool = False  # 학습률 선형 감소(실패한 시도, 최종은 끔)
    obs_norm: bool = False  # 관측 누적 표준화(실패한 시도, 최종은 끔)

    def resolved(self) -> "AlgoConfig":
        """알고리즘 이름에 맞게 학습 규칙을 정한다. A2C = PPO에서 clip과 반복 학습을 뺀 것, REINFORCE = A2C에서 크리틱을 뺀 것."""
        if self.algo == "ppo":
            return self
        if self.algo == "a2c":
            return replace(self, clip=0.0, epochs=1, minibatch=0)
        if self.algo == "reinforce":
            return replace(self, clip=0.0, epochs=1, minibatch=0, vf_coef=0.0, gae_lambda=1.0)
        raise ValueError(f"모르는 알고리즘: {self.algo}")

    @property
    def use_critic(self) -> bool:
        return self.algo != "reinforce"


class RunningStd:
    """보상 크기 맞추기. 할인 수익의 분산을 계속 추정하고 보상을 그 표준편차로 나눈다(세 알고리즘 공통)."""

    def __init__(self):
        self.n, self.mean, self.m2 = 0, 0.0, 0.0

    def update(self, xs) -> None:
        for x in xs:
            self.n += 1
            d = x - self.mean
            self.mean += d / self.n
            self.m2 += d * (x - self.mean)

    @property
    def std(self) -> float:
        return float(np.sqrt(self.m2 / self.n)) if self.n > 1 else 1.0


def gae(rewards: np.ndarray, values: np.ndarray, last_value: float, gamma: float, lam: float):
    """한 에피소드의 GAE 이점과 가치 목표(크리틱이 있는 A2C·PPO).

    delta_t = r_t + gamma * V(s_{t+1}) - V(s_t),  A_t = delta_t + gamma * lam * A_{t+1}
    에피소드는 시간 제한(25주기)으로 끝나므로 마지막 상태 가치 last_value로 이어 붙인다(truncation).
    """
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float64)
    nxt_v, run = last_value, 0.0
    for t in range(T - 1, -1, -1):
        delta = rewards[t] + gamma * nxt_v - values[t]
        run = delta + gamma * lam * run
        adv[t] = run
        nxt_v = values[t]
    return adv, adv + values


def discounted_returns(rewards: np.ndarray, gamma: float) -> np.ndarray:
    """할인 수익 G_t = r_t + gamma * G_{t+1}. REINFORCE의 학습 신호이며 보상 크기 맞추기에도 쓴다."""
    out = np.zeros(len(rewards), dtype=np.float64)
    run = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        run = rewards[t] + gamma * run
        out[t] = run
    return out


def ppo_policy_loss(logp_new: torch.Tensor, logp_old: torch.Tensor, adv: torch.Tensor, clip: float):
    """정책 손실. clip > 0(PPO)이면 대리 목적 L = E[min(r A, clip(r, 1-e, 1+e) A)],
    clip = 0(A2C, REINFORCE)이면 일반 정책 경사 E[log pi * A]. r은 새 정책과 자료를 모은 정책의 확률 비다.
    """
    if clip > 0:
        ratio = torch.exp(logp_new - logp_old)
        unclipped = ratio * adv
        clipped = torch.clamp(ratio, 1 - clip, 1 + clip) * adv
        loss = -torch.min(unclipped, clipped).mean()
        clipfrac = ((ratio - 1).abs() > clip).float().mean().item()
        return loss, clipfrac
    return -(logp_new * adv).mean(), 0.0


class Trainer:
    """학습기. collect()로 현재 정책의 에피소드를 모으고 update()로 신경망을 고친다."""

    def __init__(self, env: SignalEnv, algo: AlgoConfig, seed: int = 0):
        self.env = env
        self.cfg = algo.resolved()
        self.seed = seed
        # 재현성: 가중치 초기화와 미니배치 순서는 torch 시드로, 학습 에피소드 시드는 아래 _seed_rng로 고정한다
        torch.manual_seed(seed)
        self.model = ActorCritic(env.obs_dim, env.n_actions, self.cfg.hidden, use_critic=self.cfg.use_critic,
                                 obs_norm=self.cfg.obs_norm)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr, eps=1e-5)
        # 학습 에피소드 시드: 실행 시드에서 뽑는다(검증·시험 시드와 겹치지 않는 범위)
        self._seed_rng = np.random.default_rng(np.random.SeedSequence([seed, 2026]))
        self.ret_std = RunningStd()

    def next_episode_seed(self) -> int:
        return int(self._seed_rng.integers(0, 400_000))

    @torch.no_grad()
    def collect(self, n_episodes: int, scenario: str = "random") -> dict:
        """현재 정책으로 에피소드 n_episodes개를 돌려 학습 자료를 모은다(자료 모으기는 no_grad)."""
        env, model = self.env, self.model
        obs_l, mask_l, act_l, logp_l, adv_l, ret_l = [], [], [], [], [], []
        ep_returns, ep_delays = [], []
        for _ in range(n_episodes):
            obs, _ = env.reset(seed=self.next_episode_seed(), options={"scenario": scenario})
            e_obs, e_mask, e_act, e_logp, e_rew, e_val = [], [], [], [], [], []
            done = False
            info = {}
            while not done:
                mask = env.action_mask()
                o = torch.as_tensor(obs).unsqueeze(0)
                m = torch.as_tensor(mask).unsqueeze(0)
                d = model.dist(o, m)
                a = d.sample()
                e_logp.append(float(d.log_prob(a)))
                e_val.append(float(model.value(o)) if self.cfg.use_critic else 0.0)
                e_obs.append(obs)
                e_mask.append(mask)
                e_act.append(int(a))
                obs, r, term, trunc, info = env.step(int(a))
                e_rew.append(r)
                done = term or trunc
            # 보상 크기 맞추기(할인 수익의 표준편차로 나눔) 뒤 이점을 낸다. REINFORCE는 할인 수익 G_t를 그대로 쓴다
            raw = np.asarray(e_rew)
            self.ret_std.update(discounted_returns(raw, self.cfg.gamma))
            rew = raw / max(self.ret_std.std, 1e-8)
            if self.cfg.use_critic:
                last_v = float(model.value(torch.as_tensor(obs).unsqueeze(0)))
                adv, ret = gae(rew, np.asarray(e_val), last_v, self.cfg.gamma, self.cfg.gae_lambda)
            else:
                ret = discounted_returns(rew, self.cfg.gamma)
                adv = ret.copy()
            obs_l += e_obs; mask_l += e_mask; act_l += e_act; logp_l += e_logp
            adv_l.append(adv); ret_l.append(ret)
            ep_returns.append(float(raw.sum()))
            ep_delays.append(info["episode"]["avg_delay"])
        return {
            "obs": torch.as_tensor(np.asarray(obs_l), dtype=torch.float32),
            "mask": torch.as_tensor(np.asarray(mask_l), dtype=torch.bool),
            "act": torch.as_tensor(act_l, dtype=torch.long),
            "logp": torch.as_tensor(logp_l, dtype=torch.float32),
            "adv": torch.as_tensor(np.concatenate(adv_l), dtype=torch.float32),
            "ret": torch.as_tensor(np.concatenate(ret_l), dtype=torch.float32),
            "ep_return": float(np.mean(ep_returns)), "ep_delay": float(np.mean(ep_delays)),
        }

    def update(self, batch: dict) -> dict:
        """학습 루프 한 번. 미니배치마다 순전파 -> 손실 -> backward() -> 기울기 자르기 -> optimizer.step().

        손실 = 정책 손실 + vf_coef x 가치 MSE - ent_coef x 엔트로피(REINFORCE는 가치 항 없음).
        A2C와 REINFORCE는 epochs 1, 미니배치 = 전체 배치라 같은 루프가 한 번만 돈다.
        """
        c = self.cfg
        n = len(batch["act"])
        adv = batch["adv"]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)  # 이점 정규화(세 알고리즘 공통)
        mb = c.minibatch if c.minibatch and c.minibatch < n else n
        stats = {"pg_loss": [], "v_loss": [], "entropy": [], "approx_kl": [], "clipfrac": []}
        for _ in range(c.epochs):
            perm = torch.randperm(n)
            for s in range(0, n, mb):
                idx = perm[s:s + mb]
                # 순전파와 손실
                d = self.model.dist(batch["obs"][idx], batch["mask"][idx])
                logp = d.log_prob(batch["act"][idx])
                pg, cf = ppo_policy_loss(logp, batch["logp"][idx], adv[idx], c.clip)
                ent = d.entropy().mean()
                loss = pg - c.ent_coef * ent
                v_loss = torch.tensor(0.0)
                if c.use_critic:
                    v = self.model.value(batch["obs"][idx])
                    v_loss = 0.5 * ((v - batch["ret"][idx]) ** 2).mean()
                    loss = loss + c.vf_coef * v_loss
                # 역전파와 갱신
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), c.max_grad_norm)
                self.opt.step()
                with torch.no_grad():
                    kl = (batch["logp"][idx] - logp).mean().item()
                stats["pg_loss"].append(pg.detach().item()); stats["v_loss"].append(float(v_loss.detach()))
                stats["entropy"].append(ent.item()); stats["approx_kl"].append(kl); stats["clipfrac"].append(cf)
        if self.model.obs_norm:
            # 모으는 동안에는 통계를 고정하고(logp_old와 같은 정규화), 학습이 끝난 뒤 이번 배치로 갱신한다
            self.model.update_obs_stats(batch["obs"])
        return {k: float(np.mean(v)) for k, v in stats.items()}

    def set_progress(self, frac_done: float) -> None:
        """학습률 감소(lr_anneal). frac_done은 지금까지 끝낸 업데이트 비율(0~1)."""
        if self.cfg.lr_anneal:
            for g in self.opt.param_groups:
                g["lr"] = self.cfg.lr * max(1.0 - frac_done, 0.0)

    def save(self, path) -> None:
        torch.save({"state_dict": self.model.state_dict(), "algo": asdict(self.cfg),
                    "obs_dim": self.env.obs_dim, "n_actions": self.env.n_actions,
                    "obs_norm": self.model.obs_norm}, path)


def load_policy(path) -> ActorCritic:
    """저장한 가중치로 정책을 다시 만든다. 평가에 쓰므로 model.eval()로 둔다."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    algo = ck["algo"]
    model = ActorCritic(ck["obs_dim"], ck["n_actions"], algo["hidden"], use_critic=algo["algo"] != "reinforce",
                        obs_norm=ck.get("obs_norm", False))
    sd = ck["state_dict"]
    for k in ("obs_mean", "obs_var", "obs_count"):  # obs_* 버퍼가 없는 예전 형식 파일도 읽는다
        sd.setdefault(k, model.state_dict()[k])
    model.load_state_dict(sd)
    model.eval()
    return model
