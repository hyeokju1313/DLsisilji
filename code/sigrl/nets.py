"""정책 신경망(액터)과 가치 신경망(크리틱). nn.Module을 상속해 직접 정의한다(보고서 3장).

세 알고리즘(REINFORCE, A2C, PPO)이 같은 클래스를 쓴다. REINFORCE는 크리틱 없이(use_critic=False) 쓴다.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


def mlp(inp: int, hidden: int, out: int, out_gain: float) -> nn.Sequential:
    """(B, inp) -> Linear -> Tanh -> Linear -> Tanh -> Linear -> (B, out).

    직교 초기화를 쓴다. 은닉층은 gain √2, 출력층은 out_gain이다. 정책 출력층은 0.01로 작게 시작해
    처음에는 모든 허용 행동을 거의 같은 확률로 고른다.
    """
    net = nn.Sequential(
        nn.Linear(inp, hidden), nn.Tanh(),
        nn.Linear(hidden, hidden), nn.Tanh(),
        nn.Linear(hidden, out),
    )
    for i, layer in enumerate(m for m in net if isinstance(m, nn.Linear)):
        gain = out_gain if i == 2 else np.sqrt(2)
        nn.init.orthogonal_(layer.weight, gain)
        nn.init.zeros_(layer.bias)
    return net


class ActorCritic(nn.Module):
    """액터와 크리틱을 따로 둔 두 MLP(은닉 128 x 2, tanh).

    액터  : 관측 (B, obs_dim) -> (B, 128) -> (B, 128) -> 행동 로짓 (B, n_actions)
    크리틱: 관측 (B, obs_dim) -> (B, 128) -> (B, 128) -> 상태 가치 V(s) (B, 1)
    최종 모델은 obs_dim 76, n_actions 25라 액터 29,593개, 크리틱 26,497개 파라미터다(model_summary.py로 출력).
    둘을 나눠 가치 손실의 기울기가 정책 쪽 표현을 흔들지 않게 했다.
    """

    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128, use_critic: bool = True, obs_norm: bool = False):
        super().__init__()
        self.obs_dim, self.n_actions, self.hidden = obs_dim, n_actions, hidden
        self.actor = mlp(obs_dim, hidden, n_actions, out_gain=0.01)
        self.critic = mlp(obs_dim, hidden, 1, out_gain=1.0) if use_critic else None
        # 관측 누적 표준화(선택). 실패한 시도라 최종 모델은 쓰지 않는다. 통계는 버퍼라 가중치와 같이 저장된다.
        self.obs_norm = obs_norm
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_var", torch.ones(obs_dim))
        self.register_buffer("obs_count", torch.tensor(1e-4))

    def _prep(self, obs: torch.Tensor) -> torch.Tensor:
        if not self.obs_norm:
            return obs
        return torch.clamp((obs - self.obs_mean) / torch.sqrt(self.obs_var + 1e-8), -10.0, 10.0)

    @torch.no_grad()
    def update_obs_stats(self, obs: torch.Tensor) -> None:
        """배치 평균·분산을 누적 통계에 합친다(병렬 분산 합치기 공식)."""
        b_mean, b_var, b_n = obs.mean(0), obs.var(0, unbiased=False), obs.shape[0]
        n = self.obs_count
        tot = n + b_n
        delta = b_mean - self.obs_mean
        self.obs_mean += delta * b_n / tot
        self.obs_var.copy_((self.obs_var * n + b_var * b_n + delta ** 2 * n * b_n / tot) / tot)
        self.obs_count.fill_(float(tot))

    def dist(self, obs: torch.Tensor, mask: torch.Tensor) -> Categorical:
        """순전파: 관측 (B, obs_dim) -> 행동 분포(Categorical, 행동 n_actions개)."""
        logits = self.actor(self._prep(obs))
        # 행동 가리기: 녹색 범위(최소·보행·최대, 현행 대비 ±10초)를 벗어나는 행동은 확률 0
        logits = logits.masked_fill(~mask, -1e9)
        return Categorical(logits=logits)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        """순전파: 관측 (B, obs_dim) -> 상태 가치 (B,)."""
        if self.critic is None:
            raise RuntimeError("크리틱이 없는 모델입니다(REINFORCE)")
        return self.critic(self._prep(obs)).squeeze(-1)

    @torch.no_grad()
    def act(self, obs: np.ndarray, mask: np.ndarray, sample: bool = False, rng: np.random.Generator | None = None) -> int:
        """평가용 행동 선택 한 번. no_grad라 기울기를 만들지 않는다. sample=False면 확률이 가장 높은 허용 행동."""
        o = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        m = torch.as_tensor(mask, dtype=torch.bool).unsqueeze(0)
        probs = self.dist(o, m).probs.squeeze(0).numpy()
        if not sample:
            return int(np.argmax(np.where(mask, probs, -1.0)))
        rng = rng or np.random.default_rng()
        p = np.where(mask, probs, 0.0)
        return int(rng.choice(len(p), p=p / p.sum()))
