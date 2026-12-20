# scripts/augment.py
# 학습용 증강 (E2에서 채택): 세로축 무작위 회전 + 좌우 반전
import numpy as np
import torch

# 좌우 관절 쌍 (MediaPipe 33개 관절 번호)
LR_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18),
            (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
MIRROR = list(range(33))
for a, b in LR_PAIRS:
    MIRROR[a], MIRROR[b] = b, a


def rotate_mirror(xb, gen=None):
    """xb (B, 30, 99) 또는 (B, 30, 102). 배치의 윈도우마다 세로축(y) 기준 무작위 회전(0~360도) + 50% 확률 좌우 반전.
    MediaPipe 3D 좌표는 엉덩이 중심이 원점이라, 회전하면 몸의 위치는 그대로이고 보는 각도만 바뀐다."""
    B, T, F = xb.shape
    J = F // 3                      # 33관절 (E6: + 화면 이동 벡터 1개 = 34)
    p = xb.reshape(B, T, J, 3)
    th = torch.rand(B, generator=gen) * 2 * np.pi
    c, s = torch.cos(th)[:, None, None], torch.sin(th)[:, None, None]
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    p = torch.stack([c * x + s * z, y, -s * x + c * z], dim=-1)
    flip = torch.rand(B, generator=gen) < 0.5
    pm = p[:, :, MIRROR + list(range(33, J))].clone()
    pm[..., 0] = -pm[..., 0]
    p = torch.where(flip[:, None, None, None], pm, p)
    return p.reshape(B, T, -1)
