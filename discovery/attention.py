'''
Attention between images: a set transformer that scores every H1 image from H0 and the whole of H1 at once.

The architecture is that of the attention-adadetect project ("relational" and "fixed metric" scorers): the image features only decide
which images attend to which (cosine similarity, per head a learned temperature and, in the relational scorer, a learned linear metric).
The token states start as the bare marker, H0 or H1, and never contain an image's features, so the network can only compare images.
The parameter names are the project's, so its checkpoints load.

The network has no argument for the calibration / test split, and no positions: permuting H1 permutes its scores.
'''
import torch
import torch.nn.functional as F
from torch import nn

FEATURE_DIM = 64 # The PCA dimensions of the input features


class RelationalAttention(nn.Module):
    def __init__(self, dim: int, heads: int, learn_metric: bool) -> None:
        super().__init__()
        self.h = heads
        self.w = nn.Parameter(torch.eye(FEATURE_DIM).repeat(heads, 1, 1), requires_grad=learn_metric)
        self.v, self.out = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.scale = nn.Parameter(torch.linspace(1.5, 3.5, heads)[:, None, None]) # Log inverse temperatures
        # The empty slot: takes the attention when nothing in the bank is similar
        self.empty_k = nn.Parameter(self.scale.detach().exp() * 0.05 + 0.5)
        self.empty_v = nn.Parameter(torch.zeros(heads, 1, dim // heads))

    def forward(self, z: torch.Tensor, states: torch.Tensor, bank: int) -> torch.Tensor:
        '''z: the features, states: the token states; the first bank images are attended to.'''
        e = F.normalize(z @ self.w, dim=-1) # (heads, images, features)
        q = e * self.scale.clamp(max=5).exp()
        k = e[:, :bank]
        v = self.v(states[:bank]).reshape(k.shape[1], self.h, -1).transpose(0, 1)
        q = torch.cat([q, torch.ones_like(q[..., :1])], -1) # An extra coordinate carries the empty slot's constant score
        k = torch.cat([k, torch.zeros_like(k[..., :1])], -1)
        k0 = torch.cat([torch.zeros_like(k[:, :1, :-1]), self.empty_k * 10], -1)
        attended = F.scaled_dot_product_attention(q[None], torch.cat([k, k0], 1)[None], torch.cat([v, self.empty_v], 1)[None], scale=1.0)[0]
        return self.out(attended.transpose(0, 1).reshape(len(z), -1))


class AttentionScorer(nn.Module):
    '''
    forward(h0, h1) gives one novelty logit per H1 image. use_mixed: attend to H0 and H1 (the full model), or to H0 only.
    learn_metric: the relational scorer, or (False) plain cosine similarity, where only the temperatures are learned.
    '''
    def __init__(self, use_mixed: bool, learn_metric: bool = True, dim: int = 128, heads: int = 8, depth: int = 3) -> None:
        super().__init__()
        self.use_mixed = use_mixed
        self.marker = nn.Parameter(torch.randn(2, dim) * 0.5)
        self.att = nn.ModuleList(RelationalAttention(dim, heads, learn_metric) for _ in range(depth))
        self.n1 = nn.ModuleList(nn.LayerNorm(dim) for _ in range(depth))
        self.n2 = nn.ModuleList(nn.LayerNorm(dim) for _ in range(depth))
        self.mlp = nn.ModuleList(nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim)) for _ in range(depth))
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 1))

    def forward(self, h0: torch.Tensor, h1: torch.Tensor) -> torch.Tensor:
        n, z = len(h0), torch.cat([h0, h1])
        t = torch.cat([self.marker[0].expand(n, -1), self.marker[1].expand(len(h1), -1)])
        for att, n1, n2, mlp in zip(self.att, self.n1, self.n2, self.mlp):
            t = t + att(z, n1(t), len(z) if self.use_mixed else n)
            t = t + mlp(n2(t))
        return self.head(t[n:].clone()).squeeze(-1) # A copy: on MPS, torch 2.3's LayerNorm gives wrong values on a slice
