"""Multi-level fusion of frozen Video Swin stage maps with aligned hand-crafted maps.

Each window (`multilevel_features`) brings, for each Swin stage k used, the
time-averaged stage map F_k [C_k, G_k, G_k] and the hand-crafted maps H_k
[K, G_k, G_k] computed at that stage's scale and pooled to the same grid, so
cell (i, j) of both describes the same square of the crop.

In "map" mode H_k is concatenated with F_k and both are processed together
by a small trainable adapter: a 1x1 convolution of the concatenation (written
as the sum of a convolution of each, which is the same thing), GELU, another
1x1 convolution and GELU, then mean and max pooling over the cells. The
convolution of H_k is zero-initialised, so training starts from the Swin-only
adapter and uses the hand-crafted maps only as far as they help. The Swin
backbone stays frozen: the adapters stand in for its later layers, so the
fused maps are processed by trained layers rather than by retrained Swin
stages.

In "vector" mode H_k is flattened and projected onto its first PCA_DIMS[k]
principal components, fitted on the training clips of each fold before
training (`fit_pca`), and added (through a zero-initialised linear layer)
to the pooled adapter output.

The pooled vectors of all stages and the window's child-tracked flag make
one token per window; a temporal encoder over the windows of each region
gives the tokens the context query attends over.
"""

import numpy as np
import torch
from torch import Tensor, nn

STAGES = (1, 2, 3, 4)
CHANNELS = {1: 128, 2: 256, 3: 512, 4: 1024}
NATIVE = {1: 56, 2: 28, 3: 14, 4: 7}  # stage grid on a 224-pixel crop
GRID = {1: 14, 2: 14, 3: 14, 4: 7}  # stored grid
WINDOWS = 16  # windows per region
# Channel ranges of the hand-crafted maps (`multilevel_features`).
GROUPS = {
    "hog": (0, 9),
    "hof": (9, 18),
    "diff": (18, 19),
    "filters": (19, 33),
    "sift": (33, 65),
    "hoghof_max": (65, 83),
}
HANDCRAFTED = 83
MODES = ("map", "vector")
PCA_DIMS = {1: 16, 2: 16, 3: 32, 4: 32}
ADAPTER = 32  # adapter width per stage


def channels(groups: tuple[str, ...]) -> np.ndarray:
    """Hand-crafted channel indices of the groups, in GROUPS order."""
    return np.concatenate(
        [np.arange(*GROUPS[g]) for g in GROUPS if g in groups] or [np.zeros(0, int)]
    )


def keys(stages, groups, crafted_stages) -> dict[str, tuple]:
    """Sample key -> (region, kind, stage, shape) of the multi-level inputs."""
    out = {}
    for region in ("pre", "event", "post"):
        for stage in stages:
            grid = GRID[stage]
            out[f"{region}_mlvst{stage}"] = (
                region,
                "vst",
                stage,
                (WINDOWS, CHANNELS[stage], grid, grid),
            )
            if groups and stage in crafted_stages:
                out[f"{region}_mlhc{stage}"] = (
                    region,
                    "hc",
                    stage,
                    (WINDOWS, len(channels(groups)), grid, grid),
                )
        out[f"{region}_mltracked"] = (region, "tracked", 0, (WINDOWS,))
    return out


class MultiLevelEncoder(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.stages = config.multilevel
        self.crafted = config.handcrafted_stages if config.handcrafted else ()
        self.mode = config.handcrafted_mode
        k = len(channels(config.handcrafted))
        width = config.width
        self.norm = nn.ModuleDict()
        self.vst = nn.ModuleDict()
        self.mix = nn.ModuleDict()
        self.hc_norm = nn.ModuleDict()
        self.hc = nn.ModuleDict()
        for stage in self.stages:
            name = str(stage)
            self.norm[name] = nn.LayerNorm(CHANNELS[stage])
            self.vst[name] = nn.Conv2d(CHANNELS[stage], ADAPTER, 1)
            self.mix[name] = nn.Conv2d(ADAPTER, ADAPTER, 1)
            if stage not in self.crafted:
                continue
            if self.mode == "map":
                self.hc_norm[name] = nn.BatchNorm2d(k)
                self.hc[name] = nn.Conv2d(k, ADAPTER, 1, bias=False)
            else:
                dims, flat = PCA_DIMS[stage], k * GRID[stage] ** 2
                self.register_buffer(f"pca_mean{stage}", torch.zeros(flat))
                self.register_buffer(f"pca_basis{stage}", torch.zeros(dims, flat))
                self.hc_norm[name] = nn.BatchNorm1d(dims)
                self.hc[name] = nn.Linear(dims, 2 * ADAPTER, bias=False)
            nn.init.zeros_(self.hc[name].weight)
        self.project = nn.Sequential(
            nn.Linear(2 * ADAPTER * len(self.stages) + 1, width), nn.GELU()
        )
        self.temporal = nn.Sequential(
            nn.Conv1d(width, width, 3, padding=1),
            nn.GELU(),
            nn.Conv1d(width, width, 3, padding=1),
            nn.GELU(),
        )

    def _pca(self, stage: int, maps: Tensor) -> Tensor:
        mean = getattr(self, f"pca_mean{stage}")
        basis = getattr(self, f"pca_basis{stage}")
        return (maps.flatten(1) - mean) @ basis.T

    @torch.no_grad()
    def fit_pca(self, samples, device: torch.device) -> None:
        """Fit each stage's PCA on the hand-crafted maps of the training windows."""
        parts = {stage: [] for stage in self.crafted}
        for sample in samples:
            for stage, rows in parts.items():
                rows += [
                    sample[f"{region}_mlhc{stage}"].float().flatten(1)
                    for region in ("pre", "event", "post")
                ]
        for stage in self.crafted:
            rows = torch.cat(parts[stage]).to(device)
            mean = rows.mean(0)
            _, _, vh = torch.linalg.svd(rows - mean, full_matrices=False)
            getattr(self, f"pca_mean{stage}").copy_(mean)
            getattr(self, f"pca_basis{stage}").copy_(vh[: PCA_DIMS[stage]])

    def forward(self, inputs: dict[str, Tensor]) -> list[Tensor]:
        """Per region, [B, WINDOWS, width] tokens."""
        regions = ("pre", "event", "post")
        first = inputs[f"pre_mlvst{self.stages[0]}"]
        batch = first.shape[0]
        pooled = []
        for stage in self.stages:
            name = str(stage)
            maps = torch.cat([inputs[f"{r}_mlvst{stage}"] for r in regions]).float()
            maps = maps.flatten(0, 1)  # [3 B W, C, G, G]
            maps = self.norm[name](maps.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            hidden = self.vst[name](maps)
            crafted = None
            if stage in self.crafted:
                crafted = torch.cat([inputs[f"{r}_mlhc{stage}"] for r in regions])
                crafted = crafted.float().flatten(0, 1)
                if self.mode == "map":
                    hidden = hidden + self.hc[name](self.hc_norm[name](crafted))
            hidden = nn.functional.gelu(self.mix[name](nn.functional.gelu(hidden)))
            vector = torch.cat([hidden.mean((2, 3)), hidden.amax((2, 3))], 1)
            if crafted is not None and self.mode == "vector":
                projected = self.hc_norm[name](self._pca(stage, crafted))
                vector = vector + self.hc[name](projected)
            pooled.append(vector)
        tracked = torch.cat([inputs[f"{r}_mltracked"] for r in regions]).float()
        pooled.append(tracked.flatten()[:, None])
        tokens = self.project(torch.cat(pooled, 1)).reshape(3, batch, WINDOWS, -1)
        return [
            self.temporal(region.transpose(1, 2)).transpose(1, 2) for region in tokens
        ]
