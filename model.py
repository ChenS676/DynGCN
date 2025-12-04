import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================
# 基础组件
# =========================

class nconv(nn.Module):
    def __init__(self):
        super(nconv, self).__init__()

    def forward(self, x, A):
        # x: [B, C, N, T], A: [N, N]
        return torch.einsum("ncvl,vw->ncwl", (x, A)).contiguous()


class linear(nn.Module):
    def __init__(self, c_in, c_out):
        super(linear, self).__init__()
        self.mlp = nn.Conv2d(
            c_in, c_out, kernel_size=(1, 1), stride=(1, 1), padding=0, bias=True
        )

    def forward(self, x):
        return self.mlp(x)


# =========================
# PowerMixDual
# =========================

class PowerMixDual(nn.Module):
    """
    融合幂律传播和双图递推：
    - 双图 (固定图 + 自适应图)
    - 每阶传播带有 power-law 系数 alpha_k
    - 不再依赖环境变量，通过构造函数参数控制各类变体
    """
    def __init__(
        self,
        c_in,
        c_out,
        K=3,
        droprate=0.1,
        temperature=1.0,
        diag_mode='self_and_neighbor',
        r_dim=10,
        use_random_base=False,      # 原 GWN_RANDOM_BASE_GRAPH
        disable_second=False,       # 原 GWN_DISABLE_SECOND_GRAPH
        second_graph_fixed=False    # 原 GWN_SECOND_GRAPH_FIXED
    ):
        super().__init__()
        assert K >= 1
        assert diag_mode in ['neighbor', 'self_and_neighbor']

        self.K = K
        self.droprate = float(droprate)
        self.temperature = float(temperature)
        self.diag_mode = diag_mode

        self.use_random_base = bool(use_random_base)
        self.disable_second = bool(disable_second)
        self.second_graph_fixed = bool(second_graph_fixed)

        self.k_convs = nn.ModuleList([nn.Conv2d(c_in, c_out, kernel_size=1) for _ in range(K)])
        self.gates = nn.Parameter(torch.ones(K), requires_grad=True)
        self.power_coef = nn.Parameter(torch.ones(K), requires_grad=True)
        self.last_power_coef = None

        self.r1 = nn.Parameter(torch.randn(1, r_dim), requires_grad=True)

    @staticmethod
    def _apply_diag(A, mode):
        if mode == 'neighbor':
            A = A.clone()
            A.fill_diagonal_(0.0)
            return A
        return A

    def _build_adj_softmax(self, M):
        M = F.relu(M)
        adj = torch.softmax(M / max(self.temperature, 1e-6), dim=1)
        adj = self._apply_diag(adj, self.diag_mode)
        if self.training and self.droprate > 0:
            adj = F.dropout(adj, p=self.droprate)
        return adj

    def _build_adj1_from_A(self, A):
        return self._build_adj_softmax(A)

    def _build_adj2_from_r1(self, N):
        r1 = self.r1
        if r1.size(0) != N:
            r1 = r1.expand(N, -1).contiguous()
        S = r1 @ r1.t()
        return self._build_adj_softmax(S)
    
    def forward(self, x, A_base):
        """
        x: [B, C, N, T]
        A_base: [N, N] 作为基础图
        """
        B, C, N, T = x.shape

        with torch.no_grad():
            self.last_power_coef = self.power_coef.detach().cpu()

        # === 第一条路径使用的基础图（可选择随机） ===
        if self.use_random_base:
            A_work = torch.rand_like(A_base)
            # 可选：强制对称
            # A_work = 0.5 * (A_work + A_work.t())
        else:
            A_work = A_base

        adj_1 = self._build_adj1_from_A(A_work)

        # === 第二条路径：关 / 固定 / 自适应 ===
        if self.disable_second:
            adj_2 = None
        elif self.second_graph_fixed:
            adj_2 = self._build_adj1_from_A(A_work)
        else:
            adj_2 = self._build_adj2_from_r1(N)

        # === 注入 + 幂律递推 ===
        inj = [self.k_convs[k](x) * self.gates[k] for k in range(self.K)]

        # 路一
        z = inj[0].permute(0, 3, 2, 1).contiguous().view(B * T, N, -1)
        for k in range(1, self.K):
            coef = self.power_coef[k]
            z = adj_1 @ z + coef * inj[k].permute(0, 3, 2, 1).contiguous().view(B * T, N, -1)
        z = z.view(B, T, N, -1).permute(0, 3, 2, 1).contiguous()

        # 路二（可选）
        if adj_2 is None:
            z2 = 0
        else:
            z2 = inj[0].permute(0, 3, 2, 1).contiguous().view(B * T, N, -1)
            for k in range(1, self.K):
                coef = self.power_coef[k]
                z2 = adj_2 @ z2 + coef * inj[k].permute(0, 3, 2, 1).contiguous().view(B * T, N, -1)
            z2 = z2.view(B, T, N, -1).permute(0, 3, 2, 1).contiguous()

        return z + z2


# =========================
# Graph WaveNet 主体（PowerMix-only）
# =========================

class gwnet(nn.Module):
    def __init__(
        self,
        device,
        num_nodes,
        dropout=0.3,
        supports=None,
        gcn_bool=True,
        addaptadj=True,
        aptinit=None,
        in_dim=2,
        out_dim=12,
        residual_channels=32,
        dilation_channels=32,
        skip_channels=256,
        end_channels=512,
        kernel_size=2,
        blocks=4,
        layers=2,
        # -------- 原先由环境变量控制的参数，现在改为显式参数 --------
        diag_mode='self_and_neighbor',
        powermix_K=3,
        powermix_droprate=0.1,
        powermix_temperature=1.0,
        use_random_base=False,
        disable_second=False,
        second_graph_fixed=False,
    ):
        super(gwnet, self).__init__()
        self.dropout = dropout
        self.blocks = blocks
        self.layers = layers
        self.gcn_bool = gcn_bool
        self.addaptadj = addaptadj
        self.device = device

        # 现在只使用 PowerMixDual，等价于 self.use_powermix = 1
        self.use_powermix = True
        assert diag_mode in ["neighbor", "self_and_neighbor"]
        self.diag_mode = diag_mode

        self.powermix_K = int(powermix_K)
        self.powermix_droprate = float(powermix_droprate)
        self.powermix_temperature = float(powermix_temperature)
        self.use_random_base = bool(use_random_base)
        self.disable_second = bool(disable_second)
        self.second_graph_fixed = bool(second_graph_fixed)

        # 模块容器（只保留必要的）
        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.residual_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.bn = nn.ModuleList()
        self.powermix_convs = nn.ModuleList()

        self.start_conv = nn.Conv2d(
            in_channels=in_dim,
            out_channels=residual_channels,
            kernel_size=(1, 1)
        )

        # 计算感受野
        receptive_field = 1
        new_dilation = 1
        for _b in range(blocks):
            for _i in range(layers):
                receptive_field += (kernel_size - 1) * new_dilation
                new_dilation *= 2
        self.receptive_field = receptive_field

        # supports
        self.supports = supports
        self.supports_len = len(supports) if supports is not None else 0

        # 自适应邻接
        if gcn_bool and addaptadj:
            if aptinit is None:
                if self.supports is None:
                    self.supports = []
                self.nodevec1 = nn.Parameter(
                    torch.randn(num_nodes, 10).to(device),
                    requires_grad=True
                )
                self.nodevec2 = nn.Parameter(
                    torch.randn(10, num_nodes).to(device),
                    requires_grad=True
                )
                self.supports_len += 1
            else:
                U, S, V = torch.svd(aptinit)
                initemb1 = U[:, :10] @ torch.diag(S[:10].pow(0.5))
                initemb2 = torch.diag(S[:10].pow(0.5)) @ V[:, :10].t()
                self.nodevec1 = nn.Parameter(initemb1.to(device), requires_grad=True)
                self.nodevec2 = nn.Parameter(initemb2.to(device), requires_grad=True)
                self.supports_len += 1

        # 构建层（空间模块仅使用 PowerMixDual）
        new_dilation = 1
        for _b in range(blocks):
            for _i in range(layers):
                # filter & gate
                self.filter_convs.append(
                    nn.Conv2d(
                        residual_channels,
                        dilation_channels,
                        kernel_size=(1, kernel_size),
                        dilation=new_dilation
                    )
                )
                self.gate_convs.append(
                    nn.Conv2d(
                        residual_channels,
                        dilation_channels,
                        kernel_size=(1, kernel_size),
                        dilation=new_dilation
                    )
                )

                # residual & skip
                self.residual_convs.append(
                    nn.Conv2d(dilation_channels, residual_channels, kernel_size=(1, 1))
                )
                self.skip_convs.append(
                    nn.Conv2d(dilation_channels, skip_channels, kernel_size=(1, 1))
                )
                self.bn.append(nn.BatchNorm2d(residual_channels))

                # 仅 PowerMixDual，一路 or 纯时间卷积由 gcn_bool 控制
                if gcn_bool and self.use_powermix:
                    self.powermix_convs.append(
                        PowerMixDual(
                            c_in=dilation_channels,
                            c_out=residual_channels,
                            K=self.powermix_K,
                            droprate=self.powermix_droprate,
                            temperature=self.powermix_temperature,
                            diag_mode=self.diag_mode,
                            r_dim=10,
                            use_random_base=self.use_random_base,
                            disable_second=self.disable_second,
                            second_graph_fixed=self.second_graph_fixed
                        )
                    )
                else:
                    self.powermix_convs.append(None)

                new_dilation *= 2

        self.end_conv_1 = nn.Conv2d(
            skip_channels, end_channels, kernel_size=(1, 1), bias=True
        )
        self.end_conv_2 = nn.Conv2d(
            end_channels, out_dim, kernel_size=(1, 1), bias=True
        )

    def _build_adaptive_adj(self):
        adp = F.softmax(F.relu(torch.mm(self.nodevec1, self.nodevec2)), dim=1)
        return adp

    def _collect_supports(self):
        sup = []
        if self.supports is not None:
            sup += self.supports
        if self.gcn_bool and self.addaptadj:
            sup.append(self._build_adaptive_adj())
        return sup if len(sup) > 0 else None

    def forward(self, input):
        # input: [B, C_in, N, T_in]
        in_len = input.size(3)
        if in_len < self.receptive_field:
            x = F.pad(input, (self.receptive_field - in_len, 0, 0, 0))
        else:
            x = input

        x = self.start_conv(x)
        skip = 0

        new_supports = self._collect_supports() if self.gcn_bool else None

        layer_idx = 0
        for _b in range(self.blocks):
            for _i in range(self.layers):
                residual = x
                filt = torch.tanh(self.filter_convs[layer_idx](residual))
                gate = torch.sigmoid(self.gate_convs[layer_idx](residual))
                x = filt * gate

                # skip
                s = self.skip_convs[layer_idx](x)
                try:
                    skip = skip[:, :, :, -s.size(3):]
                except Exception:
                    skip = 0
                skip = s + skip

                # 空间聚合：只用 PowerMixDual，否则退化为 1x1 残差卷积
                if (
                    self.gcn_bool
                    and (new_supports is not None)
                    and (self.powermix_convs[layer_idx] is not None)
                ):
                    if len(new_supports) > 0:
                        A_base = new_supports[0]
                    else:
                        A_base = self._build_adaptive_adj()
                    x = self.powermix_convs[layer_idx](x, A_base)
                else:
                    x = self.residual_convs[layer_idx](x)

                # 残差 & BN
                x = x + residual[:, :, :, -x.size(3):]
                x = self.bn[layer_idx](x)
                layer_idx += 1

        x = F.relu(skip)
        x = F.relu(self.end_conv_1(x))
        x = self.end_conv_2(x)
        return x

