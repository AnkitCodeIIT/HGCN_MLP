import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from torch.nn.modules.module import Module

from math_utils import arcosh, cosh, sinh, artanh, tanh

def get_dim_act_curv(param):
    """
    Helper function to get dimension and activation at every layer.
    :param args:
    :return:
    """
    if not param["act"]:
        act = lambda x: x
    else:
        act = getattr(F, param["act"])
    acts = [act] * (param["num_layers"] - 1)
    dims = [param["feat_dim"]] + ([param["hidden_dim"]] * (param["num_layers"] - 1))
    n_curvatures = param["num_layers"] - 1
    if param["curvatures"] is None:
        # create list of trainable curvature parameters
        curvatures = [nn.Parameter(torch.Tensor([1.])) for _ in range(n_curvatures)]
    else:
        # fixed curvature
        curvatures = [torch.tensor([param["curvatures"]]) for _ in range(n_curvatures)]
    return dims, acts, curvatures

class DenseAtt(nn.Module):
    def __init__(self, in_features, dropout):
        super(DenseAtt, self).__init__()
        self.dropout = dropout
        self.linear = nn.Linear(2 * in_features, 1, bias=True)
        self.in_features = in_features

    def forward (self, x, adj):
        n = x.size(0)
        # n x 1 x d
        x_left = torch.unsqueeze(x, 1)
        x_left = x_left.expand(-1, n, -1)
        # 1 x n x d
        x_right = torch.unsqueeze(x, 0)
        x_right = x_right.expand(n, -1, -1)

        x_cat = torch.cat((x_left, x_right), dim=2)
        att_adj = self.linear(x_cat).squeeze()
        att_adj = F.sigmoid(att_adj)
        att_adj = torch.mul(adj.to_dense(), att_adj)
        return att_adj

class Hyperboloid:    
    def __init__(self, ):
        super(Hyperboloid, self).__init__()
        # self.name = 'PoincareBall'
        self.name = 'Hyperboloid'
        self.min_norm = 1e-15
        self.eps = {torch.float32: 1e-2, torch.float64: 1e-5}

    def sqdist(self, p1, p2, c):
        sqrt_c = c ** 0.5
        dist_c = artanh(
            sqrt_c * self.mobius_add(-p1, p2, c, dim=-1).norm(dim=-1, p=2, keepdim=False)
        )
        dist = dist_c * 2 / sqrt_c
        return dist ** 2

    def _lambda_x(self, x, c):
        x_sqnorm = torch.sum(x.data.pow(2), dim=-1, keepdim=True)
        return 2 / (1. - c * x_sqnorm).clamp_min(self.min_norm)

    def egrad2rgrad(self, p, dp, c):
        lambda_p = self._lambda_x(p, c)
        dp /= lambda_p.pow(2)
        return dp

    def proj(self, x, c):
        norm = torch.clamp_min(x.norm(dim=-1, keepdim=True, p=2), self.min_norm)
        maxnorm = (1 - self.eps[x.dtype]) / (c ** 0.5)
        cond = norm > maxnorm
        projected = x / norm * maxnorm
        return torch.where(cond, projected, x)

    def proj_tan(self, u, p, c):
        return u

    def proj_tan0(self, u, c):
        return u

    def expmap(self, u, p, c):
        sqrt_c = c ** 0.5
        u_norm = u.norm(dim=-1, p=2, keepdim=True).clamp_min(self.min_norm)
        second_term = (
                tanh(sqrt_c / 2 * self._lambda_x(p, c) * u_norm)
                * u
                / (sqrt_c * u_norm)
        )
        gamma_1 = self.mobius_add(p, second_term, c)
        return gamma_1

    def logmap(self, p1, p2, c):
        sub = self.mobius_add(-p1, p2, c)
        sub_norm = sub.norm(dim=-1, p=2, keepdim=True).clamp_min(self.min_norm)
        lam = self._lambda_x(p1, c)
        sqrt_c = c ** 0.5
        return 2 / sqrt_c / lam * artanh(sqrt_c * sub_norm) * sub / sub_norm

    def expmap0(self, u, c):
        sqrt_c = c ** 0.5
        u_norm = torch.clamp_min(u.norm(dim=-1, p=2, keepdim=True), self.min_norm)
        gamma_1 = tanh(sqrt_c * u_norm) * u / (sqrt_c * u_norm)
        return gamma_1

    def logmap0(self, p, c):
        sqrt_c = c ** 0.5
        p_norm = p.norm(dim=-1, p=2, keepdim=True).clamp_min(self.min_norm)
        scale = 1. / sqrt_c * artanh(sqrt_c * p_norm) / p_norm
        return scale * p

    def mobius_add(self, x, y, c, dim=-1):
        x2 = x.pow(2).sum(dim=dim, keepdim=True)
        y2 = y.pow(2).sum(dim=dim, keepdim=True)
        xy = (x * y).sum(dim=dim, keepdim=True)
        num = (1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y
        denom = 1 + 2 * c * xy + c ** 2 * x2 * y2
        denom = denom.clamp_min(self.min_norm)
        # Also clamp to prevent overflow
        # denom = denom.clamp_max(1e10)
        return num / denom

    def mobius_matvec(self, m, x, c):
        sqrt_c = c ** 0.5
        x_norm = x.norm(dim=-1, keepdim=True, p=2).clamp_min(self.min_norm)
        #mx = F.linear(input=x, weight=m, bias=None) 
        mx = x @ m.transpose(-1, -2)
        mx_norm = mx.norm(dim=-1, keepdim=True, p=2).clamp_min(self.min_norm)
        res_c = tanh(mx_norm / x_norm * artanh(sqrt_c * x_norm)) * mx / (mx_norm * sqrt_c)
        
        # Use boolean condition instead of uint8
        cond = (mx == 0).all(dim=-1, keepdim=True)  # Check if all elements are zero
        res_0 = torch.zeros(1, dtype=res_c.dtype, device=res_c.device)
        
        res = torch.where(cond, res_0, res_c)
        return res

        """
        # Safe norms with more aggressive clamping
        x_norm = torch.clamp_min(x.norm(dim=-1, keepdim=True, p=2), 1e-7)
        mx = x @ m.transpose(-1, -2)
        mx_norm = torch.clamp_min(mx.norm(dim=-1, keepdim=True, p=2), 1e-7)
        
        # Safe ratio to prevent extreme values
        ratio = mx_norm / x_norm
        ratio = torch.clamp(ratio, min=1e-7, max=1e7)  # Prevent division by tiny numbers
        
        # CRITICAL: artanh argument MUST be < 1
        sqrt_c_x_norm = sqrt_c * x_norm
        sqrt_c_x_norm = torch.clamp(sqrt_c_x_norm, max=0.999999)  # Must be < 1!
        
        # Safe artanh
        artanh_term = artanh(sqrt_c_x_norm)
        
        # Clamp tanh argument to prevent overflow
        tanh_arg = ratio * artanh_term
        tanh_arg = torch.clamp(tanh_arg, min=-15, max=15)  # tanh(±15) ≈ ±1
        
        tanh_term = torch.tanh(tanh_arg)
        
        # Safe division
        denominator = mx_norm * sqrt_c
        denominator = torch.clamp_min(denominator, 1e-10)
        
        res = tanh_term * mx / denominator
        
        # Handle near-zero mx case
        zero_mask = (mx_norm.squeeze(-1) < 1e-10)
        if zero_mask.any():
            res[zero_mask] = 0
        
        # Final NaN check and fix
        if torch.isnan(res).any():
            nan_mask = torch.isnan(res)
            res = torch.where(nan_mask, torch.zeros_like(res), res)
        return res"""

    def init_weights(self, w, c, irange=1e-5):
        w.data.uniform_(-irange, irange)
        return w

    def _gyration(self, u, v, w, c, dim: int = -1):
        u2 = u.pow(2).sum(dim=dim, keepdim=True)
        v2 = v.pow(2).sum(dim=dim, keepdim=True)
        uv = (u * v).sum(dim=dim, keepdim=True)
        uw = (u * w).sum(dim=dim, keepdim=True)
        vw = (v * w).sum(dim=dim, keepdim=True)
        c2 = c ** 2
        a = -c2 * uw * v2 + c * vw + 2 * c2 * uv * vw
        b = -c2 * vw * u2 - c * uw
        d = 1 + 2 * c * uv + c2 * u2 * v2
        return w + 2 * (a * u + b * v) / d.clamp_min(self.min_norm)

    def inner(self, x, c, u, v=None, keepdim=False):
        if v is None:
            v = u
        lambda_x = self._lambda_x(x, c)
        return lambda_x ** 2 * (u * v).sum(dim=-1, keepdim=keepdim)

    def ptransp(self, x, y, u, c):
        lambda_x = self._lambda_x(x, c)
        lambda_y = self._lambda_x(y, c)
        return self._gyration(y, -x, u, c) * lambda_x / lambda_y

    def ptransp_(self, x, y, u, c):
        lambda_x = self._lambda_x(x, c)
        lambda_y = self._lambda_x(y, c)
        return self._gyration(y, -x, u, c) * lambda_x / lambda_y

    def ptransp0(self, x, u, c):
        lambda_x = self._lambda_x(x, c)
        return 2 * u / lambda_x.clamp_min(self.min_norm)

    def to_hyperboloid(self, x, c):
        K = 1./ c
        sqrtK = K ** 0.5
        sqnorm = torch.norm(x, p=2, dim=1, keepdim=True) ** 2
        return sqrtK * torch.cat([K + sqnorm, 2 * sqrtK * x], dim=1) / (K - sqnorm)

class HyperbolicGraphConvolution(nn.Module):
    """
    Hyperbolic graph convolution layer.
    """

    def __init__(self, in_features, out_features, c_in, c_out, dropout, act, use_bias, use_att, local_agg):
        super(HyperbolicGraphConvolution, self).__init__()
        self.linear = HypLinear(in_features, out_features, c_in, dropout, use_bias)
        self.agg = HypAgg(c_in, out_features, dropout, use_att, local_agg)
        self.hyp_act = HypAct(c_in, c_out, act)

    def forward(self, input):
        x, adj = input
        # print(f"  HyperbolicGraphConvolution.forward()")
        # print(f"    Input x range: [{x.min():.6f}, {x.max():.6f}]")
        
        h = self.linear.forward(x)
        # print(f"    After HypLinear - range: [{h.min():.6f}, {h.max():.6f}]")
        # if torch.isnan(h).any():
        #     print("    ERROR: NaN after HypLinear!")
        #     return None, None
        
        h = self.agg.forward(h, adj)
        # print(f"    After HypAgg - range: [{h.min():.6f}, {h.max():.6f}]")
        # if torch.isnan(h).any():
        #     print("    ERROR: NaN after HypAgg!")
        #     return None, None
        
        h = self.hyp_act.forward(h)
        # print(f"    After HypAct - range: [{h.min():.6f}, {h.max():.6f}]")
        # if torch.isnan(h).any():
        #     print("    ERROR: NaN after HypAct!")
        #     return None, None
        output = h, adj
        return output


class HypLinear(nn.Module):
    """
    Hyperbolic linear layer.
    """

    def __init__(self, in_features, out_features, c, dropout, use_bias):
        super(HypLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.c = c
        self.dropout = dropout
        self.use_bias = use_bias
        self.bias = nn.Parameter(torch.Tensor(out_features))
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.manifold = Hyperboloid()
        self.reset_parameters()

    def reset_parameters(self):
        init.xavier_uniform_(self.weight, gain=math.sqrt(2))
        init.constant_(self.bias, 0)

    def forward(self, x):
        drop_weight = F.dropout(self.weight, self.dropout, training=self.training)
        c = self.c.abs().clamp(min=1e-6, max=1.0) if isinstance(self.c, nn.Parameter) else self.c
        mv = self.manifold.mobius_matvec(drop_weight, x, c)
        res = self.manifold.proj(mv, c)
        if self.use_bias:
            bias = self.manifold.proj_tan0(self.bias.view(1, -1), c)
            hyp_bias = self.manifold.expmap0(bias, c)
            hyp_bias = self.manifold.proj(hyp_bias, c)
            res = self.manifold.mobius_add(res, hyp_bias, c=c)
            res = self.manifold.proj(res, c)
        return res

    def extra_repr(self):
        return 'in_features={}, out_features={}, c={}'.format(
            self.in_features, self.out_features, self.c
        )


class HypAgg(Module):
    """
    Hyperbolic aggregation layer.
    """

    def __init__(self, c, in_features, dropout, use_att, local_agg):
        super(HypAgg, self).__init__()
        self.c = c
        self.manifold = Hyperboloid()
        self.in_features = in_features
        self.dropout = dropout
        self.local_agg = local_agg
        self.use_att = use_att
        if self.use_att:
            self.att = DenseAtt(in_features, dropout)

    def forward(self, x, adj):
        x = self.manifold.proj(x, c=self.c)   
        x_tangent = self.manifold.logmap0(x, c=self.c)
        if self.use_att:
            if self.local_agg:
                x_local_tangent = []
                for i in range(x.size(0)):
                    x_local_tangent.append(self.manifold.logmap(x[i], x, c=self.c))
                x_local_tangent = torch.stack(x_local_tangent, dim=0)
                adj_att = self.att(x_tangent, adj)
                att_rep = adj_att.unsqueeze(-1) * x_local_tangent
                support_t = torch.sum(adj_att.unsqueeze(-1) * x_local_tangent, dim=1)
                output = self.manifold.proj(self.manifold.expmap(x, support_t, c=self.c), c=self.c)
                return output
            else:
                adj_att = self.att(x_tangent, adj)
                support_t = torch.matmul(adj_att, x_tangent)
        else:
            support_t = torch.spmm(adj, x_tangent)
        output = self.manifold.proj(self.manifold.expmap0(support_t, c=self.c), c=self.c)
        return output

    def extra_repr(self):
        return 'c={}'.format(self.c)


class HypAct(Module):
    """
    Hyperbolic activation layer.
    """

    def __init__(self, c_in, c_out, act):
        super(HypAct, self).__init__()
        self.c_in = c_in
        self.c_out = c_out
        self.act = act
        self.manifold = Hyperboloid()

    def forward(self, x):
        xt = self.act(self.manifold.logmap0(x, c=self.c_in))
        xt = self.manifold.proj_tan0(xt, c=self.c_out)
        return self.manifold.proj(self.manifold.expmap0(xt, c=self.c_out), c=self.c_out)

    def extra_repr(self):
        return 'c_in={}, c_out={}'.format(
            self.c_in, self.c_out
        )