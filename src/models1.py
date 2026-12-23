import copy
import numpy as np
from scipy.stats import entropy
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from dgl.nn import GraphConv, SAGEConv, GATConv
from utils import *
from hyperboloid import *
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class Linear(nn.Module):
    """
    Simple Linear layer with dropout.
    """

    def __init__(self, in_features, out_features, dropout, act, use_bias):
        super(Linear, self).__init__()
        self.dropout = dropout
        self.linear = nn.Linear(in_features, out_features, use_bias)
        self.act = act

    def forward(self, x):
        hidden = self.linear.forward(x)
        hidden = F.dropout(hidden, self.dropout, training=self.training)
        out = self.act(hidden)
        return out


class MLP(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim, output_dim, dropout_ratio, norm_type='none'):
        super(MLP, self).__init__()
        self.num_layers = num_layers
        self.norm_type = norm_type
        self.dropout = nn.Dropout(dropout_ratio)
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()

        if num_layers == 1:
            self.layers.append(nn.Linear(input_dim, output_dim))
        else:
            self.layers.append(nn.Linear(input_dim, hidden_dim))
            if self.norm_type == "batch":
                self.norms.append(nn.BatchNorm1d(hidden_dim))
            elif self.norm_type == "layer":
                self.norms.append(nn.LayerNorm(hidden_dim))

            for i in range(num_layers - 2):
                self.layers.append(nn.Linear(hidden_dim, hidden_dim))
                if self.norm_type == "batch":
                    self.norms.append(nn.BatchNorm1d(hidden_dim))
                elif self.norm_type == "layer":
                    self.norms.append(nn.LayerNorm(hidden_dim))

            self.layers.append(nn.Linear(hidden_dim, output_dim))

    def forward(self, feats):
        h = feats
        h_list = []

        for l, layer in enumerate(self.layers):
            h = layer(h)
            if l != self.num_layers - 1:
                if self.norm_type != "none":
                    h = self.norms[l](h)
                h = F.relu(h)
                h = self.dropout(h)
            h_list.append(h)

        return h_list, h


class GCN(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim, output_dim, dropout_ratio, activation):
        super(GCN, self).__init__()
        self.num_layers = num_layers
        self.dropout = nn.Dropout(dropout_ratio)
        self.layers = nn.ModuleList()

        if num_layers == 1:
            self.layers.append(GraphConv(input_dim, output_dim, activation=activation))
        else:
            self.layers.append(GraphConv(input_dim, hidden_dim, activation=activation))
            for i in range(num_layers - 2):
                self.layers.append(GraphConv(hidden_dim, hidden_dim, activation=activation))
            self.layers.append(GraphConv(hidden_dim, output_dim))

    def forward(self, g, feats):
        h = feats
        h_list = []

        for l, layer in enumerate(self.layers):
            h = layer(g, h)
            if l != self.num_layers - 1:
                h = self.dropout(h)
            h_list.append(h)
            
        return h_list, h

class GAT(nn.Module):
    def __init__(
        self,num_layers, input_dim, hidden_dim, output_dim, dropout_ratio, activation, num_heads=4, attn_drop=0.3, negative_slope=0.2, residual=False):
        super(GAT, self).__init__()
        hidden_dim //= num_heads
        self.num_layers = num_layers
        self.layers = nn.ModuleList()

        heads = ([num_heads] * num_layers) + [1]

        self.layers.append(GATConv(input_dim, hidden_dim, heads[0], dropout_ratio, attn_drop, negative_slope, False, activation))
        for l in range(1, num_layers - 1):
            self.layers.append(GATConv(hidden_dim * heads[l-1], hidden_dim, heads[l], dropout_ratio, attn_drop, negative_slope, residual, activation))
        self.layers.append(GATConv(hidden_dim * heads[-2], output_dim, heads[-1], dropout_ratio, attn_drop, negative_slope, residual, None))

    def forward(self, g, feats):
        h = feats
        h_list = []

        for l, layer in enumerate(self.layers):
            h = layer(g, h)
            if l != self.num_layers - 1:
                h = h.flatten(1)
            else:
                h = h.mean(1)
            h_list.append(h)

        return h_list, h


class GraphSAGE(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim, output_dim, dropout_ratio, activation):
        super(GraphSAGE, self).__init__()
        self.num_layers = num_layers
        self.dropout = nn.Dropout(dropout_ratio)
        self.layers = nn.ModuleList()
        self.activation = activation

        if num_layers == 1:
            self.layers.append(SAGEConv(input_dim, output_dim, aggregator_type='gcn'))
        else:
            self.layers.append(SAGEConv(input_dim, hidden_dim, aggregator_type='gcn'))
            for i in range(num_layers - 2):
                self.layers.append(SAGEConv(hidden_dim, hidden_dim, aggregator_type='gcn'))
            self.layers.append(SAGEConv(hidden_dim, output_dim, aggregator_type='gcn'))

    def forward(self, g, feats,emb=0):
        h = feats
        h_list = []

        for l, layer in enumerate(self.layers):
            h = layer(g, h)
            if l != self.num_layers - 1:
                h = self.activation(h)
                h = self.dropout(h)
            h_list.append(h)
            
        return h_list, h

class HGCN(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim, output_dim,
                 dropout_ratio, activation, c, bias=True,
                 use_att=False, local_agg=False):
        super(HGCN, self).__init__()
        assert num_layers > 1, "HGCN requires num_layers > 1"

        self.num_layers = num_layers
        self.c = c
        self.dropout = nn.Dropout(dropout_ratio)
        self.manifold = Hyperboloid()
        self.curvatures = nn.ParameterList([
                nn.Parameter(torch.Tensor([1.])) for _ in range(num_layers + 1)
            ])
        self.layers = nn.ModuleList()

        # First layer: input_dim → hidden_dim
        self.layers.append(HyperbolicGraphConvolution(
            input_dim, hidden_dim,
            self.curvatures[0], self.curvatures[1],
            dropout_ratio, activation, bias, use_att, local_agg
        ))

        # Hidden layers: hidden_dim → hidden_dim
        for i in range(1, num_layers - 1):
            self.layers.append(HyperbolicGraphConvolution(
                hidden_dim, hidden_dim,
                self.curvatures[i], self.curvatures[i + 1],
                dropout_ratio, activation, bias, use_att, local_agg
            ))

        # Output layer: hidden_dim → output_dim, identity activation
        # self.layers.append(HyperbolicGraphConvolution(
        #     hidden_dim, output_dim,
        #     self.curvatures[num_layers - 1], self.curvatures[num_layers],
        #     dropout_ratio, activation, bias, use_att, local_agg
        # ))

        # Decoder: tangent space → class logits
        self.decoder = Linear(hidden_dim, output_dim, dropout_ratio, lambda x: x, bias)

    def get_c(self, i):
        c = self.curvatures[i]
        if isinstance(c, nn.Parameter):
            return c.abs().clamp(min=1e-6, max=1.0)  # keep c in (0, 1]
        return c


    def compute_metrics(self, embeddings, data, split):
        idx = data[f'idx_{split}']
        output = self.decode(embeddings, data['adj_train_norm'], idx)
        loss = F.nll_loss(output, data['labels'][idx], self.weights)
        acc, f1 = acc_f1(output, data['labels'][idx], average=self.f1_average)
        metrics = {'loss': loss, 'acc': acc, 'f1': f1}
        return metrics

    def forward(self, adj, feat):
        if torch.isnan(feat).any():
            print("Warning: NaN in input features!")

        # Lift into hyperbolic space
        feat_tan = self.manifold.proj_tan0(feat, self.curvatures[0])
        h = self.manifold.expmap0(feat_tan, c=self.curvatures[0])
        h = self.manifold.proj(h, c=self.curvatures[0])

        h_list = []
        for l, layer in enumerate(self.layers):
            h, _ = layer((h, adj))
            if l != self.num_layers - 1:
                h = self.dropout(h)
            h_list.append(h)

        h = self.manifold.proj(h, c=self.curvatures[-1])   # guard before logmap0
        # Map back to tangent space and decode
        if torch.isnan(h).any():
            print("NaN h")
            exit()

        h_tangent = self.manifold.proj_tan0(
            self.manifold.logmap0(h, c=self.curvatures[-1]),
            c=self.curvatures[-1]
        )
        if torch.isnan(h_tangent).any():
            print("NaN h_tangent")
            exit()

        out = self.decoder(h_tangent)
        return h_list, out
    
class Model(nn.Module):
    def __init__(self, param, model_type=None):
        super(Model, self).__init__()
        self.param = param

        if model_type == 'teacher':
            self.model_name = param["teacher"]
        else:
            self.model_name = param["student"]

        if "MLP" in self.model_name:
            self.encoder = MLP(
                num_layers=param["num_layers"],
                input_dim=param["feat_dim"],
                hidden_dim=param["hidden_dim"],
                output_dim=param["label_dim"],
                dropout_ratio=param["dropout_s"],
                norm_type=param["norm_type"],
            )
        elif "HGCN" in self.model_name:
            self.encoder = HGCN(
                num_layers=param["num_layers"],
                input_dim=param["feat_dim"],     # ← was missing before
                hidden_dim=param["hidden_dim"],
                output_dim=param["label_dim"],
                dropout_ratio=param["dropout_t"],
                activation=F.relu,
                c=param["curvatures"],
            )
        elif "GCN" in self.model_name:
            self.encoder = GCN(
                num_layers=param["num_layers"],
                input_dim=param["feat_dim"],
                hidden_dim=param["hidden_dim"],
                output_dim=param["label_dim"],
                dropout_ratio=param["dropout_t"],
                activation=F.relu,
            )
        elif "GAT" in self.model_name:
            self.encoder = GAT(
                num_layers=param["num_layers"],
                input_dim=param["feat_dim"],
                hidden_dim=param["hidden_dim"],
                output_dim=param["label_dim"],
                dropout_ratio=param["dropout_t"],
                activation=F.relu,
            )
        elif "SAGE" in self.model_name:
            self.encoder = GraphSAGE(
                num_layers=param["num_layers"],
                input_dim=param["feat_dim"],
                hidden_dim=param["hidden_dim"],
                output_dim=param["label_dim"],
                dropout_ratio=param["dropout_t"],
                activation=F.relu,
            )

    def forward(self, g, feats):
        if "MLP" in self.model_name:
            return self.encoder(feats)[1]

        elif "HGCN" in self.model_name:
            # Build sparse adj matrix from DGL graph
            adj = None
            if g is not None:
                adj = g.adj().to_dense().to(feats.device)
                # Add self-loops
                adj = adj + torch.eye(adj.size(0), device=adj.device)
                # Symmetric normalization D^{-1/2} A D^{-1/2}
                deg = adj.sum(dim=1).clamp(min=1)
                deg_inv_sqrt = deg.pow(-0.5)
                adj = deg_inv_sqrt.unsqueeze(1) * adj * deg_inv_sqrt.unsqueeze(0)
 

            # Normalize features before lifting to hyperbolic space
            feats_norm = feats / (feats.norm(dim=1, keepdim=True) + 1e-5)

            # encoder returns (h_list, logits) — logits already decoded
            _, logits = self.encoder(adj, feats_norm)
            return logits                          # ← no second classifier

        else:
            return self.encoder(g, feats)[1]


class Com_KD_Prob(nn.Module):
    def __init__(self, param):
        super(Com_KD_Prob, self).__init__()
        self.param = param

        self.power = param['init_power']
        self.momentum = param['momentum']
        self.bins_num = param['bins_num']
        self.noise_level = 1.0

        self.delta_entropy = None

    def initialization(self, model, g, feats):

        g = g.to(device)

        model.eval()
        data_teacher = model.forward(g, feats).softmax(dim=-1).detach().cpu().numpy()
    
        weight_t = []
        for i in range(data_teacher.shape[0]):
            weight_t.append(entropy(data_teacher[i]))
        weight_t = np.array(weight_t)

        # feats_noise = copy.deepcopy(feats)
        feats_noise = feats + torch.randn(feats.shape[0], feats.shape[1]).to(device) * self.noise_level
        out_noise = model.forward(g, feats_noise).softmax(dim=-1).detach().cpu().numpy()

        weight_s = np.zeros(feats.shape[0])
        for i in range(feats.shape[0]):
            weight_s[i] = np.abs(entropy(out_noise[i]) - weight_t[i])
        self.delta_entropy = weight_s / np.max(weight_s)

    def func(self, x, a):
        return 1 - x ** a

    def fit(self, func, xdata, ydata):
        popt, pcov = curve_fit(func, xdata, ydata, p0 = [self.power])
        return popt[0]

    def updata(self, logits_t, logits_s):

        weight_true = []
        weight_false = []
        for i in range(logits_t.shape[0]):
            if np.argmax(logits_t[i]) == np.argmax(logits_s[i]):
                weight_true.append(self.delta_entropy[i])
            else:
                weight_false.append(self.delta_entropy[i])
        weight_true = np.array(weight_true)
        weight_false = np.array(weight_false)

        hist_t, bins_t = np.histogram(weight_true, bins=self.bins_num, range=(0, 1))
        hist_s, bins_s = np.histogram(weight_false, bins=self.bins_num, range=(0, 1))

        prob = np.zeros(hist_t.shape[0])
        for i in range(hist_t.shape[0]):
            prob[i] = 1.0 * hist_t[i] / (hist_t[i] + hist_s[i] + 1e-6)
        prob = (prob - np.min(prob)) / (np.max(prob) - np.min(prob))
        update_power = self.fit(self.func, bins_t[:-1] + 0.05, prob)
        self.power = self.momentum * self.power + (1-self.momentum) * update_power

    def predict_prob(self):
        return 1 - self.delta_entropy ** self.power


    def plot_fit_curve(self, logits_t, logits_s, labels):

        weight_true = []
        weight_false = []
        for i in range(logits_t.shape[0]):
            if np.argmax(logits_t[i]) == labels[i] and np.argmax(logits_s[i]) == labels[i]:
                weight_true.append(self.delta_entropy[i])
            else:
                weight_false.append(self.delta_entropy[i])
        weight_true = np.array(weight_true)
        weight_false = np.array(weight_false)

        hist_t, bins_t = np.histogram(weight_true, bins=self.bins_num, range=(0, 1))
        hist_s, bins_s = np.histogram(weight_false, bins=self.bins_num, range=(0, 1))

        prob = np.zeros(hist_t.shape[0])
        for i in range(hist_t.shape[0]):
            prob[i] = 1.0 * hist_t[i] / (hist_t[i] + hist_s[i] + 1e-6)
        prob = (prob - np.min(prob)) / (np.max(prob) - np.min(prob))
    
        plt.bar(bins_t[:-1] + 0.05, prob, color = 'r', edgecolor = 'black', alpha = 0.3, width=0.7/self.bins_num)

        x = np.arange(0, 1, 0.001)
        y = 1 - x ** self.power

        plt.plot(x, y)
        plt.grid()

        check_writable('../outputs/images/{}/'.format(self.param['dataset']), overwrite=False)
        plt.savefig('../outputs/images/{}/drowning_{}_{}_{}.png'.format(self.param['dataset'], self.param['init_power'], self.param['momentum'], self.param['seed']), dpi=200)
