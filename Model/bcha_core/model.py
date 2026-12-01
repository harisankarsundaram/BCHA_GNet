import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from bcha_core.ontology import COCO_EDGES, NUM_CLASSES

# ── 1. Graph Definition ──
def get_spatial_graph(num_nodes=17, edges=COCO_EDGES):
    """Creates a normalized adjacency matrix for the physical skeleton."""
    A = np.zeros((num_nodes, num_nodes))
    for i, j in edges:
        A[i, j] = 1
        A[j, i] = 1
    # Add self loops
    A = A + np.eye(num_nodes)
    
    # Normalize
    D = np.sum(A, axis=1)
    D_inv_sqrt = np.power(D, -0.5)
    D_inv_sqrt[np.isinf(D_inv_sqrt)] = 0.
    D_mat_inv_sqrt = np.diag(D_inv_sqrt)
    
    A_norm = D_mat_inv_sqrt @ A @ D_mat_inv_sqrt
    return torch.tensor(A_norm, dtype=torch.float32)

import numpy as np

def normalize_digraph(A):
    # A is a 2D square array
    Dl = np.sum(A, axis=0)
    h, w = A.shape
    Dn = np.zeros((w, w))
    for i in range(w):
        if Dl[i] > 0:
            Dn[i, i] = Dl[i] ** (-1)
    AD = np.dot(A, Dn)
    return AD

def get_spatial_partitioned_graph():
    """Creates the 3-partition adjacency matrix used by PYSKL ST-GCN++ for COCO 17-joints."""
    num_node = 17
    inward = [
        (15, 13), (13, 11), (16, 14), (14, 12), (11, 5), (12, 6),
        (9, 7), (7, 5), (10, 8), (8, 6), (5, 0), (6, 0),
        (1, 0), (3, 1), (2, 0), (4, 2)
    ]
    outward = [(j, i) for (i, j) in inward]
    self_link = [(i, i) for i in range(num_node)]
    
    def edge2mat(link):
        A = np.zeros((num_node, num_node))
        for i, j in link:
            A[j, i] = 1
        return A

    Iden = edge2mat(self_link)
    In = normalize_digraph(edge2mat(inward))
    Out = normalize_digraph(edge2mat(outward))
    A = np.stack((Iden, In, Out))
    return torch.tensor(A, dtype=torch.float32)

class STGCNPlusSpatialConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.num_subsets = 3
        
        # PYSKL layout with adaptive='init' (learned matrix initialized to partitioned graph)
        A = get_spatial_partitioned_graph()
        self.A = nn.Parameter(A.clone())

        # PYSKL unit_gcn logic (conv_pos='pre')
        self.conv = nn.Conv2d(in_channels, out_channels * self.num_subsets, 1)
        self.bn = nn.BatchNorm2d(out_channels)
        
    def forward(self, x):
        # x: [B, C, V, T]
        B, C, V, T = x.shape
        
        x = self.conv(x) # [B, out_channels * 3, V, T]
        x = x.view(B, self.num_subsets, -1, V, T) # [B, 3, out_channels, V, T]
        
        # PYSKL Einsum logic: 'nkctv,kvw->nctw'
        x = x.permute(0, 1, 2, 4, 3).contiguous() # [B, 3, out_channels, T, V]
        x = torch.einsum('nkctv,kvw->nctw', x, self.A).contiguous() # [B, out_channels, T, V]
        
        x = x.permute(0, 1, 3, 2).contiguous() # [B, out_channels, V, T]
        return self.bn(x)

class GraphConv(nn.Module):
    def __init__(self, in_channels, out_channels, num_nodes=17):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, 1)
        self.A = nn.Parameter(get_spatial_graph(num_nodes, COCO_EDGES), requires_grad=False)
        # Adaptive Graph Component (Learned Graph)
        self.B = nn.Parameter(torch.zeros_like(self.A))
        nn.init.uniform_(self.B, -1e-4, 1e-4)
        
    def forward(self, x):
        # x: [B, C, V, T]
        B, C, V, T = x.shape
        x = x.permute(0, 3, 2, 1).contiguous().view(B*T, V, C) # [B*T, V, C]
        
        # Combine Physical and Adaptive graphs
        adj = self.A + self.B
        x = torch.matmul(adj, x) # [B*T, V, C]
        
        x = x.view(B, T, V, C).permute(0, 3, 2, 1).contiguous() # [B, C, V, T]
        
        # Transform node features
        # Flatten V and T to 1D sequence for 1D convolution
        x = x.view(B, C, V*T)
        x = self.conv(x)
        x = x.view(B, -1, V, T)
        return x

class TemporalConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=9, stride=1):
        super().__init__()
        pad = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(in_channels, out_channels, (1, kernel_size), stride=(1, stride), padding=(0, pad))
        self.bn = nn.BatchNorm2d(out_channels)
        
    def forward(self, x):
        # x: [B, C, V, T]
        return self.bn(self.conv(x))

class MultiScaleTemporalBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=9, stride=1):
        super().__init__()
        # 3 branches with different dilations
        self.branch1 = nn.Conv2d(in_channels, out_channels//3, (1, 3), stride=(1, stride), padding=(0, 1), dilation=(1, 1))
        self.branch2 = nn.Conv2d(in_channels, out_channels//3, (1, 3), stride=(1, stride), padding=(0, 2), dilation=(1, 2))
        self.branch3 = nn.Conv2d(in_channels, out_channels - 2*(out_channels//3), (1, 3), stride=(1, stride), padding=(0, 4), dilation=(1, 4))
        self.bn = nn.BatchNorm2d(out_channels)
        
    def forward(self, x):
        # x: [B, C, V, T]
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x3 = self.branch3(x)
        out = torch.cat([x1, x2, x3], dim=1)
        return self.bn(out)

class DilatedTemporalBlock(nn.Module):
    """Serial dilated temporal convolution with explicit dilation parameter.
    Phase 18A-4B: replaces MS-TCN parallel branches with a single dilated conv.
    """
    def __init__(self, in_channels, out_channels, stride=1, dilation=1):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=(1, 3),
            stride=(1, stride),
            padding=(0, dilation),
            dilation=(1, dilation)
        )
        self.bn = nn.BatchNorm2d(out_channels)
        
    def forward(self, x):
        # x: [B, C, V, T]
        return self.bn(self.conv(x))

class GraphAttentionBlock(nn.Module):
    def __init__(self, in_channels, out_channels, num_nodes=17):
        super().__init__()
        self.W = nn.Conv1d(in_channels, out_channels, 1)
        self.a = nn.Parameter(torch.zeros(1, 2 * out_channels, 1, 1))
        nn.init.xavier_normal_(self.a.data, gain=1.414)
        self.leakyrelu = nn.LeakyReLU(0.2)
        
    def forward(self, x):
        # x: [B, C, V, T]
        B, C, V, T = x.shape
        
        # Linear transformation
        x_flat = x.view(B, C, V*T)
        h = self.W(x_flat).view(B, -1, V, T) # [B, out_channels, V, T]
        
        h_mean = h.mean(dim=-1) # [B, out_channels, V]
        
        # Broadcast for pairs: [B, C, V, 1] and [B, C, 1, V]
        h_i = h_mean.unsqueeze(3) # [B, C, V, 1]
        h_j = h_mean.unsqueeze(2) # [B, C, 1, V]
        h_pair = torch.cat([h_i.expand(-1, -1, -1, V), h_j.expand(-1, -1, V, -1)], dim=1) # [B, 2C, V, V]
        
        e = self.leakyrelu(torch.sum(self.a * h_pair, dim=1)) # [B, V, V]
        attention = F.softmax(e, dim=2) # [B, V, V]
        
        h = h.permute(0, 3, 2, 1).contiguous().view(B*T, V, -1) # [B*T, V, C]
        attention_rep = attention.repeat_interleave(T, dim=0) # [B*T, V, V]
        
        out = torch.bmm(attention_rep, h) # [B*T, V, C]
        out = out.view(B, T, V, -1).permute(0, 3, 2, 1).contiguous() # [B, C, V, T]
        
        return out

class CTRGraphConv(nn.Module):
    def __init__(self, in_channels, out_channels, num_nodes=17, groups=8):
        super().__init__()
        self.groups = groups
        self.conv1 = nn.Conv2d(in_channels, out_channels, 1)
        # Channel-wise static graph (grouped)
        self.A = nn.Parameter(get_spatial_graph(num_nodes, COCO_EDGES).unsqueeze(0).repeat(groups, 1, 1), requires_grad=True)
        
        self.conv_q = nn.Conv2d(in_channels, out_channels, 1)
        self.conv_k = nn.Conv2d(in_channels, out_channels, 1)
        
    def forward(self, x):
        # x: [B, C, V, T]
        B, C, V, T = x.shape
        # Dynamic graph
        q = self.conv_q(x).mean(dim=-1) # [B, C_out, V]
        k = self.conv_k(x).mean(dim=-1) # [B, C_out, V]
        
        q = q.view(B, self.groups, -1, V)
        k = k.view(B, self.groups, -1, V)
        
        # [B, groups, V, V]
        dynamic_adj = torch.einsum('bgcv, bgcu -> bgvu', q, k)
        dynamic_adj = torch.tanh(dynamic_adj)
        
        adj = self.A.unsqueeze(0) + dynamic_adj # [B, groups, V, V]
        
        x_trans = self.conv1(x) # [B, C_out, V, T]
        x_trans = x_trans.view(B, self.groups, -1, V, T)
        
        # Multiply graph
        out = torch.einsum('bgvu, bgcut -> bgcvt', adj, x_trans)
        out = out.contiguous().view(B, -1, V, T)
        return out


class STGCN_Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, residual=True, temporal_arch='conv1d', spatial_arch='gcn', dilation=1):
        super().__init__()
        if spatial_arch == 'gat':
            self.gcn = GraphAttentionBlock(in_channels, out_channels)
        elif spatial_arch == 'ctr_gcn':
            self.gcn = CTRGraphConv(in_channels, out_channels)
        elif spatial_arch == 'st_gcn_plus':
            self.gcn = STGCNPlusSpatialConv(in_channels, out_channels)
        else:
            self.gcn = GraphConv(in_channels, out_channels)
            
        if temporal_arch == 'ms_tcn':
            self.tcn = MultiScaleTemporalBlock(out_channels, out_channels, stride=stride)
        elif temporal_arch == 'dilated_tcn':
            self.tcn = DilatedTemporalBlock(out_channels, out_channels, stride=stride, dilation=dilation)
        else:
            self.tcn = TemporalConv(out_channels, out_channels, stride=stride)
        self.relu = nn.ReLU(inplace=True)
        
        if not residual:
            self.residual = lambda x: 0
        elif in_channels == out_channels and stride == 1:
            self.residual = lambda x: x
        else:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=(1, stride)),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        res = self.residual(x)
        x = self.gcn(x)
        x = self.tcn(x)
        return self.relu(x + res)

class DualTemporalSTGCN_Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, residual=True, spatial_arch='gcn'):
        super().__init__()
        # Shared spatial graph
        if spatial_arch == 'gat':
            self.gcn = GraphAttentionBlock(in_channels, out_channels)
        elif spatial_arch == 'ctr_gcn':
            self.gcn = CTRGraphConv(in_channels, out_channels)
        elif spatial_arch == 'st_gcn_plus':
            self.gcn = STGCNPlusSpatialConv(in_channels, out_channels)
        else:
            self.gcn = GraphConv(in_channels, out_channels)
            
        # Independent temporal pathways
        self.tcn_class = MultiScaleTemporalBlock(out_channels, out_channels, stride=stride)
        self.tcn_rep = TemporalConv(out_channels, out_channels, stride=stride)
        
        self.relu_class = nn.ReLU(inplace=True)
        self.relu_rep = nn.ReLU(inplace=True)
        
        # Residuals must be task-specific if they contain learned parameters (Conv/BN)
        if not residual:
            self.residual_class = lambda x: 0
            self.residual_rep = lambda x: 0
        elif in_channels == out_channels and stride == 1:
            self.residual_class = lambda x: x
            self.residual_rep = lambda x: x
        else:
            self.residual_class = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=(1, stride)),
                nn.BatchNorm2d(out_channels)
            )
            self.residual_rep = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=(1, stride)),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x_class, x_rep):
        res_class = self.residual_class(x_class)
        res_rep = self.residual_rep(x_rep)
        
        # Apply shared GCN independently
        spatial_class = self.gcn(x_class)
        spatial_rep = self.gcn(x_rep)
        
        # Apply task-specific TCNs
        out_class = self.relu_class(self.tcn_class(spatial_class) + res_class)
        out_rep = self.relu_rep(self.tcn_rep(spatial_rep) + res_rep)
        return out_class, out_rep

class DecoupledSTGCN_Block(nn.Module):
    """MS-TCN++ Block: Fully decoupled spatial and temporal pathways to prevent gradient interference."""
    def __init__(self, in_channels, out_channels, stride=1, residual=True, spatial_arch='gcn'):
        super().__init__()
        # Independent spatial graphs
        if spatial_arch == 'gat':
            self.gcn_class = GraphAttentionBlock(in_channels, out_channels)
            self.gcn_rep = GraphAttentionBlock(in_channels, out_channels)
        elif spatial_arch == 'ctr_gcn':
            self.gcn_class = CTRGraphConv(in_channels, out_channels)
            self.gcn_rep = CTRGraphConv(in_channels, out_channels)
        elif spatial_arch == 'st_gcn_plus':
            self.gcn_class = STGCNPlusSpatialConv(in_channels, out_channels)
            self.gcn_rep = STGCNPlusSpatialConv(in_channels, out_channels)
        else:
            self.gcn_class = GraphConv(in_channels, out_channels)
            self.gcn_rep = GraphConv(in_channels, out_channels)
            
        # Independent temporal pathways (MS-TCN for class, Conv1D for rep)
        self.tcn_class = MultiScaleTemporalBlock(out_channels, out_channels, stride=stride)
        self.tcn_rep = TemporalConv(out_channels, out_channels, stride=stride)
        
        self.relu_class = nn.ReLU(inplace=True)
        self.relu_rep = nn.ReLU(inplace=True)
        
        if not residual:
            self.residual_class = lambda x: 0
            self.residual_rep = lambda x: 0
        elif in_channels == out_channels and stride == 1:
            self.residual_class = lambda x: x
            self.residual_rep = lambda x: x
        else:
            self.residual_class = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=(1, stride)),
                nn.BatchNorm2d(out_channels)
            )
            self.residual_rep = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=(1, stride)),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x_class, x_rep):
        res_class = self.residual_class(x_class)
        res_rep = self.residual_rep(x_rep)
        
        spatial_class = self.gcn_class(x_class)
        spatial_rep = self.gcn_rep(x_rep)
        
        out_class = self.relu_class(self.tcn_class(spatial_class) + res_class)
        out_rep = self.relu_rep(self.tcn_rep(spatial_rep) + res_rep)
        return out_class, out_rep


class DecoupledSTGCN_Block_NoTCN(nn.Module):
    """E10-A: BCHA without TCN in the repetition pathway."""
    def __init__(self, in_channels, out_channels, stride=1, residual=True, spatial_arch='gcn', dilation=1):
        super().__init__()
        # Independent spatial graphs
        if spatial_arch == 'gat':
            self.gcn_class = GraphAttentionBlock(in_channels, out_channels)
            self.gcn_rep = GraphAttentionBlock(in_channels, out_channels)
        elif spatial_arch == 'ctr_gcn':
            self.gcn_class = CTRGraphConv(in_channels, out_channels)
            self.gcn_rep = CTRGraphConv(in_channels, out_channels)
        elif spatial_arch == 'st_gcn_plus':
            self.gcn_class = STGCNPlusSpatialConv(in_channels, out_channels)
            self.gcn_rep = STGCNPlusSpatialConv(in_channels, out_channels)
        else:
            self.gcn_class = GraphConv(in_channels, out_channels)
            self.gcn_rep = GraphConv(in_channels, out_channels)
            
        # Independent temporal pathways (MS-TCN for class, Bypassed for rep)
        self.tcn_class = MultiScaleTemporalBlock(out_channels, out_channels, stride=stride)
        
        # Bypass temporal convolution, preserve stride pooling
        if stride > 1:
            self.tcn_rep = nn.MaxPool2d((1, 1), stride=(1, stride))
        else:
            self.tcn_rep = nn.Identity()
        
        self.relu_class = nn.ReLU(inplace=True)
        self.relu_rep = nn.ReLU(inplace=True)
        
        if not residual:
            self.residual_class = lambda x: 0
            self.residual_rep = lambda x: 0
        elif in_channels == out_channels and stride == 1:
            self.residual_class = lambda x: x
            self.residual_rep = lambda x: x
        else:
            self.residual_class = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=(1, stride)),
                nn.BatchNorm2d(out_channels)
            )
            self.residual_rep = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=(1, stride)),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x_class, x_rep):
        res_class = self.residual_class(x_class)
        res_rep = self.residual_rep(x_rep)
        
        spatial_class = self.gcn_class(x_class)
        spatial_rep = self.gcn_rep(x_rep)
        
        out_class = self.relu_class(self.tcn_class(spatial_class) + res_class)
        out_rep = self.relu_rep(self.tcn_rep(spatial_rep) + res_rep)
        return out_class, out_rep


class DecoupledSTGCN_Block_NoSTGCN(nn.Module):
    """E10-B: BCHA without DecoupledSTGCN in the repetition pathway."""
    def __init__(self, in_channels, out_channels, stride=1, residual=True, spatial_arch='gcn', dilation=1):
        super().__init__()
        # Independent spatial graphs
        if spatial_arch == 'gat':
            self.gcn_class = GraphAttentionBlock(in_channels, out_channels)
        elif spatial_arch == 'ctr_gcn':
            self.gcn_class = CTRGraphConv(in_channels, out_channels)
        elif spatial_arch == 'st_gcn_plus':
            self.gcn_class = STGCNPlusSpatialConv(in_channels, out_channels)
        else:
            self.gcn_class = GraphConv(in_channels, out_channels)
            
        # Bypass spatial graph convolution, use 1x1 conv to map channels independently per node
        self.gcn_rep = nn.Conv2d(in_channels, out_channels, kernel_size=1)
            
        # Independent temporal pathways (MS-TCN for class, Conv1D for rep)
        self.tcn_class = MultiScaleTemporalBlock(out_channels, out_channels, stride=stride)
        self.tcn_rep = TemporalConv(out_channels, out_channels, stride=stride)
        
        self.relu_class = nn.ReLU(inplace=True)
        self.relu_rep = nn.ReLU(inplace=True)
        
        if not residual:
            self.residual_class = lambda x: 0
            self.residual_rep = lambda x: 0
        elif in_channels == out_channels and stride == 1:
            self.residual_class = lambda x: x
            self.residual_rep = lambda x: x
        else:
            self.residual_class = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=(1, stride)),
                nn.BatchNorm2d(out_channels)
            )
            self.residual_rep = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=(1, stride)),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x_class, x_rep):
        res_class = self.residual_class(x_class)
        res_rep = self.residual_rep(x_rep)
        
        spatial_class = self.gcn_class(x_class)
        spatial_rep = self.gcn_rep(x_rep)
        
        out_class = self.relu_class(self.tcn_class(spatial_class) + res_class)
        out_rep = self.relu_rep(self.tcn_rep(spatial_rep) + res_rep)
        return out_class, out_rep


class DecoupledSTGCN_Block_DilatedCls(nn.Module):
    """Fully decoupled spatial and temporal pathways. Treatment model for Phase 18A-5.
    Uses DilatedTemporalBlock for classification and TemporalConv for repetition."""
    def __init__(self, in_channels, out_channels, stride=1, residual=True, spatial_arch='gcn', dilation=1):
        super().__init__()
        # Independent spatial graphs
        if spatial_arch == 'gat':
            self.gcn_class = GraphAttentionBlock(in_channels, out_channels)
            self.gcn_rep = GraphAttentionBlock(in_channels, out_channels)
        elif spatial_arch == 'ctr_gcn':
            self.gcn_class = CTRGraphConv(in_channels, out_channels)
            self.gcn_rep = CTRGraphConv(in_channels, out_channels)
        elif spatial_arch == 'st_gcn_plus':
            self.gcn_class = STGCNPlusSpatialConv(in_channels, out_channels)
            self.gcn_rep = STGCNPlusSpatialConv(in_channels, out_channels)
        else:
            self.gcn_class = GraphConv(in_channels, out_channels)
            self.gcn_rep = GraphConv(in_channels, out_channels)
            
        # Independent temporal pathways (DilatedTemporalBlock for class, Conv1D for rep)
        self.tcn_class = DilatedTemporalBlock(out_channels, out_channels, stride=stride, dilation=dilation)
        self.tcn_rep = TemporalConv(out_channels, out_channels, stride=stride)
        
        self.relu_class = nn.ReLU(inplace=True)
        self.relu_rep = nn.ReLU(inplace=True)
        
        if not residual:
            self.residual_class = lambda x: 0
            self.residual_rep = lambda x: 0
        elif in_channels == out_channels and stride == 1:
            self.residual_class = lambda x: x
            self.residual_rep = lambda x: x
        else:
            self.residual_class = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=(1, stride)),
                nn.BatchNorm2d(out_channels)
            )
            self.residual_rep = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=(1, stride)),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x_class, x_rep):
        res_class = self.residual_class(x_class)
        res_rep = self.residual_rep(x_rep)
        
        spatial_class = self.gcn_class(x_class)
        spatial_rep = self.gcn_rep(x_rep)
        
        out_class = self.relu_class(self.tcn_class(spatial_class) + res_class)
        out_rep = self.relu_rep(self.tcn_rep(spatial_rep) + res_rep)
        return out_class, out_rep


class DecoupledSTGCN_Block_MatchedRep(nn.Module):
    """Fully decoupled spatial and temporal pathways. Treatment model for Phase 19A-2 C2 Control.
    Uses TemporalConv(k=3) for repetition to match parameters with C3."""
    def __init__(self, in_channels, out_channels, stride=1, residual=True, spatial_arch='gcn', dilation=1):
        super().__init__()
        # Independent spatial graphs
        if spatial_arch == 'gat':
            self.gcn_class = GraphAttentionBlock(in_channels, out_channels)
            self.gcn_rep = GraphAttentionBlock(in_channels, out_channels)
        elif spatial_arch == 'ctr_gcn':
            self.gcn_class = CTRGraphConv(in_channels, out_channels)
            self.gcn_rep = CTRGraphConv(in_channels, out_channels)
        elif spatial_arch == 'st_gcn_plus':
            self.gcn_class = STGCNPlusSpatialConv(in_channels, out_channels)
            self.gcn_rep = STGCNPlusSpatialConv(in_channels, out_channels)
        else:
            self.gcn_class = GraphConv(in_channels, out_channels)
            self.gcn_rep = GraphConv(in_channels, out_channels)
            
        # Independent temporal pathways (MultiScale for class, Matched Conv1D for rep)
        self.tcn_class = MultiScaleTemporalBlock(out_channels, out_channels, stride=stride)
        self.tcn_rep = TemporalConv(out_channels, out_channels, kernel_size=3, stride=stride)
        
        self.relu_class = nn.ReLU(inplace=True)
        self.relu_rep = nn.ReLU(inplace=True)
        
        if not residual:
            self.residual_class = lambda x: 0
            self.residual_rep = lambda x: 0
        elif in_channels == out_channels and stride == 1:
            self.residual_class = lambda x: x
            self.residual_rep = lambda x: x
        else:
            self.residual_class = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=(1, stride)),
                nn.BatchNorm2d(out_channels)
            )
            self.residual_rep = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=(1, stride)),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x_class, x_rep):
        res_class = self.residual_class(x_class)
        res_rep = self.residual_rep(x_rep)
        
        spatial_class = self.gcn_class(x_class)
        spatial_rep = self.gcn_rep(x_rep)
        
        out_class = self.relu_class(self.tcn_class(spatial_class) + res_class)
        out_rep = self.relu_rep(self.tcn_rep(spatial_rep) + res_rep)
        return out_class, out_rep


class DecoupledSTGCN_Block_DilatedRep(nn.Module):
    """Fully decoupled spatial and temporal pathways. Treatment model for Phase 19A.
    Uses TemporalConv for classification and DilatedTemporalBlock for repetition."""
    def __init__(self, in_channels, out_channels, stride=1, residual=True, spatial_arch='gcn', dilation=1):
        super().__init__()
        # Independent spatial graphs
        if spatial_arch == 'gat':
            self.gcn_class = GraphAttentionBlock(in_channels, out_channels)
            self.gcn_rep = GraphAttentionBlock(in_channels, out_channels)
        elif spatial_arch == 'ctr_gcn':
            self.gcn_class = CTRGraphConv(in_channels, out_channels)
            self.gcn_rep = CTRGraphConv(in_channels, out_channels)
        elif spatial_arch == 'st_gcn_plus':
            self.gcn_class = STGCNPlusSpatialConv(in_channels, out_channels)
            self.gcn_rep = STGCNPlusSpatialConv(in_channels, out_channels)
        else:
            self.gcn_class = GraphConv(in_channels, out_channels)
            self.gcn_rep = GraphConv(in_channels, out_channels)
            
        # Independent temporal pathways (MultiScale for class, Dilated for rep)
        self.tcn_class = MultiScaleTemporalBlock(out_channels, out_channels, stride=stride)
        self.tcn_rep = DilatedTemporalBlock(out_channels, out_channels, stride=stride, dilation=dilation)
        
        self.relu_class = nn.ReLU(inplace=True)
        self.relu_rep = nn.ReLU(inplace=True)
        
        if not residual:
            self.residual_class = lambda x: 0
            self.residual_rep = lambda x: 0
        elif in_channels == out_channels and stride == 1:
            self.residual_class = lambda x: x
            self.residual_rep = lambda x: x
        else:
            self.residual_class = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=(1, stride)),
                nn.BatchNorm2d(out_channels)
            )
            self.residual_rep = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=(1, stride)),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x_class, x_rep):
        res_class = self.residual_class(x_class)
        res_rep = self.residual_rep(x_rep)
        
        spatial_class = self.gcn_class(x_class)
        spatial_rep = self.gcn_rep(x_rep)
        
        out_class = self.relu_class(self.tcn_class(spatial_class) + res_class)
        out_rep = self.relu_rep(self.tcn_rep(spatial_rep) + res_rep)
        return out_class, out_rep


# ── 2. Biomechanical Encoder ──
class BiomechanicalEncoder(nn.Module):
    """Projects the 305-dim explicit biomechanical features into a dense latent state."""
    def __init__(self, input_dim=305, out_dim=128, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GroupNorm(16, hidden_dim), # Phase 19D-D
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, out_dim),
            nn.GroupNorm(16, out_dim), # Phase 19D-D
            nn.ReLU()
        )
    def forward(self, x):
        # x: [B, T, 305]
        B, T, D = x.shape
        x = x.view(B*T, D)
        x = self.net(x)
        x = x.view(B, T, -1) # [B, T, out_dim]
        return x

# ── 3. BCHAGraphNet ──
class BCHAGraphNet(nn.Module):
    def __init__(self, in_channels=3, base_channels=64, temporal_arch='conv1d', spatial_arch='gcn'):
        super().__init__()
        self.temporal_arch = temporal_arch
        self.data_bn = nn.BatchNorm1d(in_channels * 17)
        
        if temporal_arch in ['dual', 'decoupled_dual', 'decoupled_dual_dilated', 'decoupled_dual_dilated_rep', 'decoupled_dual_matched_rep', 'e10a_no_tcn', 'e10b_no_stgcn']:
            if temporal_arch == 'decoupled_dual':
                Block = DecoupledSTGCN_Block
            elif temporal_arch == 'e10a_no_tcn':
                Block = DecoupledSTGCN_Block_NoTCN
            elif temporal_arch == 'e10b_no_stgcn':
                Block = DecoupledSTGCN_Block_NoSTGCN
            elif temporal_arch == 'decoupled_dual_dilated':
                Block = DecoupledSTGCN_Block_DilatedCls
            elif temporal_arch == 'decoupled_dual_dilated_rep':
                Block = DecoupledSTGCN_Block_DilatedRep
            elif temporal_arch == 'decoupled_dual_matched_rep':
                Block = DecoupledSTGCN_Block_MatchedRep
            else:
                Block = DualTemporalSTGCN_Block
                
            if temporal_arch in ['decoupled_dual_dilated', 'decoupled_dual_dilated_rep', 'decoupled_dual_matched_rep']:
                dilations = [1, 2, 4, 8, 16]
                self.l1 = Block(in_channels, base_channels, residual=False, spatial_arch=spatial_arch, dilation=dilations[0])
                self.l2 = Block(base_channels, base_channels, spatial_arch=spatial_arch, dilation=dilations[1])
                self.l3 = Block(base_channels, base_channels, spatial_arch=spatial_arch, dilation=dilations[2])
                self.l4 = Block(base_channels, base_channels*2, stride=2, spatial_arch=spatial_arch, dilation=dilations[3])
                self.l5 = Block(base_channels*2, base_channels*2, spatial_arch=spatial_arch, dilation=dilations[4])
            else:
                self.l1 = Block(in_channels, base_channels, residual=False, spatial_arch=spatial_arch)
                self.l2 = Block(base_channels, base_channels, spatial_arch=spatial_arch)
                self.l3 = Block(base_channels, base_channels, spatial_arch=spatial_arch)
                self.l4 = Block(base_channels, base_channels*2, stride=2, spatial_arch=spatial_arch)
                self.l5 = Block(base_channels*2, base_channels*2, spatial_arch=spatial_arch)
        else:
            Block = STGCN_Block
            # Per-block dilation schedule for 'dilated_tcn' temporal arch
            dilations = [1, 2, 4, 8, 16] if temporal_arch == 'dilated_tcn' else [1, 1, 1, 1, 1]
            self.l1 = Block(in_channels, base_channels, residual=False, temporal_arch=temporal_arch, spatial_arch=spatial_arch, dilation=dilations[0])
            self.l2 = Block(base_channels, base_channels, temporal_arch=temporal_arch, spatial_arch=spatial_arch, dilation=dilations[1])
            self.l3 = Block(base_channels, base_channels, temporal_arch=temporal_arch, spatial_arch=spatial_arch, dilation=dilations[2])
            self.l4 = Block(base_channels, base_channels*2, stride=2, temporal_arch=temporal_arch, spatial_arch=spatial_arch, dilation=dilations[3]) # T/2
            self.l5 = Block(base_channels*2, base_channels*2, temporal_arch=temporal_arch, spatial_arch=spatial_arch, dilation=dilations[4])
        
    def forward(self, x):
        # x: [B, T, 17, 3] -> STGCN format: [B, C, V, T]
        B, T, V, C = x.shape
        x = x.permute(0, 3, 2, 1).contiguous() # [B, 3, 17, T]
        
        # BN across feature dimensions (V*C)
        x = x.view(B, C * V, T)
        x = self.data_bn(x)
        x = x.view(B, C, V, T)
        
        if self.temporal_arch in ['dual', 'decoupled_dual', 'decoupled_dual_dilated', 'decoupled_dual_dilated_rep', 'decoupled_dual_matched_rep', 'e10a_no_tcn', 'e10b_no_stgcn']:
            x_class = x
            x_rep = x
            x_class, x_rep = self.l1(x_class, x_rep)
            x_class, x_rep = self.l2(x_class, x_rep)
            x_class, x_rep = self.l3(x_class, x_rep)
            x_class, x_rep = self.l4(x_class, x_rep)
            x_class, x_rep = self.l5(x_class, x_rep) # [B, 128, 17, T/2]
            return x_class, x_rep
        else:
            x = self.l1(x)
            x = self.l2(x)
            x = self.l3(x)
            x = self.l4(x)
            x = self.l5(x) # [B, 128, 17, T/2]
            return x

# ── 4. Deep Biomechanical Injector ──
class DeepBiomechanicalInjector(nn.Module):
    def __init__(self, gcn_channels=128, bio_channels=128, out_channels=256):
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Linear(gcn_channels + bio_channels, out_channels),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
    def forward(self, gcn_feat, bio_feat):
        # gcn_feat: [B, C, V, T'] (T' = T/2 due to stride)
        # bio_feat: [B, T, D]
        
        # Pool GCN spatial nodes
        B, C, V, T_prime = gcn_feat.shape
        gcn_pooled = gcn_feat.mean(dim=2) # [B, C, T']
        
        # Max pool bio_feat time dimension to match T' and preserve peak transients (jerk, accel)
        bio_feat = bio_feat.permute(0, 2, 1) # [B, D, T]
        bio_pooled = F.adaptive_max_pool1d(bio_feat, T_prime) # [B, D, T']
        
        # Concatenate along channel dimension
        fused = torch.cat([gcn_pooled, bio_pooled], dim=1) # [B, C+D, T']
        
        # Apply fusion MLP per-timestep
        fused = fused.permute(0, 2, 1).contiguous().view(B*T_prime, C + bio_feat.shape[1])
        fused = self.fuse(fused)
        fused = fused.view(B, T_prime, -1) # [B, T', out_channels]
        return fused

# ── 5. PLE Multi-Task Routing ──
class Expert(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
    def forward(self, x):
        return self.net(x)

class PLEMultiTaskRouting(nn.Module):
    """
    Progressive Layered Extraction for 4 tasks: Exercise, Reps, Quality, Exertion.
    Uses 1 shared expert and 4 task-specific experts.
    """
    def __init__(self, in_dim=256, expert_dim=128):
        super().__init__()
        # Shared Expert
        self.shared_expert = Expert(in_dim, expert_dim)
        
        # Task Experts
        self.expert_ex  = Expert(in_dim, expert_dim)
        self.expert_rep = Expert(in_dim, expert_dim)
        self.expert_qlt = Expert(in_dim, expert_dim)
        self.expert_exe = Expert(in_dim, expert_dim) # Exertion
        
        # Gating Networks for each task (takes input, outputs weights for Shared vs Specific)
        self.gate_ex  = nn.Linear(in_dim, 2)
        self.gate_rep = nn.Linear(in_dim, 2)
        self.gate_qlt = nn.Linear(in_dim, 2)
        self.gate_exe = nn.Linear(in_dim, 2)
        
        # Task Heads
        self.head_ex  = nn.Linear(expert_dim, NUM_CLASSES) # Classification
        self.head_rep = nn.Linear(expert_dim, 1)           # Rep Phase (Regression/BCE)
        self.head_qlt = nn.Linear(expert_dim, 1)           # Quality Score (Regression)
        self.head_exe = nn.Linear(expert_dim, 1)           # Exertion Proxy (Regression)
        
    def forward(self, x_class, x_rep=None, target_T=None, seq_index=None, bypass_shared_expert=False):
        if x_rep is None:
            x_rep = x_class
            
        # x_class: [B, T', in_dim]
        # x_rep: [B, T', in_dim]
        # Pool temporally for gating
        seq_rep = x_class.mean(dim=1) # [B, in_dim]
        
        # Experts (process temporal sequence)
        e_ex  = self.expert_ex(x_class)
        e_qlt = self.expert_qlt(x_class)
        e_exe = self.expert_exe(x_class)
        
        # Repetition expert exclusively looks at the rep stream!
        e_rep = self.expert_rep(x_rep)
        
        if bypass_shared_expert:
            # Completely eliminate shared expert and shared gating/routing parameters
            r_ex  = e_ex
            r_qlt = e_qlt
            r_exe = e_exe
            r_rep = e_rep
        else:
            e_sh  = self.shared_expert(x_class)   # [B, T', expert_dim]
            
            # Gating Networks for each task (takes input, outputs weights for Shared vs Specific)
            g_ex  = F.softmax(self.gate_ex(seq_rep), dim=1).unsqueeze(1)
            g_qlt = F.softmax(self.gate_qlt(seq_rep), dim=1).unsqueeze(1)
            g_exe = F.softmax(self.gate_exe(seq_rep), dim=1).unsqueeze(1)
            
            # We gate rep using x_rep pooled state
            seq_rep_gating = x_rep.mean(dim=1)
            g_rep = F.softmax(self.gate_rep(seq_rep_gating), dim=1).unsqueeze(1)
            
            # Routing: w1 * Specific + w2 * Shared
            r_ex  = g_ex[:,:,0:1]*e_ex   + g_ex[:,:,1:2]*e_sh
            r_qlt = g_qlt[:,:,0:1]*e_qlt + g_qlt[:,:,1:2]*e_sh
            r_exe = g_exe[:,:,0:1]*e_exe + g_exe[:,:,1:2]*e_sh
            
            # Shared expert needs to be evaluated on x_rep for the rep routing
            e_sh_for_rep = self.shared_expert(x_rep)
            r_rep = g_rep[:,:,0:1]*e_rep + g_rep[:,:,1:2]*e_sh_for_rep
        
        # Output Heads
        # Exercise, Quality, Exertion are sequence-level: pool first
        ex_feat = r_ex.mean(dim=1)
        if seq_index is not None:
            unique_seqs = seq_index.max() + 1
            sums = torch.zeros(unique_seqs, ex_feat.shape[1], device=ex_feat.device)
            sums.scatter_add_(0, seq_index.unsqueeze(1).expand(-1, ex_feat.shape[1]), ex_feat)
            counts = torch.bincount(seq_index, minlength=unique_seqs).unsqueeze(1)
            ex_feat = sums / counts.clamp(min=1) # [B_true, expert_dim]
            
        out_ex = self.head_ex(ex_feat) # [B_true or B, NUM_CLASSES]
        
        out_qlt = self.head_qlt(r_qlt.mean(dim=1)).squeeze(-1)
        out_exe = self.head_exe(r_exe.mean(dim=1)).squeeze(-1)
        
        # Reps is frame-level (temporally interpolated to original T if necessary)
        out_rep = self.head_rep(r_rep).squeeze(-1) # [B, T']
        if target_T is not None and out_rep.shape[1] != target_T:
            out_rep = F.interpolate(out_rep.unsqueeze(1), size=target_T, mode='linear', align_corners=False).squeeze(1)
        
        return {
            'exercise': out_ex,
            'reps': out_rep,
            'quality': out_qlt,
            'exertion': out_exe
        }

# ── 6. Full Model Definition ──
class BCHA_Unified_Model(nn.Module):
    def __init__(self, bio_input_dim=305, ablation_mode='full', temporal_arch='conv1d', spatial_arch='gcn', in_channels=3):
        super().__init__()
        self.ablation_mode = ablation_mode
        if ablation_mode == 'ms_tcn_plus_plus':
            if temporal_arch == 'conv1d': # backwards compatibility 
                temporal_arch = 'decoupled_dual'
        elif ablation_mode == 'r3_dilated_cls':
            temporal_arch = 'decoupled_dual_dilated'
            
        self.gcn = BCHAGraphNet(in_channels=in_channels, temporal_arch=temporal_arch, spatial_arch=spatial_arch)
        if self.ablation_mode in ['full', 'kin_only', 'ms_tcn_plus_plus', 'r3_dilated_cls', 'r4_decoupled_bio', 'r5_decoupled_ple', 'r6_hard_decoupled', 'r4_matched', 'r7_bio_bypass', 'r7_pca_bio']:
            if self.ablation_mode in ['r4_decoupled_bio', 'r6_hard_decoupled']:
                self.bio_encoder_cls = BiomechanicalEncoder(input_dim=bio_input_dim, out_dim=128)
                self.bio_encoder_rep = BiomechanicalEncoder(input_dim=bio_input_dim, out_dim=128)
            elif self.ablation_mode == 'r4_matched':
                self.bio_encoder_cls = BiomechanicalEncoder(input_dim=bio_input_dim, out_dim=128, hidden_dim=128)
                self.bio_encoder_rep = BiomechanicalEncoder(input_dim=bio_input_dim, out_dim=128, hidden_dim=128)
            elif self.ablation_mode == 'r7_bio_bypass':
                self.bio_bypass_proj = nn.Linear(bio_input_dim, 128)
            elif self.ablation_mode == 'r7_pca_bio':
                # Frozen PCA128 projection (no learnable parameters)
                # Buffers are loaded from saved PCA artifacts before training
                self.register_buffer('pca_scaler_mean', torch.zeros(bio_input_dim))
                self.register_buffer('pca_scaler_scale', torch.ones(bio_input_dim))
                self.register_buffer('pca_components', torch.eye(128, bio_input_dim))
            else:
                self.bio_encoder = BiomechanicalEncoder(input_dim=bio_input_dim, out_dim=128)
            # Add buffers for standardization
            self.register_buffer('bio_mean', torch.zeros(bio_input_dim))
            self.register_buffer('bio_std', torch.ones(bio_input_dim))
            self.use_standardization = False
            
        if self.ablation_mode == 'full':
            self.injector = DeepBiomechanicalInjector(gcn_channels=128, bio_channels=128, out_channels=256)
        elif self.ablation_mode in ['kin_only', 'ms_tcn_plus_plus', 'r3_dilated_cls', 'r4_decoupled_bio', 'r5_decoupled_ple', 'r6_hard_decoupled', 'r4_matched', 'r7_bio_bypass', 'r7_pca_bio']:
            # Naive concatenation projection (128 from GCN + 128 from Bio -> 256)
            self.naive_proj = nn.Sequential(
                nn.Linear(256, 256),
                nn.BatchNorm1d(256),
                nn.ReLU()
            )
            if temporal_arch in ['dual', 'decoupled_dual', 'decoupled_dual_dilated', 'decoupled_dual_dilated_rep', 'decoupled_dual_matched_rep', 'e10a_no_tcn', 'e10b_no_stgcn']:
                self.naive_proj_rep = nn.Sequential(
                    nn.Linear(256, 256),
                    nn.BatchNorm1d(256),
                    nn.ReLU()
                )
        elif self.ablation_mode == 'baseline':
            # Just project GCN directly to 256
            self.baseline_proj = nn.Sequential(
                nn.Linear(128, 256),
                nn.BatchNorm1d(256),
                nn.ReLU()
            )
            if temporal_arch == 'dual':
                self.baseline_proj_rep = nn.Sequential(
                    nn.Linear(128, 256),
                    nn.BatchNorm1d(256),
                    nn.ReLU()
                )
            
        self.ple = PLEMultiTaskRouting(in_dim=256, expert_dim=128)
        
    def forward(self, poses_3d, bio_features=None, seq_index=None, **kwargs):
        """
        poses_3d: [B, T, 17, 3]
        bio_features: [B, T, D]
        """
        if getattr(self.gcn, 'temporal_arch', None) in ['dual', 'decoupled_dual', 'decoupled_dual_dilated', 'decoupled_dual_dilated_rep', 'decoupled_dual_matched_rep', 'e10a_no_tcn', 'e10b_no_stgcn']:
            gcn_feat_class, gcn_feat_rep = self.gcn(poses_3d)
            B, C, V, T_prime = gcn_feat_class.shape
            gcn_pooled_class = gcn_feat_class.mean(dim=2).permute(0, 2, 1) # [B, T', 128]
            gcn_pooled_rep = gcn_feat_rep.mean(dim=2).permute(0, 2, 1) # [B, T', 128]
        else:
            gcn_feat = self.gcn(poses_3d)           # [B, 128, 17, T']
            B, C, V, T_prime = gcn_feat.shape
            gcn_pooled_class = gcn_feat.mean(dim=2).permute(0, 2, 1) # [B, T', 128]
            gcn_pooled_rep = gcn_pooled_class
        
        if self.ablation_mode in ['full', 'kin_only', 'ms_tcn_plus_plus', 'r3_dilated_cls', 'r4_decoupled_bio', 'r5_decoupled_ple', 'r6_hard_decoupled', 'r7_bio_bypass']:
            if getattr(self, 'use_standardization', False):
                bio_features = (bio_features - self.bio_mean.to(bio_features.device)) / (self.bio_std.to(bio_features.device) + 1e-5)
        elif self.ablation_mode == 'r7_pca_bio':
            # PCA path uses its own frozen scaler (NOT bio_mean/bio_std)
            bio_features = (bio_features - self.pca_scaler_mean.to(bio_features.device)) / (self.pca_scaler_scale.to(bio_features.device) + 1e-10)
                
        if self.ablation_mode == 'full':
            bio_latent = self.bio_encoder(bio_features) # [B, T, 128]
            fused_state_class = self.injector(gcn_feat_class if 'gcn_feat_class' in locals() else gcn_feat, bio_latent) # [B, T', 256]
            if getattr(self.gcn, 'temporal_arch', None) == 'dual':
                # Re-use injector for rep stream, or just fall back to same feature if not supported
                # (Full ablation is not our focus for C8, but we handle it just in case)
                fused_state_rep = self.injector(gcn_feat_rep, bio_latent)
            else:
                fused_state_rep = None
            
        elif self.ablation_mode in ['kin_only', 'ms_tcn_plus_plus', 'r3_dilated_cls', 'r4_decoupled_bio', 'r5_decoupled_ple', 'r6_hard_decoupled', 'r4_matched', 'r7_bio_bypass', 'r7_pca_bio']:
            if self.ablation_mode in ['r4_decoupled_bio', 'r6_hard_decoupled', 'r4_matched']:
                bio_latent_cls = self.bio_encoder_cls(bio_features)
                bio_latent_rep = self.bio_encoder_rep(bio_features)
                bio_latent_cls_t = bio_latent_cls.permute(0, 2, 1)
                bio_latent_rep_t = bio_latent_rep.permute(0, 2, 1)
                bio_pooled_cls = F.adaptive_max_pool1d(bio_latent_cls_t, T_prime).permute(0, 2, 1)
                bio_pooled_rep = F.adaptive_max_pool1d(bio_latent_rep_t, T_prime).permute(0, 2, 1)
            elif self.ablation_mode == 'r7_bio_bypass':
                bio_latent = self.bio_bypass_proj(bio_features) # [B, T, 128]
                bio_latent_t = bio_latent.permute(0, 2, 1) # [B, 128, T]
                bio_pooled = F.adaptive_max_pool1d(bio_latent_t, T_prime).permute(0, 2, 1) # [B, T', 128]
                bio_pooled_cls = bio_pooled
                bio_pooled_rep = bio_pooled
            elif self.ablation_mode == 'r7_pca_bio':
                # Frozen PCA projection: [B, T, 305] @ [305, 128] -> [B, T, 128]
                bio_latent = bio_features @ self.pca_components.T  # No gradient through buffers
                bio_latent_t = bio_latent.permute(0, 2, 1) # [B, 128, T]
                bio_pooled = F.adaptive_max_pool1d(bio_latent_t, T_prime).permute(0, 2, 1) # [B, T', 128]
                bio_pooled_cls = bio_pooled
                bio_pooled_rep = bio_pooled
            else:
                bio_latent = self.bio_encoder(bio_features) # [B, T, 128]
                bio_latent_t = bio_latent.permute(0, 2, 1) # [B, 128, T]
                bio_pooled = F.adaptive_max_pool1d(bio_latent_t, T_prime).permute(0, 2, 1) # [B, T', 128]
                bio_pooled_cls = bio_pooled
                bio_pooled_rep = bio_pooled
            
            # Process class stream
            concat_feat_class = torch.cat([gcn_pooled_class, bio_pooled_cls], dim=2) # [B, T', 256]
            fused_state_class = concat_feat_class.contiguous().view(B*T_prime, 256)
            fused_state_class = self.naive_proj(fused_state_class)
            fused_state_class = fused_state_class.view(B, T_prime, 256)
            
            # Process rep stream
            if getattr(self.gcn, 'temporal_arch', None) in ['dual', 'decoupled_dual', 'decoupled_dual_dilated', 'decoupled_dual_dilated_rep', 'decoupled_dual_matched_rep', 'e10a_no_tcn', 'e10b_no_stgcn']:
                concat_feat_rep = torch.cat([gcn_pooled_rep, bio_pooled_rep], dim=2)
                fused_state_rep = concat_feat_rep.contiguous().view(B*T_prime, 256)
                fused_state_rep = self.naive_proj_rep(fused_state_rep)
                fused_state_rep = fused_state_rep.view(B, T_prime, 256)
            else:
                fused_state_rep = fused_state_class
            
        elif self.ablation_mode == 'baseline':
            # Process class stream
            fused_state_class = gcn_pooled_class.contiguous().view(B*T_prime, 128)
            fused_state_class = self.baseline_proj(fused_state_class)
            fused_state_class = fused_state_class.view(B, T_prime, 256)
            
            # Process rep stream
            if getattr(self.gcn, 'temporal_arch', None) == 'dual':
                fused_state_rep = gcn_pooled_rep.contiguous().view(B*T_prime, 128)
                fused_state_rep = self.baseline_proj_rep(fused_state_rep)
                fused_state_rep = fused_state_rep.view(B, T_prime, 256)
            else:
                fused_state_rep = None
        
        T = poses_3d.shape[1]
        
        # 3. Task Routing & Heads
        if self.ablation_mode in ['r5_decoupled_ple', 'r6_hard_decoupled']:
            outputs = self.ple(fused_state_class, fused_state_rep, target_T=T, seq_index=seq_index, bypass_shared_expert=True)
        elif self.ablation_mode in ['ms_tcn_plus_plus', 'r3_dilated_cls', 'r4_decoupled_bio', 'r4_matched']:
            outputs = self.ple(fused_state_class, fused_state_rep, target_T=T, seq_index=seq_index, bypass_shared_expert=False)
        else:
            bypass_ple = self.ablation_mode in ['r5_decoupled_ple', 'r6_hard_decoupled']
            outputs = self.ple(fused_state_class, fused_state_rep, target_T=T, seq_index=seq_index, bypass_shared_expert=bypass_ple)
        return outputs
