# contour2calorie/gnn_refinement/gnn_model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data, Batch

class FeatureExtractor(nn.Module):
    """
    从U-Net的多尺度特征图中为轮廓点采样特征。
    """
    def __init__(self):
        super().__init__()

    def forward(self, feature_maps, contours):
        """
        Args:
            feature_maps (list[torch.Tensor]): U-Net解码器输出的一系列特征图。
                                                我们期望它从浅到深（分辨率从高到低）。
            contours (torch.Tensor): 轮廓点坐标，形状为 (B, N, 2)，其中 B 是批量大小,
                                     N 是点的数量, 2 代表 (x, y)。
        Returns:
            torch.Tensor: 每个轮廓点拼接后的特征向量，形状为 (B, N, C_total)。
        """
        batch_size, num_points, _ = contours.shape
        sampled_features_list = []

        for fm in feature_maps:
            # 获取特征图的尺寸
            fm_h, fm_w = fm.shape[2], fm.shape[3]
            
            # 将轮廓坐标归一化到 [-1, 1] 范围，以匹配 grid_sample 的要求
            # grid_sample 要求 (x, y) 顺序，所以我们先反转坐标维度
            normalized_contours = contours.clone()
            normalized_contours[..., 0] = (normalized_contours[..., 0] / (fm_w - 1)) * 2 - 1
            normalized_contours[..., 1] = (normalized_contours[..., 1] / (fm_h - 1)) * 2 - 1
            
            # grid_sample 需要的输入形状是 (B, 1, N, 2)，所以增加一个维度
            grid = normalized_contours.unsqueeze(1)

            # 使用 grid_sample 进行采样
            # fm 的形状是 (B, C, H, W)
            # grid 的形状是 (B, 1, N, 2)
            # 输出 sampled_fm 的形状是 (B, C, 1, N)
            sampled_fm = F.grid_sample(fm, grid, mode='bilinear', padding_mode='border', align_corners=True)
            
            # 调整形状以进行拼接
            # (B, C, 1, N) -> (B, C, N) -> (B, N, C)
            sampled_fm = sampled_fm.squeeze(2).permute(0, 2, 1)
            sampled_features_list.append(sampled_fm)

        # 将来自不同尺度特征图的特征拼接起来
        # (B, N, C1), (B, N, C2), ... -> (B, N, C1+C2+...)
        concatenated_features = torch.cat(sampled_features_list, dim=-1)
        return concatenated_features


class GNNRefinementNet(nn.Module):
    """
    使用GNN对轮廓进行精炼，预测每个点的偏移量。
    """
    def __init__(self, input_feature_dim, gnn_hidden_dim=64, num_layers=3):
        super().__init__()
        
        # 初始的线性层，将拼接后的特征映射到GNN的隐藏维度
        self.initial_linear = nn.Linear(input_feature_dim + 2, gnn_hidden_dim) # +2 是因为我们把坐标也作为特征

        # GNN卷积层列表
        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(GCNConv(gnn_hidden_dim, gnn_hidden_dim))

        # 最终的线性层，从GNN的输出预测2D偏移量
        self.final_linear = nn.Linear(gnn_hidden_dim, 2)

    def forward(self, initial_contours, contour_features):
        """
        Args:
            initial_contours (torch.Tensor): 初始轮廓点坐标, (B, N, 2)。
            contour_features (torch.Tensor): 从U-Net提取的轮廓点特征, (B, N, C)。

        Returns:
            torch.Tensor: 预测的2D偏移量, (B, N, 2)。
        """
        batch_size, num_points, _ = initial_contours.shape
        
        # 1. 将坐标作为节点特征的一部分
        # (B, N, C) 和 (B, N, 2) -> (B, N, C+2)
        x = torch.cat([contour_features, initial_contours], dim=-1)
        x = F.relu(self.initial_linear(x))

        # 2. 构建图结构 (边)
        # 对于一个轮廓，每个点与它的前一个和后一个点相连，形成一个环
        edge_index_list = []
        for i in range(num_points):
            edge_index_list.append([i, (i + 1) % num_points])
            edge_index_list.append([(i + 1) % num_points, i])
        
        # 将边转换为PyG需要的格式 (2, E)，并复制到每个batch和对应的设备
        edge_index = torch.tensor(edge_index_list, dtype=torch.long).t().contiguous().to(x.device)

        # 3. GNN前向传播
        for conv in self.convs:
            # GCNConv期望的输入是 (Total_Nodes, Features) 和 (2, Total_Edges)
            # 我们需要将batch数据扁平化，然后处理完再恢复
            
            # (B, N, D) -> (B*N, D)
            x_flat = x.view(-1, x.shape[-1])
            
            # 为整个batch构建边索引
            # PyG的batching机制需要对每个图的节点索引进行偏移
            batch_edge_index = []
            for i in range(batch_size):
                batch_edge_index.append(edge_index + i * num_points)
            batch_edge_index = torch.cat(batch_edge_index, dim=1)

            x_flat = F.relu(conv(x_flat, batch_edge_index))
            
            # (B*N, D) -> (B, N, D)
            x = x_flat.view(batch_size, num_points, -1)

        # 4. 预测最终的偏移量
        offsets = self.final_linear(x)
        
        return offsets

if __name__ == '__main__':
    # --- 单元测试 ---
    print("--- GNN Refinement Module Unit Test ---")
    
    # 模拟参数
    B, N, C1, C2, H, W = 2, 128, 32, 16, 64, 64
    
    # 1. 测试 FeatureExtractor
    print("\n1. Testing FeatureExtractor...")
    feature_extractor = FeatureExtractor()
    # 模拟两个尺度的特征图
    fm1 = torch.randn(B, C1, H, W)
    fm2 = torch.randn(B, C2, H // 2, W // 2)
    # 模拟轮廓点坐标 (0-63之间)
    contours = torch.rand(B, N, 2) * (W - 1)
    
    features = feature_extractor([fm1, fm2], contours)
    print(f"Input contours shape: {contours.shape}")
    print(f"Feature map shapes: {fm1.shape}, {fm2.shape}")
    print(f"Output features shape: {features.shape}")
    assert features.shape == (B, N, C1 + C2)
    print("FeatureExtractor test PASSED.")

    # 2. 测试 GNNRefinementNet
    print("\n2. Testing GNNRefinementNet...")
    gnn_net = GNNRefinementNet(input_feature_dim=C1+C2)
    offsets = gnn_net(contours, features)
    print(f"Input contours shape: {contours.shape}")
    print(f"Input features shape: {features.shape}")
    print(f"Output offsets shape: {offsets.shape}")
    assert offsets.shape == (B, N, 2)
    print("GNNRefinementNet test PASSED.")
