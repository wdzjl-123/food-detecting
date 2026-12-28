# contour2calorie/models.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp

# 注意：这个文件是从我们之前的 snake_food_segmentation 项目中适配而来的。
# 关键改动：
# 1. SnakeConv 和 UNetSnake 现在在同一个文件中，方便管理。
# 2. UNetSnake 的 forward 方法被拆分为 get_features 和 refine_contour，
#    以适应 Contour2Calorie 框架的需求。

class SnakeConv(nn.Module):
    """
    一维蛇形卷积模块，用于优化轮廓点。
    """
    def __init__(self, state_dim, feature_dim, conv_hidden=128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(state_dim + feature_dim, conv_hidden, 1),
            nn.ReLU(),
            nn.Conv1d(conv_hidden, conv_hidden, 1),
            nn.ReLU(),
            nn.Conv1d(conv_hidden, 2, 1)
        )

    def forward(self, contour_points, features):
        """
        接收轮廓点和U-Net特征图，预测每个点的偏移量。
        """
        h, w = features.shape[2:]
        # 将轮廓点归一化到 [-1, 1] 范围，以用于 grid_sample
        normalized_points = contour_points.clone()
        normalized_points[..., 0] = (normalized_points[..., 0] / (w - 1)) * 2 - 1
        normalized_points[..., 1] = (normalized_points[..., 1] / (h - 1)) * 2 - 1

        # 从特征图中采样每个轮廓点对应的特征
        sampled_features = F.grid_sample(features, normalized_points.unsqueeze(1), align_corners=True)
        sampled_features = sampled_features.squeeze(2)

        # 准备卷积的输入
        contour_features = contour_points.permute(0, 2, 1)
        full_features = torch.cat([contour_features, sampled_features], dim=1)

        # 使用环形填充（circular padding）来处理闭合轮廓
        pad_size = 4
        padded_features = F.pad(full_features, (pad_size, pad_size), mode='circular')
        
        offsets = self.conv(padded_features)
        offsets = offsets[..., pad_size:-pad_size]

        return offsets.permute(0, 2, 1)

class ContourRefiner(nn.Module):
    """
    轮廓优化模型，整合了U-Net特征提取器和蛇形卷积。
    这是 UNetSnake 的改造版本。
    """
    def __init__(self, num_points=128, iterations=3, device='cpu'):
        super().__init__()
        self.num_points = num_points
        self.iterations = iterations
        self.device = device
        
        # 加载预训练的U-Net模型
        self.unet = smp.Unet(
            encoder_name="resnet34",
            encoder_weights="imagenet",
            in_channels=3,
            classes=1,
        )
        
        # 蛇形卷积模块
        # U-Net resnet34 最后一个解码器块输出的特征维度是 32
        self.feature_dim = 32 
        self.snake_conv = SnakeConv(state_dim=2, feature_dim=self.feature_dim)

        # 注册一个 hook 来捕获U-Net解码器的深层特征
        self.feature_hook = None
        def hook_fn(module, input, output):
            self.feature_hook = output
        
        # 将 hook 附加到U-Net的最后一个解码器块
        self.unet.decoder.blocks[3].register_forward_hook(hook_fn)
        
        self.to(self.device)
        self.eval()

    def load_snake_weights(self, model_path):
        """
        更加健壮的权重加载方法。
        它通过按顺序匹配层来加载权重，而不是依赖固定的层名，
        以解决 state_dict 键不匹配的问题。
        """
        try:
            full_state_dict = torch.load(model_path, map_location=self.device)
            
            # 提取蛇形卷积的权重
            snake_conv_weights = [v for k, v in full_state_dict.items() if 'snake_conv' in k]

            if not snake_conv_weights:
                print("警告: 在提供的模型文件中找不到 'snake_conv' 的权重。将使用随机初始化的权重。")
                return

            # 获取当前模型中蛇形卷积的 state_dict
            model_snake_state_dict = self.snake_conv.state_dict()
            
            # 如果权重数量匹配，则按顺序加载
            if len(snake_conv_weights) == len(model_snake_state_dict):
                new_state_dict = {}
                model_keys = list(model_snake_state_dict.keys())
                for i, key in enumerate(model_keys):
                    new_state_dict[key] = snake_conv_weights[i]
                
                self.snake_conv.load_state_dict(new_state_dict)
                print("成功加载了已训练的蛇形卷积权重（通过顺序匹配）。")
            else:
                print(f"警告: 权重数量不匹配。模型需要 {len(model_snake_state_dict)} 个权重, 但文件中找到了 {len(snake_conv_weights)} 个。将使用随机初始化的权重。")

        except FileNotFoundError:
            print(f"警告: 在 '{model_path}' 找不到蛇形卷积模型文件。将使用随机初始化的权重。")
        except Exception as e:
            print(f"加载蛇形卷积权重时出错: {e}。将使用随机初始化的权重。")

    def get_features(self, image_tensor):
        """
        步骤1: 运行U-Net，提取用于轮廓优化的特征图。
        """
        with torch.no_grad():
            # U-Net的输出（logits）我们在这里不直接使用，
            # 但运行它会触发hook来捕获我们需要的特征图。
            _ = self.unet(image_tensor)
        return self.feature_hook

    def refine_contour(self, initial_contour, features):
        """
        步骤2: 使用蛇形卷积迭代地优化初始轮廓。
        """
        current_contours = initial_contour.clone().to(self.device)
        
        with torch.no_grad():
            for _ in range(self.iterations):
                offsets = self.snake_conv(current_contours, features)
                current_contours = current_contours + offsets

        return current_contours


# =================================================================================
# 新增模型: EfficientUNetSnake 的适配器
# =================================================================================
# 从您预先写好的模型文件中导入核心的EfficientUNetSnake架构
from snake_food_segmentation.models.efficient_unet_snake import EfficientUNetSnake as EfficientUNetSnakeBase
from .utils import masks_to_contours # 确保从本项目的utils导入依赖

class EfficientContourRefiner(nn.Module):
    """
    一个适配器类，它封装了 `EfficientUNetSnake` 模型，
    使其具有与现有 `ContourRefiner` 完全相同的接口。
    这使得在主程序中可以轻松地切换模型，而无需更改任何调用代码。
    """
    def __init__(self, encoder_name='efficientnet_b3', num_points=128, iterations=3, device='cpu'):
        super().__init__()
        self.num_points = num_points
        self.iterations = iterations
        self.device = device

        # 1. 实例化核心的EfficientUNetSnake模型
        self.efficient_unet_snake = EfficientUNetSnakeBase(
            encoder_name=encoder_name,
            pretrained=True, # 始终使用预训练的编码器
            num_points=num_points,
            iterations=iterations
        )

        # 2. 注册一个 hook 来捕获解码器最后一层的特征图
        # 这是 get_features() 方法所需要的
        self.feature_hook = None
        def hook_fn(module, input, output):
            # EfficientUNetSnake的解码器输出是一个列表，我们取最后一个（最高分辨率的）
            self.feature_hook = output[-1]
        
        # 将 hook 附加到 EfficientUNetSnake 的整个解码器上
        self.efficient_unet_snake.decoder.register_forward_hook(hook_fn)

        self.to(self.device)
        self.eval()

    def load_snake_weights(self, model_path):
        """
        加载整个 EfficientUNetSnake 模型的预训练权重。
        注意：这会加载包括编码器、解码器和Snake模块在内的所有权重。
        """
        try:
            self.efficient_unet_snake.load_state_dict(torch.load(model_path, map_location=self.device))
            print(f"成功从 '{model_path}' 加载了完整的 EfficientUNetSnake 权重。")
        except FileNotFoundError:
            print(f"警告: 在 '{model_path}' 找不到模型文件。将使用随机初始化的权重。")
        except Exception as e:
            print(f"加载 EfficientUNetSnake 权重时出错: {e}。将使用随机初始化的权重。")

    def get_features(self, image_tensor):
        """
        步骤1: 运行模型的前半部分，提取用于轮廓优化的特征图。
        """
        with torch.no_grad():
            # 运行完整的前向传播会触发hook来捕获我们需要的特征图
            _ = self.efficient_unet_snake(image_tensor)
        return self.feature_hook

    def refine_contour(self, initial_contour, features):
        """
        步骤2: 使用模型内置的蛇形卷积迭代地优化初始轮廓。
        注意：这里的 'initial_contour' 参数实际上被忽略了，因为
        EfficientUNetSnake 会从它自己生成的粗略掩码中计算初始轮廓。
        这是一个为了保持接口一致性而做的妥协。
        """
        # 再次运行模型以获取最终轮廓
        # 这不是最高效的方式，但确保了逻辑的封装性
        with torch.no_grad():
            _, final_contour = self.efficient_unet_snake.forward_from_features(features, initial_contour)
        return final_contour

    def forward(self, image_tensor):
        """
        提供一个完整的端到端前向传播，以防需要。
        """
        with torch.no_grad():
            coarse_mask, final_contour = self.efficient_unet_snake(image_tensor)
        return coarse_mask, final_contour

# 为了让refine_contour更高效，我们需要对EfficientUNetSnakeBase做个小修改
# 我们给它增加一个可以从外部特征和轮廓开始优化的方法

def forward_from_features(self, features, initial_contour):
    """
    一个附加到EfficientUNetSnakeBase类的新方法。
    它允许我们跳过编码器和解码器，直接从给定的特征图和初始轮廓开始进行refinement。
    """
    current_contours = initial_contour.clone().to(features.device)
    with torch.no_grad():
        for _ in range(self.iterations):
            offsets = self.snake_conv(current_contours, features)
            current_contours = current_contours + offsets
    # 返回一个与主forward方法签名兼容的元组
    return None, final_contour

# 使用猴子补丁（Monkey Patching）将新方法动态添加到基类中
EfficientUNetSnakeBase.forward_from_features = forward_from_features

# =================================================================================
# 全新模块: 轮廓图谱优化模块 (Contour-Graph Refinement Module, CGRM)
# =================================================================================

class GraphConvLayer(nn.Module):
    """
    一个基础的图卷积层，使用批处理矩阵乘法实现，无需专门的图库。
    """
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, node_features, adj_matrix):
        """
        node_features: (B, N, C_in)
        adj_matrix: (B, N, N)
        """
        support = torch.matmul(node_features, self.weight) # (B, N, C_out)
        output = torch.bmm(adj_matrix, support)       # (B, N, C_out)
        return output

class ContourGraphRefinementModule(nn.Module):
    """
    CGRM: 从粗略掩码中提取轮廓点，构建图，并通过图卷积网络进行推理，
    最终预测轮廓点的偏移量以优化分割结果。
    """
    def __init__(self, feature_dim, num_nodes=128, k_neighbors=8, gcn_hidden=128, gcn_layers=3):
        super().__init__()
        self.num_nodes = num_nodes
        self.k_neighbors = k_neighbors

        # 1. 轮廓提取: 使用Sobel滤波器来检测边缘
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.sobel = nn.Conv2d(1, 2, kernel_size=3, padding=1, bias=False)
        self.sobel.weight.data = torch.cat([sobel_x, sobel_y], dim=0)
        self.sobel.weight.requires_grad = False # 滤波器是固定的

        # 2. 图卷积网络
        self.gcn_layers = nn.ModuleList()
        node_feat_dim = feature_dim + 2 # 特征 + (x, y) 坐标
        self.gcn_layers.append(GraphConvLayer(node_feat_dim, gcn_hidden))
        for _ in range(gcn_layers - 1):
            self.gcn_layers.append(GraphConvLayer(gcn_hidden, gcn_hidden))
        
        # 3. 偏移量预测
        self.offset_predictor = nn.Sequential(
            nn.Linear(gcn_hidden, gcn_hidden // 2),
            nn.ReLU(),
            nn.Linear(gcn_hidden // 2, 2) # 预测 (dx, dy)
        )

    def forward(self, features, coarse_mask):
        """
        features: (B, C, H, W) - U-Net解码器的特征图
        coarse_mask: (B, 1, H, W) - U-Net预测的粗略分割掩码
        """
        B, C, H, W = features.shape
        device = features.device

        # --- 步骤 1: 轮廓节点提取 ---
        # 使用Sobel滤波器计算梯度幅值
        grad = self.sobel(coarse_mask).pow(2).sum(1, keepdim=True).sqrt() # (B, 1, H, W)
        
        # 在每个batch中独立提取top-k个点
        # topk需要一个2D输入，所以我们先展平
        grad_flat = grad.view(B, -1)
        _, top_indices = torch.topk(grad_flat, self.num_nodes, dim=1) # (B, num_nodes)
        
        # 将一维索引转换为二维坐标
        y_coords = top_indices // W
        x_coords = top_indices % W
        initial_contour_points = torch.stack([x_coords, y_coords], dim=2).float() # (B, num_nodes, 2)

        # --- 步骤 2: 节点特征采样 ---
        # 将坐标归一化到 [-1, 1] 以便 grid_sample
        normalized_points = initial_contour_points.clone()
        normalized_points[..., 0] = (normalized_points[..., 0] / (W - 1)) * 2 - 1
        normalized_points[..., 1] = (normalized_points[..., 1] / (H - 1)) * 2 - 1
        
        # 采样图像特征
        sampled_features = F.grid_sample(
            features, normalized_points.view(B, 1, -1, 2), align_corners=True
        ).squeeze(2).permute(0, 2, 1) # (B, num_nodes, C)

        # 组合成节点初始特征: 图像特征 + 坐标
        node_features = torch.cat([sampled_features, initial_contour_points], dim=2) # (B, num_nodes, C+2)

        # --- 步骤 3: 图构建 (邻接矩阵) ---
        # 计算所有节点对之间的距离
        dist_matrix = torch.cdist(initial_contour_points, initial_contour_points, p=2) # (B, num_nodes, num_nodes)
        
        # 找到每个节点的k个最近邻 (包括自身)
        _, nn_indices = torch.topk(dist_matrix, self.k_neighbors, dim=2, largest=False) # (B, num_nodes, k)
        
        # 构建邻接矩阵 A
        adj = torch.zeros(B, self.num_nodes, self.num_nodes, device=device)
        batch_indices = torch.arange(B, device=device).view(-1, 1, 1)
        node_indices = torch.arange(self.num_nodes, device=device).view(1, -1, 1)
        adj[batch_indices, node_indices, nn_indices] = 1
        adj[batch_indices, nn_indices, node_indices] = 1 # 确保对称

        # 归一化邻接矩阵 D^(-0.5) * A * D^(-0.5)
        I = torch.eye(self.num_nodes, device=device).unsqueeze(0).expand_as(adj)
        A_hat = adj + I
        D_hat = A_hat.sum(dim=2, keepdim=True)
        D_hat_inv_sqrt = torch.pow(D_hat, -0.5).nan_to_num(0)
        norm_adj = D_hat_inv_sqrt * A_hat * D_hat_inv_sqrt # (B, N, N)

        # --- 步骤 4: 图卷积推理 ---
        x = node_features
        for gcn_layer in self.gcn_layers:
            x = F.relu(gcn_layer(x, norm_adj))

        # --- 步骤 5: 轮廓偏移预测 ---
        offsets = self.offset_predictor(x) # (B, num_nodes, 2)
        
        refined_contour_points = initial_contour_points + offsets

        return refined_contour_points, initial_contour_points


class UnetWithCGRM(nn.Module):
    """
    一个完整的端到端模型，它封装了U-Net和CGRM。
    """
    def __init__(self, encoder_name="resnet34", encoder_weights="imagenet", num_nodes=128, k_neighbors=8, device='cpu', num_classes=1):
        super().__init__()
        self.device = device
        
        # 1. U-Net 特征提取器
        self.unet = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=num_classes, # 使用传入的类别数
        )
        
        # 2. CGRM 模块
        # 确定U-Net解码器输出的特征维度
        # 对于 resnet34, 最后一个解码器块输出32个通道
        # 对于 efficientnet-b3, 最后一个解码器块输出48个通道
        decoder_feature_dim = self.unet.decoder.blocks[-1].conv2[0].out_channels
        self.cgrm = ContourGraphRefinementModule(
            feature_dim=decoder_feature_dim,
            num_nodes=num_nodes,
            k_neighbors=k_neighbors
        )

        # 3. 注册 hook 来捕获U-Net解码器的深层特征
        self.feature_hook = None
        def hook_fn(module, input, output):
            self.feature_hook = output
        
        # 将 hook 附加到U-Net的最后一个解码器块
        self.unet.decoder.blocks[-1].register_forward_hook(hook_fn)
        
        self.to(self.device)

    def forward(self, image_tensor):
        """
        image_tensor: (B, 3, H, W)
        """
        # 运行U-Net，得到粗略掩码，并触发hook来捕获特征图
        coarse_mask_logits = self.unet(image_tensor)
        coarse_mask_prob = torch.sigmoid(coarse_mask_logits)
        
        # 从捕获的特征和粗略掩码中优化轮廓
        refined_contour, initial_contour = self.cgrm(self.feature_hook, coarse_mask_prob)
        
        return coarse_mask_logits, refined_contour, initial_contour