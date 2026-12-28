# snake_food_segmentation/models/unet_swin_erm.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import numpy as np

# --- RASE 模块所需的新增导入 ---
# 如果这些库没有安装，将会抛出 ImportError
try:
    from skimage.segmentation import slic
    from skimage.graph import rag_mean_color
    from scipy.sparse import coo_matrix
    from torch_geometric.nn import GATConv
    from torch_scatter import scatter_mean
    import networkx as nx
except ImportError as e:
    print(f"Import Error: {e}. Please install required libraries for RASE module: 'scikit-image', 'scipy', 'torch-geometric', 'torch-scatter'")
    # 设置一个标志或虚拟类，以便在没有库的情况下代码不会完全崩溃
    RASE_dependencies_available = False
else:
    RASE_dependencies_available = True
# --- 结束新增导入 ---


# 导入我们之前已经验证过的注意力U-Net组件
from .efficient_unet_attention import AttentionGate, DecoderBlock, UNetDecoder
# 导入ERM模块
from .unet_edge_refinement import EdgeRefinementModule

# 从timm库中导入Swin Transformer Block
try:
    from timm.models.swin_transformer import SwinTransformerBlock
except ImportError:
    print("Warning: SwinTransformerBlock could not be imported from timm. Please ensure you have a recent version of timm installed.")
    SwinTransformerBlock = None

# =================================================================================
# 0. RASE (Region-Aware Skip Connection Enhancement) 模块
# =================================================================================
if RASE_dependencies_available:
    class RASEModule(nn.Module):
        """
        Region-Aware Skip Connection Enhancement (RASE) Module.
        Enhances skip connection features by reasoning on a region-graph representation.
        """
        def __init__(self, in_channels, k=50, gat_layers=2, gat_heads=4):
            """
            Args:
                in_channels (int): Number of channels of the input feature map F_enc.
                k (int): The approximate number of superpixels (regions).
                gat_layers (int): Number of layers in the Graph Attention Network.
                gat_heads (int): Number of attention heads in each GAT layer.
            """
            super().__init__()
            self.k = k
            self.in_channels = in_channels

            # GAT layers for region reasoning
            self.gat_convs = nn.ModuleList()
            for _ in range(gat_layers):
                self.gat_convs.append(GATConv(in_channels, in_channels, heads=gat_heads, concat=False, dropout=0.1))

            # Final fusion layer
            self.fusion_conv = nn.Conv2d(in_channels * 2, in_channels, kernel_size=1, padding=0, bias=True)

        def _build_graph(self, segments, device):
            """Builds a region adjacency graph (RAG) from superpixel segments."""
            # Using dummy weights for rag_mean_color as we only need the adjacency
            dummy_image = np.zeros(segments.shape + (1,), dtype=np.uint8)
            rag = rag_mean_color(dummy_image, segments, mode='distance')
            
            # Get adjacency matrix and convert to edge_index for PyG
            adj_matrix = nx.to_scipy_sparse_matrix(rag).tocoo()
            row = torch.from_numpy(adj_matrix.row.astype(np.int64)).to(device)
            col = torch.from_numpy(adj_matrix.col.astype(np.int64)).to(device)
            edge_index = torch.stack([row, col], dim=0)
            return edge_index

        def forward(self, F_enc, x_orig):
            """
            Args:
                F_enc (Tensor): Encoder feature map, shape (B, C, H, W).
                x_orig (Tensor): Original input image, shape (B, 3, H_orig, W_orig).
            
            Returns:
                Tensor: Enhanced feature map F_enhanced, shape (B, C, H, W).
            """
            B, C, H, W = F_enc.shape
            device = F_enc.device

            # --- Step 1: Content-Adaptive Region Mapping (SLIC) ---
            # SLIC works on CPU with (H, W, C) numpy arrays.
            # We process each image in the batch individually.
            list_F_region = []
            list_S = []
            list_edge_index = []

            with torch.no_grad():
                # Downsample original image to match feature map size for SLIC
                x_resized = F.interpolate(x_orig, size=(H, W), mode='bilinear', align_corners=False)
                x_resized_np = x_resized.permute(0, 2, 3, 1).cpu().numpy()

            for i in range(B):
                # SLIC returns a segmentation map S as a numpy array
                S_np = slic(x_resized_np[i], n_segments=self.k, compactness=10, sigma=1, start_label=0)
                
                # Convert to tensor and store for later PyTorch operations
                S_tensor = torch.from_numpy(S_np).to(device)
                list_S.append(S_tensor)

                # --- Step 3a: Build Graph (do it here to parallelize) ---
                # Use the numpy version (S_np) for the scikit-image function
                rag = rag_mean_color(x_resized_np[i], S_np, mode='distance')
                # Use the more compatible nx.adjacency_matrix function
                adj = nx.adjacency_matrix(rag).tocoo()
                edge_index = torch.tensor(np.array([adj.row, adj.col]), dtype=torch.long, device=device)
                list_edge_index.append(edge_index)

            # --- Step 2: Pixel-to-Region Feature Aggregation ---
            # Flatten feature map and segmentation map for scatter_mean
            F_enc_flat = F_enc.permute(0, 2, 3, 1).reshape(B, -1, C) # (B, H*W, C)
            S_flat = torch.stack(list_S).view(B, -1) # (B, H*W)
            
            # We need to offset the segment IDs for each batch item
            S_offsets = torch.arange(B, device=device) * (S_flat.max() + 1)
            S_flat_batch_aware = S_flat + S_offsets.view(-1, 1)

            # Perform scatter mean across the whole batch
            F_region = scatter_mean(F_enc_flat.reshape(-1, C), S_flat_batch_aware.reshape(-1).long(), dim=0)
            
            # --- Step 3b: Graph-based Region Reasoning (GAT) ---
            # We need to create a single giant graph for the batch
            batch_edge_index = torch.cat([list_edge_index[i] + S_offsets[i] for i in range(B)], dim=1)
            
            F_prime_region = F_region
            for gat_conv in self.gat_convs:
                F_prime_region = F.relu(gat_conv(F_prime_region, batch_edge_index))

            # --- Step 4: Region-to-Pixel Feature Broadcasting ---
            F_context_flat = F_prime_region[S_flat_batch_aware.long()] # (B*H*W, C)
            F_context = F_context_flat.reshape(B, H, W, C).permute(0, 3, 1, 2) # (B, C, H, W)

            # --- Step 5: Final Feature Fusion ---
            F_fused = torch.cat([F_enc, F_context], dim=1)
            F_enhanced = self.fusion_conv(F_fused)

            return F_enhanced

# =================================================================================
# 1. 带有Swin Transformer瓶颈和边缘优化模块的U-Net模型 (原始)
# =================================================================================
class EfficientUNetSwinERM(nn.Module):
    """
    The original model that replaces the bottleneck of the U-Net with a Swin Transformer Block
    to enhance global context modeling, while keeping the ERM for edge refinement.
    """
    def __init__(
        self,
        encoder_name='efficientnet_b3',
        pretrained=True,
        decoder_channels=(256, 128, 64, 32),
        num_classes=104,
        image_size=256,
        swin_num_heads=16,
        swin_window_size=4
    ):
        super().__init__()
        
        if SwinTransformerBlock is None:
            raise RuntimeError("SwinTransformerBlock is not available. Please update your 'timm' library.")

        self.encoder = timm.create_model(
            encoder_name,
            features_only=True,
            pretrained=pretrained,
            out_indices=(0, 1, 2, 3, 4)
        )
        self.encoder_channels = [info['num_chs'] for info in self.encoder.feature_info]
        
        bottleneck_dim = self.encoder_channels[-1]
        bottleneck_resolution = image_size // 32
        
        self.swin_bottleneck = SwinTransformerBlock(
            dim=bottleneck_dim,
            input_resolution=(bottleneck_resolution, bottleneck_resolution),
            num_heads=swin_num_heads,
            window_size=swin_window_size,
            shift_size=0,
            mlp_ratio=4.,
            qkv_bias=True,
            drop_path=0.1,
            norm_layer=nn.LayerNorm
        )
        
        self.decoder = UNetDecoder(
            encoder_channels=self.encoder_channels,
            decoder_channels=decoder_channels
        )
        
        self.edge_refinement_module = EdgeRefinementModule(
            in_channels=decoder_channels[-1],
            out_channels=decoder_channels[-1]
        )
        
        self.segmentation_head = nn.Conv2d(decoder_channels[-1], num_classes, kernel_size=1)

    def forward(self, x):
        input_size = x.shape[2:]
        features = self.encoder(x)
        
        bottleneck_feature = features[-1]
        bottleneck_permuted = bottleneck_feature.permute(0, 2, 3, 1)
        processed_bottleneck_permuted = self.swin_bottleneck(bottleneck_permuted)
        processed_bottleneck = processed_bottleneck_permuted.permute(0, 3, 1, 2)
        
        modified_features = features[:-1] + [processed_bottleneck]

        decoder_output = self.decoder(modified_features)
        refined_output = self.edge_refinement_module(decoder_output, x)
        logits = self.segmentation_head(refined_output)
        upsampled_logits = F.interpolate(logits, size=input_size, mode='bilinear', align_corners=False)

        return upsampled_logits

# =================================================================================
# 2. 集成了RASE模块的新模型
# =================================================================================
class EfficientUNetSwinERM_RASE(nn.Module):
    """
    The new model integrating the RASE module onto a skip connection.
    """
    def __init__(
        self,
        encoder_name='efficientnet_b3',
        pretrained=True,
        decoder_channels=(256, 128, 64, 32),
        num_classes=104,
        image_size=256,
        swin_num_heads=16,
        swin_window_size=4,
        # --- RASE Config ---
        rase_k=75,
        rase_gat_layers=2,
        rase_gat_heads=4,
        rase_target_skip_connection_index=2 # 0-indexed. 2 corresponds to 1/8 resolution (C3).
    ):
        super().__init__()
        
        if not RASE_dependencies_available:
            raise RuntimeError("RASE dependencies are not met. Please install 'scikit-image', 'scipy', 'torch-geometric', 'torch-scatter'.")
        if SwinTransformerBlock is None:
            raise RuntimeError("SwinTransformerBlock is not available. Please update your 'timm' library.")

        self.encoder = timm.create_model(
            encoder_name,
            features_only=True,
            pretrained=pretrained,
            out_indices=(0, 1, 2, 3, 4)
        )
        encoder_channels = [info['num_chs'] for info in self.encoder.feature_info]
        self.rase_target_idx = rase_target_skip_connection_index
        
        # --- 1. 定义RASE模块 ---
        rase_in_channels = encoder_channels[self.rase_target_idx]
        self.rase_module = RASEModule(
            in_channels=rase_in_channels,
            k=rase_k,
            gat_layers=rase_gat_layers,
            gat_heads=rase_gat_heads
        )
        
        # --- 2. 定义Swin Transformer瓶颈 ---
        bottleneck_dim = encoder_channels[-1]
        bottleneck_resolution = image_size // 32
        self.swin_bottleneck = SwinTransformerBlock(
            dim=bottleneck_dim,
            input_resolution=(bottleneck_resolution, bottleneck_resolution),
            num_heads=swin_num_heads,
            window_size=swin_window_size,
            shift_size=0,
            mlp_ratio=4.,
            qkv_bias=True,
            drop_path=0.1,
            norm_layer=nn.LayerNorm
        )
        
        # --- 3. 定义解码器 ---
        self.decoder = UNetDecoder(
            encoder_channels=encoder_channels,
            decoder_channels=decoder_channels
        )
        
        # --- 4. 定义边缘优化模块 ---
        self.edge_refinement_module = EdgeRefinementModule(
            in_channels=decoder_channels[-1],
            out_channels=decoder_channels[-1]
        )
        
        # --- 5. 定义分割头 ---
        self.segmentation_head = nn.Conv2d(decoder_channels[-1], num_classes, kernel_size=1)

    def forward(self, x):
        input_size = x.shape[2:]
        
        # 1. 从编码器获取原始特征，并立即转换为可修改的列表
        features = self.encoder(x)
        final_features = list(features)

        # 2. 在同一个列表上应用RASE模块
        # 直接在列表的指定位置上操作
        target_feature = final_features[self.rase_target_idx]
        enhanced_feature = self.rase_module(target_feature, x)
        final_features[self.rase_target_idx] = enhanced_feature
        
        # 3. 在同一个列表上应用Swin瓶颈
        # 直接对列表的最后一个元素（瓶颈特征）进行操作和替换
        bottleneck_feature = final_features[-1]
        bottleneck_permuted = bottleneck_feature.permute(0, 2, 3, 1)
        processed_bottleneck_permuted = self.swin_bottleneck(bottleneck_permuted)
        processed_bottleneck = processed_bottleneck_permuted.permute(0, 3, 1, 2)
        final_features[-1] = processed_bottleneck # 原地替换
        
        # 4. 将最终处理好的特征列表送入解码器及后续模块
        decoder_output = self.decoder(final_features) # 使用统一的、最终的特征列表
        refined_output = self.edge_refinement_module(decoder_output, x)
        logits = self.segmentation_head(refined_output)
        upsampled_logits = F.interpolate(logits, size=input_size, mode='bilinear', align_corners=False)

        return upsampled_logits

if __name__ == '__main__':
    print("--- Model Test: EfficientUNetSwinERM (Original) ---")
    try:
        model = EfficientUNetSwinERM(encoder_name='efficientnet_b3', image_size=256, num_classes=1)
        model.eval()
        dummy_input = torch.randn(2, 3, 256, 256)
        with torch.no_grad():
            output_logits = model(dummy_input)
        assert output_logits.shape == (2, 1, 256, 256)
        print("Original model test PASSED.")
    except Exception as e:
        print(f"Original model test FAILED. Error: {e}")

    print("\n--- Model Test: EfficientUNetSwinERM_RASE ---")
    if not RASE_dependencies_available:
        print("Skipping RASE model test because dependencies are not installed.")
    else:
        try:
            # 使用一个小的k值以加快测试速度
            model_rase = EfficientUNetSwinERM_RASE(encoder_name='efficientnet_b1', image_size=256, num_classes=1, rase_k=10)
            model_rase.eval()
            print("RASE model created successfully.")
            
            dummy_input = torch.randn(2, 3, 256, 256)
            print(f"Input shape: {dummy_input.shape}")

            with torch.no_grad():
                output_logits_rase = model_rase(dummy_input)

            print(f"Output logits shape: {output_logits_rase.shape}")
            assert output_logits_rase.shape == (2, 1, 256, 256)
            print("\nRASE model test PASSED. The new model is structurally sound.")
        except Exception as e:
            import traceback
            print(f"\nRASE model test FAILED. Error: {e}")
            traceback.print_exc()