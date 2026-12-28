import timm
import torch
import torch.nn.functional as F
from torch import nn


# --- Helper function to build the backbone ---
def build_backbone(config):
    backbone_name = config.get("backbone_name", "swin_large_patch4_window7_224")  # Upgraded backbone
    pretrained = config.get("pretrained", True)
    img_size = config.get("img_size", 512)  # Increased resolution
    out_indices = config.get("out_indices", (0, 1, 2, 3))
    print(f"Building backbone: {backbone_name} for image size {img_size}x{img_size}")
    backbone = timm.create_model(
        backbone_name, pretrained=pretrained, features_only=True, out_indices=out_indices, img_size=img_size
    )
    backbone.feature_info = backbone.feature_info.get_dicts()
    print(f"  - Feature channels: {[info['num_chs'] for info in backbone.feature_info]}")
    return backbone


# --- Building Block Modules (Existing from previous model, kept for compatibility) ---


class PPM(nn.Module):
    def __init__(self, in_channels, out_channels, pool_scales=(1, 2, 3, 6)):
        super().__init__()
        self.pool_layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(scale),
                    nn.Conv2d(in_channels, out_channels, 1, bias=False),
                    nn.SyncBatchNorm(out_channels),
                    nn.ReLU(inplace=True),
                )
                for scale in pool_scales
            ]
        )
        self.conv_original = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False), nn.SyncBatchNorm(out_channels), nn.ReLU(inplace=True)
        )
        self.conv_last = nn.Sequential(
            nn.Conv2d(out_channels * (len(pool_scales) + 1), out_channels, 3, padding=1, bias=False),
            nn.SyncBatchNorm(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        target_size = x.shape[-2:]
        feats = [self.conv_original(x)]
        feats.extend(
            [F.interpolate(pool(x), target_size, mode="bilinear", align_corners=False) for pool in self.pool_layers]
        )
        x = torch.cat(feats, dim=1)
        return self.conv_last(x)


class ASPP(nn.Module):
    def __init__(self, in_channels, out_channels, atrous_rates=(3, 6, 12)):
        super().__init__()
        modules = []
        modules.append(
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, bias=False),
                nn.SyncBatchNorm(out_channels),
                nn.ReLU(inplace=True),
            )
        )
        for rate in atrous_rates:
            modules.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, 3, padding=rate, dilation=rate, bias=False),
                    nn.SyncBatchNorm(out_channels),
                    nn.ReLU(inplace=True),
                )
            )
        self.convs = nn.ModuleList(modules)
        self.project = nn.Sequential(
            nn.Conv2d(len(self.convs) * out_channels, out_channels, 1, bias=False),
            nn.SyncBatchNorm(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
        )

    def forward(self, x):
        res = []
        for conv in self.convs:
            res.append(conv(x))
        res = torch.cat(res, dim=1)
        return self.project(res)


class AttentionFusion(nn.Module):
    def __init__(self, in_channels_high, in_channels_low, out_channels):
        super().__init__()
        self.conv_low = nn.Sequential(
            nn.Conv2d(in_channels_low, out_channels, 1, bias=False),
            nn.SyncBatchNorm(out_channels),
            nn.ReLU(inplace=True),
        )
        self.conv_high = nn.Sequential(
            nn.Conv2d(in_channels_high, out_channels, 1, bias=False),
            nn.SyncBatchNorm(out_channels),
            nn.ReLU(inplace=True),
        )
        self.attention = nn.Sequential(
            nn.Conv2d(out_channels * 2, out_channels, 3, padding=1, bias=False),
            nn.SyncBatchNorm(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, 2, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, high_res_feat, low_res_feat):
        low_res_feat_upsampled = F.interpolate(
            low_res_feat, size=high_res_feat.shape[-2:], mode="bilinear", align_corners=False
        )

        high_res_proj = self.conv_high(high_res_feat)
        low_res_proj = self.conv_low(low_res_feat_upsampled)

        combined = torch.cat([high_res_proj, low_res_proj], dim=1)
        weights = self.attention(combined)

        fused = high_res_proj * weights[:, 0:1, :, :] + low_res_proj * weights[:, 1:2, :, :]
        return fused


class AuxiliaryHead(nn.Module):
    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 4, 3, padding=1, bias=False),
            nn.SyncBatchNorm(in_channels // 4),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Conv2d(in_channels // 4, num_classes, 1),
        )

    def forward(self, x):
        return self.head(x)


# --- New Modules for SE-FoodSegNet ---


class SemanticConcern(nn.Module):
    def __init__(self, in_ch, num_classes, hidden=128):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_ch, hidden, 3, padding=1, bias=False),
            nn.SyncBatchNorm(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, num_classes, 1),  # coarse semantic map (logits, will be sigmoid/softmax later)
        )

    def forward(self, x):
        # x is typically from a lower resolution feature (e.g., c3 or fused c3/c4)
        return self.proj(x)  # Return logits, apply sigmoid/softmax outside if needed for masking


class RegionExpert(nn.Module):
    def __init__(self, in_ch, out_ch, expert_hidden=64):
        super().__init__()
        # Simplified small U-Net like expert for a region patch
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, expert_hidden, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(expert_hidden, expert_hidden, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(expert_hidden, out_ch, 1),
        )

    def forward(self, patch_feat):
        return self.net(patch_feat)


class SemanticGuidedFusion(nn.Module):
    def __init__(self, gp_ch, lp_ch, out_ch, num_classes):
        super().__init__()
        self.gp_proj = nn.Sequential(
            nn.Conv2d(gp_ch, out_ch, 1, bias=False), nn.SyncBatchNorm(out_ch), nn.ReLU(inplace=True)
        )
        self.lp_proj = nn.Sequential(
            nn.Conv2d(lp_ch, out_ch, 1, bias=False), nn.SyncBatchNorm(out_ch), nn.ReLU(inplace=True)
        )
        # Semantic attention for fusion weights
        self.semantic_attn = nn.Sequential(
            nn.Conv2d(num_classes, out_ch, 1, bias=False),  # Use num_classes from coarse map
            nn.SyncBatchNorm(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, 2, 1),  # Output 2 channels for GP and LP weights
            nn.Sigmoid(),
        )
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.SyncBatchNorm(out_ch), nn.ReLU(inplace=True)
        )

    def forward(self, gp_feat, lp_feat, s_coarse_logits):
        # s_coarse_logits: [B, num_classes, H, W]
        # Upsample s_coarse_logits to match feature resolution
        s_coarse_upsampled = F.interpolate(
            s_coarse_logits, size=gp_feat.shape[-2:], mode="bilinear", align_corners=False
        )  # Ensure same resolution as gp_feat

        gp_p = self.gp_proj(gp_feat)
        lp_p = self.lp_proj(lp_feat)

        # Generate semantic-guided weights
        weights = self.semantic_attn(s_coarse_upsampled)  # [B, 2, H, W]

        # Apply weights
        fused = gp_p * weights[:, 0:1, :, :] + lp_p * weights[:, 1:2, :, :]

        return self.fuse_conv(fused)


class ShapeAwareFPN(nn.Module):
    def __init__(self, in_channels_list, out_ch):
        super().__init__()
        self.lateral_convs = nn.ModuleList()
        self.fpn_convs = nn.ModuleList()

        for in_channels in in_channels_list:
            self.lateral_convs.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, out_ch, 1, bias=False), nn.SyncBatchNorm(out_ch), nn.ReLU(inplace=True)
                )
            )
            self.fpn_convs.append(
                nn.Sequential(
                    nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.SyncBatchNorm(out_ch), nn.ReLU(inplace=True)
                )
            )

        # Placeholder for Deformable Convolution (requires external library like mmcv)
        # For now, use regular conv as placeholder
        self.deform_conv_placeholder = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.deform_bn = nn.SyncBatchNorm(out_ch)
        self.deform_relu = nn.ReLU(inplace=True)

    def forward(self, feats, boundary_map=None):
        # feats: list of features from high->low resolution (e.g., c1, c2, fused_gp_lp)
        # boundary_map: [B, 1, H, W] (probability map from boundary head)

        # Apply lateral convolutions
        lateral_features = [lateral_conv(f) for lateral_conv, f in zip(self.lateral_convs, feats)]

        # Build FPN from top to bottom
        # Start from the lowest resolution feature (last in list)
        out = [self.fpn_convs[-1](lateral_features[-1])]  # Apply conv to the lowest res lateral feature

        for i in range(len(lateral_features) - 2, -1, -1):
            # Upsample previous FPN level
            upsampled_prev_fpn = F.interpolate(
                out[0], size=lateral_features[i].shape[-2:], mode="bilinear", align_corners=False
            )

            # Apply boundary-guided refinement during upsampling
            if boundary_map is not None:
                # Upsample boundary map to current feature resolution
                current_boundary_map = F.interpolate(
                    boundary_map, size=upsampled_prev_fpn.shape[-2:], mode="bilinear", align_corners=False
                )

                # Simple gating: boundary areas get more weight from upsampled features
                # This is a conceptual placeholder. More complex conditioning (e.g., deformable offsets) would go here.
                gate = current_boundary_map  # Use boundary map directly as a gate (values 0-1)
                upsampled_prev_fpn = upsampled_prev_fpn * (1 + gate)  # Example: amplify features near boundary

            # Combine lateral and upsampled features
            fused_feature = lateral_features[i] + upsampled_prev_fpn

            # Apply FPN conv (e.g., 3x3 conv)
            fused_feature = self.fpn_convs[i](fused_feature)

            out.insert(0, fused_feature)  # Insert at the beginning to maintain high->low order

        # Apply deformable conv placeholder (conceptual)
        # In a real implementation, this would be a proper DeformableConv2d
        # conditioned on the boundary map or learned offsets.
        final_fpn_features = []
        for f in out:
            # This is a simplified placeholder for deformable conv
            f_deform = self.deform_conv_placeholder(f)
            f_deform = self.deform_bn(f_deform)
            f_deform = self.deform_relu(f_deform)
            final_fpn_features.append(f_deform)

        return final_fpn_features  # List of shape-aware FPN features


# --- Main Model: SE-FoodSegNet ---
class SE_FoodSegNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        print("Initializing SE-FoodSegNet...")
        num_classes = config.get("num_classes", 104)

        # 1. Swin Backbone
        backbone_config = config.get("backbone", {})
        backbone_config["img_size"] = config.get("img_size", 512)
        self.backbone = build_backbone(backbone_config)
        [info["num_chs"] for info in self.backbone.feature_info]

        # Get SE-FoodSegNet specific parameters
        se_params = config.get("se_foodsegnet_params", {})

        # 2. Global Path (GP)
        self.global_path_aspp = ASPP(in_channels=se_params["c3_ch"], out_channels=se_params["gp_aspp_out_channels"])
        self.global_path_ppm = PPM(in_channels=se_params["c4_ch"], out_channels=se_params["gp_ppm_out_channels"])

        # 3. Local Path (LP)
        self.local_path_c1 = nn.Sequential(
            nn.Conv2d(se_params["c1_ch"], se_params["lp_out_channels"], 3, padding=1, bias=False),
            nn.SyncBatchNorm(se_params["lp_out_channels"]),
            nn.ReLU(inplace=True),
        )
        self.local_path_c2 = nn.Sequential(
            nn.Conv2d(se_params["c2_ch"], se_params["lp_out_channels"], 3, padding=1, bias=False),
            nn.SyncBatchNorm(se_params["lp_out_channels"]),
            nn.ReLU(inplace=True),
        )

        # 4. Region Expert Path (REP)
        self.semantic_concern = SemanticConcern(in_ch=se_params["c3_ch"], num_classes=config["num_classes"])
        self.region_expert = RegionExpert(
            in_ch=se_params["c1_ch"], out_ch=se_params["lp_out_channels"]
        )  # Expert operates on c1 patches

        # 5. Semantic-Guided Fusion (SGF)
        self.sgf = SemanticGuidedFusion(
            gp_ch=se_params["gp_aspp_out_channels"],  # Output of global_path_aspp
            lp_ch=se_params["lp_out_channels"],  # Output of local_path_c2
            out_ch=se_params["fusion_out_channels"],
            num_classes=config["num_classes"],
        )

        # 6. Shape-aware FPN (replaces standard FPN)
        fpn_in_channels_list = [se_params["c1_ch"], se_params["c2_ch"], se_params["fusion_out_channels"]]
        self.shape_fpn = ShapeAwareFPN(fpn_in_channels_list, out_ch=se_params["fpn_out_channels"])

        # 7. Shared Head for final predictions
        self.shared_head = nn.Sequential(
            nn.Conv2d(
                se_params["fpn_out_channels"] * len(fpn_in_channels_list),
                se_params["head_out_channels"],
                3,
                padding=1,
                bias=False,
            ),
            nn.SyncBatchNorm(se_params["head_out_channels"]),
            nn.ReLU(inplace=True),
        )

        # 8. Final Prediction Heads
        self.seg_head = nn.Conv2d(se_params["head_out_channels"], num_classes, 1)
        self.boundary_head = nn.Sequential(
            nn.Conv2d(se_params["head_out_channels"], se_params["head_out_channels"] // 4, 3, padding=1, bias=False),
            nn.SyncBatchNorm(se_params["head_out_channels"] // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(se_params["head_out_channels"] // 4, 1, 1),
        )

        # 9. Auxiliary Head (from previous model, for compatibility)
        self.aux_head = AuxiliaryHead(in_channels=se_params["c3_ch"], num_classes=num_classes)

        print("SE-FoodSegNet assembled successfully.")

    def forward(self, images):
        target_size = images.shape[-2:]

        # 1. Backbone features
        features = self.backbone(images)
        c1, c2, c3, c4 = features  # c1 highest resolution, c4 lowest

        # Permute features if necessary (from HWC to CHW for timm features_only=True)
        # Note: timm's features_only=True usually returns NCHW, but double check if any custom backbone changes it.
        # Assuming NCHW for now.

        # 2. Global Path (GP)
        gp_aspp_out = self.global_path_aspp(c3)
        gp_ppm_out = self.global_path_ppm(c4)
        # For SGF, we need a single GP feature. Let's fuse them simply for now.
        # In a real implementation, this fusion could be more sophisticated.
        gp_feat = (
            F.interpolate(gp_ppm_out, size=gp_aspp_out.shape[-2:], mode="bilinear", align_corners=False) + gp_aspp_out
        )

        # 3. Local Path (LP)
        self.local_path_c1(c1)
        lp_c2_out = self.local_path_c2(c2)
        # For SGF, we need a single LP feature. Let's use lp_c2_out as the representative LP feature for SGF.
        lp_feat = lp_c2_out  # Or a fusion of lp_c1_out and lp_c2_out

        # 4. Region Expert Path (REP) - Conceptual implementation
        # Generate coarse semantic map
        s_coarse_logits = self.semantic_concern(c3)  # Use c3 for coarse semantic map

        # --- Region Selection (Conceptual) ---
        # This part is highly dependent on specific implementation of region selection (e.g., NMS on coarse map)
        # and patch extraction. It's complex for a skeleton.
        # For now, we'll assume REP output is a feature map that enhances LP features.
        # In a full implementation, you would:
        #   a. Convert s_coarse_logits to masks/regions.
        #   b. Crop patches from c1 (highest resolution feature) based on selected regions.
        #   c. Pass patches to self.region_expert.
        #   d. Reconstruct a feature map from expert outputs and add/concatenate to lp_feat.
        rep_enhanced_lp_feat = lp_feat  # Placeholder: REP output would modify lp_feat

        # 5. Semantic-Guided Fusion (SGF)
        # Fuses GP output (gp_feat) and REP-enhanced LP output (rep_enhanced_lp_feat)
        # Ensure resolutions match for SGF input
        gp_feat_upsampled = F.interpolate(
            gp_feat, size=rep_enhanced_lp_feat.shape[-2:], mode="bilinear", align_corners=False
        )
        fused_sgf_output = self.sgf(gp_feat_upsampled, rep_enhanced_lp_feat, s_coarse_logits)

        # 6. Shape-aware FPN
        # Input features for ShapeAwareFPN: c1, c2, and the fused output from SGF
        # c1 and c2 need to be processed by lateral convs in ShapeAwareFPN
        # The boundary_map for ShapeAwareFPN will come from the boundary_head output (BGR)

        # Initial FPN features (before ShapeAwareFPN processing)
        # Note: ShapeAwareFPN expects features from high to low resolution
        fpn_input_feats = [c1, c2, fused_sgf_output]  # c1 highest, fused_sgf_output lowest resolution for FPN input

        # 7. Shared Head for initial predictions (before BGR loop)
        # Concatenate and process FPN features
        # This is a simplified concatenation. ShapeAwareFPN returns a list of features.
        # We need to combine them for the shared head.

        # Placeholder for initial boundary prediction (for BGR)
        # This will be refined in the BGR loop
        initial_boundary_logits = self.boundary_head(
            self.shared_head(
                torch.cat(
                    [
                        F.interpolate(f, size=fpn_input_feats[0].shape[-2:], mode="bilinear", align_corners=False)
                        for f in fpn_input_feats
                    ],
                    dim=1,
                )
            )
        )

        # --- Boundary-Guided Refinement (BGR) Loop (Conceptual) ---
        # This is an iterative refinement process. For a skeleton, we'll show one pass.
        # In a full implementation, this would be a loop (e.g., 1-2 iterations)

        refined_boundary_map = torch.sigmoid(initial_boundary_logits)  # Convert logits to probability map

        # Pass boundary map to ShapeAwareFPN for boundary-guided upsampling/fusion
        # The ShapeAwareFPN's forward pass will use this boundary_map
        shape_fpn_output_feats = self.shape_fpn(fpn_input_feats, boundary_map=refined_boundary_map)

        # Concatenate and process refined FPN features for final heads
        # Ensure all features are upsampled to the highest resolution FPN output (shape_fpn_output_feats[0])
        final_shared_head_input = torch.cat(
            [
                F.interpolate(f, size=shape_fpn_output_feats[0].shape[-2:], mode="bilinear", align_corners=False)
                for f in shape_fpn_output_feats
            ],
            dim=1,
        )

        shared_features = self.shared_head(final_shared_head_input)

        # Final predictions
        seg_logits = self.seg_head(shared_features)
        boundary_logits = self.boundary_head(shared_features)  # Re-predict boundary after refinement
        aux_logits = self.aux_head(c3)  # Auxiliary head remains on c3

        # Upsample all outputs to target size
        seg_logits = F.interpolate(seg_logits, target_size, mode="bilinear", align_corners=False)
        boundary_logits = F.interpolate(boundary_logits, target_size, mode="bilinear", align_corners=False)
        aux_logits = F.interpolate(aux_logits, target_size, mode="bilinear", align_corners=False)

        return seg_logits, boundary_logits.squeeze(1), aux_logits  # Return final predictions
