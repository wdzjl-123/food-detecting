# utils.py
import cv2
import torch
import numpy as np

def masks_to_contours(masks: torch.Tensor, num_points: int = 128) -> torch.Tensor:
    batch_contours = []
    masks_np = masks.squeeze(1).cpu().numpy().astype(np.uint8)

    for mask_np in masks_np:
        contours, _ = cv2.findContours(mask_np, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

        if not contours:
            contour = np.zeros((num_points, 2), dtype=np.float32)
        else:
            contour = max(contours, key=len).squeeze(1).astype(np.float32)

            if len(contour) < 2:
                contour = np.array([contour[0]] * num_points, dtype=np.float32)
            else:
                segment_lengths = np.sqrt(np.sum(np.diff(contour, axis=0, append=contour[0:1])**2, axis=1))
                arc_len = np.sum(segment_lengths)

                if arc_len < 1e-6:
                    contour = np.array([contour[0]] * num_points, dtype=np.float32)
                else:
                    sampled_dists = np.linspace(0, arc_len, num_points, endpoint=False)
                    cumulative_lengths = np.cumsum(segment_lengths)
                    cumulative_lengths = np.insert(cumulative_lengths, 0, 0)
                    new_points = np.zeros((num_points, 2), dtype=np.float32)
                    segment_indices = np.searchsorted(cumulative_lengths, sampled_dists, side='right') - 1

                    for i, dist in enumerate(sampled_dists):
                        idx = segment_indices[i]
                        start_point = contour[idx]
                        end_point = contour[(idx + 1) % len(contour)]
                        
                        segment_len = segment_lengths[idx]
                        if segment_len < 1e-6:
                            t = 0.0
                        else:
                            t = (dist - cumulative_lengths[idx]) / segment_len
                        
                        new_points[i] = start_point * (1.0 - t) + end_point * t
                    
                    contour = new_points

        batch_contours.append(torch.from_numpy(contour))

    return torch.stack(batch_contours).to(masks.device)