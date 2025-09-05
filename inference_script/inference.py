setup_CLI_commands = '''
!pip install numpy torch trimesh

I think that's all the necessary packages for running on CPU...
'''

import argparse
from typing import Union
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import trimesh

from KneeKeypointModel import KneeKeypointModel



def predict_keypoints_from_stl(model_path: str, 
                               stl_file: str,
                               num_keypoints: int = 5,
                               max_points: int = 8192,
                               device: str = 'cuda',
                               return_confidence: bool = False) -> Union[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    

    model = KneeKeypointModel(num_keypoints=num_keypoints) #load model
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    # Using trimesh now :)
    mesh = trimesh.load(stl_file)
    if mesh.vertices.shape[0] == 0:
        raise ValueError(f"Failed to load mesh: {stl_file}")
    
    num_sample_points = max_points * 2  # over-sample
    points, _ = trimesh.sample.sample_surface(mesh, num_sample_points)

    if len(points) < max_points:
        print(f"Warning: Only {len(points)} points sampled.")
    
    centroid = np.mean(points, axis=0)
    centered_points = points - centroid
    max_distance = np.max(np.linalg.norm(centered_points, axis=1))
    normalized_points = centered_points / max_distance

    # === 4. If needed, downsample to max_points ===
    if len(normalized_points) > max_points:
        indices = np.random.choice(len(normalized_points), size=max_points, replace=False)
        sampled_points = normalized_points[indices]
        orig_points = points[indices]  # save original scale for mapping back
    else:
        sampled_points = normalized_points
        orig_points = points

    # === 5. Model inference ===
    input_tensor = torch.FloatTensor(sampled_points).unsqueeze(0).to(device)  # (1, N, 3)
    preds = model(input_tensor)  # (1, num_keypoints, N)
    
    # Get predicted indices and confidence scores
    with torch.no_grad():  # Disable gradient tracking for inference
        #pred_scofres = F.softmax(preds, dim=-1)  # Old confidence function, scaled values to small
        pred_scores = torch.sigmoid(preds)  # Apply sigmoid to get independent probabilities (0-1)
        confidences = torch.max(pred_scores, dim=-1)[0].squeeze(0).cpu().detach().numpy()  # Get max probability for each keypoint
        pred_indices = torch.argmax(preds, dim=-1).squeeze(0).cpu().numpy()  # (num_keypoints,)

    # === 6. Get predicted coordinates in world space ===
    predicted_xyz = orig_points[pred_indices]  # use un-normalized, un-centered points

    if return_confidence:
        return predicted_xyz, confidences
    return predicted_xyz

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Generate keypoint coordinates from Knee 3D model.")
    parser.add_argument("model_path", type=str, help="Path to the trained model (.pth file).")
    parser.add_argument("mesh_path", type=str, help="Path to the input PDF file.")
    parser.add_argument("--num_keypoints", type=int, default=5, help="Number of keypoints the model predicts.")
    parser.add_argument("--max_points", type=int, default=8192, help="Maximum number of points to sample from the mesh.")
    parser.add_argument("--device", type=str, default='cpu', help="Computation device ('cpu' or 'cuda').")
    parser.add_argument("--confidence", action="store_true", help="Include confidence scores in the output.")

    args = parser.parse_args()
    
    result = predict_keypoints_from_stl(
        model_path=args.model_path,
        stl_file=args.mesh_path,
        num_keypoints=args.num_keypoints,
        max_points=args.max_points,
        device=args.device,
        return_confidence=args.confidence
    )

    if args.confidence:
        predicted_coords, confidences = result
        print("Predicted keypoint coordinates (XYZ) and confidence scores:")
        for coord, conf in zip(predicted_coords, confidences):
            print(f"{coord[0]:.6f} {coord[1]:.6f} {coord[2]:.6f} Confidence: {conf:.4f}")
    else:
        predicted_coords = result
        print("Predicted keypoint coordinates (XYZ):")
        for coord in predicted_coords:
            print(f"{coord[0]:.6f} {coord[1]:.6f} {coord[2]:.6f}")
