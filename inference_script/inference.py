setup_CLI_commands = '''
!pip install numpy torch open3d

I think that's all the necessary packages for running on CPU...
'''

import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import open3d as o3d

from KneeKeypointModel import KneeKeypointModel



def predict_keypoints_from_stl(model_path: str, 
                               stl_file: str,
                               num_keypoints: int = 5,
                               max_points: int = 8192,
                               device: str = 'cuda') -> np.ndarray:
    

    model = KneeKeypointModel(num_keypoints=num_keypoints) #load model
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    mesh = o3d.io.read_triangle_mesh(stl_file) # read input mesh in
    if len(mesh.vertices) == 0:
        raise ValueError(f"Failed to load mesh: {stl_file}")
    
    num_sample_points = max_points * 2  # over-sample
    pcd = mesh.sample_points_uniformly(number_of_points=num_sample_points)
    points = np.asarray(pcd.points)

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
    pred_indices = torch.argmax(preds, dim=-1).squeeze(0).cpu().numpy()  # (num_keypoints,)

    # === 6. Get predicted coordinates in world space ===
    predicted_xyz = orig_points[pred_indices]  # use un-normalized, un-centered points

    return predicted_xyz

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Generate keypoint coordinates from Knee 3D model.")
    parser.add_argument("model_path", type=str, help="Path to the trained model (.pth file).")
    parser.add_argument("pdf_path", type=str, help="Path to the input PDF file.")
    parser.add_argument("--num_keypoints", type=int, default=5, help="Number of keypoints the model predicts.")
    parser.add_argument("--max_points", type=int, default=8192, help="Maximum number of points to sample from the mesh.")
    parser.add_argument("--device", type=str, default='cpu', help="Computation device ('cpu' or 'cuda').")

    args = parser.parse_args()
    
    predicted_coords = predict_keypoints_from_stl(
        model_path=args.model_path,
        stl_file=args.pdf_path,
        num_keypoints=args.num_keypoints,
        max_points=args.max_points,
        device=args.device
    )

    #print("Predicted keypoint coordinates (XYZ):")
    for i in predicted_coords:
        print(*i)
