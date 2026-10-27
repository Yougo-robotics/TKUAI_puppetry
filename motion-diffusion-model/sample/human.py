import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np


class Human():
    def __init__(self):
        pass

    def plot_skeleton_22(self,ax,pose_data):
        """
        Plots a 3D skeleton with 22 joints.
        
        Args:
            pose_data: A numpy array of shape (22, 3) containing (x, y, z) coordinates.
        """
        
        # 1. Define the Kinetic Chain (The Bones)
        # This is the standard SMPL 22-joint topology used in Motion Diffusion papers.
        # The list represents the parent index for each joint index. 
        # -1 indicates the root (Pelvis).
        parents = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
        
        # 2. Setup the Plot
        
        # 3. Define Colors (matching your reference image)
        # Left side: Blue-ish, Right side: Green-ish, Center: Cyan/Grey
        # Note: These indices assume standard SMPL ordering. 
        # You might need to tweak them if your array order is different.
        
        # Standard SMPL 22 indices often map as:
        # 0:Pelvis, 1:L_Hip, 2:R_Hip, 3:Spine1, 4:L_Knee, 5:R_Knee, 6:Spine2, 
        # 7:L_Ankle, 8:R_Ankle, 9:Spine3, 10:L_Foot, 11:R_Foot, 12:Neck, 
        # 13:L_Collar, 14:R_Collar, 15:Head, 16:L_Shoulder, 17:R_Shoulder, 
        # 18:L_Elbow, 19:R_Elbow, 20:L_Wrist, 21:R_Wrist
        
        edge_colors = []
        
        # Loop through joints (skipping root at 0) to draw lines to parents
        for i in range(1, len(parents)):
            parent_idx = parents[i]
            
            # Get coordinates
            x_pair = [pose_data[i, 0], pose_data[parent_idx, 0]]
            z_pair = [pose_data[i, 1], pose_data[parent_idx, 1]] # Swap Y and Z usually for matplotlib
            y_pair = [pose_data[i, 2], pose_data[parent_idx, 2]]
            
            # Determine color based on index (Left vs Right body parts)
            # Left side usually odd indices (1, 4, 7...) in SMPL, but let's be broad
            if i in [1, 4, 7, 10, 13, 16, 18, 20]: 
                col = 'dodgerblue' # Left
            elif i in [2, 5, 8, 11, 14, 17, 19, 21]:
                col = 'seagreen'   # Right
            else:
                col = 'turquoise'  # Spine/Center
            
            markersize = 4
            marker = 'o'
            if i in [20,21]:
                marker='x'
                markersize = 8

            ax.plot(x_pair, y_pair, z_pair, color=col, linewidth=3, marker=marker, markersize=markersize)
            ax.text(x_pair[0], y_pair[0], z_pair[0], str(i), color='black', fontsize=12)

        # 4. Aspect Ratio Correction (Crucial for 3D plots)
        # Matplotlib 3D defaults to a non-cubic box, which distorts skeletons.
        # We find the max range and force all axes to be equal.
        min_vals = np.min(pose_data, axis=0)
        max_vals = np.max(pose_data, axis=0)
        max_range = (max_vals - min_vals).max() / 2.0
        mid_vals = (max_vals + min_vals) / 2.0

        ax.set_xlim(mid_vals[0] - max_range, mid_vals[0] + max_range)
        ax.set_ylim(mid_vals[2] - max_range, mid_vals[2] + max_range) # Note axis swap if needed
        ax.set_zlim(mid_vals[1] - max_range, mid_vals[1] + max_range)

        # Clean up
        ax.set_xlabel('X')
        ax.set_ylabel('Z (Depth)')
        ax.set_zlabel('Y (Height)')
        #ax.view_init(elev=10, azim=20) # Set camera angle
        plt.title("3D Skeleton (22 Joints)")
