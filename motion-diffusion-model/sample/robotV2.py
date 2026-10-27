import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.widgets import Slider, RadioButtons
from .motor_control import Motor
from scipy.spatial.transform import Rotation as R

class Robot:
    def __init__(self):
        # --- Kinematic Parameters ---
        self.motors = Motor()

        #box limits to avoid self colision
        dx_min, dy_min, dz_min = -40,-80,-70
        dx_max, dy_max, dz_max = 40,80,10


        self.last_solution_r = np.array([0.0, 0.0, 0.0])
        self.last_solution_l = np.array([0.0, 0.0, 0.0])

        self.box_min  = [dx_min, dy_min, dz_min]
        self.box_max  = [dx_max, dy_max, dz_max]
        self.box_data = [dx_min, dy_min, dz_min,dx_max, dy_max, dz_max]

        #sphere limits to avoid out of reach points
        self.center1 = [7.0, 62.0, -16.25]
        self.radius1 = 160

        self.center2 = [7.0, -62.0, -16.25]
        self.radius2 = 160


        self.params = {
            'right': {
                'base_offset': np.array([7.0, 62.0, -16.25]),
                'd1': np.array([0.0, 27.0, -10.5]),
                'L2': 85.75,
                'L3': 80.0,
                'rest_angle': -np.pi/2  # Points +Y at 0
            },
            'left': {
                'base_offset': np.array([7.0, -62.0, -16.25]),
                'd1': np.array([0.0, -27.0, -10.5]),
                'L2': 85.75,
                'L3': 80.0,
                'rest_angle': np.pi/2   # Points -Y at 0
            }
        }

        # --- Joint Limits (Radians) ---
        # self.limits = {
        #     'j0': (-np.pi, np.pi), 
        #     'j1': (np.radians(-90), np.radians(90)),
        #     'j2': (np.radians(-110), np.radians(110))
        # }

        self.limits = {
            'j0': (-np.pi, np.pi), 
            'j1': (-np.pi, np.pi), 
            'j2': (-np.pi, np.pi)
        }



    def _rotation_y(self, theta):
        c, s = np.cos(theta), np.sin(theta)
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

    def _rotation_z(self, theta):
        c, s = np.cos(theta), np.sin(theta)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    def forward_kinematics(self, joints, side='right'):
        p = self.params[side]
        q0, q1, q2 = joints
        
        # Link vectors (Length along Y in local frame)
        sign_y = 1.0 if side == 'right' else -1.0
        d2 = np.array([0.0, p['L2'] * sign_y, 0.0])
        d3 = np.array([0.0, p['L3'] * sign_y, 0.0])
        
        # Base
        p_base = np.array([0, 0, 0])
        p_j0 = p['base_offset']
        
        # Rotations
        R0 = self._rotation_y(q0)
        p_j1 = p_j0 + R0 @ p['d1']
        
        R1 = R0 @ self._rotation_z(q1)
        p_j2 = p_j1 + R1 @ d2
        
        R2 = R1 @ self._rotation_z(q2)
        p_end = p_j2 + R2 @ d3
        
        return {"base": p_base, "j0": p_j0, "j1": p_j1, "j2": p_j2, "end": p_end}

    def solve_all_ik(self, target_point, side='right'):
        """
        Returns a list of all 4 possible mathematical solutions [q0, q1, q2].
        """
        p = self.params[side]
        x, y, z = target_point
        
        # 1. Local Target relative to J0
        px = x - p['base_offset'][0]
        py = y - p['base_offset'][1]
        pz = z - p['base_offset'][2]
        
        solutions = []

        # --- Solve q0 (Shoulder) ---
        offset_z = p['d1'][2] 
        r_xz = np.sqrt(px**2 + pz**2)
        
        if r_xz < abs(offset_z) - 1e-4:
            return [] # Target unreachable by shoulder rotation
        
        alpha = np.arctan2(pz, px)
        gamma_base = np.arcsin(np.clip(offset_z / r_xz, -1.0, 1.0))
        
        q0_candidates = [
            gamma_base - alpha,              
            (np.pi - gamma_base) - alpha     
        ]

        # --- Solve q1, q2 for each q0 ---
        for q0 in q0_candidates:
            q0 = (q0 + np.pi) % (2 * np.pi) - np.pi
            
            c0, s0 = np.cos(-q0), np.sin(-q0)
            p_planar_x = px * c0 + pz * s0
            p_planar_y = py
            
            vx = p_planar_x - p['d1'][0]
            vy = p_planar_y - p['d1'][1]
            
            dist_sq = vx**2 + vy**2
            L2, L3 = p['L2'], p['L3']
            
            cos_q2 = (dist_sq - L2**2 - L3**2) / (2 * L2 * L3)
            
            if abs(cos_q2) > 1.0001:
                continue 
            
            cos_q2 = np.clip(cos_q2, -1.0, 1.0)
            q2_mag = np.arccos(cos_q2)
            
            q2_candidates = [q2_mag, -q2_mag]
            
            for q2 in q2_candidates:
                phi = np.arctan2(vy, vx)
                beta = np.arctan2(L3 * np.sin(q2), L2 + L3 * np.cos(q2))
                theta_global = phi - beta
                q1 = theta_global + p['rest_angle']
                q1 = (q1 + np.pi) % (2 * np.pi) - np.pi
                
                solutions.append(np.array([q0, q1, q2]))

        return solutions

    def get_best_solution(self, target_point, side='right'):
            """
            Finds all solutions, checks limits, and returns the one closest to the LAST solution.
            """
            candidates = self.solve_all_ik(target_point, side)
            valid_solutions = []
            
            l_j0, u_j0 = self.limits['j0']
            l_j1, u_j1 = self.limits['j1']
            l_j2, u_j2 = self.limits['j2']

            # Retrieve the last known position for the specific side
            last_sol = self.last_solution_r if side == 'right' else self.last_solution_l

            for sol in candidates:
                q0, q1, q2 = sol
                if not (l_j0 <= q0 <= u_j0): continue
                if not (l_j1 <= q1 <= u_j1): continue
                if not (l_j2 <= q2 <= u_j2): continue
                valid_solutions.append(sol)
                
            if not valid_solutions:
                if candidates:
                    print(f"Warning: {side.capitalize()} target valid geometrically but out of limits. Clamping best fit.")
                    
                    # Find the candidate closest to the previous position (minimize movement)
                    best = min(candidates, key=lambda x: np.linalg.norm(x - last_sol))

                    clamped_sol = np.clip(best, [l_j0, l_j1, l_j2], [u_j0, u_j1, u_j2])

                    if side == 'right':
                        self.last_solution_r = clamped_sol
                    else:
                        self.last_solution_l = clamped_sol
                    
                    return clamped_sol

                else:
                    print(f"Warning: {side.capitalize()} target unreachable.")
                    return last_sol

            # Find the valid solution closest to the previous position
            best_sol = min(valid_solutions, key=lambda x: np.linalg.norm(x - last_sol))

            if side == 'right':
                self.last_solution_r = best_sol
            else:
                self.last_solution_l = best_sol

            return best_sol
        
    def plot_interactive(self, target_right, target_left):
        # Initial Best Calculation
        joints_r_rad = self.get_best_solution(target_right, 'right')
        joints_l_rad = self.get_best_solution(target_left, 'left')
        
        joints_r_deg = np.degrees(joints_r_rad)
        joints_l_deg = np.degrees(joints_l_rad)
        
        print(f"Initial Right Sol: {joints_r_deg}")
        print(f"Initial Left Sol:  {joints_l_deg}")

        # Plot Setup
        fig = plt.figure(figsize=(14, 10))
        ax = fig.add_subplot(111, projection='3d')
        plt.subplots_adjust(left=0.1, bottom=0.35)

        # Draw Helpers
        def get_line(pts):
            return ([pts['base'][0], pts['j0'][0], pts['j1'][0], pts['j2'][0], pts['end'][0]],
                    [pts['base'][1], pts['j0'][1], pts['j1'][1], pts['j2'][1], pts['end'][1]],
                    [pts['base'][2], pts['j0'][2], pts['j1'][2], pts['j2'][2], pts['end'][2]])

        # --- DRAW TORSO (New Addition) ---
        # 1. Vertical Spine: From Ground (Z=-200) to Origin (0,0,0) to Center of Shoulders (7, 0, -16.25)
        spine_x = [0, 0, 7]
        spine_y = [0, 0, 0]
        spine_z = [-200, 0, -16.25]
        ax.plot(spine_x, spine_y, spine_z, 'k-', linewidth=6, alpha=0.4, label='Torso')
        
        # 2. Shoulder Bar: From Left Shoulder Base to Right Shoulder Base
        clavicle_x = [7, 7]
        clavicle_y = [-62, 62]
        clavicle_z = [-16.25, -16.25]
        ax.plot(clavicle_x, clavicle_y, clavicle_z, 'k-', linewidth=6, alpha=0.4)
        # ---------------------------------

        # Initial Trace
        pts_r = self.forward_kinematics(joints_r_rad, 'right')
        lxr, lyr, lzr = get_line(pts_r)
        line_r, = ax.plot(lxr, lyr, lzr, 'o-', c='blue', lw=3, label='Right')
        
        pts_l = self.forward_kinematics(joints_l_rad, 'left')
        lxl, lyl, lzl = get_line(pts_l)
        line_l, = ax.plot(lxl, lyl, lzl, 'o-', c='green', lw=3, label='Left')

        # Targets
        ax.scatter(*target_right, c='blue', marker='x', s=100)
        ax.scatter(*target_left, c='green', marker='x', s=100)

        # Environment
        limit = 300
        ax.set_xlim(-limit/2, limit)
        ax.set_ylim(-limit, limit)
        ax.set_zlim(-limit/2, limit)
        ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
        ax.set_title("Robust IK Solution with Torso")

        # --- SLIDERS ---
        def make_ax(idx, side_offset):
            return plt.axes([0.20, 0.25 - (idx * 0.04) + side_offset, 0.60, 0.025])

        lims = {k: np.degrees(v) for k, v in self.limits.items()}
        
        s_r0 = Slider(make_ax(0, 0.02), 'R J0', lims['j0'][0], lims['j0'][1], valinit=joints_r_deg[0])
        s_r1 = Slider(make_ax(1, 0.02), 'R J1', lims['j1'][0], lims['j1'][1], valinit=joints_r_deg[1])
        s_r2 = Slider(make_ax(2, 0.02), 'R J2', lims['j2'][0], lims['j2'][1], valinit=joints_r_deg[2])
        
        s_l0 = Slider(make_ax(0, -0.15), 'L J0', lims['j0'][0], lims['j0'][1], valinit=joints_l_deg[0])
        s_l1 = Slider(make_ax(1, -0.15), 'L J1', lims['j1'][0], lims['j1'][1], valinit=joints_l_deg[1])
        s_l2 = Slider(make_ax(2, -0.15), 'L J2', lims['j2'][0], lims['j2'][1], valinit=joints_l_deg[2])

        def update(val):
            # Right
            jr = np.radians([s_r0.val, s_r1.val, s_r2.val])
            pr = self.forward_kinematics(jr, 'right')
            lx, ly, lz = get_line(pr)
            line_r.set_data(lx, ly); line_r.set_3d_properties(lz)
            
            # Left
            jl = np.radians([s_l0.val, s_l1.val, s_l2.val])
            pl = self.forward_kinematics(jl, 'left')
            lx, ly, lz = get_line(pl)
            line_l.set_data(lx, ly); line_l.set_3d_properties(lz)
            
            # Error Calc
            er = np.linalg.norm(pr['end'] - target_right)
            el = np.linalg.norm(pl['end'] - target_left)
            ax.set_title(f"Distance Errors -> Right: {er:.1f} | Left: {el:.1f}")
            fig.canvas.draw_idle()

        for s in [s_r0, s_r1, s_r2, s_l0, s_l1, s_l2]:
            s.on_changed(update)

        plt.show()



    def un_rotate_points(self,  origin_point, up_axis_point,
                                right_shoulder_point, left_shoulder_point ,
                                r_to_transorm, l_to_transorm):



        # 1. CENTER EVERYTHING (Translation)
        # You must subtract the origin from the points you want to transform too!
        up_axis_point        = up_axis_point - origin_point
        right_shoulder_point = right_shoulder_point - origin_point
        left_shoulder_point  = left_shoulder_point - origin_point
        
        # These are the actual data arrays you want to fix
        r_centered = r_to_transorm - origin_point
        l_centered = l_to_transorm - origin_point

        # 2. CALCULATE BASIS VECTORS
        # A. Primary Axis (Up/Z)
        up_vector_raw = up_axis_point
        up_vector_norm = up_vector_raw / np.linalg.norm(up_vector_raw)

        # B. Secondary Axis (Shoulders) - Temporary
        shoulder_vector_raw = left_shoulder_point-right_shoulder_point

        # C. Third Axis (Forward/X) - Created via Cross Product
        # Cross product of Up and Shoulders gives a vector pointing straight Forward (or Back)
        forward_vec = np.cross(up_vector_norm, shoulder_vector_raw)
        forward_vec = forward_vec / np.linalg.norm(forward_vec)

        # D. Recalculate True Shoulder Axis (Y) - To ensure 90 degree angles
        # Cross product of Forward and Up gives the perfect Sideways vector
        # (Fixed your typo here: 'up_vec' -> 'up_vector_norm')
        right_vec = np.cross(forward_vec, up_vector_norm)

        # 3. CONSTRUCT ROTATION MATRIX
        # We stack the vectors as ROWS.
        # This creates a matrix that projects vectors onto these axes.
        # Row 0 (X): Forward
        # Row 1 (Y): Shoulders (Right)
        # Row 2 (Z): Up
        rotation_matrix = np.array([forward_vec, right_vec, up_vector_norm])

        # 4. APPLY ROTATION
        # We use transpose (.T) because our points are typically shape (N, 3)
        
        # fig = plt.figure(figsize=(8, 8))
        # ax = fig.add_subplot(121, projection='3d')
        # limit = 1
        # ax.set_xlim(-limit/2, limit)
        # ax.set_ylim(-limit, limit)
        # ax.set_zlim(-limit/2, limit)

        # origin_point = np.array([0,0,0])
        # ax.scatter(*[0,0,0], c='red', marker='x')
        # ax.scatter(*origin_point, c='red')
        # ax.scatter(*up_axis_point, c='blue')
        # plt.plot([origin_point[0],up_axis_point[0]],[origin_point[1],up_axis_point[1]],[origin_point[2],up_axis_point[2]], c='blue')
        # ax.scatter(*right_shoulder_point ,c='green')
        # plt.plot([origin_point[0],right_shoulder_point[0]],[origin_point[1],right_shoulder_point[1]],[origin_point[2],right_shoulder_point[2]],c='green')
        # ax.scatter(*left_shoulder_point,c='green')
        # plt.plot([origin_point[0],left_shoulder_point[0]],[origin_point[1],left_shoulder_point[1]],[origin_point[2],left_shoulder_point[2]],c='green')
        # plt.plot([right_shoulder_point[0],left_shoulder_point[0]],[right_shoulder_point[1],left_shoulder_point[1]],[right_shoulder_point[2],left_shoulder_point[2]],c='red')
        # plt.plot([right_shoulder_point[0],r_centered[0]],[right_shoulder_point[1],r_centered[1]],[right_shoulder_point[2],r_centered[2]])
        # plt.plot([left_shoulder_point[0],l_centered[0]],[left_shoulder_point[1],l_centered[1]],[left_shoulder_point[2],l_centered[2]])


        r_final              = r_centered @ rotation_matrix.T
        l_final              = l_centered @ rotation_matrix.T
        # up_axis_point        = up_axis_point @ rotation_matrix.T
        # right_shoulder_point = right_shoulder_point @ rotation_matrix.T
        # left_shoulder_point  = left_shoulder_point @ rotation_matrix.T

        # ax = fig.add_subplot(122, projection='3d')
        # ax.set_xlim(-limit/2, limit)
        # ax.set_ylim(-limit, limit)
        # ax.set_zlim(-limit/2, limit)

        # ax.scatter(*origin_point, c='red')
        # ax.scatter(*up_axis_point, c='blue')
        # plt.plot([origin_point[0],up_axis_point[0]],[origin_point[1],up_axis_point[1]],[origin_point[2],up_axis_point[2]], c='blue')
        # ax.scatter(*right_shoulder_point ,c='green')
        # plt.plot([origin_point[0],right_shoulder_point[0]],[origin_point[1],right_shoulder_point[1]],[origin_point[2],right_shoulder_point[2]],c='green')
        # ax.scatter(*left_shoulder_point,c='green')
        # plt.plot([origin_point[0],left_shoulder_point[0]],[origin_point[1],left_shoulder_point[1]],[origin_point[2],left_shoulder_point[2]],c='green')
        # plt.plot([right_shoulder_point[0],left_shoulder_point[0]],[right_shoulder_point[1],left_shoulder_point[1]],[right_shoulder_point[2],left_shoulder_point[2]],c='red')
        # plt.plot([right_shoulder_point[0],r_final[0]],[right_shoulder_point[1],r_final[1]],[right_shoulder_point[2],r_final[2]])
        # plt.plot([left_shoulder_point[0],l_final[0]],[left_shoulder_point[1],l_final[1]],[left_shoulder_point[2],l_final[2]])
        # plt.show()

        return r_final, l_final




    def get_targets(self,pose_data):

        pose_data = pose_data[:, [2, 0, 1]]

        # Standard SMPL 22 indices:
        # 0:Pelvis, 1:L_Hip, 2:R_Hip, 3:Spine1, 4:L_Knee, 5:R_Knee, 6:Spine2, 
        # 7:L_Ankle, 8:R_Ankle, 9:Spine3, 10:L_Foot, 11:R_Foot, 12:Neck, 
        # 13:L_Collar, 14:R_Collar, 15:Head, 16:L_Shoulder, 17:R_Shoulder, 
        # 18:L_Elbow, 19:R_Elbow, 20:L_Wrist, 21:R_Wrist


        #first we reproject the points by removing the rotation of the human torso
        scaling = 400 #scale from human to robot worldframe
        origin_point   = pose_data[9]*scaling
        neck_point     = pose_data[12]*scaling
        right_shoulder = pose_data[17]*scaling
        left_shoulder  = pose_data[16]*scaling
        hand_l_pose    = pose_data[21]*scaling
        hand_r_pose    = pose_data[20]*scaling

        hand_r_pose,hand_l_pose = self.un_rotate_points(
                                                        origin_point, 
                                                        neck_point,
                                                        right_shoulder, 
                                                        left_shoulder, 
                                                        hand_r_pose,
                                                        hand_l_pose)


        x_mult = -1
        x_offset = 0
        y_mult = 1.0
        z_mult = 1.0
        z_offset = 0

        target_right = np.array([hand_r_pose[0]*x_mult+x_offset,hand_r_pose[1]*y_mult,hand_r_pose[2]*z_mult-z_offset])
        target_left  = np.array([hand_l_pose[0]*x_mult+x_offset,hand_l_pose[1]*y_mult,hand_l_pose[2]*z_mult-z_offset])
        return target_right,target_left

    def plot_skeleton_22(self, ax,pose_data, show_limits = False):

        target_right,target_left       = self.get_targets(pose_data)
        target_right_lm,target_left_lm = self.ensure_point_limits(target_right,target_left)


        # target_right_lm = target_right
        # target_left_lm = target_left


        # Initial Best Calculation
        joints_r_rad = self.get_best_solution(target_right_lm, 'right')
        joints_l_rad = self.get_best_solution(target_left_lm, 'left')
        joints_r_deg = np.degrees(joints_r_rad)
        joints_l_deg = np.degrees(joints_l_rad)


        
        # Draw Helpers
        def get_line(pts):
            return ([pts['base'][0], pts['j0'][0], pts['j1'][0], pts['j2'][0], pts['end'][0]],
                    [pts['base'][1], pts['j0'][1], pts['j1'][1], pts['j2'][1], pts['end'][1]],
                    [pts['base'][2], pts['j0'][2], pts['j1'][2], pts['j2'][2], pts['end'][2]])

        # --- DRAW TORSO (New Addition) ---
        # 1. Vertical Spine: From Ground (Z=-200) to Origin (0,0,0) to Center of Shoulders (7, 0, -16.25)
        spine_x = [0, 0, 7]
        spine_y = [0, 0, 0]
        spine_z = [-200, 0, -16.25]
        ax.plot(spine_x, spine_y, spine_z, 'k-', linewidth=6, alpha=0.4, label='Torso')
        
        # 2. Shoulder Bar: From Left Shoulder Base to Right Shoulder Base
        clavicle_x = [7, 7]
        clavicle_y = [-62, 62]
        clavicle_z = [-16.25, -16.25]
        ax.plot(clavicle_x, clavicle_y, clavicle_z, 'k-', linewidth=6, alpha=0.4)
        # ---------------------------------

        # Initial Trace
        pts_r = self.forward_kinematics(joints_r_rad, 'right')
        lxr, lyr, lzr = get_line(pts_r)
        line_r, = ax.plot(lxr, lyr, lzr, 'o-', c='red', lw=3, label='Right')
        
        pts_l = self.forward_kinematics(joints_l_rad, 'left')
        lxl, lyl, lzl = get_line(pts_l)
        line_l, = ax.plot(lxl, lyl, lzl, 'o-', c='green', lw=3, label='Left')

        # Targets
        ax.scatter(*target_right_lm, c='green', marker='x', s=100)
        ax.scatter(*target_left_lm, c='green', marker='x', s=100)
        if(show_limits):
            ax.scatter(*target_right, c='blue', marker='x', s=100)
            ax.scatter(*target_left, c='blue', marker='x', s=100)
            self.plot_wireframe_box(ax, self.box_data)
            self.plot_sphere(ax, self.center1, self.radius1)
            self.plot_sphere(ax, self.center2, self.radius2)



        # Environment
        limit = 300
        ax.set_xlim(-limit/2, limit)
        ax.set_ylim(-limit, limit)
        ax.set_zlim(-limit/2, limit)
        ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
        ax.set_title("Robust IK Solution with Torso")

    def move(self,pose_data):
        target_right,target_left       = self.get_targets(pose_data)
        target_right_lm,target_left_lm = self.ensure_point_limits(target_right,target_left)


        joints_r_rad = self.get_best_solution(target_right_lm, 'right')
        joints_l_rad = self.get_best_solution(target_left_lm, 'left')
        joints_r_deg = np.degrees(joints_r_rad)
        joints_l_deg = np.degrees(joints_l_rad)
        head = np.zeros(2,)

        target = np.concatenate((joints_r_deg,joints_l_deg,head))
        self.motors.control_arms(target)




    def ensure_point_limits(self,point_r, point_l):

        point_r = self.project_point_to_box(point_r, self.box_min, self.box_max)
        point_r = self.project_point_to_sphere(point_r, self.center1, self.radius1)

        point_l = self.project_point_to_box(point_l, self.box_min, self.box_max)
        point_l = self.project_point_to_sphere(point_l, self.center2, self.radius2)

        #additional limits for when the hands are on the start pose
        # point_r[0] = max(point_r[0],20)
        # point_l[0]  = max(point_l[0],20)
        point_r[2] = max(point_r[2],-150)
        point_l[2]  = max(point_l[2], -150)
   

        return point_r,point_l





    def project_point_to_box(self,point, box_min, box_max):
        # Ensure inputs are numpy arrays
        p = np.asarray(point)
        b_min = np.asarray(box_min)
        b_max = np.asarray(box_max)

        # 1. Check if the point is strictly inside the box
        # We use (>= and <=) to handle points exactly on the boundary as "inside"
        # though technically they don't need projection.
        is_inside = np.all(p >= b_min) and np.all(p <= b_max)

        if not is_inside:
            return p

        # 2. Calculate distances to all 6 faces
        # Distances to the minimum boundaries (negative side)
        dist_to_min = p - b_min
        # Distances to the maximum boundaries (positive side)
        dist_to_max = b_max - p

        # 3. Find which face is closest
        # We concatenate to get an array of 6 values: [dx_min, dy_min, dz_min, dx_max, dy_max, dz_max]
        all_dists = np.concatenate((dist_to_min, dist_to_max))

        # Find the index of the minimum distance
        min_idx = np.argmin(all_dists)

        # 4. Project
        projected_p = p.copy()

        # The first 3 indices (0,1,2) correspond to x,y,z of b_min
        # The last 3 indices (3,4,5) correspond to x,y,z of b_max
        if min_idx < 3:
            projected_p[min_idx] = b_min[min_idx]
        else:
            axis = min_idx - 3
            projected_p[axis] = b_max[axis]

        return projected_p


    def project_point_to_sphere(self,point, center, radius):
        """
        Projects a point onto the surface of a sphere if it is outside.
        If the point is inside, it remains unchanged.
        
        Parameters:
        - point: array-like (x, y, z)
        - center: array-like (x, y, z)
        - radius: float
        
        Returns:
        - np.array: The clamped coordinates.
        """
        point = np.array(point, dtype=float)
        center = np.array(center, dtype=float)
        
        # Calculate vector from center to point
        vec = point - center
        
        # Calculate distance (Euclidean norm)
        dist = np.linalg.norm(vec)
        
        # Check if outside sphere
        if dist > radius:
            # Normalize vector (make length 1) and scale by radius
            # Formula: center + (vec / dist) * radius
            return center + vec * (radius / dist)
        
        # Return original point if inside or on surface
        return point



    def plot_wireframe_box(self,ax, bbox):
        x0, y0, z0, x1, y1, z1 = bbox
        ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], [z0, z0, z0, z0, z0], color='b')
        # Top square
        ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], [z1, z1, z1, z1, z1], color='b')
        # Vertical lines
        ax.plot([x0, x0], [y0, y0], [z0, z1], color='b')
        ax.plot([x1, x1], [y0, y0], [z0, z1], color='b')
        ax.plot([x1, x1], [y1, y1], [z0, z1], color='b')
        ax.plot([x0, x0], [y1, y1], [z0, z1], color='b')

    def plot_sphere(self, ax, center, radius):
        xc, yc, zc = center
        
        # 1. Generate the grid of angles
        u = np.linspace(0, 2 * np.pi, 100) # Azimuthal angle
        v = np.linspace(0, np.pi, 100)     # Polar angle

        # 2. Convert spherical to Cartesian coordinates
        # Formula:
        # x = x0 + r * cos(u) * sin(v)
        # y = y0 + r * sin(u) * sin(v)
        # z = z0 + r * cos(v)
        
        x = xc + radius * np.outer(np.cos(u), np.sin(v))
        y = yc + radius * np.outer(np.sin(u), np.sin(v))
        z = zc + radius * np.outer(np.ones(np.size(u)), np.cos(v))

        # 3. Plot surface
        # alpha controls transparency (0=invisible, 1=solid)
        ax.plot_surface(x, y, z, color='r', alpha=0.3, linewidth=0)



