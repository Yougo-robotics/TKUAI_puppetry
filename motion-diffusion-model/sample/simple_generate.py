import sys
import torch
import numpy as np

# Internal imports
from utils.fixseed import fixseed
from utils.parser_util import generate_args
from utils.model_util import create_model_and_diffusion, load_saved_model
from utils import dist_util
from utils.sampler_util import ClassifierFreeSampleModel
from data_loaders.get_data import get_dataset_loader
from data_loaders.humanml.scripts.motion_process import recover_from_ric
from data_loaders.tensors import collate

class MotionGenerator:
    def __init__(self, model_path, device_id=0):
        # 1. Trick the parser: pass an empty list so it doesn't read sys.argv
        # We also provide the mandatory model_path here
        sys.argv = ['main.py', '--model_path', model_path] 
        self.args = generate_args()
        
        # 2. Manual Overrides (The "No Extra Shit" config)
        self.args.model_path = model_path
        self.args.device = device_id
        self.args.dataset = 'humanml'
        self.args.batch_size = 1
        self.args.guidance_param = 2.5
        
        # 3. Setup Environment
        dist_util.setup_dist(self.args.device)
        fixseed(self.args.seed)
        self.device = dist_util.dev()

        # 4. Initialize Data & Model
        # We need the loader just to get the data dimensions/metadata
        self.max_frames = 196
        self.fps = 20
        self.data = get_dataset_loader(
            name=self.args.dataset,
            batch_size=1,
            num_frames=self.max_frames,
            split='test',
            hml_mode='text_only',
            device=self.device
        )

        self.model, self.diffusion = create_model_and_diffusion(self.args, self.data)
        load_saved_model(self.model, self.args.model_path, use_avg=self.args.use_ema)

        if self.args.guidance_param != 1:
            self.model = ClassifierFreeSampleModel(self.model)
            
        self.model.to(self.device)
        self.model.eval()

    def generate(self, prompt, motion_length=6.0, input_motion=None):
        # Convert seconds to frame count
        n_frames = min(self.max_frames, int(motion_length * self.fps))
        
        # Collate input first to get the structure
        collate_args = [{'inp': torch.zeros(n_frames), 'tokens': None, 'lengths': n_frames, 'text': prompt}]
        _, model_kwargs = collate(collate_args)
        
        # Move inputs to GPU/CPU
        model_kwargs['y'] = {k: v.to(self.device) if torch.is_tensor(v) else v 
                                for k, v in model_kwargs['y'].items()}

        if input_motion is not None:

            shape = (1, self.model.njoints, self.model.nfeats, n_frames)

            input_motion     = input_motion.to(self.device)
            inpainted_motion = torch.zeros(shape, device=self.device)
            
            current_context_len = input_motion.shape[-1]
            inpainted_motion[..., :current_context_len] = input_motion

            # 4. Create the In-painting Mask
            # True/1.0 = Keep the ground truth (context)
            # False/0.0 = Generate new motion
            inpainting_mask = torch.zeros(shape, device=self.device)
            inpainting_mask[..., :current_context_len] = True  

            # 5. INJECT INTO MODEL_KWARGS
            # This is the crucial step. MDM looks for these specific keys to enforce constraints.
            model_kwargs['y']['inpainted_motion'] = inpainted_motion
            model_kwargs['y']['inpainting_mask']  = inpainting_mask.bool()

        if self.args.guidance_param != 1:
            model_kwargs['y']['scale'] = torch.ones(1, device=self.device) * self.args.guidance_param

        # Pre-encode text
        with torch.no_grad():
            model_kwargs['y']['text_embed'] = self.model.encode_text(model_kwargs['y']['text'])

            # Diffusion Loop
            sample = self.diffusion.p_sample_loop(
                self.model,
                (1, self.model.njoints, self.model.nfeats, n_frames),
                clip_denoised=False,
                model_kwargs=model_kwargs,
                skip_timesteps=0,  # Start from pure noise
                init_image=None,   # Not needed because we are using model_kwargs for inpainting
                progress=True
            )
            raw_sample = sample.clone()

            # Transform from internal representation (hml_vec) to XYZ positions
            if self.model.data_rep == 'hml_vec':
                n_joints = 22 if sample.shape[1] == 263 else 21
                sample = self.data.dataset.t2m_dataset.inv_transform(sample.cpu().permute(0, 2, 3, 1)).float()
                sample = recover_from_ric(sample, n_joints)
                sample = sample.view(-1, *sample.shape[2:]).permute(0, 2, 3, 1)

            # Convert rotations to XYZ if necessary
            rot2xyz_pose_rep = 'xyz' if self.model.data_rep in ['xyz', 'hml_vec'] else self.model.data_rep
            sample = self.model.rot2xyz(
                x=sample, mask=None, pose_rep=rot2xyz_pose_rep, glob=True, 
                translation=True, jointstype='smpl', vertstrans=True
            )

        return raw_sample, sample.squeeze().cpu().numpy()