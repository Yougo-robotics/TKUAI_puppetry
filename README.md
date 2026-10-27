# Text-to-Motion Puppetry Robot

This project makes a two-arm Dynamixel robot act out a text prompt, for example *"the person claps his hands strongly"*.

It is built on [Motion Diffusion Model (MDM)](https://github.com/guytevet/motion-diffusion-model) by Guy Tevet et al. MDM generates a human motion from the text. The code in `motion-diffusion-model/sample/` then retargets the hand trajectories onto the robot arms in real time.

## Repository layout

```
TKUAI_puppetry/
└── motion-diffusion-model/     MDM clone + robot code
    ├── sample/                 ← robot code lives here (main.py, robotV2.py, ...)
    ├── pretrained_models/      MDM checkpoints (not in git)
    ├── dataset/HumanML3D/      normalization stats + splits (not in git)
    ├── body_models/ glove/ t2m/  (not in git)
    └── ...                     upstream MDM code
```

## Architecture

```
text prompts (sample/main.py)
   │
   ▼
MotionGenerator (sample/simple_generate.py)
   MDM humanml_trans_dec_512_bert + DistilBERT text encoder
   output: 22 SMPL joints × XYZ × frames (20 fps)
   clips are chained with inpainting: the last 50 frames of clip i
   are fixed as context for clip i+1, so the transitions are smooth
   │
   ▼  for each frame
   ├─ Human.plot_skeleton_22   (sample/human.py)    left plot: human skeleton
   └─ Robot.move               (sample/robotV2.py)  right plot + real robot
        1. get_targets          keep only the wrists, scale human → robot (×400),
                                remove the torso rotation (spine3 / neck /
                                shoulder frame), mirror left/right
        2. ensure_point_limits  project each hand target into a self-collision
                                box and a reach sphere (r=160) around each shoulder
        3. get_best_solution    analytic 3-DOF IK per arm (L2=85.75, L3=80),
                                picks the solution closest to the previous one
        4. Motor.control_arms   (sample/motor_control.py)
                                [R0 R1 R2 L0 L1 L2 head0 head1] degrees → ticks,
                                sync-written to the Dynamixels
```

The retargeting matches end-effectors only. The robot follows the human's hand positions, not the human's joint angles. The two head motors are always sent to 0.

## Files

Files added on top of upstream MDM (paths relative to `motion-diffusion-model/`):

| File | Purpose |
|---|---|
| `sample/main.py` | Entry point: generates the clips, animates the plots and drives the robot |
| `sample/simple_generate.py` | `MotionGenerator`: loads MDM once, `generate(prompt, seconds, input_motion)` |
| `sample/robotV2.py` | `Robot`: kinematics, IK, workspace limits, retargeting, robot plot. `plot_interactive` gives slider-based IK debugging |
| `sample/human.py` | `Human`: 22-joint skeleton plot |
| `sample/motor_control.py` | `Motor`: Dynamixel port, torque and position control. Run it directly to send all motors to zero |
| `sample/dynamixel_tests.py` | Scans the serial port for Dynamixel IDs and baud rates |
| `text_promts/promt1.txt` | Example prompt for upstream `sample/generate.py` (not used by `main.py`) |

## Hardware

- 8 × Dynamixel X-series (XL430 / XC430 / 2XL430), protocol 2.0, IDs **11–18**
  - 11–13: right arm, 14–16: left arm, 17–18: head
- USB adapter on `/dev/ttyUSB0`, **1 000 000 baud**
- Zero position is 2048 ticks. Per-joint sign flips and offsets are in `Motor.control_arms`.

If the motors don't respond, run `python sample/dynamixel_tests.py` from `motion-diffusion-model/` to find their IDs and baud rate.

## Models and data

Everything except DistilBERT is in `motion-diffusion-model/`. The large files are excluded by `.gitignore`, so copy them over by hand when moving the project to another machine:

| Path | Used for |
|---|---|
| `pretrained_models/humanml_trans_dec_512_bert/models_to_upload/humanml_trans_dec_512_bert/model000200000.pt` | MDM checkpoint loaded by `main.py` (a `model000600000.pt` is also available) |
| `body_models/smpl/` | SMPL model |
| `dataset/HumanML3D/` (`Mean.npy`, `Std.npy`, splits) | Normalization and data-loader setup |
| `glove/`, `t2m/` | Evaluation only, not needed to run the robot |

DistilBERT (`distilbert/distilbert-base-uncased`, see `model/mdm.py`) is downloaded from the Hugging Face Hub on the first run, so that first run needs internet.

## Setup

```bash
conda activate mdm          # ~/anaconda3/envs/mdm (torch, transformers 4.30, spacy, clip)
pip install dynamixel-sdk   # already installed in the mdm env
sudo usermod -aG dialout $USER   # serial port access (log out/in afterwards)
```

`Motor.open_dynamixel_port` also runs `sudo chmod 666 /dev/ttyUSB0`, so it may ask for your password.

## Running

Run from inside `motion-diffusion-model/`, because the data paths are relative to it:

```bash
cd "/media/jaesik/New Volume/TKUAI_puppetry/motion-diffusion-model"
python -m sample.main
```

What happens:
1. All clips are generated first, which takes a while on the first run while the model loads.
2. The motors are torqued on and the robot replays the clips while the two plots animate.
3. Torque is switched off at the end.

To change what the robot does, edit `texts_` in `sample/main.py`. Note that `motion_len` is passed to `generate()` as **seconds**, and clips are capped at 196 frames (9.8 s).

## Safety notes

- Software clamping to the motors' position limits is **disabled** in `Motor.map_degrees_to_ticks`. The commented-out line re-enables it. Only the Cartesian box and sphere limits in `robotV2.py` protect the robot.
- If the script crashes mid-run, torque stays on. Run `python -c "from sample.motor_control import Motor; m=Motor(); m.open_dynamixel_port(); m.turn_off()"` from `motion-diffusion-model/`, or power-cycle the motors.

## Credits

Motion generation: [guytevet/motion-diffusion-model](https://github.com/guytevet/motion-diffusion-model) (MIT, see `motion-diffusion-model/LICENSE`). Their README is not included here. See the GitHub page for the original instructions, data downloads and citation.
