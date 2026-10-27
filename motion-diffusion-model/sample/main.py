#!/usr/bin/env python3

import os
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
from .human import Human
from .robotV2 import Robot
from dynamixel_sdk import *
from .simple_generate import MotionGenerator






#model loading and init 
REPO_ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
motion_model = MotionGenerator(os.path.join(REPO_ROOT, "pretrained_models/humanml_trans_dec_512_bert/models_to_upload/humanml_trans_dec_512_bert/model000200000.pt"))
print("=========================")

texts_         = ["The person scratches his head using his left hand",
                  "the person claps his hands strongly",
                  "the person waves strngly to say goodye with its arm",
                  "the person stands still",]
motion_len     = [180,180,180,180,180]

all_motions    = []
context_frames = 50

last_frame = None

for i in range(len(texts_)):

    raw_output,motion = motion_model.generate(texts_[i], motion_len[i], input_motion = last_frame)
    motion = motion[...,context_frames:]

    last_frame = raw_output[...,-context_frames:]
    all_motions.append(motion)
    print(f"Generated clip {i+1}/{len(texts_)}")



human_model = Human()
robot_model = Robot()
robot_model.motors.turn_on()

fig = plt.figure(figsize=(8, 8))
ax1 = fig.add_subplot(121, projection='3d')
ax2 = fig.add_subplot(122, projection='3d')


for t in range(len(all_motions)):
    curent_motion = all_motions[t]
    for i in range(curent_motion.shape[-1]):

        #i = 50
        ax1.cla()
        human_model.plot_skeleton_22(ax1,curent_motion[...,i])
        ax2.cla()
        robot_model.plot_skeleton_22(ax2,curent_motion[...,i], show_limits = False)
        robot_model.move(curent_motion[...,i])

        ax1.set_title(texts_[t]) # Set the title


        plt.draw()
        plt.pause(0.001)
        #plt.show()
        #print(i)


robot_model.motors.turn_off()
