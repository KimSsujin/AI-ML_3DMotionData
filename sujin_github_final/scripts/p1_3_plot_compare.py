import numpy as np
import matplotlib.pyplot as plt

base = "el_HLUDDYJs"                                    
target = np.load(f"./data/processed/{base}_target.npy") # soomthing 전
smooth = np.load(f"./data/processed/{base}_smooth.npy") # soomthing 후

joint = 28                                              # 28번 = 오른쪽 발목
plt.plot(target[:, joint, 1], label="before")           # [모든 프레임, 28번 관절, y값]
plt.plot(smooth[:, joint, 1], label="after")
plt.xlabel("frame")
plt.ylabel("height (m)")
plt.legend()
plt.savefig("smooth_compare.png")                       
plt.show()