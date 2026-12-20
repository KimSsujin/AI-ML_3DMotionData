import json
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from p3_train_mlp import ActionMLP

# 1. 검증 문제와 정답 불러오기
X_val = np.load("data/dataset_smooth/X_val.npy") #data/dataset -> data/dataset_smooth -> data/dataset_angle -> data/dataset_combo
y_true = np.load("data/dataset_smooth/y_val.npy")
labels = json.load(open("data/dataset_smooth/labels.json", encoding="utf-8"))
class_names = list(labels.keys())             # ['Lunge', 'Skater jump', 'Squat']

# 2. 학습한 모델 불러오기
model = ActionMLP(num_classes=3) #실험2: ActionMLP(input_size=300, num_classes=3), 실험3: input_size=30 * 109, num_classes=3)
model.load_state_dict(torch.load("checkpoints/best_mlp_smooth.pth")) #best_mlp.pth → best_mlp_smooth.pth -> best_mlp_angle.pth

# 3. 모델에게 문제 풀게 하기
y_pred = model(torch.tensor(X_val)).argmax(dim=1).numpy()

# 4. 혼동 행렬 (교수님 코드 그대로)
cm = confusion_matrix(y_true, y_pred)
ConfusionMatrixDisplay(cm, display_labels=class_names).plot()
plt.savefig("results/confusion_matrix_smooth2.png")