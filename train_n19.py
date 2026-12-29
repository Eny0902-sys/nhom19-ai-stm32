import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

CSV_PATH = "nhom19_gestures.csv"
MODEL_PATH = "model_n19.pkl"

df = pd.read_csv(CSV_PATH)

# Tự động tách cột nhãn (hỗ trợ cả trường hợp cột 'label' ở đầu hoặc cuối file CSV)
if "label" in df.columns:
    y_raw = df["label"].astype(str).values
    X_raw = df.drop(columns=["label"]).values.astype(np.float32)
else:
    # Mặc định cột đầu tiên là nhãn, 42 cột sau là tọa độ (x, y)
    y_raw = df.iloc[:, 0].astype(str).values
    X_raw = df.iloc[:, 1:].values.astype(np.float32)

def augment_hand_sample(vec_42, angles_deg=(-25, -18, -10, -5, 0, 5, 10, 18, 25), include_flip=True):
    """Xoay cổ tay quanh gốc (0, 0) theo nhiều góc và lật gương để nhận cả 2 tay."""
    coords = vec_42.reshape(21, 2)
    variants = [coords]
    if include_flip:
        flipped = coords.copy()
        flipped[:, 0] = -flipped[:, 0]
        variants.append(flipped)

    augmented = []
    for base in variants:
        for deg in angles_deg:
            rad = np.deg2rad(deg)
            c, s = np.cos(rad), np.sin(rad)
            rot_mat = np.array([[c, -s], [s, c]], dtype=np.float32)
            rot = base @ rot_mat.T

            # Chuẩn hóa lại đúng như hàm normalize_hand() trong run_n19.py
            rot -= rot[0]
            max_val = np.max(np.abs(rot))
            if max_val > 0:
                rot /= max_val
            augmented.append(rot.flatten())
    return augmented

# Chia tập train/test trước khi nhân bản để đánh giá độ chính xác công bằng
X_tr_raw, X_te_raw, y_tr_raw, y_te_raw = train_test_split(
    X_raw, y_raw, test_size=0.2, random_state=42, stratify=y_raw
)

X_train_aug, y_train_aug = [], []
for x_vec, label in zip(X_tr_raw, y_tr_raw):
    for aug_vec in augment_hand_sample(x_vec):
        X_train_aug.append(aug_vec)
        y_train_aug.append(label)

X_train_aug = np.array(X_train_aug, dtype=np.float32)
y_train_aug = np.array(y_train_aug)

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train_aug, y_train_aug)

y_pred = model.predict(X_te_raw)
print(f"So mau goc: {len(X_raw)} | So mau train sau khi xoay goc: {len(X_train_aug)}")
print(f"Do chinh xac tren tap test goc: {accuracy_score(y_te_raw, y_pred) * 100:.2f}%")

with open(MODEL_PATH, "wb") as f:
    pickle.dump(model, f)
print(f"Da luu model moi vao {MODEL_PATH}!")
