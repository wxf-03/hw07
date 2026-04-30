import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# ======================
# 1. 修改后的路径（选下面其中一种）
# ======================
# 方案A（推荐）：移到D盘后用这个
base_dir = "D:/chest_xray"
train_dir = os.path.join(base_dir, "train")
test_dir = os.path.join(base_dir, "test")

print(f"数据集路径：{base_dir}")
print(f"训练集路径：{train_dir}")

# 手动打印一下，确认文件夹存在
print("train文件夹是否存在：", os.path.exists(train_dir))
print("train/NORMAL是否存在：", os.path.exists(os.path.join(train_dir, "NORMAL")))
print("train/PNEUMONIA是否存在：", os.path.exists(os.path.join(train_dir, "PNEUMONIA")))

# ======================
# 2. 数据增强 & 加载
# ======================
img_size = 150
batch_size = 32

datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    validation_split=0.2
)

test_datagen = ImageDataGenerator(rescale=1./255)

train_generator = datagen.flow_from_directory(
    train_dir,
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode="binary",
    subset="training"
)

val_generator = datagen.flow_from_directory(
    train_dir,
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode="binary",
    subset="validation"
)

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=(img_size, img_size),
    batch_size=1,
    class_mode="binary",
    shuffle=False
)

# ======================
# 3. 搭建CNN模型
# ======================
model = Sequential([
    Conv2D(32, (3,3), activation="relu", input_shape=(img_size, img_size, 3)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation="relu"),
    MaxPooling2D(2,2),
    Conv2D(128, (3,3), activation="relu"),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(256, activation="relu"),
    Dropout(0.5),
    Dense(1, activation="sigmoid")
])

model.compile(optimizer=Adam(learning_rate=0.0001), loss="binary_crossentropy", metrics=["accuracy"])
model.summary()

# ======================
# 4. 训练模型
# ======================
epochs = 10
history = model.fit(
    train_generator,
    epochs=epochs,
    validation_data=val_generator
)

# ======================
# 5. 绘制训练曲线
# ======================
plt.figure(figsize=(12,4))
plt.subplot(1,2,1)
plt.plot(history.history["loss"], label="train loss")
plt.plot(history.history["val_loss"], label="val loss")
plt.title("Loss 曲线")
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history["accuracy"], label="train acc")
plt.plot(history.history["val_accuracy"], label="val acc")
plt.title("Accuracy 曲线")
plt.legend()
plt.savefig("training_curve.png")
plt.show()

# ======================
# 6. 测试集评估
# ======================
test_generator.reset()
preds = model.predict(test_generator, verbose=1)
y_pred = (preds > 0.5).astype(int).flatten()
y_true = test_generator.classes

print(classification_report(y_true, y_pred, target_names=["Normal","Pneumonia"]))

cm = confusion_matrix(y_true, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", 
            xticklabels=["Normal","Pneumonia"],
            yticklabels=["Normal","Pneumonia"])
plt.title("混淆矩阵")
plt.savefig("confusion_matrix.png")
plt.show()
# ======================
# 5. 绘制训练曲线（强制保存到 D:\人工智能通识\hw07）
# ======================
import os

# 你要保存的路径
save_path = r"D:\人工智能通识\hw07"
os.makedirs(save_path, exist_ok=True)  # 自动创建文件夹

plt.figure(figsize=(12,4))
plt.subplot(1,2,1)
plt.plot(history.history["loss"], label="train loss")
plt.plot(history.history["val_loss"], label="val loss")
plt.title("Loss 曲线")
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history["accuracy"], label="train acc")
plt.plot(history.history["val_accuracy"], label="val acc")
plt.title("Accuracy 曲线")
plt.legend()

plt.savefig(os.path.join(save_path, "training_curve.png"), dpi=300, bbox_inches="tight")
plt.close()
print("✅ 训练曲线已保存到：", os.path.join(save_path, "training_curve.png"))

# ======================
# 6. 混淆矩阵（也保存到 D:\人工智能通识\hw07）
# ======================
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", 
            xticklabels=["Normal","Pneumonia"],
            yticklabels=["Normal","Pneumonia"])
plt.title("混淆矩阵")
plt.xlabel("预测标签")
plt.ylabel("真实标签")

plt.savefig(os.path.join(save_path, "confusion_matrix.png"), dpi=300, bbox_inches="tight")
plt.close()
print("✅ 混淆矩阵已保存到：", os.path.join(save_path, "confusion_matrix.png"))