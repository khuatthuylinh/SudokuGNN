import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt


# 1. Định nghĩa lớp GNN chuyên sâu với Residual Connection
class DeepGraphConv(layers.Layer):
    def __init__(self, units, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.dense = layers.Dense(units)
        self.bn = layers.BatchNormalization()

    def call(self, x, adj):
        support = self.dense(x)
        out = tf.matmul(adj, support)
        out = self.bn(out)
        return tf.nn.swish(out + x)  # Residual Connection để học sâu hơn

    def get_config(self):
        config = super().get_config()
        config.update({"units": self.units})
        return config


# 2. Tạo ma trận kề chuẩn hóa (Tránh bùng nổ gradient)
def get_adjacency_matrix():
    adj = np.zeros((81, 81), dtype='float32')
    for i in range(81):
        r1, c1 = i // 9, i % 9
        for j in range(81):
            r2, c2 = j // 9, j % 9
            if r1 == r2 or c1 == c2 or (r1 // 3 == r2 // 3 and c1 // 3 == c2 // 3):
                if i != j: adj[i, j] = 1.0
    row_sum = np.array(adj.sum(1))
    # Tránh chia cho 0 nếu có node cô lập (dù Sudoku không có)
    row_sum[row_sum == 0] = 1
    d_inv = np.power(row_sum, -1).flatten()
    d_mat = np.diag(d_inv)
    return d_mat.dot(adj)


# 3. Hàm vẽ biểu đồ
def plot_training_results(history):
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs_range = range(len(acc))

    plt.figure(figsize=(14, 6))

    # Biểu đồ Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy', color='#4CAF50', linewidth=2)
    plt.plot(epochs_range, val_acc, label='Validation Accuracy', color='#FF9800', linewidth=2)
    plt.title('Độ chính xác của mô hình (Accuracy)', fontsize=14)
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend(loc='lower right')
    plt.grid(True, linestyle='--', alpha=0.6)

    # Biểu đồ Loss
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss', color='#F44336', linewidth=2)
    plt.plot(epochs_range, val_loss, label='Validation Loss', color='#2196F3', linewidth=2)
    plt.title('Độ mất mát (Loss)', fontsize=14)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend(loc='upper right')
    plt.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    plt.show()


def train():
    try:
        df = pd.read_csv('sudoku.csv', nrows=100000)
    except FileNotFoundError:
        print("Lỗi: Không tìm thấy file sudoku.csv!")
        return

    X = []
    for q in df['quizzes']:
        nodes = np.zeros((81, 11))
        for i, char in enumerate(q):
            val = int(char)
            nodes[i, val] = 1.0
            if val != 0: nodes[i, 10] = 1.0
        X.append(nodes)
    X = np.array(X)

    Y = np.array([np.array([int(c) for c in s]).reshape((9, 9)) for s in df['solutions']]) - 1

    x_train, x_val, y_train, y_val = train_test_split(X, Y, test_size=0.1, random_state=42)
    adj = get_adjacency_matrix()

    # Xây dựng Model
    input_layer = layers.Input(shape=(81, 11))
    x = layers.Dense(128)(input_layer)

    for _ in range(5):
        x = DeepGraphConv(128)(x, adj)

    x = layers.Dropout(0.2)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(81 * 9)(x)
    output = layers.Reshape((9, 9, 9))(x)
    output = layers.Activation('softmax')(output)

    model = models.Model(inputs=input_layer, outputs=output)
    model.compile(optimizer=tf.keras.optimizers.Adam(0.0005),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    # Callbacks
    checkpoint = callbacks.ModelCheckpoint('sudoku_gnn_best.h5', monitor='val_accuracy',
                                           save_best_only=True, mode='max', verbose=1)
    early_stop = callbacks.EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True)
    reduce_lr = callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=0.00001)

    print("Bắt đầu huấn luyện")
    # Lưu toàn bộ quá trình vào biến history
    history = model.fit(
        x_train, y_train,
        epochs=40,
        batch_size=64,
        validation_data=(x_val, y_val),
        callbacks=[checkpoint, early_stop, reduce_lr]
    )

    print("Huấn luyện hoàn tất!")
    plot_training_results(history)


if __name__ == "__main__":
    train()