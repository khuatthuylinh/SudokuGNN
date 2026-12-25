import numpy as np
import tensorflow as tf

class DeepGraphConv(tf.keras.layers.Layer):
    def __init__(self, units, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.dense = tf.keras.layers.Dense(units)
        self.bn = tf.keras.layers.BatchNormalization()

    def call(self, x, adj):
        adj = tf.cast(adj, tf.float32)
        support = self.dense(x)
        out = tf.matmul(adj, support)
        out = self.bn(out)
        return tf.nn.swish(out + x)

class SudokuGNNLogic:
    def __init__(self):
        try:
            self.model = tf.keras.models.load_model(
                "sudoku_gnn_best.h5",
                custom_objects={"DeepGraphConv": DeepGraphConv}
            )
        except Exception as e:
            print(f"Lỗi load model: {e}")

        self.adj = self.get_adjacency_matrix()

    def get_adjacency_matrix(self):
        adj = np.zeros((81, 81), dtype='float32')
        for i in range(81):
            r1, c1 = i // 9, i % 9
            for j in range(81):
                r2, c2 = j // 9, j % 9
                if r1 == r2 or c1 == c2 or (r1 // 3 == r2 // 3 and c1 // 3 == c2 // 3):
                    if i != j:
                        adj[i, j] = 1.0
        row_sum = adj.sum(axis=1)
        row_sum[row_sum == 0] = 1
        adj = adj / row_sum[:, np.newaxis]
        return adj.astype('float32')

    def encode(self, grid):
        nodes = np.zeros((81, 11), dtype='float32')
        flat = grid.flatten()
        for i, val in enumerate(flat):
            val = int(val)
            if 0 <= val <= 9:
                nodes[i, val] = 1.0
                if val != 0:
                    nodes[i, 10] = 1.0
        return np.array([nodes])

    def is_valid(self, grid, r, c, num):
        if num in grid[r, :]: return False
        if num in grid[:, c]: return False
        br, bc = (r // 3) * 3, (c // 3) * 3
        if num in grid[br:br + 3, bc:bc + 3].flatten(): return False
        return True

    def is_board_valid(self, grid):
        """Kiểm tra toàn bộ bảng nhập vào có vi phạm luật Sudoku không"""
        temp = grid.copy()
        for r in range(9):
            for c in range(9):
                val = temp[r, c]
                if val != 0:
                    temp[r, c] = 0
                    if not self.is_valid(temp, r, c, val):
                        return False
                    temp[r, c] = val
        return True

    def solve(self, grid):
        grid = grid.astype(int)
        if not self.is_board_valid(grid):
            raise ValueError("Đề bài nhập vào không hợp lệ hoặc bị trùng số!")

        # 1. AI dự báo ma trận xác suất ưu tiên
        x = self.encode(grid)
        probs = self.model.predict(x, verbose=0)[0]

        # 2. Xử lý Shape đầu ra của AI (đưa về dạng 9x9xN)
        if len(probs.shape) == 2:  # Nếu đầu ra phẳng 81xN
            probs = probs.reshape(9, 9, -1)

        def backtrack(curr_grid):
            for i in range(9):
                for j in range(9):
                    if curr_grid[i][j] == 0:
                        candidates = list(range(1, 10))

                        try:
                            candidates.sort(key=lambda n: -probs[i, j, n - 1])
                        except IndexError:
                            # Phòng hờ trường hợp model trả về ít hơn 9 lớp
                            pass

                        for num in candidates:
                            if self.is_valid(curr_grid, i, j, num):
                                curr_grid[i][j] = num
                                if backtrack(curr_grid):
                                    return True
                                curr_grid[i][j] = 0  # Quay lui
                        return False
            return True

        res_grid = grid.copy()
        if backtrack(res_grid):
            return res_grid
        else:
            return grid  # Không tìm thấy lời giải