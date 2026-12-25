import tkinter as tk
from tkinter import messagebox
import numpy as np
from sudoku_logic_gnn import SudokuGNNLogic


class SudokuApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Sudoku Solver")
        self.root.configure(bg="#DCE6F1")

        self.logic = SudokuGNNLogic()
        self.entries = [[None for _ in range(9)] for _ in range(9)]

        self.create_title()
        self.create_grid()
        self.create_button()

    # ===== TITLE =====
    def create_title(self):
        title = tk.Label(
            self.root,
            text="SUDOKU",
            font=("Segoe UI", 20, "bold"),
            bg="#DCE6F1",
            fg="#3A6EA5"
        )
        title.pack(pady=10)

    # ===== GRID =====
    def create_grid(self):
        frame = tk.Frame(self.root, bg="#DCE6F1")
        frame.pack()

        cell_size = 50

        for i in range(9):
            for j in range(9):

                # màu nhẹ xen kẽ
                if (i + j) % 2 == 0:
                    bg_color = "#F5F9FF"
                else:
                    bg_color = "#EAF1F8"

                cell_frame = tk.Frame(
                    frame,
                    width=cell_size,
                    height=cell_size,
                    bg="#4F81BD",  # màu viền
                    highlightthickness=1,
                    highlightbackground="#4F81BD"
                )
                cell_frame.grid(row=i, column=j)

                cell_frame.grid_propagate(False)

                e = tk.Entry(
                    cell_frame,
                    font=("Segoe UI", 16, "bold"),
                    justify="center",
                    bg=bg_color,
                    fg="#1A1A1A",
                    relief="flat",
                    bd=0
                )

                e.place(
                    relx=0.5,
                    rely=0.5,
                    anchor="center",
                    width=cell_size - 2,
                    height=cell_size - 2
                )

                self.entries[i][j] = e

    def clear(self):
        if messagebox.askyesno("Xác nhận", "Xóa toàn bộ bảng?"):
            for i in range(9):
                for j in range(9):
                    self.entries[i][j].delete(0, tk.END)

    # ===== BUTTON =====
    def create_button(self):
        frame = tk.Frame(self.root, bg="#DCE6F1")
        frame.pack(pady=20)

        solve_btn = tk.Button(
            frame,
            text="SOLVE",
            font=("Segoe UI", 14, "bold"),
            bg="#4F81BD",
            fg="white",
            activebackground="#3A6EA5",
            relief="flat",
            padx=30,
            pady=10,
            command=self.solve
        )
        solve_btn.pack(side="left", padx=10)

        clear_btn = tk.Button(
            frame,
            text="CLEAR",
            font=("Segoe UI", 14, "bold"),
            bg="#ADB5BD",
            fg="white",
            activebackground="#6C757D",
            relief="flat",
            padx=30,
            pady=10,
            command=self.clear
        )
        clear_btn.pack(side="left", padx=10)

    # ===== GET GRID =====
    def get_grid(self):
        grid = np.zeros((9, 9), dtype=int)
        for i in range(9):
            for j in range(9):
                val = self.entries[i][j].get()
                grid[i][j] = int(val) if val.isdigit() else 0
        return grid

    # ===== SET GRID =====
    def set_grid(self, solution, original_grid):
        for i in range(9):
            for j in range(9):
                val = solution[i][j]
                # Chỉ điền nếu ô đó khác 0
                if val != 0:
                    self.entries[i][j].delete(0, tk.END)
                    self.entries[i][j].insert(0, str(val))

                    # Nếu ô này vốn dĩ trống (đề bài bằng 0) thì đổi màu xanh cho nổi
                    if original_grid[i][j] == 0:
                        self.entries[i][j].config(fg="#4F81BD")  # Màu xanh AI
                    else:
                        self.entries[i][j].config(fg="#1A1A1A")  # Màu đen đề bài
                else:
                    self.entries[i][j].delete(0, tk.END)  # Nếu là 0 thì để trắng

    # ===== SOLVE =====
    def solve(self):
        try:
            initial_grid = self.get_grid()
            # Gửi bản copy đi giải để không làm hỏng dữ liệu gốc
            solution = self.logic.solve(initial_grid.copy())

            # Kiểm tra xem solution có thực sự khác initial_grid không
            if np.array_equal(solution, initial_grid) and np.any(initial_grid == 0):
                messagebox.showwarning("Thông báo", "Không tìm thấy lời giải cho bảng này!")

            self.set_grid(solution, initial_grid)
        except Exception as e:
            messagebox.showerror("Error", f"Lỗi: {str(e)}")


if __name__ == "__main__":
    root = tk.Tk()
    app = SudokuApp(root)
    root.mainloop()