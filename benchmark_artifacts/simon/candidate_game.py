import tkinter as tk
from tkinter import messagebox
import random
import math

class WidgetGridApp:

    def __init__(self, root):
        self.root = root
        self.master = root
        self.root.title('Simon Game')
        self.root.geometry('480x540')
        self.score = 0
        self.game_over = False
        self.current_input = ''
        self.display_var = tk.StringVar(value='')
        self.display_label = tk.Label(self.root, textvariable=self.display_var, font=('Arial', 18, 'bold'), bg='#1e1e2e', fg='white', anchor='center', padx=12, pady=12, relief=tk.SUNKEN, wraplength=440)
        self.display_label.pack(fill=tk.X, padx=8, pady=8)
        self.grid_frame = tk.Frame(self.root)
        self.grid_frame.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)
        self.setup_ui()
        self._configure_grid_weights()
        self.setup_controls()

    def _configure_grid_weights(self):
        try:
            cols, rows = self.grid_frame.grid_size()
            for r in range(rows):
                self.grid_frame.grid_rowconfigure(r, weight=1)
            for c in range(cols):
                self.grid_frame.grid_columnconfigure(c, weight=1)
        except Exception:
            pass

    def setup_controls(self):
        self.root.bind('<KeyPress>', self.on_key_press)

    def setup_ui(self):
        self.board = [[None for _ in range(4)] for _ in range(4)]
        self.sequence = []
        self.index = 0
        self.current_input = ''
        self.game_over = False
        for r in range(4):
            for c in range(4):
                btn = tk.Button(self.grid_frame, text='', command=lambda r=r, c=c: self.on_button_click(r, c))
                btn.grid(row=r, column=c, sticky='nsew', padx=2, pady=2)
                self.board[r][c] = btn

    def on_button_click(self, r, c):
        if self.game_over:
            return
        btn = self.board[r][c]
        if self.sequence:
            if btn['text'] == self.sequence[self.index]:
                self.current_input += btn['text']
                self.index += 1
                self.update_display()
                if self.index == len(self.sequence):
                    self.check_winner()
            else:
                self.game_over = True
                self.display_var.set('Game Over! Score: {}'.format(self.score))
                self.reset_game()
        else:
            self.sequence.append(btn['text'])
            self.current_input += btn['text']
            self.index += 1

    def on_key_press(self, event):
        if event.keysym in ('r', 'R', 'Escape'):
            self.reset_game()

    def reset_game(self):
        self.board = [[None for _ in range(4)] for _ in range(4)]
        self.sequence = []
        self.index = 0
        self.current_input = ''
        self.display_var.set('Sequence: ')
        self.score = 0
        for r in range(4):
            for c in range(4):
                btn = self.board[r][c]
                btn.config(text='', state=tk.NORMAL)

    def update_display(self):
        if self.game_over:
            self.display_var.set('Game Over! Score: {}'.format(self.score))
        else:
            self.display_var.set('Sequence: {}'.format(''.join(self.sequence[:self.index + 1])))

    def check_winner(self):
        if self.current_input == ''.join(self.sequence):
            self.score += 1
            self.display_var.set('Sequence: {} | Score: {}'.format(''.join(self.sequence), self.score))
            self.sequence.append(random.choice(['red', 'green', 'blue', 'yellow']))
            self.index = 0
            self.current_input = ''
            self.update_display()
            self.setup_next_round()
        else:
            self.game_over = True
            self.display_var.set('Game Over! Score: {}'.format(self.score))
            self.reset_game()

    def setup_next_round(self):
        for r in range(4):
            for c in range(4):
                btn = self.board[r][c]
                btn.config(text='', state=tk.NORMAL)
        for i in range(self.score):
            btn = self.board[self.sequence[i] % 4][self.sequence[i] // 4]
            btn.config(text=btn['text'], state=tk.DISABLED)
            self.root.after(500, lambda btn=btn: btn.config(text='', state=tk.NORMAL))
if __name__ == '__main__':
    root = tk.Tk()
    app = WidgetGridApp(root)
    root.mainloop()
