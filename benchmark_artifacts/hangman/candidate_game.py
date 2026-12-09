import tkinter as tk
from tkinter import messagebox
import random
import math

class WidgetGridApp:

    def __init__(self, root):
        self.root = root
        self.master = root
        self.root.title('Hangman')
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
        self.word = 'example'
        self.guesses = []
        self.attempts = 6
        self.display_var.set(''.join(['_' if char not in self.guesses else char for char in self.word]))
        for r in range(5):
            for c in range(5):
                btn = tk.Button(self.grid_frame, text=' ', font=('Arial', 24), width=4, height=2, command=lambda v=r * 5 + c: self.on_button_click(v))
                btn.grid(row=r, column=c, sticky='nsew', padx=2, pady=2)
                self.buttons = [[None] * 5 for _ in range(5)]
                self.buttons[r][c] = btn

    def on_button_click(self, value):
        if self.game_over:
            return
        letter = chr(value + ord('A'))
        if letter in self.guesses:
            return
        self.guesses.append(letter)
        self.display_var.set(''.join(['_' if char not in self.guesses else char for char in self.word]))
        if letter not in self.word:
            self.attempts -= 1
            self.display_label.config(text=f'Attempts left: {self.attempts}')
        if self.check_winner():
            self.display_var.set('You win!')
            self.game_over = True
        if self.attempts == 0:
            self.display_var.set(f'You lose! The word was: {self.word}')
            self.game_over = True

    def on_key_press(self, event):
        ch = event.char
        if event.keysym in ('Return', 'KP_Enter'):
            self.on_button_click('=')
        elif event.keysym == 'Escape':
            self.reset_game()
        elif ch and ch.isprintable() and (not ch.isspace()):
            self.on_button_click(ch.upper() if ch.isalpha() else ch)

    def reset_game(self):
        self.word = 'example'
        self.guesses = []
        self.attempts = 6
        self.display_var.set(''.join(['_' if char not in self.guesses else char for char in self.word]))
        self.game_over = False
        for r in range(5):
            for c in range(5):
                self.buttons[r][c].config(text=' ')

    def update_display(self):
        if self.game_over:
            return
        self.display_var.set(''.join(['_' if char not in self.guesses else char for char in self.word]))
        if self.check_winner():
            self.display_var.set('You win!')
            self.game_over = True
        if self.attempts == 0:
            self.display_var.set(f'You lose! The word was: {self.word}')
            self.game_over = True

    def check_winner(self):
        if all((char in self.guesses for char in self.word)):
            return True
        return False
if __name__ == '__main__':
    root = tk.Tk()
    app = WidgetGridApp(root)
    root.mainloop()
