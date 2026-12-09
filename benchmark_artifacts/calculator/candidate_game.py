import tkinter as tk
from tkinter import messagebox
import random
import math

class WidgetGridApp:

    def __init__(self, root):
        self.root = root
        self.master = root
        self.root.title('Calculator')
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
        self.buttons = []
        buttons = [['7', '8', '9', '/'], ['4', '5', '6', '*'], ['1', '2', '3', '-'], ['C', '0', '=', '+']]
        for r, row in enumerate(buttons):
            for c, btn_text in enumerate(row):
                btn = tk.Button(self.grid_frame, text=btn_text, font=('Arial', 16), width=5, height=2, command=lambda v=btn_text: self.on_button_click(v))
                btn.grid(row=r, column=c, sticky='nsew', padx=2, pady=2)
                self.buttons.append([])
                self.buttons[r].append(btn)

    def on_button_click(self, value):
        if value == '=':
            try:
                result = eval(self.current_input)
                self.display_var.set(str(result))
            except ZeroDivisionError:
                self.display_var.set('Error: Division by zero')
            except Exception as e:
                self.display_var.set(f'Error: {str(e)}')
        elif value == 'C':
            self.current_input = ''
            self.display_var.set('')
        else:
            self.current_input += value
            self.display_var.set(self.current_input)

    def on_key_press(self, event):
        ch = event.char
        if event.keysym in ('Return', 'KP_Enter'):
            self.on_button_click('=')
        elif event.keysym == 'Escape':
            self.reset_game()
        elif ch and ch.isprintable() and (not ch.isspace()):
            self.on_button_click(ch.upper() if ch.isalpha() else ch)

    def reset_game(self):
        self.current_input = ''
        self.game_over = False
        for w in self.grid_frame.winfo_children():
            w.destroy()
        self.setup_ui()
        self._configure_grid_weights()

    def update_display(self):
        self.current_input = ''
        self.display_var.set('')
        if 'Error' in self.display_var.get():
            self.game_over = True
            self.display_var.set('Error: Calculation failed. Please reset.')
        else:
            self.game_over = False
            self.display_var.set('')

    def handle_reset(self):
        self.current_input = ''
        self.display_var.set('')
        self.game_over = False
        self.buttons = []
        self.display_label.config(text='0')

    def evaluate_expression(self):
        try:
            result = eval(self.current_input)
            self.display_var.set(str(result))
        except ZeroDivisionError:
            self.display_var.set('Error: Division by zero')
        except Exception as e:
            self.display_var.set(f'Error: {str(e)}')
if __name__ == '__main__':
    root = tk.Tk()
    app = WidgetGridApp(root)
    root.mainloop()
