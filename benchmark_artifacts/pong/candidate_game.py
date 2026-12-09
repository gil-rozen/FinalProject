import tkinter as tk
import random
import math
CANVAS_WIDTH = 600
CANVAS_HEIGHT = 400

class ArcadeGame:

    def __init__(self, root):
        self.root = root
        self.master = root
        self.root.title('Pong Game')
        self.root.resizable(False, False)
        self.score = 0
        self.score1 = 0
        self.score2 = 0
        self.game_over = False
        self.pressed_keys = set()
        self.score_label = tk.Label(self.root, text="Score: 0  |  Press 'R' to Restart", font=('Arial', 14, 'bold'), bg='#1e1e2e', fg='white', pady=6)
        self.score_label.pack(fill=tk.X)
        self.canvas = tk.Canvas(self.root, width=CANVAS_WIDTH, height=CANVAS_HEIGHT, bg='black', highlightthickness=0)
        self.canvas.pack()
        self.setup_game()
        self.setup_controls()

    def _to_bbox(self, obj):
        if isinstance(obj, int):
            c = self.canvas.coords(obj)
            if c and len(c) >= 4:
                return c[:4]
            if c and len(c) == 2:
                return [c[0] - 5, c[1] - 5, c[0] + 5, c[1] + 5]
            return None
        if isinstance(obj, (tuple, list)):
            if len(obj) == 4 and all((isinstance(v, (int, float)) for v in obj)):
                return list(obj)
            if len(obj) == 2 and all((isinstance(v, (int, float)) for v in obj)):
                return [obj[0], obj[1], obj[0], obj[1]]
        return None

    def check_collision(self, id1, id2):
        try:
            if isinstance(id2, (list, tuple, set)) and (not (len(id2) in (2, 4) and all((isinstance(v, (int, float)) for v in id2)))):
                return any((self.check_collision(id1, item) for item in id2))
            c1 = self._to_bbox(id1)
            c2 = self._to_bbox(id2)
            if not c1 or not c2:
                return False
            return not (c1[2] < c2[0] or c1[0] > c2[2] or c1[3] < c2[1] or (c1[1] > c2[3]))
        except Exception:
            return False

    def setup_controls(self):
        self.root.bind('<KeyPress>', self.on_key_press)
        self.root.bind('<KeyRelease>', self.on_key_release)
        self.root.after(25, self.game_loop)

    def on_key_press(self, event):
        self.pressed_keys.add(event.keysym)
        if event.keysym in ('r', 'R'):
            self.reset_game()
        else:
            self.handle_key(event.keysym)

    def on_key_release(self, event):
        self.pressed_keys.discard(event.keysym)

    def game_loop(self):
        if not self.game_over:
            self.update_game()
        self.root.after(25, self.game_loop)

    def setup_game(self):
        self.canvas.config(bg='black')
        self.score_label.config(text=f'Score: {self.score1}  |  {self.score2}')
        self.paddle1 = self.canvas.create_rectangle(10, 200, 30, 300, fill='white')
        self.paddle2 = self.canvas.create_rectangle(570, 200, 590, 300, fill='white')
        self.ball = self.canvas.create_oval(300, 200, 320, 220, fill='white')
        self.paddle1_speed = 5
        self.paddle2_speed = 5
        self.ball_speed_x = 3
        self.ball_speed_y = 3

    def update_game(self):
        self.move_paddles()
        self.update_ball()
        self.update_score()

    def handle_key(self, key):
        if key == 'w':
            self.pressed_keys.add('w')
        elif key == 's':
            self.pressed_keys.add('s')
        elif key == 'Up':
            self.pressed_keys.add('Up')
        elif key == 'Down':
            self.pressed_keys.add('Down')
        elif key == 'r':
            self.reset_game()

    def reset_game(self):
        self.score1 = 0
        self.score2 = 0
        self.score_label.config(text=f'Score: {self.score1}  |  {self.score2}')
        self.canvas.coords(self.ball, 300, 200, 320, 220)
        self.canvas.coords(self.paddle1, 10, 200, 30, 300)
        self.canvas.coords(self.paddle2, 570, 200, 590, 300)
        self.pressed_keys.clear()

    def move_paddles(self):
        if 'w' in self.pressed_keys:
            self.canvas.move(self.paddle1, 0, -self.paddle1_speed)
        if 's' in self.pressed_keys:
            self.canvas.move(self.paddle1, 0, self.paddle1_speed)
        if 'Up' in self.pressed_keys:
            self.canvas.move(self.paddle2, 0, -self.paddle2_speed)
        if 'Down' in self.pressed_keys:
            self.canvas.move(self.paddle2, 0, self.paddle2_speed)

    def update_ball(self):
        self.canvas.move(self.ball, self.ball_speed_x, self.ball_speed_y)
        x1, y1, x2, y2 = self.canvas.coords(self.ball)
        if y1 <= 0 or y2 >= CANVAS_HEIGHT:
            self.ball_speed_y *= -1
        if self.check_collision(self.ball, self.paddle1) or self.check_collision(self.ball, self.paddle2):
            self.ball_speed_x *= -1
        if x1 <= 0:
            self.score2 += 1
            self.score_label.config(text=f'Score: {self.score1}  |  {self.score2}')
            self.reset_game()
        elif x2 >= CANVAS_WIDTH:
            self.score1 += 1
            self.score_label.config(text=f'Score: {self.score1}  |  {self.score2}')
            self.reset_game()

    def update_score(self):
        if self.check_collision(self.ball, self.paddle1):
            self.score1 += 1
        elif self.check_collision(self.ball, self.paddle2):
            self.score2 += 1
        self.score_label.config(text=f'Score: {self.score1}  |  {self.score2}')
if __name__ == '__main__':
    root = tk.Tk()
    app = ArcadeGame(root)
    root.mainloop()
