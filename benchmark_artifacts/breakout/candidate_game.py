import tkinter as tk
import random
import math
CANVAS_WIDTH = 600
CANVAS_HEIGHT = 400

class ArcadeGame:

    def __init__(self, root):
        self.root = root
        self.master = root
        self.root.title('Breakout')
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
        paddle_width = 100
        paddle_height = 20
        paddle_x = (CANVAS_WIDTH - paddle_width) // 2
        self.paddle = self.canvas.create_rectangle(paddle_x, CANVAS_HEIGHT - paddle_height, paddle_x + paddle_width, CANVAS_HEIGHT, fill='white')
        ball_radius = 10
        ball_x = (CANVAS_WIDTH - ball_radius * 2) // 2
        ball_y = CANVAS_HEIGHT - ball_radius * 2 - 10
        self.ball = self.canvas.create_oval(ball_x, ball_y, ball_x + ball_radius * 2, ball_y + ball_radius * 2, fill='white')
        brick_width = 50
        brick_height = 10
        brick_rows = 5
        brick_cols = 10
        brick_spacing = 5
        brick_x = (CANVAS_WIDTH - brick_width * brick_cols - (brick_cols - 1) * brick_spacing) // 2
        brick_y = 50
        self.bricks = []
        for row in range(brick_rows):
            for col in range(brick_cols):
                brick_id = self.canvas.create_rectangle(brick_x + col * (brick_width + brick_spacing), brick_y + row * (brick_height + brick_spacing), brick_x + (col + 1) * (brick_width + brick_spacing), brick_y + (row + 1) * (brick_height + brick_spacing), fill='red')
                self.bricks.append(brick_id)
        self.score = 0
        self.lives = 3

    def update_game(self):
        self.canvas.move(self.ball, 0, 5)
        ball_x1, ball_y1, ball_x2, ball_y2 = self.canvas.coords(self.ball)
        if ball_y1 <= 0:
            self.canvas.move(self.ball, 0, -5)
            self.score_label.config(text=f'Score: {self.score}  |  Lives: {self.lives}')
        elif ball_y2 >= CANVAS_HEIGHT:
            self.lives -= 1
            self.canvas.coords(self.ball, (CANVAS_WIDTH - 10) // 2, 200, (CANVAS_WIDTH + 10) // 2, 220)
            self.score_label.config(text=f'Score: {self.score}  |  Lives: {self.lives}')
        if self.check_collision(self.ball, self.paddle):
            self.canvas.move(self.ball, 0, -5)
        for brick_id in self.bricks[:]:
            brick_x1, brick_y1, brick_x2, brick_y2 = self.canvas.coords(brick_id)
            if self.check_collision(self.ball, brick_id):
                self.canvas.delete(brick_id)
                self.score += 10
                self.score_label.config(text=f'Score: {self.score}  |  Lives: {self.lives}')
                if len(self.bricks) == 0:
                    self.score += 50
                    self.score_label.config(text=f'Score: {self.score}  |  Lives: {self.lives}')
                    self.setup_game()
        if self.lives == 0:
            self.game_over = True
            self.score_label.config(text=f'Game Over! Score: {self.score}')

    def handle_key(self, key):
        if key == 'Left':
            if self.paddle.x1 > 0:
                self.canvas.move(self.paddle, -10, 0)
        elif key == 'Right':
            if self.paddle.x2 < CANVAS_WIDTH:
                self.canvas.move(self.paddle, 10, 0)

    def reset_game(self):
        self.score = 0
        self.score1 = 0
        self.score2 = 0
        self.game_over = False
        self.setup_game()
if __name__ == '__main__':
    root = tk.Tk()
    app = ArcadeGame(root)
    root.mainloop()
