class Repetitions:
    def __init__(self, min_consecutive:int=2, default_value=None):
        if min_consecutive < 2:
            raise ValueError("min_consecutive must be at least 2")
        self.consecutive = min_consecutive
        self.current_accepted = default_value if default_value else None
        self.current_dragged = 0
        self.dragged_count = 0

    def __call__(self, new_value):
        if self.current_accepted is None:
            self.current_accepted = new_value
            return 0, new_value

        if new_value == self.current_accepted:
            return 0, self.current_accepted

        if new_value == self.current_dragged:
            self.dragged_count += 1
            if self.dragged_count >= self.consecutive:
                self.current_accepted = new_value
                to_correct = self.dragged_count - 1
                self.dragged_count = 0
                return to_correct, new_value
            else:
                return 0, self.current_accepted
        else:
            self.current_dragged = new_value
            self.dragged_count = 1
            return 0, self.current_accepted
