class NotFound(Exception):
    pass


class Refused(Exception):
    pass


class Outdated(Exception):
    def __init__(self, step: str, message: str, **kept):
        super().__init__(message)
        self.step, self.kept = step, kept


class Failed(Exception):
    def __init__(self, message: str, **kept):
        super().__init__(message)
        self.kept = kept
