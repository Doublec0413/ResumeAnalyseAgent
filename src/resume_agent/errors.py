class PipelineError(Exception):
    def __init__(self, code: str, stage: str, user_message: str, retryable: bool = False):
        super().__init__(user_message); self.code = code; self.stage = stage; self.user_message = user_message; self.retryable = retryable
