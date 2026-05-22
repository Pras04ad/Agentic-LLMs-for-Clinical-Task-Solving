class MemoryAgent:
    def __init__(self):
        self.memory = []

    def add(self, step, info):
        clean_info = info.split("Give a concise clinical answer")[-1].strip()
        self.memory.append(f"{step}: {clean_info}")

    def get_context(self):
        return "\n".join(self.memory)