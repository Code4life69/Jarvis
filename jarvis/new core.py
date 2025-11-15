from .memory import MemoryManager
# ...
self.mem = MemoryManager.create(
    embed_model_name=self.cfg.embed_model_name,
    episode_collection="jarvis_episodes",
    docs_collection="jarvis_files",
)
