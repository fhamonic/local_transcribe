"""What front ends call, the command line and the window: the commands on a video, on a project and on the voice
library, which __all__ lists. Each is defined in a module of this package, with the steps and helpers it calls, but for
whisper_models(), in models.py: docs/architecture.md maps them."""
from local_transcribe.models import whisper_models
from local_transcribe.pipeline.name_cmd import Change, name_project
from local_transcribe.pipeline.open_cmd import open_project
from local_transcribe.pipeline.transcribe_cmd import transcribe_video, video_settings
from local_transcribe.pipeline.voices_cmd import add_from_file, add_from_project, remove_person, rename_person

__all__ = ["transcribe_video", "name_project", "Change", "add_from_project", "add_from_file", "remove_person",
           "rename_person", "whisper_models", "video_settings", "open_project"]
