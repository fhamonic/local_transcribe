"""What `local-transcribe devices` says, as data: the GPUs whisper-server can use, in the order `--device gpu:N` counts
them; where nemo-speech finds the speakers for each of them, and the GPUs it alone lists; whether voiceprints can be
made. Each is listed by a call of its own, so that a front end can show one before the next is listed. cli.py writes
them as lines."""
from dataclasses import dataclass
from pathlib import Path

from local_transcribe import nemo, supervisor, voiceprint, vulkan

ON_THEN_OFF, OFF = "on, then off", "off"  # how a GPU's attempts use ggml's cooperative matrices


def coopmat(attempts: list[supervisor.Attempt]) -> str | None:
    """ON_THEN_OFF when a GPU's attempts try cooperative matrices on, then off if that fails; OFF when they turn them
    off; None when they set nothing about them."""
    return ON_THEN_OFF if len(attempts) > 1 else OFF if "GGML_VK_DISABLE_COOPMAT" in attempts[0].env else None


@dataclass(frozen=True)
class Gpu:
    """A GPU as one engine reaches it."""
    device: vulkan.Device  # as the engine lists it: its index is the engine's own number, nemo-speech's vulkan:N
    coopmat: str | None  # coopmat() of its attempts


def _gpu(attempts: list[supervisor.Attempt]) -> Gpu:
    return Gpu(attempts[0].device, coopmat(attempts))


def gpus(server: Path, report=None) -> list[Gpu]:
    """whisper-server's GPUs, integrated ones included, in the order `--device gpu:N` counts them: a GPU's N is its
    place here. `report` hears of the listings that failed."""
    return [_gpu(attempts) for attempts in supervisor.gpu_attempts(server, report, lister=vulkan.list_devices)]


@dataclass(frozen=True)
class SpeakerGpus:
    """Where nemo-speech finds the speakers."""
    same: list[Gpu | None]  # for each of whisper-server's gpu:N, that GPU as nemo-speech lists it; None: the CPU
    only: list[Gpu]  # the GPUs nemo-speech alone lists, which it uses by default when they are discrete
    discrete: bool  # whether nemo-speech lists a discrete GPU; without one it finds the speakers on the CPU by default


def speaker_gpus(binary: Path, whisper_gpus: list[Gpu], report=None, warn=None) -> SpeakerGpus:
    """Where nemo-speech, `binary`, finds the speakers, for whisper-server's `whisper_gpus` (gpus()'s). `report` hears
    of the listings that failed, `warn` of nemo-speech's device lines that disagree with its JSON. Raises EngineError
    when nemo-speech cannot list its GPUs."""
    listed = vulkan.candidates(binary, report, lister=nemo.lister(warn))
    devices = [g.device for g in whisper_gpus]
    same = []
    for n in range(len(devices)):
        attempts = supervisor.same_gpu(n, devices, listed)
        same.append(_gpu(attempts) if attempts else None)
    known = set(supervisor.gpu_keys(devices))
    only = [_gpu(supervisor.device_attempts(d)) for d, key in zip(listed, supervisor.gpu_keys(listed))
            if key not in known]
    return SpeakerGpus(same, only, not all(d.integrated for d in listed))


@dataclass(frozen=True)
class Voiceprints:
    """Whether voiceprints can be made, which is on the CPU: the versions of the voices extra's packages, or why not."""
    versions: dict[str, str] | None  # voiceprint.Embedder.versions(); None when they cannot be made
    why_not: str | None


def voiceprints() -> Voiceprints:
    try:
        return Voiceprints(voiceprint.Embedder.versions(), None)
    except voiceprint.VoicesUnavailable as e:
        return Voiceprints(None, str(e))
