"""Per-episode alarm detection; querying an observation must not update history."""
from detector import Detector


def make_detector(settings):
    return Detector(settings.DANGER_DISPERSION_THRESHOLD,
                    settings.DANGER_MEAN_SPREAD_THRESHOLD,
                    settings.DANGER_STAGNATION_FRAMES,
                    settings.DANGER_STAGNATION_THRESHOLD)
