"""Create segmentation overlay images."""

from rectify.utils.segmentation import save_segmentation_overlays


def run(build, logfile):
    save_segmentation_overlays(build)
