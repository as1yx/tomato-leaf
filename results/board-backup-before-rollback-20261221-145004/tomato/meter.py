import image

from decision import measure_counts
from settings import BLUE_LAB, GREEN_LAB, GLARE_LAB, ROI, EDGE_MARGIN
from settings import MIN_LEAF_PX, MAX_LEAF_FRACTION, MIN_EDGE_PX


def white_pixels(mask, roi):
    _, _, width, height = roi
    bins = mask.get_histogram(roi=roi, l_bins=2, a_bins=2, b_bins=2).l_bins()
    return int(bins[1] * width * height + 0.5)


class GreenMeter:
    def __init__(self):
        _, _, self.width, self.height = ROI
        self.box = (0, 0, self.width, self.height)
        self.inner = (EDGE_MARGIN, EDGE_MARGIN, self.width - 2 * EDGE_MARGIN,
                      self.height - 2 * EDGE_MARGIN)
        self.area = self.width * self.height
        self.crop = image.Image(self.width, self.height, image.RGB565)
        self.leaf = image.Image(self.width, self.height, image.RGB565)
        self.work = image.Image(self.width, self.height, image.RGB565)

    def measure(self, frame):
        self.crop.draw_image(frame, 0, 0, roi=ROI)
        self.crop.copy_to(self.leaf)
        self.leaf.binary([BLUE_LAB], invert=True)
        # The foreground is the union of the non-blue connected regions.
        # Counting the mask itself retains interior holes and yellow/brown pixels.
        leaf_px = white_pixels(self.leaf, self.box)
        if leaf_px < MIN_LEAF_PX:
            return dict(status='too_small', green_pct=None, leaf_px=None, green_px=None)
        if leaf_px > MAX_LEAF_FRACTION * self.area:
            return dict(status='overfull', green_pct=None, leaf_px=None, green_px=None)
        edge_px = leaf_px - white_pixels(self.leaf, self.inner)
        if edge_px >= MIN_EDGE_PX:
            return dict(status='touches_edge', green_pct=None, leaf_px=None, green_px=None)

        self.crop.copy_to(self.work)
        self.work.binary([GREEN_LAB])
        self.work.b_and(self.leaf)
        green_px = white_pixels(self.work, self.box)

        self.crop.copy_to(self.work)
        self.work.binary([GLARE_LAB])
        self.work.b_and(self.leaf)
        glare_px = white_pixels(self.work, self.box)

        status, green_pct = measure_counts(leaf_px, green_px, glare_px, edge_px, self.area)
        return dict(status=status, green_pct=green_pct,
                    leaf_px=leaf_px if status == 'ok' else None,
                    green_px=green_px if status == 'ok' else None)
