"""Protect the two-interpolation/pixel-coordinate contract of rotated ROIs."""
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from soccer_lsd import SoccerLSD


def legacy_crop(image, rect):
    center, size, angle = rect
    matrix = cv2.getRotationMatrix2D(center, angle, 1)
    rotated = cv2.warpAffine(image, matrix, image.shape[1::-1], borderMode=cv2.BORDER_REFLECT)
    patch = cv2.getRectSubPix(rotated, tuple(map(int,size)), center)
    return patch, matrix, center, size


class RotatedCropTest(unittest.TestCase):
    def assert_same(self, image, rect):
        reference = legacy_crop(image, rect)
        current = SoccerLSD.crop_rotated_rect(image, rect)
        for a,b in zip(reference,current,strict=True):
            np.testing.assert_array_equal(a,b)

    def test_axes_fractional_centers_and_outside_borders(self):
        rng=np.random.default_rng(21)
        for shape in ((1,1),(2,5),(19,31),(71,93),(97,128)):
            for channels in (1,3):
                for dtype in (np.uint8,np.float32):
                    image=rng.integers(0,256,(*shape,channels),dtype=np.uint8).astype(dtype)
                    if channels==1:
                        image=image[...,0]
                    for angle in (0.,90.,-90.,33.7):
                        for center in ((0.,0.),(shape[1]-.125,shape[0]-.75),
                                       (shape[1]*.37,shape[0]*.31),(-2.25,shape[0]+3.5)):
                            self.assert_same(image,(center,(17.9,11.8),angle))

    def test_random_pixels_and_large_strides(self):
        rng=np.random.default_rng(104)
        for shape in ((73,95),(98,256),(137,383),(101,512)):
            for dtype in (np.uint8,np.float32):
                image=rng.integers(0,256,(*shape,3),dtype=np.uint8).astype(dtype)
                for _ in range(35):
                    center=tuple(map(float,rng.uniform((-15,-15),(shape[1]+15,shape[0]+15))))
                    size=tuple(map(float,rng.uniform((1,1),(shape[1]*1.4,shape[0]*1.4))))
                    self.assert_same(image,(center,size,float(rng.uniform(-180,180))))

    def test_noncontiguous_input_and_invalid_size(self):
        image=np.arange(60*80*3,dtype=np.uint8).reshape(60,80,3)[:,::2]
        self.assert_same(image,((16.25,19.75),(14.9,12.5),42.))
        for size in ((0.,5.),(5.,0.)):
            self.assert_same(image,((10.,10.),size,0.))

    def test_full_hd_width_with_guarded_simd_tail(self):
        rng=np.random.default_rng(2026)
        for dtype in (np.uint8,np.float32):
            image=rng.integers(0,256,(157,1920,3),dtype=np.uint8).astype(dtype)
            for _ in range(20):
                center=tuple(map(float,rng.uniform((-15,-15),(1935,172))))
                size=tuple(map(float,rng.uniform((1,1),(440,210))))
                self.assert_same(image,(center,size,float(rng.uniform(-180,180))))


if __name__=='__main__':
    cv2.setNumThreads(1)
    unittest.main()
