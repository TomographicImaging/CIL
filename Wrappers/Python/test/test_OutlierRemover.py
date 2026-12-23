#  Copyright 2026 United Kingdom Research and Innovation
#  Copyright 2026 The University of Manchester
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
#
# Authors:
# CIL Developers, listed at: https://github.com/TomographicImaging/CIL/blob/master/NOTICE.txt

import unittest

import numpy
from utils import initialise_tests

from cil.framework import AcquisitionGeometry, ImageGeometry, VectorGeometry
from cil.processors import OutlierRemover

initialise_tests()


class TestOutlierRemover(unittest.TestCase):

    def setUp(self):
        ag = AcquisitionGeometry.create_Parallel3D()
        ag.set_panel([6, 5]).set_angles([0, 1, 2])
        self.data = ag.allocate(None)
        # every projection has a different level, so mixing them would show
        for i in range(3):
            self.data.array[i] = 10 * (i + 1)
        self.expected = self.data.array.copy()
        self.data.array[1, 2, 3] = 500
        self.data.array[2, 0, 0] = 0

    def test_bright(self):
        out = OutlierRemover(diff=5)(self.data)
        self.expected[2, 0, 0] = 0
        numpy.testing.assert_array_equal(out.array, self.expected)
        self.assertEqual(self.data.array[1, 2, 3], 500)

    def test_dark_in_place(self):
        OutlierRemover(diff=5, mode='dark')(self.data, out=self.data)
        self.expected[1, 2, 3] = 500
        numpy.testing.assert_array_equal(self.data.array, self.expected)

    def test_diff_is_a_threshold(self):
        original = self.data.array.copy()
        out = OutlierRemover(diff=480)(self.data)
        numpy.testing.assert_array_equal(out.array, original)

    def test_image_data_is_filtered_per_slice(self):
        data = ImageGeometry(5, 5, 2).allocate(1)
        data.array[1] = 100
        data.array[0, 2, 2] = 50
        out = OutlierRemover(diff=5, radius=2)(data)
        self.assertEqual(out.array[0, 2, 2], 1)
        self.assertTrue(numpy.all(out.array[1] == 100))

    def test_unsigned_integer_data_does_not_wrap(self):
        data = ImageGeometry(5, 5, dtype=numpy.uint16).allocate(2)
        data.array[2, 2] = 0
        out = OutlierRemover(diff=5, mode='bright')(data)
        numpy.testing.assert_array_equal(out.array, data.array)

    def test_bad_arguments(self):
        for kwargs in [{'diff': -1}, {'diff': 1, 'radius': 0}, {'diff': 1, 'radius': 1.5},
                       {'diff': 1, 'mode': 'both'}]:
            with self.assertRaises(ValueError):
                OutlierRemover(**kwargs)
        with self.assertRaises(TypeError):
            OutlierRemover(diff=1).set_input(VectorGeometry(3).allocate(0))


if __name__ == '__main__':
    unittest.main()
