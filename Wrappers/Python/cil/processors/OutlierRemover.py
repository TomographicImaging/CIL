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

from numbers import Integral

import numpy
from scipy.ndimage import median_filter

from cil.framework import DataProcessor, AcquisitionData, ImageData


class OutlierRemover(DataProcessor):
    r'''
    Replaces outlier pixels, such as zingers or dead pixels, with the local median.

    A pixel is a bright outlier if it is more than `diff` above the median of
    its neighbourhood, and a dark outlier if it is more than `diff` below it.
    All other pixels are left unchanged.

    For `AcquisitionData` the median is taken over the detector (`horizontal`
    and `vertical`) of each projection. For `ImageData` it is taken in the
    plane of each slice (`horizontal_x` and `horizontal_y`). Projections,
    slices and channels are never mixed.

    Parameters
    ----------
    diff : float
        The difference from the local median above which a pixel is an outlier,
        in the units of the data
    radius : int, default 1
        The number of pixels on each side of a pixel included in its
        neighbourhood, so the median window is `2 * radius + 1` pixels wide
    mode : str, default 'bright'
        Which outliers to replace: 'bright' or 'dark'

    Examples
    --------
    >>> processor = OutlierRemover(diff=0.5, radius=1, mode='bright')
    >>> processor.set_input(data)
    >>> corrected = processor.get_output()
    '''

    def __init__(self, diff, radius=1, mode='bright'):

        if diff is None or not diff >= 0:
            raise ValueError("`diff` must be zero or greater. Got {}".format(diff))
        if not isinstance(radius, Integral) or radius < 1:
            raise ValueError("`radius` must be a positive integer. Got {}".format(radius))
        if mode not in ('bright', 'dark'):
            raise ValueError("`mode` must be 'bright' or 'dark'. Got {}".format(mode))

        super(OutlierRemover, self).__init__(diff=diff, radius=radius, mode=mode)

    def check_input(self, data):

        if not isinstance(data, (AcquisitionData, ImageData)):
            raise TypeError('Processor supports only AcquisitionData and ImageData')

        if numpy.iscomplexobj(data.array):
            raise TypeError('Processor does not support complex data')

        if not any(label.startswith('horizontal') for label in data.dimension_labels):
            raise ValueError('Data must have a horizontal dimension')

        return True

    def process(self, out=None):

        data = self.get_input()
        array = data.as_array()

        # in an ImageData 'vertical' indexes the slices, so it is not part of the plane
        if isinstance(data, ImageData):
            spatial = ('horizontal_x', 'horizontal_y')
        else:
            spatial = ('horizontal', 'vertical')
        size = [2 * self.radius + 1 if label in spatial else 1 for label in data.dimension_labels]
        median = median_filter(array, size=size, mode='reflect')

        # compare rather than subtract, so unsigned integer data cannot wrap around
        if self.mode == 'bright':
            outliers = array > median.astype(numpy.float64) + self.diff
        else:
            outliers = array < median.astype(numpy.float64) - self.diff

        if out is None:
            out = data.copy()

        out.fill(numpy.where(outliers, median, array))

        return out
