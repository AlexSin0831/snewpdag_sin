"""
4TimeSeriesTo4Hist_Smoothing_Toy: build aligned SOFT histograms for one lag array 
                                  using Gassuian normal distribution as the smoothing kernel
                                  apply the pre-made functions in PairTimeSeriesToHist_Smoothing_Toy.py 
configuration: 
    in_ts1_field / in_hist1_field : field name of the TimeSeries / Histogram of det1
    in_ts2_field                  : field name of the TimeSeries of det2 (must be non-IceCube)
    in_ts3_field                  : field name of the TimeSeries of det3 (must be non-IceCube)
    in_ts4_field                  : field name of the TimeSeries of det4 (must be non-IceCube)

    out_hist_filed                : field name of the histograms output
    bin_width                     : bin-width of the histogram generated

    (Optional:)
    hist1_ic                      : if True, we analyse the histogram by IceCube.
                                    if False, we analyse the TimeSeries by IceCube. 
    window_start                  : the starting time of our region of interest to a detector's TimeSeries / Histogram
    window_size                   : how long should we pay attention to the TimeSeries / Histogram?
    lag_array_field               : field name of the lag dictionary (default: trials/lags)
    pixel_field                   : field name of the pixel list (default: trials/guess_sn_pixel)
    sigma_gnd                     : standard deviation of the Gaussian normal distribution
    impact_range                  : how wide can a time stamp smear out in our soft histogram?
    cache_hist1                   : True / False (reuse the soft histogram of det1 across pixels in the same alert)
    det1                          : name of the reference detector in TimeLagArray (default: IC)
    det2 / det3 / det4            : names of the other detectors in histogram order (defaults: SK, SNOP, JUNO)
"""

import numpy as np

from snewpdag.dag import Node
from snewpdag.dag.lib import fetch_field, store_field
from snewpdag.values import Hist1D, TimeSeries
from .PairTimeSeriesToHist_Smoothing_Toy import (
    gaussian_noise, shift_timeseries, ts_to_soft_hist, hard_hist_to_soft_hist,
)


class FourTimeSeriesTo4Hist_Smoothing_Toy(Node):
    def __init__(self, in_ts1_field=None, in_ts2_field=None, in_ts3_field=None,
                 in_ts4_field=None, out_hist_field=None, bin_width=None, **kwargs):
        if bin_width is None:
            bin_width = kwargs.pop('hist_bin_width', None)
        if bin_width is None:
            raise TypeError('bin_width is a compulsory argument in this node, thank you.')

        self.in_ts1_field = in_ts1_field
        self.in_ts2_field = in_ts2_field
        self.in_ts3_field = in_ts3_field
        self.in_ts4_field = in_ts4_field
        self.in_hist1_field = kwargs.pop('in_hist1_field', None)
        self.out_hist_field = out_hist_field
        self.bin_width = float(bin_width)

        self.window_start = kwargs.pop('window_start', None)
        self.window_size = kwargs.pop('window_size', None)
        self.sigma_gnd = kwargs.pop('sigma_gnd', 0.01)
        self.impact_range = kwargs.pop('impact_range', 0.05)
        self.hist1_ic = kwargs.pop('hist1_ic', False)
        self.cache_hist1 = kwargs.pop('cache_hist1', True)

        self.det1 = kwargs.pop('det1', 'IC')
        self.det2 = kwargs.pop('det2', 'SK')
        self.det3 = kwargs.pop('det3', 'SNOP')
        self.det4 = kwargs.pop('det4', 'JUNO')
        self.lag_array_field = kwargs.pop('lag_array_field', 'trials/lags')
        self.pixel_field = kwargs.pop('pixel_field', 'trials/guess_sn_pixel')

        if len({self.det1, self.det2, self.det3, self.det4}) != 4:
            raise ValueError('The four detector names must be distinct.')
        
        for value in (self.bin_width, self.sigma_gnd, self.impact_range):
            if not np.isfinite(value) or value <= 0:
                raise ValueError('bin_width, sigma_gnd and impact_range must be finite and positive.')
        super().__init__(**kwargs)

    def define_window(self, data_1, time_series, lag_arrays):
        if self.window_start is not None and self.window_size is not None:
            start = self.window_start
            stop = self.window_start + self.window_size
        else:
            starts = []
            stops = []
            if self.hist1_ic:
                starts.append(data_1.xlow)
                stops.append(data_1.xhigh)
            elif data_1.times.size > 0:
                starts.append(data_1.times.min())
                stops.append(data_1.times.max())
            for ts, lags in zip(time_series, lag_arrays):
                if ts.times.size > 0:
                    starts.append(ts.times.min() + lags.min())
                    stops.append(ts.times.max() + lags.max())
            if not starts:
                raise ValueError('Set window_start and window_size when all time series are empty.')
            start = min(starts)
            stop = max(stops)

        if not np.isfinite(start) or not np.isfinite(stop) or stop <= start:
            raise ValueError('Invalid time window, please adjust window_start and window_size.')
        nbins = int(np.ceil((stop - start) / self.bin_width))
        return float(start), float(stop), nbins

    def retrieve_lag(self, data):
        pixels, valid = fetch_field(data, self.pixel_field)
        if not valid:
            raise ValueError(f"Pixel field '{self.pixel_field}' is not found in data.")
        
        pixels = np.asarray(pixels)
        if pixels.ndim != 1 or pixels.size == 0 or not np.issubdtype(pixels.dtype, np.integer):
            raise ValueError('Expected a non-empty list of integer pixel numbers.')

        lag_data, valid = fetch_field(data, self.lag_array_field)
        if not valid:
            raise ValueError(f"Lag array field '{self.lag_array_field}' is not found in data.")
        if self.det1 in lag_data:
            raise ValueError(f"Detector '{self.det1}' must be the reference detector in TimeLagArray.")

        lag_arrays = []
        for detector in (self.det2, self.det3, self.det4):
            lags, valid = fetch_field(lag_data, (detector, 'lag'))
            if not valid:
                raise ValueError(f"Lags for detector '{detector}' are not found in data.")
            lags = np.asarray(lags, dtype=np.float64)
            if lags.shape != pixels.shape or not np.all(np.isfinite(lags)):
                raise ValueError(f"Expected one finite lag per pixel for detector '{detector}'.")
            lag_arrays.append(lags)
        return pixels, lag_arrays

    def alert(self, data):
        in_field = self.in_hist1_field if self.hist1_ic else self.in_ts1_field
        data_1, valid = fetch_field(data, in_field)
        data_type = Hist1D if self.hist1_ic else TimeSeries
        if not valid or not isinstance(data_1, data_type):
            raise ValueError(f"Expected {data_type.__name__} in field '{in_field}'.")

        time_series = []
        for in_field in (self.in_ts2_field, self.in_ts3_field, self.in_ts4_field):
            ts, valid = fetch_field(data, in_field)
            if not valid or not isinstance(ts, TimeSeries):
                raise ValueError(f"Expected TimeSeries in field '{in_field}'.")
            time_series.append(ts)

        pixels, lag_arrays = self.retrieve_lag(data)
        window_start, window_stop, nbins = self.define_window(data_1, time_series, lag_arrays)

        def kernel_contribution_calculator(offset):
            return gaussian_noise(offset, self.sigma_gnd)

        hist_args = (kernel_contribution_calculator, self.bin_width, self.impact_range, window_start, window_stop)
        
        # just choose the correct function
        if self.hist1_ic:
            make_hist1 = hard_hist_to_soft_hist
            hist1_input = data_1
        else:
            make_hist1 = ts_to_soft_hist
            hist1_input = data_1.times

        hist1 = make_hist1(hist1_input, *hist_args) if self.cache_hist1 else None

        # All four histograms use the same bin edges at every pixel.
        edges = window_start + np.arange(nbins + 1) * self.bin_width
        edges.flags.writeable = False
        histograms = []
        for pixel, *pixel_lags in zip(pixels, *lag_arrays):
            shifted_histograms = []
            for ts, lag in zip(time_series, pixel_lags):
                # TimeLagArray gives t_ref - t_detector. shift_timeseries subtracts its argument.
                shifted_times = shift_timeseries(ts.times, -lag)
                shifted_histograms.append(ts_to_soft_hist(shifted_times, *hist_args))
            hist2, hist3, hist4 = shifted_histograms
            histograms.append({
                'pixel': int(pixel),
                'hist1': hist1.copy() if hist1 is not None else make_hist1(hist1_input, *hist_args),
                'hist2': hist2,
                'hist3': hist3,
                'hist4': hist4,
                'edges': edges,
                'shifted_edges': edges,
                'start': window_start,
                'stop': float(edges[-1]),
                'bin_width': self.bin_width,
                'real_window_nbins': nbins
            })

        payload = {'histograms': histograms,
                   'detectors': (self.det1, self.det2, self.det3, self.det4),
                   'pixel_list': pixels.copy(),
                   'start': window_start,
                   'stop': float(edges[-1]),
                   'bin_width': self.bin_width,
                   'nbins': nbins,
                   }
        store_field(data, self.out_hist_field, payload)
        return True

