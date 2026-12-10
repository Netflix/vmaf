import unittest

import numpy as np

from test.testutil import set_default_576_324_videos_for_testing
from vmaf.config import VmafConfig
from vmaf.core.quality_runner import PsnrQualityRunner
from vmaf.tools.misc import MyTestCase, QualityRunnerTestMixin, import_python_file
from vmaf.tools.stats import ListStats


class QualityRunnerTestMixinTest(MyTestCase, QualityRunnerTestMixin):

    def setUp(self):
        super().setUp()
        ref_path, dis_path, asset, asset_original = set_default_576_324_videos_for_testing()
        self.data = (
            [30.755063979166664, PsnrQualityRunner, asset, None],
        )

    def test_run_each(self):
        for data_each in self.data:
            self.run_each(*data_each)

    def test_plot_frame_scores(self):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        for data_each in self.data:
            new_data_each = data_each[1:]
            self.plot_frame_scores(ax, *new_data_each, label='src01_hrc01_576x324.yuv')
        ax.legend()
        ax.grid()
        # from vmaf.config import DisplayConfig; DisplayConfig.show(write_to_dir=None)


class MiscTest(unittest.TestCase):

    def test_import_python_file(self):
        ds = import_python_file(VmafConfig.test_resource_path('example_raw_dataset2.py'))
        self.assertEqual(ds.dataset_name, 'example')
        self.assertEqual(ds.yuv_fmt, 'yuv420p')
        self.assertEqual(ds.ref_videos[0]['content_id'], 0)
        self.assertEqual(ds.ref_videos[0]['path'], '/dir/yuv/checkerboard_1920_1080_10_3_0_0.yuv')
        self.assertEqual(ds.dis_videos[3]['content_id'], 1)
        self.assertEqual(ds.dis_videos[3]['asset_id'], 3)
        self.assertEqual(ds.dis_videos[3]['os'], [70, 75, 80, 85, 90])
        self.assertEqual(ds.dis_videos[3]['path'], '/dir/yuv/flat_1920_1080_10.yuv')

    def test_import_python_file_with_override(self):
        ds = import_python_file(VmafConfig.test_resource_path('example_raw_dataset2.py'), override={'dir': '/xyz'})
        self.assertEqual(ds.dataset_name, 'example')
        self.assertEqual(ds.yuv_fmt, 'yuv420p')
        self.assertEqual(ds.ref_videos[0]['content_id'], 0)
        self.assertEqual(ds.ref_videos[0]['path'], '/xyz/yuv/checkerboard_1920_1080_10_3_0_0.yuv')
        self.assertEqual(ds.dis_videos[3]['content_id'], 1)
        self.assertEqual(ds.dis_videos[3]['asset_id'], 3)
        self.assertEqual(ds.dis_videos[3]['os'], [70, 75, 80, 85, 90])
        self.assertEqual(ds.dis_videos[3]['path'], '/xyz/yuv/flat_1920_1080_10.yuv')

    def test_import_python_file_with_override_and_add_new(self):
        ds = import_python_file(VmafConfig.test_resource_path('example_raw_dataset3.py'),
                                override={'dir': '/xyz', 'quality_width': 960, 'quality_height': 540})
        self.assertEqual(ds.dataset_name, 'example')
        self.assertEqual(ds.yuv_fmt, 'yuv420p')
        self.assertEqual(ds.ref_videos[0]['content_id'], 0)
        self.assertEqual(ds.ref_videos[0]['path'], '/xyz/yuv/checkerboard_1920_1080_10_3_0_0.yuv')
        self.assertEqual(ds.dis_videos[3]['content_id'], 1)
        self.assertEqual(ds.dis_videos[3]['asset_id'], 3)
        self.assertEqual(ds.dis_videos[3]['os'], [70, 75, 80, 85, 90])
        self.assertEqual(ds.dis_videos[3]['path'], '/xyz/yuv/flat_1920_1080_10.yuv')
        self.assertEqual(ds.quality_width, 960)
        self.assertEqual(ds.quality_height, 540)

    def test_import_python_file_with_override_multiple_in_one_line(self):
        ds = import_python_file(VmafConfig.test_resource_path('example_raw_dataset4.py'),
                                override={'dir': '/xyz', 'quality_width': 960, 'quality_height': 540})
        self.assertEqual(ds.dataset_name, 'example')
        self.assertEqual(ds.yuv_fmt, 'yuv420p')
        self.assertEqual(ds.ref_videos[0]['content_id'], 0)
        self.assertEqual(ds.ref_videos[0]['path'], '/xyz/yuv/checkerboard_1920_1080_10_3_0_0.yuv')
        self.assertEqual(ds.dis_videos[3]['content_id'], 1)
        self.assertEqual(ds.dis_videos[3]['asset_id'], 3)
        self.assertEqual(ds.dis_videos[3]['os'], [70, 75, 80, 85, 90])
        self.assertEqual(ds.dis_videos[3]['path'], '/xyz/yuv/flat_1920_1080_10.yuv')
        self.assertEqual(ds.quality_width, 960)
        self.assertEqual(ds.quality_height, 540)



class ListStatsMovingAverageTest(unittest.TestCase):

    def test_moving_average_long_input_unchanged(self):
        # existing behavior for inputs longer than the window is preserved
        out = ListStats.moving_average([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 3, type='simple')
        np.testing.assert_allclose(out, [3.0, 3.0, 3.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])

    def test_moving_average_input_same_length_as_window(self):
        # used to raise IndexError: index 3 is out of bounds for axis 0 with size 3
        out = ListStats.moving_average([1, 2, 3], 3, type='simple')
        np.testing.assert_allclose(out, [2.0, 2.0, 2.0])

    def test_moving_average_input_shorter_than_window(self):
        # window shrinks to the input length: simple average of [4, 8] is 6
        out = ListStats.moving_average([4.0, 8.0], 5, type='simple')
        np.testing.assert_allclose(out, [6.0, 6.0])
        out = ListStats.moving_average([5.0], 2)
        np.testing.assert_allclose(out, [5.0])

    def test_moving_average_empty_input(self):
        out = ListStats.moving_average([], 2)
        self.assertEqual(len(out), 0)
